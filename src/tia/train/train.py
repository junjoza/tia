"""Training loop and validation for transformer model.

This module implements the main training loop for the transformer-based
machine translation model, including validation, metric computation, and
checkpoint management.

Key Features:
    - Full training loop with progress tracking via tqdm
    - Validation loop with greedy decoding
    - Automatic checkpoint saving based on metrics
    - TensorBoard logging for loss and metrics
    - Support for resuming from checkpoints
    - Cross-entropy loss with label smoothing

The training process:
    1. Load configuration and initialize model
    2. Resume from checkpoint if available
    3. For each epoch:
        a. Train on batches with backpropagation
        b. Run validation and compute metrics (CER, WER, BLEU)
        c. Save checkpoint with current metrics
    4. Log all metrics to TensorBoard

Example:
    >>> from pathlib import Path
    >>> config_path = Path('config.json')
    >>> train(config_path)
"""

from tokenizers import Tokenizer
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from tia.transformers import greedy_decode
from tia.transformers.youtube import build_transformer

from .checkpoint import CheckpointManager, EarlyStopping
from .schema import Config
from .utils import get_datasets, get_device, get_metrics, get_tokenizer, model_preload


def run_validation(
    model,
    validation_ds,
    tokenizer: Tokenizer,
    max_len,
    device,
    global_step,
    writer,
    num_examples=2,
) -> dict[str, float]:
    """Run validation loop and compute translation quality metrics.

    Performs greedy decoding on the validation set and computes character error
    rate (CER), word error rate (WER), and BLEU score. Prints example translations
    to console and logs all metrics to TensorBoard.

    Args:
        model: Trained transformer model in eval mode
        validation_ds: Validation dataloader (batch size must be 1)
        tokenizer: Tokenizer for decoding model outputs
        max_len: Maximum sequence length for decoding
        device: Torch device (cpu/cuda/mps)
        global_step: Current global training step for logging
        writer: TensorBoard SummaryWriter for metric logging
        num_examples: Number of translation examples to print to console (default: 2)

    Returns:
        Dictionary with validation metrics: {'cer': float, 'wer': float, 'bleu': float}

    Note:
        The validation dataloader must have batch_size=1 for greedy decoding.
    """
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []
    eos_id = tokenizer.convert_tokens_to_ids('<EOS>')

    try:
        # get the console window width
        console_width = os.get_terminal_size().columns
    except:
        # If we can't get the console width, use 80 as default
        console_width = 80

    with torch.no_grad():
        batch_iter = tqdm(
            validation_ds,
            desc="Running validation loop",
            position=1,
            total=len(validation_ds),
        )
        for batch in batch_iter:
            count += 1
            encoder_input = batch["encoder_input"].to(device)  # (b, seq_len)
            encoder_mask = batch["encoder_mask"].to(device)  # (b, 1, 1, seq_len)

            model_out = greedy_decode(
                model,
                encoder_input,
                encoder_mask,
                tokenizer,
                max_len,
                device,
            )

            # model_out: [batch, T]
            model_out = model_out.detach().cpu().numpy()

            for b in range(encoder_input.size(0)):
                source_text = batch["src_text"][b]
                target_text = batch["tgt_text"][b]
                model_out_text = tokenizer.decode(model_out[b], skip_special_tokens=True)

                source_texts.append(source_text)
                expected.append(target_text)
                predicted.append(model_out_text)

                if count < num_examples:
                    batch_iter.write("-" * console_width)
                    batch_iter.write(f"{'SOURCE: ':>12}{source_text}")
                    batch_iter.write(f"{'TARGET: ':>12}{target_text}")
                    batch_iter.write(f"{'PREDICTED: ':>12}{model_out_text}")
                count += 1

    return get_metrics(writer, source_texts, expected, predicted, global_step)


def train(config_path: Path) -> None:
    """Main training function for transformer model with early stopping and top-k checkpoints.

    Orchestrates the complete training pipeline including:
        - Device selection and configuration loading
        - Model, tokenizer, and dataloader initialization
        - Checkpoint loading for resume capability
        - Training loop with backpropagation
        - Validation and metric computation
        - Checkpoint saving with automatic top-k pruning
        - Early stopping to prevent overfitting
        - TensorBoard logging

    The function automatically:
        - Detects best available device (CUDA > MPS > CPU)
        - Resumes from latest checkpoint if available
        - Logs training loss and validation metrics to TensorBoard
        - Saves checkpoints after each epoch with BLEU score
        - Removes worst checkpoints when max_checkpoints limit is exceeded
        - Stops training early if monitored metric doesn't improve

    Args:
        config_path: Path to JSON configuration file containing all training parameters

    Raises:
        FileNotFoundError: If config_path does not exist
        ValidationError: If configuration JSON is invalid

    Example:
        >>> from pathlib import Path
        >>> config = Path('configs/train_config.json')
        >>> train(config)

    Configuration Features:
        - Set model.max_checkpoints to limit number of saved checkpoints
        - Set model.higher_is_better to specify metric optimization direction
        - Enable early_stopping.enabled to use early stopping
        - Configure early_stopping.patience for number of epochs to wait
        - Set early_stopping.monitor to track specific metric ('bleu', 'cer', 'wer')
    """
    device = get_device()
    config = Config.model_validate_json(config_path.read_bytes())

    # Initialize checkpoint manager with top-k configuration
    ckpts = CheckpointManager(
        config.model.path,
        config.model.template,
        max_checkpoints=config.model.max_checkpoints,
        higher_is_better=config.model.higher_is_better,
    )
    model_file = ckpts.load("latest")

    # Initialize early stopping if enabled
    early_stopping = None
    if config.early_stopping.enabled:
        early_stopping = EarlyStopping(
            patience=config.early_stopping.patience,
            min_delta=config.early_stopping.min_delta,
            higher_is_better=config.early_stopping.higher_is_better,
            verbose=config.early_stopping.verbose,
        )
        print(f"\nEarly stopping enabled: monitoring '{config.early_stopping.monitor}' "
              f"with patience={config.early_stopping.patience}")

    tokenizer = get_tokenizer(config)
    train_dl, val_dl = get_datasets(config, tokenizer)

    model = build_transformer(config.vocab_size, config.seq_len, config.d_model, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-9)
    model = model.to(device)

    initial_epoch, global_step = model_preload(model, optimizer, model_file)

    metrics_path = Path(config.metrics.path)
    metrics_path.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(config.metrics.path)

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tokenizer.convert_tokens_to_ids(
            config.tokenizer.special_tokens.pad_token
        ),
        label_smoothing=0.1,
    ).to(device)

    for epoch in range(initial_epoch, config.num_epochs):
        model.train()
        batch_iterator = tqdm(
            enumerate(train_dl),
            desc=f"Epoch {epoch + 1:03d}/{config.num_epochs}",
            total=len(train_dl),
        )

        def log(msg):
            batch_iterator.write(msg)

        for idx, batch in batch_iterator:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)

            # Run the tensors through the encoder, decoder and theprojection layer
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(
                encoder_output, encoder_mask, decoder_input, decoder_mask
            )
            proj_output = model.project(decoder_output)

            # Compare the output with the label
            label = batch["label"].to(device)

            # Compute the output with the label
            loss = loss_fn(proj_output.view(-1, tokenizer.vocab_size), label.view(-1))
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

            # Log the loss
            writer.add_scalar("train loss", loss.item(), global_step)
            writer.flush()

            # Backpropagate the loss
            loss.backward()

            # Update the weights
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

        metrics = run_validation(
            model,
            val_dl,
            tokenizer,
            config.seq_len,
            device,
            global_step,
            writer,
            num_examples=5
        )

        # Save checkpoint (with automatic top-k pruning if configured)
        ckpts.save(model, optimizer, global_step, epoch, metrics, 'sacrebleu')

        # Check early stopping if enabled
        if early_stopping is not None:
            monitor_metric = metrics.get(config.early_stopping.monitor)
            if monitor_metric is not None:
                early_stopping(monitor_metric)
                if early_stopping.early_stop:
                    print(f"\n{'='*80}")
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    print(f"Best {config.early_stopping.monitor}: {early_stopping.best_score:.6f}")
                    print(f"{'='*80}\n")
                    break
            else:
                print(f"Warning: Monitored metric '{config.early_stopping.monitor}' "
                      f"not found in metrics: {list(metrics.keys())}")
