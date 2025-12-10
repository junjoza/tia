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

import platform
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Optional

import torch
import torch.nn as nn
import torchmetrics
from comet.models.base import CometModel
from torch.utils.data.dataloader import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.metric import Metric as TorchMetric
from tqdm import tqdm

from tia.train.metrics import Metrics
from tia.transformers import greedy_decode
from tia.transformers.youtube import build_transformer

from .checkpoint import CheckpointManager, EarlyStopping
from .schema import Config
from .utils import (
    build_scheduler,
    get_console_width,
    get_datasets,
    get_device,
    get_tokenizer,
    load_comet_model,
    model_preload,
)


class Trainer:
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

    def __init__(self, config_path: Path) -> None:
        self.device = get_device()
        self.config = Config.model_validate_json(config_path.read_bytes())
        # Metrcis
        metrics = Metrics()
        self.monitor = metrics[self.config.metrics.monitor]

        model_path_t = Template(self.config.model.path)
        self.ckpt_mng = CheckpointManager(
            model_path_t.safe_substitute(experiment=self.config.experiment),
            self.config.model.template,
            max_checkpoints=self.config.model.max_checkpoints,
            higher_is_better=self.monitor.higher_is_better,
            current_hyperparams=self.config.model.hyperparams,
        )
        model_file = self.ckpt_mng.load("latest")

        # Initialize early stopping if enabled
        self.early_stopping = None
        if self.config.early_stopping.enabled:
            self.early_stopping = EarlyStopping(
                patience=self.config.early_stopping.patience,
                min_delta=self.config.early_stopping.min_delta,
                higher_is_better=self.monitor.higher_is_better,
                verbose=self.config.early_stopping.verbose,
            )
            print(
                f"\nEarly stopping enabled: monitoring '{self.monitor.name}' "
                f"with patience={self.config.early_stopping.patience}"
            )

        self.tokenizer = get_tokenizer(self.config)
        self.train_dl, self.val_dl = get_datasets(
            self.config,
            self.tokenizer,
            samples=self.config.samples,
        )

        self.model = build_transformer(
            self.config.vocab_size,
            self.config.seq_len,
            device=self.device,
            **self.config.model.hyperparams.dict(),
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.optimizer.lr,
            betas=self.config.optimizer.betas,
            eps=self.config.optimizer.eps,
            weight_decay=self.config.optimizer.weight_decay,
        )
        total_steps = len(self.train_dl) * self.config.num_epochs
        self.scheduler = build_scheduler(
            self.optimizer, self.config.warmup_steps, total_steps
        )
        self.model = self.model.to(self.device)

        self.initial_epoch, self.global_step, self.val_steps = model_preload(
            self.model, self.optimizer, model_file
        )

        base = Path(self.config.metrics.path)
        template = Template(self.config.metrics.template)
        sub_folder = template.safe_substitute(
            date=datetime.now().strftime("%Y%m%d%H%M%S"),
            experiment=self.config.experiment,
            lr=f"lr_{self.config.optimizer.lr}",
        )
        metrics_path = base / sub_folder
        metrics_path.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(metrics_path)
        # self.writer.add_hparams(self.config.model.hyperparams.dict(), {})

        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=self.tokenizer.convert_tokens_to_ids(
                self.config.tokenizer.special_tokens.pad_token
            ),
        ).to(self.device)

        self.comet_model: Optional[CometModel] = None
        if platform.system() != "Darwin":
            self.comet_model = load_comet_model()

    def run(self) -> None:
        for epoch in range(self.initial_epoch, self.config.num_epochs):
            # Training
            self.epoch_training(epoch + 1)

            # Validation
            metrics = self.epoch_validation(epoch + 1)

            if not metrics:
                continue

            # Save checkpoint (with automatic top-k pruning if configured)
            self.ckpt_mng.save(
                self.model,
                self.optimizer,
                self.global_step,
                self.val_steps,
                epoch,
                metrics,
                self.monitor.name,
            )

            # Check early stopping if enabled
            if self.early_stopping is not None:
                monitor_metric = metrics.get(self.monitor.name)
                if monitor_metric is not None:
                    self.early_stopping(monitor_metric)
                    if self.early_stopping.early_stop:
                        print(f"\n{'=' * 80}")
                        print(f"Early stopping triggered at epoch {epoch + 1}")
                        print(
                            f"Best {self.monitor.name}: {self.early_stopping.best_score:.6f}"
                        )
                        print(f"{'=' * 80}\n")
                        break
                else:
                    print(
                        f"Warning: Monitored metric '{self.monitor.name}' "
                        f"not found in metrics: {list(metrics.keys())}"
                    )
        self.ckpt_mng.list(self.monitor.name)

    def epoch_training(self, epoch: int) -> None:
        self.model.train()
        avg_loss, self.global_step = self.teacher_forcing(
            epoch, self.global_step, self.train_dl, is_training=True
        )
        self.writer.add_scalar("train/avg_loss", avg_loss, epoch)
        self.writer.flush()

    def teacher_forcing(
        self,
        epoch: int,
        global_step: int,
        dataloader: DataLoader,
        is_training: bool = True,
    ) -> (float, int):
        iterator = tqdm(
            dataloader,
            desc=f"Epoch {epoch:03d}/{self.config.num_epochs}{' [Train]' if is_training else ' [Val]'}",
        )
        accumulative_loss = 0
        loss_count = 0
        tag = "train" if is_training else "validation"

        for batch in iterator:
            encoder_input = batch["encoder_input"].to(self.device)
            decoder_input = batch["decoder_input"].to(self.device)
            encoder_mask = batch["encoder_mask"].to(self.device)
            decoder_mask = batch["decoder_mask"].to(self.device)
            label = batch["label"].to(self.device)

            proj_output = self.model(
                encoder_input, decoder_input, encoder_mask, decoder_mask
            )

            # Compute the loss
            loss = self.loss_fn(
                proj_output.view(-1, self.tokenizer.vocab_size), label.view(-1)
            )

            accumulative_loss += loss.item()
            loss_count += 1

            self.writer.add_scalar(f"{tag}/loss", loss.item(), global_step)
            self.writer.flush()

            iterator.set_postfix({"loss": f"{loss.item():6.3f}"})
            global_step += 1

            if not is_training:
                continue

            # Backpropagate the loss
            loss.backward()

            # Update the weights
            self.optimizer.step()
            self.optimizer.zero_grad()

            self.scheduler.step()

        return accumulative_loss / loss_count, global_step

    def epoch_validation(self, epoch: int) -> Optional[dict[str, float]]:
        self.model.eval()
        score_metrics = {}

        # Validation Loss
        with torch.no_grad():
            score_metrics["avg_loss"], self.val_steps = self.teacher_forcing(
                epoch, self.val_steps, self.val_dl, is_training=False
            )

        if epoch % self.config.val_window:
            for name, score in score_metrics.items():
                self.writer.add_scalar(f"validation/{name}", score, epoch)
            self.writer.flush()
            return score_metrics

        # Metrics
        with torch.no_grad():
            metrics, examples = self.generate_metrics(epoch, self.config.num_examples)

        # Compute Final Metrics
        score_metrics.update(
            {name: metric.compute().item() for name, metric in metrics.items()}
        )

        # Dump Score metrics
        for name, score in score_metrics.items():
            self.writer.add_scalar(f"validation/{name}", score, epoch)
        self.writer.flush()

        # Dump Examples
        console_width = get_console_width()
        print(f"\n{' VALIDATION EXAMPLES ':=^{console_width}}")
        for i, (src, ref, pred, talk_id) in enumerate(
            zip(examples[0], examples[1], examples[2], examples[3])
        ):
            # Console output
            print(f"\n{f' Talk_id {talk_id} ':-^{console_width}}")
            print(f"{'SOURCE: ':>12}{src}")
            print(f"{'TARGET: ':>12}{ref}")
            print(f"{'PREDICTED: ':>12}{pred}")
            print(f"{'=' * console_width}")

            # TensorBoard logging (per epoch)
            self.writer.add_text(f"examples/epoch_{epoch}/source_{i}", src, epoch)
            self.writer.add_text(f"examples/epoch_{epoch}/reference_{i}", ref, epoch)
            self.writer.add_text(f"examples/epoch_{epoch}/prediction_{i}", pred, epoch)

        self.writer.flush()

        return score_metrics

    def generate_metrics(
        self, epoch, num_examples: int = 3
    ) -> (dict[str, TorchMetric], tuple[list, list, list, list]):
        bos_token = self.config.tokenizer.special_tokens.bos_token
        eos_token = self.config.tokenizer.special_tokens.eos_token
        pad_token = self.config.tokenizer.special_tokens.pad_token
        coverage = (
            min(1.0, max(self.config.val_coverage, 0.0))
            if self.config.val_coverage is not None
            else 1.0
        )

        # Init Metrics
        metrics = {
            "bleu": torchmetrics.BLEUScore(),
            "sacrebleu": torchmetrics.SacreBLEUScore(),
            "wer": torchmetrics.WordErrorRate(),
            "cer": torchmetrics.CharErrorRate(),
        }

        # Reset Metrics
        for metric in metrics.values():
            metric.reset()

        example_sources = []
        example_references = []
        example_predictions = []
        example_ids = []

        max_batch_size = int(len(self.val_dl) * coverage)

        # Main validation loop
        iterator = tqdm(
            enumerate(self.val_dl),
            desc=f"Epoch {epoch:03d}/{self.config.num_epochs} [Metrics]",
            total=max_batch_size,
        )

        for index, batch in iterator:
            encoder_input = batch["encoder_input"].to(self.device)  # (b, seq_len)
            encoder_mask = batch["encoder_mask"].to(self.device)  # (b, 1, 1, seq_len)
            references = [[r] for r in batch["tgt_text"]]
            ids = batch["talk_id"]

            model_out = greedy_decode(
                self.model,
                encoder_input,
                encoder_mask,
                self.config.seq_len,
                self.device,
                self.tokenizer.convert_tokens_to_ids(bos_token),
                self.tokenizer.convert_tokens_to_ids(eos_token),
                self.tokenizer.convert_tokens_to_ids(pad_token),
            )

            predictions = []
            for i in range(encoder_input.size(0)):
                pred_tokens = model_out[i].cpu().numpy()
                prediction = self.tokenizer.decode(
                    pred_tokens, skip_special_tokens=True
                )
                predictions.append(prediction)

            # Update metrics
            for name, metric in metrics.items():
                if name in ("sacrebleu", "bleu"):
                    metric.update(predictions, references)
                else:
                    metric.update(predictions, batch["tgt_text"])

            # Collect examples for logging (only first N)
            if len(example_predictions) < num_examples:
                take = min(num_examples - len(example_predictions), len(references))
                for i in range(take):
                    example_sources.append(batch["src_text"][i])
                    example_references.append(references[i][0])
                    example_predictions.append(predictions[i])
                    example_ids.append(ids[i])
            if index + 1 >= max_batch_size:
                break
        return metrics, (
            example_sources,
            example_references,
            example_predictions,
            example_ids,
        )
