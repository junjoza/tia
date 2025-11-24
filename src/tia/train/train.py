import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from tia.transformers import greedy_decode
from tia.transformers.youtube import build_transformer

from .checkpoint import CheckpointManager
from .schema import Config
from .utils import get_datasets, get_device, get_metrics, get_tokenizer, model_preload


def run_validation(
    model,
    validation_ds,
    tokenizer,
    max_len,
    device,
    global_step,
    writer,
    num_examples=2,
) -> dict[str, float]:
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []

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

            # check that the batch size is 1
            assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            model_out = greedy_decode(
                model,
                encoder_input,
                encoder_mask,
                tokenizer,
                max_len,
                device,
            )

            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            model_out_text = tokenizer.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            # Print the source, target and model output
            batch_iter.write("-" * console_width)
            batch_iter.write(f"{'SOURCE: ':>12}{source_text}")
            batch_iter.write(f"{'TARGET: ':>12}{target_text}")
            batch_iter.write(f"{'PREDICTED: ':>12}{model_out_text}")

            if count == num_examples:
                batch_iter.write("-" * console_width)
                break

    return get_metrics(writer, expected, predicted, global_step)


def train(config_path: Path):
    device = get_device()
    config = Config.model_validate_json(config_path.read_bytes())
    ckpts = CheckpointManager(config.model.path, config.model.template)
    model_file = ckpts.load("latest")

    tokenizer = get_tokenizer(config)
    train_dl, val_dl = get_datasets(config, tokenizer)

    model = build_transformer(config.vocab_size, config.seq_len, config.d_model)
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
            batch_iterator.wirte(msg)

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
            log,
            global_step,
            writer,
        )
        ckpts.save(model, optimizer, global_step, epoch, metrics, 'bleu')
