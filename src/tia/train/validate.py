import json
from pathlib import Path

import torch
from tqdm import tqdm

from tia.train.schema import Config, HyperParams
from tia.train.utils import get_datasets, get_device, get_tokenizer
from tia.transformers import greedy_decode
from tia.transformers.youtube import build_transformer


def validate_checkpoints(config_path: Path, base_dir: Path, out_dir: Path) -> None:
    config = Config.model_validate_json(config_path.read_bytes())
    tokenizer = get_tokenizer(config)
    t_config = config.tokenizer

    device = get_device()

    print("Getting models paths...")
    models_dir = [model_dir for model_dir in base_dir.iterdir()]
    models_dir.sort()

    bos_token = t_config.special_tokens.bos_token
    eos_token = t_config.special_tokens.eos_token
    pad_token = t_config.special_tokens.pad_token

    results = {}

    _, val_dataloader = get_datasets(
        config,
        tokenizer,
        samples=config.samples,
    )
    coverage = 0.5
    max_batch_size = int(len(val_dataloader) * coverage)

    for model_dir in tqdm(models_dir, desc="Models"):
        checkpoints = [checkpoint for checkpoint in model_dir.iterdir()]
        results[model_dir.name] = {}

        ckpt_iter = tqdm(
            checkpoints,
            desc="checkpoints",
            position=1,
            leave=False,
        )

        for ckpt_path in ckpt_iter:
            # Load the model
            state = torch.load(ckpt_path, map_location=device)
            epoch = state["epoch"]
            hyperparams = HyperParams(**state["hyperparams"])

            model = build_transformer(
                config.vocab_size,
                config.seq_len,
                device=device,
                **hyperparams.dict(),
            )
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            model.to(device)

            # Init vars
            srcs, refs, hyps = [], [], []

            for curr_index, batch in tqdm(
                enumerate(val_dataloader),
                desc="Translations",
                position=2,
                total=max_batch_size,
                leave=False,
            ):
                encoder_input = batch["encoder_input"].to(device)  # (b, seq_len)
                encoder_mask = batch["encoder_mask"].to(device)  # (b, 1, 1, seq_len)
                refs.extend([r for r in batch["tgt_text"]])
                srcs.extend([s for s in batch["src_text"]])

                model_out = greedy_decode(
                    model,
                    encoder_input,
                    encoder_mask,
                    config.seq_len,
                    device,
                    tokenizer.convert_tokens_to_ids(bos_token),
                    tokenizer.convert_tokens_to_ids(eos_token),
                    tokenizer.convert_tokens_to_ids(pad_token),
                )

                for i in range(encoder_input.size(0)):
                    pred_tokens = model_out[i].cpu().numpy()
                    prediction = tokenizer.decode(pred_tokens, skip_special_tokens=True)
                    hyps.append(prediction)

                if curr_index + 1 >= max_batch_size:
                    break

            assert len(srcs) == len(refs) and len(refs) == len(hyps), "Error in format"

            # Open TensorBoard experiment
            experiment = f"{model_dir.name}-lr_5e-05"
            data = [{"src": s, "ref": r, "mt": h} for s, r, h in zip(srcs, refs, hyps)]
            output = {
                "epoch": epoch + 1,
                "hyperparams": hyperparams.dict(),
                "experiment": experiment,
                "data": data,
            }
            out_base = out_dir / f"{model_dir.name}"
            out_base.mkdir(parents=True, exist_ok=True)
            out_file = out_base / f"{ckpt_path.stem}.jsonl"

            with out_file.open("w") as f:
                f.write(json.dumps(output) + "\n")
