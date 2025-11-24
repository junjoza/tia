from pathlib import Path

import pandas as pd
import torch
import torchmetrics
from torch.utils.data import DataLoader
from tqdm import tqdm
from transfomers import PreTrainedTokenizerFast

from tia.transformers.youtube import Transformer

from .dataset import BilingualDataset
from .schema import Config


def get_device():
    device = (
        "cude"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"Device name: {torch.cuda.get_device_name(device.index)}")
        print(
            f"Device memory: {torch.cuda.get_device_properties(device.index).total_memory / 1024**3} GB"
        )
    elif device == "mps":
        print("Device name: <mps>")
    else:
        print("NOTE: If you have a GPU, consider using it for training.")
        print(
            "      On a Windows machine with NVidia GPU, check this video: https://www.youtube.com/watch?v=GMSjDTU8Zlc"
        )
        print(
            "      On a Mac machine, run: pip3 install --pre torch torchvision torchaudio torchtext --index-url https://download.pytorch.org/whl/nightly/cpu"
        )
    return torch.device(device)


def gen_roundtrip(df: pd.DataFrame, src: str, tgt: str) -> pd.DataFrame:
    records = []

    for _, row in tqdm(df.iterrows(), desc="Generating roundtrip"):
        records.append(
            {
                "X": row[src],
                "y": row[tgt],
                "talk_id": row["talk_id"],
                "dir": f"{src}_to_{tgt}",
            }
        )

        records.append(
            {
                "X": row[tgt],
                "y": row[src],
                "talk_id": row["talk_id"],
                "dir": f"{tgt}_to_{src}",
            }
        )
    return pd.DataFrame(records)


def get_datasets(config: Config, tokenizer: PreTrainedTokenizerFast) -> tuple[DataLoader, DataLoader]:
    src = config.src
    tgt = config.tgt
    corpus = config.model.corpus
    bos = config.tokenizer.special_tokens.bos_token
    eos = config.tokenizer.special_tokens.eos_token
    pad = config.tokenizer.special_tokens.pad_token
    seq_len = config.seq_len

    df = pd.read_csv(corpus, usecols=["talk_id", src, tgt]).dropna()

    train_df = df.sample(frac=0.9, random_state=42)
    val_df = df.drop(train_df.index)

    train_df = gen_roundtrip(train_df, src, tgt)
    val_df = gen_roundtrip(val_df, src, tgt)

    lang_tokens = {
        src: getattr(config.tokenizer.special_tokens, f"{src}_token"),
        tgt: getattr(config.tokenizer.special_tokens, f"{tgt}_token"),
    }

    train_ds = BilingualDataset(
        train_df,
        seq_len,
        tokenizer,
        bos_token=bos,
        eos_token=eos,
        pad_token=pad,
        lang_tokens=lang_tokens,
    )
    val_ds = BilingualDataset(
        val_df,
        seq_len,
        tokenizer,
        bos_token=bos,
        eos_token=eos,
        pad_token=pad,
        lang_tokens=lang_tokens,
    )
    train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=1)
    return train_dl, val_dl


def get_tokenizer(config: Config) -> PreTrainedTokenizerFast:
    t_config = config.tokenizer
    path = Path(t_config.path)
    template = t_config.template.format(
        corpus=t_config.corpus,
        vocab_size=config.vocab_size,
        src=config.src,
        tgt=config.tgt,
    )

    filename = path / template
    print(f"Tokenizer filename: '{filename}'")
    print(f"kwargs: {t_config.special_tokens.dict()}")
    return PreTrainedTokenizerFast(
        tokenizer_file=str(filename), **t_config.special_tokens.dict()
    )


def model_preload(model: Transformer, optimizer, model_file):
    if not model_file:
        return 0, 0

    state = torch.load(model_file)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    return state["epoch"] + 1, state["global_step"]


def get_metrics(writer, y, y_pred, global_step: int) -> dict[str, float]:
    if not writer:
        return {"cer": 0.0, "wer": 0.0, "bleu": 0.0}

    # Evaluate the character error rate
    # Compute the char error rate
    metric = torchmetrics.CharErrorRate()
    cer = metric(y_pred, y)
    writer.add_scalar("validation cer", cer, global_step)
    writer.flush()

    # Compute the word error rate
    metric = torchmetrics.WordErrorRate()
    wer = metric(y_pred, y)
    writer.add_scalar("validation wer", wer, global_step)
    writer.flush()

    # Compute the BLEU metric
    metric = torchmetrics.BLEUScore()
    bleu = metric(y_pred, y)
    writer.add_scalar("validation BLEU", bleu, global_step)
    writer.flush()
    return {"cer": cer.item(), "wer": wer.item(), "bleu": bleu.item()}
