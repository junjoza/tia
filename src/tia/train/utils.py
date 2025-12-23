"""Utility functions for training setup and data loading.

This module provides essential utility functions for setting up the training
environment, including device detection, dataset preparation, tokenizer loading,
checkpoint restoration, and metric computation.

Key Functions:
    - get_device: Automatic device detection (CUDA/MPS/CPU)
    - gen_roundtrip: Generate bidirectional translation pairs
    - get_datasets: Create train/validation dataloaders
    - get_tokenizer: Load pretrained tokenizer
    - model_preload: Restore model and optimizer from checkpoint

Example Usage:
    >>> from tia.train.utils import get_device, get_datasets, get_tokenizer
    >>> device = get_device()
    >>> tokenizer = get_tokenizer(config)
    >>> train_dl, val_dl = get_datasets(config, tokenizer)
"""

import math
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from comet import download_model, load_from_checkpoint
from comet.models.base import CometModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from tia.transformers.youtube import Transformer

from .dataset import BilingualDataset
from .schema import Config


def get_device() -> torch.device:
    """Detect and return the best available device (CUDA > MPS > CPU).

    Automatically detects the best available compute device in order of preference:
    1. CUDA (NVIDIA GPU)
    2. MPS (Apple Silicon GPU)
    3. CPU (fallback)

    Prints device information including name and memory for CUDA devices.

    Returns:
        PyTorch device object configured for the best available hardware

    Example:
        >>> device = get_device()
        Using device: cuda
        Device name: NVIDIA GeForce RTX 3080
        Device memory: 10.0 GB
    """
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    # print(f"Using device: {device}")
    # if device == "cuda":
    #     print(f"Device name: {torch.cuda.get_device_name(device.index)}")
    #     print(
    #         f"Device memory: {torch.cuda.get_device_properties(device.index).total_memory / 1024**3} GB"
    #     )
    # elif device == "mps":
    #     print("Device name: <mps>")
    # else:
    #     print("NOTE: If you have a GPU, consider using it for training.")
    #     print(
    #         "      On a Windows machine with NVidia GPU, check this video: https://www.youtube.com/watch?v=GMSjDTU8Zlc"
    #     )
    #     print(
    #         "      On a Mac machine, run: pip3 install --pre torch torchvision torchaudio torchtext --index-url https://download.pytorch.org/whl/nightly/cpu"
    #     )
    return torch.device(device)


def gen_roundtrip(df: pd.DataFrame, src: str, tgt: str) -> pd.DataFrame:
    """Generate bidirectional translation pairs from bilingual data.

    Creates both src->tgt and tgt->src translation pairs from the input DataFrame,
    effectively doubling the dataset size for multilingual training. This allows
    the model to learn translation in both directions simultaneously.

    Args:
        df: DataFrame with source and target language columns (must include 'talk_id')
        src: Source language column name (e.g., 'en')
        tgt: Target language column name (e.g., 'es')

    Returns:
        DataFrame with columns:
            - X: Input text (source)
            - y: Output text (target)
            - talk_id: Original talk identifier
            - dir: Translation direction (e.g., 'en_to_es' or 'es_to_en')

    Example:
        >>> df = pd.DataFrame({'en': ['Hello'], 'es': ['Hola'], 'talk_id': [1]})
        >>> roundtrip_df = gen_roundtrip(df, 'en', 'es')
        >>> len(roundtrip_df)
        2  # One en->es, one es->en
    """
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


def get_datasets(
    config: Config,
    tokenizer: PreTrainedTokenizerFast,
    samples: Optional[int] = None,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation dataloaders.

    Loads the corpus, performs train/validation split (90/10), generates bidirectional
    translation pairs, and creates BilingualDataset instances wrapped in DataLoaders.

    The function:
        1. Loads corpus CSV and drops missing values
        2. Splits into 90% train, 10% validation
        3. Generates roundtrip pairs (src->tgt and tgt->src)
        4. Creates BilingualDataset with proper tokenization
        5. Wraps datasets in DataLoaders

    Args:
        config: Training configuration containing:
            - src/tgt: Language codes
            - model.corpus: Path to corpus CSV
            - seq_len: Maximum sequence length
            - batch_size: Training batch size
            - tokenizer.special_tokens: Token definitions
        tokenizer: Pretrained tokenizer for text encoding

    Returns:
        Tuple of (train_dataloader, validation_dataloader)
        - Training dataloader: batch_size from config, shuffled
        - Validation dataloader: batch_size=1, shuffled

    Example:
        >>> train_dl, val_dl = get_datasets(config, tokenizer)
        >>> for batch in train_dl:
        ...     encoder_input = batch['encoder_input']
        ...     decoder_input = batch['decoder_input']
    """
    src = config.src
    tgt = config.tgt
    corpus = config.model.corpus
    bos = config.tokenizer.special_tokens.bos_token
    eos = config.tokenizer.special_tokens.eos_token
    pad = config.tokenizer.special_tokens.pad_token
    seq_len = config.seq_len

    df = pd.read_csv(corpus, usecols=["talk_id", src, tgt]).dropna()
    if samples:
        df = df.iloc[:samples]

    train_df = df.sample(frac=0.9, random_state=42)
    val_df: pd.DataFrame = df.drop(train_df.index)

    train_df = gen_roundtrip(train_df, src, tgt)
    val_df = gen_roundtrip(val_df, src, tgt)

    print(f"Tain: Original Sentences (EN->ES): {len(train_df) / 2:,}.")
    print(f"Train: Sentences with RoundTrip (EN<->ES): {len(train_df):,}.")
    print(f"Validation: Origina Sentences (EN->ES): {len(val_df) / 2:,}.")
    print(f"Validation: Sentences with RoundTrip (EN<->ES): {len(val_df):,}.")
    print(f"Total sentences (EN->ES): {(len(train_df) + len(val_df)) / 2:,}")
    print(f"Total sentences (EN<->ES): {len(train_df) + len(val_df):,}")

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
    val_dl = DataLoader(val_ds, batch_size=config.batch_size, shuffle=1)
    print("Example:")
    print(f"SRC text: {train_ds[0]['src_text']}")
    print(f"TGT text: {train_ds[0]['tgt_text']}")
    print(f"Encoder Inputs: {train_ds[1]['encoder_input']}")
    print(f"Decoder Inputs: {train_ds[0]['decoder_input']}")
    print(f"Labels: {train_ds[0]['label']}")
    return train_dl, val_dl


def get_tokenizer(config: Config) -> PreTrainedTokenizerFast:
    """Load pretrained tokenizer from configuration.

    Constructs the tokenizer filename from the configuration template and loads
    the pretrained tokenizer with all special tokens configured.

    Args:
        config: Training configuration containing:
            - tokenizer.path: Directory containing tokenizer files
            - tokenizer.template: Filename template with placeholders
            - tokenizer.corpus: Corpus identifier
            - vocab_size: Vocabulary size
            - src/tgt: Language codes
            - tokenizer.special_tokens: Special token definitions

    Returns:
        Loaded PreTrainedTokenizerFast with special tokens configured

    Raises:
        FileNotFoundError: If tokenizer file doesn't exist

    Example:
        >>> tokenizer = get_tokenizer(config)
        >>> tokenizer.vocab_size
        30000
    """
    t_config = config.tokenizer
    path = Path(t_config.path)
    template = t_config.template.format(
        corpus=t_config.corpus,
        vocab_size=config.vocab_size,
        src=config.src,
        tgt=config.tgt,
    )

    filename = path / template
    # print(f"Tokenizer filename: '{filename}'")
    # print(f"kwargs: {t_config.special_tokens.dict()}")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(filename), **t_config.special_tokens.dict()
    )
    # print("Special tokens:")
    # for name, token in t_config.special_tokens.dict().items():
    #     print(
    #         f"name:{name} -> token:{token} -> id:{tokenizer.convert_tokens_to_ids(token)}"
    #     )
    return tokenizer


def model_preload(model: Transformer, optimizer, model_file) -> tuple[int, int, int]:
    """Load model and optimizer state from checkpoint.

    Restores model weights, optimizer state, epoch counter, and global step
    from a saved checkpoint. If no checkpoint is provided, returns initial values.

    Args:
        model: Transformer model to load state into
        optimizer: Optimizer to load state into (e.g., Adam)
        model_file: Path to checkpoint file or None for fresh start

    Returns:
        Tuple of (starting_epoch, global_step):
            - starting_epoch: Epoch to resume from (0 if no checkpoint)
            - global_step: Global training step counter (0 if no checkpoint)

    Note:
        The returned starting_epoch is incremented by 1 from the saved epoch
        to continue training from the next epoch.

    Example:
        >>> model = build_transformer(...)
        >>> optimizer = torch.optim.Adam(model.parameters())
        >>> epoch, step = model_preload(model, optimizer, 'checkpoint.pt')
        >>> print(f"Resuming from epoch {epoch}, step {step}")
    """
    if not model_file:
        return 0, 0, 0

    print(f"Preloading {model_file}")
    state = torch.load(model_file, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    return state["epoch"] + 1, state["global_step"], state["val_steps"]


def get_console_width() -> int:
    try:
        # get the console window width
        console_width = os.get_terminal_size().columns
    except:
        # If we can't get the console width, use 80 as default
        console_width = 80
    return console_width


def build_scheduler(
    optimizer, warmup_steps, total_steps, min_lr=1e-6
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))

        # Cosine decay
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))

        return max(min_lr / optimizer.defaults["lr"], cosine_decay)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_comet_model(model_name: str = "Unbabel/wmt22-comet-da") -> CometModel:
    """
    Download and load the COMET-QE model.
    """
    model_path = download_model(model_name)
    return load_from_checkpoint(model_path)
