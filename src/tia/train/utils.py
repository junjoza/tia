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
    - get_metrics: Compute and log translation metrics

Example Usage:
    >>> from tia.train.utils import get_device, get_datasets, get_tokenizer
    >>> device = get_device()
    >>> tokenizer = get_tokenizer(config)
    >>> train_dl, val_dl = get_datasets(config, tokenizer)
"""

from pathlib import Path

import pandas as pd
import torch
import torchmetrics
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast
from comet import load_from_checkpoint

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


def get_datasets(config: Config, tokenizer: PreTrainedTokenizerFast) -> tuple[DataLoader, DataLoader]:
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
    print(f"Tokenizer filename: '{filename}'")
    print(f"kwargs: {t_config.special_tokens.dict()}")
    tokenizer =  PreTrainedTokenizerFast(
        tokenizer_file=str(filename), **t_config.special_tokens.dict()
    )
    print("Special tokens:")
    for name, token in t_config.special_tokens.dict().items():
        print(f"name:{name} -> token:{token} -> id:{tokenizer.convert_tokens_to_ids(token)}")
    return tokenizer


def model_preload(model: Transformer, optimizer, model_file) -> tuple[int, int]:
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
        return 0, 0

    state = torch.load(model_file)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    return state["epoch"] + 1, state["global_step"]


def get_metrics(writer, X: str, y, y_pred, global_step: int) -> dict[str, float]:
    """Compute translation metrics (CER, WER, BLEU) and log to TensorBoard.

    Calculates three standard machine translation metrics:
        - CER (Character Error Rate): Character-level accuracy
        - WER (Word Error Rate): Word-level accuracy
        - BLEU (Bilingual Evaluation Understudy): N-gram overlap score

    All metrics are computed using torchmetrics and logged to TensorBoard.

    Args:
        writer: TensorBoard SummaryWriter for logging (or None to skip logging)
        y: Ground truth translations (list of strings)
        y_pred: Predicted translations (list of strings)
        global_step: Current global training step for TensorBoard x-axis

    Returns:
        Dictionary with metric scores:
            - 'cer': Character error rate (lower is better)
            - 'wer': Word error rate (lower is better)
            - 'bleu': BLEU score (higher is better, 0-1 range)

    Note:
        If writer is None, returns zeros for all metrics without computation.

    Example:
        >>> y_true = ["Hello world"]
        >>> y_pred = ["Hello world"]
        >>> metrics = get_metrics(writer, y_true, y_pred, global_step=100)
        >>> print(f"BLEU: {metrics['bleu']:.4f}")
    """
    if not writer:
        return {"cer": 999.0, "wer": 999.0, "bleu": 0.0, "comet": 0.0}

    # Evaluate the character error rate
    # Compute the char error rate
    metric = torchmetrics.CharErrorRate()
    cer = metric(y_pred, y)
    writer.add_scalar("validation cer", cer, global_step)

    # Compute the word error rate
    metric = torchmetrics.WordErrorRate()
    wer = metric(y_pred, y)
    writer.add_scalar("validation wer", wer, global_step)

    # Compute the BLEU metric
    metric = torchmetrics.BLEUScore()
    bleu = metric(y_pred, y)
    writer.add_scalar("validation BLEU", bleu, global_step)

    comet = load_from_checkpoint("Unbabel/wmt22-comet-da")

    # COMET expects a list of dicts:
    data = [
        {
            "src": s,
            "ref": t,      # reference
            "mt": p,      # model output
        }
        for s, t, p in zip(X, y, y_pred)
    ]

    try:
        comet_score = comet.predict(
            predictions=data,
            model="Unbabel/wmt22-comet-da"  # 3-argument COMET model
        )["scores"][0]
    except Exception as e:
        print("⚠️ COMET failed:", e)
        comet_score = 0.0

    writer.add_scalar("validation comet_qe", comet_score, global_step)
    writer.flush()

    return {
        "cer": cer.item(),
        "wer": wer.item(),
        "bleu": bleu.item(),
        "comet_qe": float(comet_score),
    }
    return {"cer": cer.item(), "wer": wer.item(), "bleu": bleu.item()}
