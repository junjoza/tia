"""Configuration schemas for training using Pydantic models.

This module defines the complete configuration structure for transformer model training
using Pydantic for validation and type safety. The configuration is organized into
hierarchical models for better organization and reusability.

Key Components:
    - BaseConfigModel: Common configuration for file paths and templates
    - SpecialTokens: Special token definitions for tokenizer
    - TokenizerConfig: Tokenizer-specific configuration
    - MetricsConfig: Metrics tracking and logging configuration
    - Config: Main training configuration aggregating all sub-configurations

Example:
    >>> config_json = '''
    ... {
    ...     "vocab_size": 30000,
    ...     "d_model": 512,
    ...     "seq_len": 256,
    ...     "batch_size": 32,
    ...     "num_epochs": 10,
    ...     "lr": 0.0001,
    ...     "src": "en",
    ...     "tgt": "es",
    ...     "model": {"path": "./models", "template": "model_{epoch}.pt", "corpus": "data.csv"},
    ...     "tokenizer": {...},
    ...     "metrics": {"path": "./logs", "metrics": ["bleu", "cer", "wer"]}
    ... }
    ... '''
    >>> config = Config.model_validate_json(config_json)
"""

from typing import Literal, Self, Optional

from pydantic import BaseModel

class HyperParams(BaseModel):
    d_model: int = 512,
    d_ff: int = 2048,
    n_layers: int = 6,
    n_heads: int = 8,

    def __eq__(self, other: object) -> bool:
        """Check if hyperparameters are equal."""
        if not isinstance(other, HyperParams):
            return False
        return (self.d_model == other.d_model and
                self.d_ff == other.d_ff and
                self.n_layers == other.n_layers and
                self.n_heads == other.n_heads)

class BaseConfigModel(BaseModel):
    """Base configuration for file paths and templates.

    Attributes:
        path: Directory path for storing files (models, tokenizers, etc.)
        template: Filename template with placeholders for dynamic naming
        corpus: Path to the training corpus CSV file
        max_checkpoints: Maximum number of checkpoints to keep (None = unlimited)
        higher_is_better: Whether higher metric values are better for checkpoint selection
    """

    path: str
    template: str
    corpus: str
    max_checkpoints: int | None = None
    hyperparams: Optional[HyperParams] = None


class SpecialTokens(BaseModel):
    """Special tokens for tokenizer configuration.

    Defines all special tokens used by the tokenizer for sequence processing
    and language identification in multilingual translation.

    Attributes:
        bos_token: Beginning of sequence token (e.g., '<BOS>')
        eos_token: End of sequence token (e.g., '<EOS>')
        pad_token: Padding token for sequence alignment (e.g., '<PAD>')
        en_token: English language identifier token (e.g., '<EN>')
        es_token: Spanish language identifier token (e.g., '<ES>')
    """

    bos_token: str
    eos_token: str
    pad_token: str
    en_token: str
    es_token: str


class TokenizerConfig(BaseConfigModel):
    """Tokenizer configuration including special tokens.

    Extends BaseConfigModel with tokenizer-specific special tokens configuration.

    Attributes:
        path: Directory path for tokenizer files (inherited)
        template: Tokenizer filename template (inherited)
        corpus: Training corpus path (inherited)
        special_tokens: Special tokens configuration object
    """

    special_tokens: SpecialTokens


class MetricsConfig(BaseModel):
    """Metrics tracking configuration for TensorBoard logging.

    Attributes:
        path: Directory path for TensorBoard logs
        metrics: List of metric names to track (e.g., ['bleu', 'cer', 'wer'])
    """

    path: str
    template: str
    monitor: Literal['bleu', 'avg_loss', 'cer', 'wer', 'sacrebleu', 'comet']

class OptimizerConfig(BaseModel):
    lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float


class EarlyStoppingConfig(BaseModel):
    """Early stopping configuration to prevent overfitting.

    Attributes:
        enabled: Whether to use early stopping (default: False)
        patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change in monitored metric to qualify as improvement
        monitor: Metric to monitor ('bleu', 'cer', 'wer', or 'loss')
        higher_is_better: True if higher metric values are better (e.g., BLEU),
                         False if lower is better (e.g., loss, CER, WER)
        verbose: Print messages when metric improves or patience counter increases

    Example:
        >>> # Stop training if BLEU doesn't improve for 5 epochs
        >>> early_stopping = EarlyStoppingConfig(
        ...     enabled=True, patience=5, monitor='bleu', higher_is_better=True
        ... )
    """

    enabled: bool = False
    patience: int = 5
    min_delta: float = 0.0
    monitor: str = "bleu"
    verbose: bool = True


class Config(BaseModel):
    """Main training configuration aggregating all sub-configurations.

    This is the top-level configuration object that encompasses all training
    parameters, model architecture settings, and data processing configurations.

    Attributes:
        vocab_size: Vocabulary size for the tokenizer and model (e.g., 30000)
        d_model: Model embedding/hidden dimension (e.g., 512)
        seq_len: Maximum sequence length for encoder and decoder (e.g., 256)
        batch_size: Training batch size (e.g., 32)
        num_epochs: Number of training epochs (e.g., 10)
        lr: Learning rate for Adam optimizer (e.g., 0.0001)
        src: Source language code, must be 'en' or 'es'
        tgt: Target language code, must be 'en' or 'es'
        model: Model checkpoint configuration (path, template, corpus)
        tokenizer: Tokenizer configuration with special tokens
        metrics: Metrics tracking configuration for evaluation
        early_stopping: Early stopping configuration (optional)

    Note:
        Configuration can be loaded from JSON using:
        >>> config = Config.model_validate_json(json_path.read_bytes())
    """

    experiment: str
    vocab_size: int
    seq_len: int
    batch_size: int
    num_epochs: int
    warmup_steps: int
    src: Literal["en", "es"]
    preload: Literal["best"]
    tgt: Literal["en", "es"]
    model: BaseConfigModel
    tokenizer: TokenizerConfig
    metrics: MetricsConfig
    early_stopping: EarlyStoppingConfig = EarlyStoppingConfig()
    samples: Optional[int] = None
    val_window: int
    optimizer: OptimizerConfig
    num_examples: int
    val_coverage: Optional[float] = None

