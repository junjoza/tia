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

from typing import Literal

from pydantic import BaseModel


class BaseConfigModel(BaseModel):
    """Base configuration for file paths and templates.

    Attributes:
        path: Directory path for storing files (models, tokenizers, etc.)
        template: Filename template with placeholders for dynamic naming
        corpus: Path to the training corpus CSV file
    """

    path: str
    template: str
    corpus: str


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
    metrics: list[str]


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

    Note:
        Configuration can be loaded from JSON using:
        >>> config = Config.model_validate_json(json_path.read_bytes())
    """
    
    vocab_size: int
    d_model: int
    seq_len: int
    batch_size: int
    num_epochs: int
    lr: float
    src: Literal["en", "es"]
    tgt: Literal["en", "es"]
    model: BaseConfigModel
    tokenizer: TokenizerConfig
    metrics: MetricsConfig
