"""Transformer model utilities and inference functions.

This package provides the complete transformer implementation and utilities
for neural machine translation, including:

Components:
    - youtube: Full transformer architecture (encoder-decoder)
    - utils: Inference utilities (greedy decoding)

The transformer implementation follows the "Attention Is All You Need" paper
architecture with modifications for the YouTube TED Talk translation task.

Example:
    >>> from tia.transformers import greedy_decode
    >>> from tia.transformers.youtube import build_transformer
    >>>
    >>> # Build model
    >>> model = build_transformer(vocab_size=30000, seq_len=256, d_model=512)
    >>>
    >>> # Perform inference
    >>> output = greedy_decode(model, source, source_mask, tokenizer, max_len, device)
"""

from .utils import greedy_decode

__all__ = ['greedy_decode']
