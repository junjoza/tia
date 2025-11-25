"""Inference utilities for transformer models.

This module provides inference functions for the transformer model, focusing on
autoregressive text generation using greedy decoding strategy.

Key Functions:
    - greedy_decode: Generate translations using greedy search (argmax selection)

The greedy decoding approach selects the most probable token at each step,
making it fast but potentially suboptimal compared to beam search. It's
suitable for real-time inference and evaluation during training.

Example:
    >>> import torch
    >>> from tia.transformers.utils import greedy_decode
    >>>
    >>> # Prepare inputs
    >>> source = torch.tensor([[1, 2, 3, 4, 5]])  # [batch=1, seq_len]
    >>> source_mask = torch.ones(1, 1, 1, 5)
    >>>
    >>> # Generate translation
    >>> output = greedy_decode(
    ...     model=model,
    ...     source=source,
    ...     source_mask=source_mask,
    ...     tokenizer=tokenizer,
    ...     max_len=256,
    ...     device=torch.device('cpu')
    ... )
"""

import torch
from transformers import PreTrainedTokenizerFast

from tia.train.dataset import causal_mask
from tia.transformers.youtube import Transformer


def greedy_decode(
    model: Transformer,
    source: torch.Tensor,
    source_mask: torch.Tensor,
    tokenizer: PreTrainedTokenizerFast,
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate translation using greedy decoding strategy.

    Performs autoregressive generation by:
        1. Encoding the source sequence once
        2. Starting with <BOS> token in decoder
        3. At each step, selecting the most probable next token (argmax)
        4. Appending selected token to decoder input
        5. Stopping when <EOS> is generated or max_len is reached

    This is a fast but greedy approach - it doesn't explore alternative paths
    like beam search. The encoder output is computed once and reused for all
    decoding steps for efficiency.

    Args:
        model: Trained transformer model (must be in eval mode)
        source: Source sequence tensor with shape [batch=1, seq_len]
        source_mask: Source attention mask with shape [batch=1, 1, 1, seq_len]
        tokenizer: Tokenizer for converting special tokens to IDs
        max_len: Maximum output sequence length (generation stops if reached)
        device: Torch device (cpu/cuda/mps) for tensor operations

    Returns:
        Generated token IDs tensor with shape [output_length] (batch dimension removed)

    Note:
        - Batch size must be 1 for greedy decoding
        - Model should be in eval mode before calling this function
        - Uses hardcoded '<BOS>' and '<EOS>' token strings

    Example:
        >>> model.eval()
        >>> with torch.no_grad():
        ...     output_ids = greedy_decode(model, source, mask, tokenizer, 256, device)
        ...     translation = tokenizer.decode(output_ids.cpu().numpy())
    """
    batch_size = source.size(0)

    bos_id = tokenizer.convert_tokens_to_ids("<BOS>")
    eos_id = tokenizer.convert_tokens_to_ids("<EOS>")
    pad_id = tokenizer.convert_tokens_to_ids("<PAD>")

    # Encode once
    encoder_output = model.encode(source, source_mask)

    # Decoder input starts with BOS per example
    decoder_input = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len):
        tgt_mask = causal_mask(decoder_input.size(1)).to(device)

        out = model.decode(encoder_output, source_mask, decoder_input, tgt_mask)
        logits = model.project(out[:, -1])
        next_tokens = torch.argmax(logits, dim=1) # [batch]

        # Si ya terminó, forzamos PAD
        next_tokens = torch.where(
            finished, torch.tensor(pad_id, device=device), next_tokens
        )

        # Concatenamos
        decoder_input = torch.cat([decoder_input, next_tokens.unsqueeze(1)], dim=1)

        # Marcar nuevos EOS
        finished |= next_tokens == eos_id

        # Si TODOS terminaron
        if finished.all():
            break

    # rellenar el resto con PAD para que todas tengan el mismo tamaño
    if decoder_input.size(1) < max_len:
        pad_len = max_len - decoder_input.size(1)
        pad_tensor = torch.full(
            (batch_size, pad_len), pad_id, dtype=torch.long, device=device
        )
        decoder_input = torch.cat([decoder_input, pad_tensor], dim=1)

    return decoder_input
