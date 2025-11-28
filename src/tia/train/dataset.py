"""PyTorch dataset for bilingual translation training.

This module provides a custom Dataset implementation for bilingual machine translation
tasks. It handles tokenization, special token insertion, and mask generation for
encoder-decoder transformer architectures.

Key Features:
    - Automatic encoder-decoder input preparation
    - Language token insertion for multilingual models
    - Causal masking for decoder autoregressive generation
    - Configurable sequence length with padding/truncation

Example:
    >>> from transformers import PreTrainedTokenizerFast
    >>> import pandas as pd
    >>>
    >>> df = pd.DataFrame({
    ...     'X': ['Hello world'],
    ...     'y': ['Hola mundo'],
    ...     'talk_id': [1],
    ...     'dir': ['en_to_es']
    ... })
    >>> dataset = BilingualDataset(
    ...     df=df,
    ...     seq_len=512,
    ...     tokenizer=tokenizer,
    ...     bos_token='<BOS>',
    ...     eos_token='<EOS>',
    ...     pad_token='<PAD>',
    ...     lang_tokens={'en': '<EN>', 'es': '<ES>'}
    ... )
"""

import torch
from pandas import DataFrame
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast


class BilingualDataset(Dataset):
    """Dataset for bilingual translation with special token handling.

    Prepares encoder-decoder pairs for transformer training by:
        1. Adding language direction tokens (source + target language indicators)
        2. Inserting special tokens (BOS, EOS, PAD)
        3. Creating attention masks for encoder and decoder
        4. Generating causal masks for autoregressive decoding

    The encoder input format is: <BOS><SRC_LANG><TGT_LANG>source_text<EOS>
    The decoder input format is: <BOS><TGT_LANG>target_text
    The label format is: <TGT_LANG>target_text<EOS>

    Args:
        df: DataFrame with columns: X (source), y (target), talk_id, dir (language direction)
        seq_len: Maximum sequence length for both encoder and decoder
        tokenizer: Pretrained tokenizer implementing HuggingFace interface
        bos_token: Beginning of sequence token
        eos_token: End of sequence token
        pad_token: Padding token
        lang_tokens: Dictionary mapping language codes to language tokens (e.g., {'en': '<EN>', 'es': '<ES>'})
    """

    def __init__(
        self,
        df: DataFrame,
        seq_len: int,
        tokenizer: PreTrainedTokenizerFast,
        *,
        bos_token: str,
        eos_token: str,
        pad_token: str,
        lang_tokens: dict[str, str],
    ):
        self.df = df
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.lang_tokens = lang_tokens

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx) -> dict[str, torch.Tensor | str]:
        """Get tokenized encoder-decoder pair with masks.

        Args:
            idx: Index of item in dataset

        Returns:
            Dictionary with encoder_input, decoder_input, masks, labels, and metadata
        """
        item = self.df.iloc[idx]
        X = item["X"] # Hola Mundo
        y = item["y"] # Hello World
        src_lang, tgt_lang = item["dir"].split("_to_", 2) #en_to_es, es_to_en
        src_token = self.lang_tokens[src_lang]
        tgt_token = self.lang_tokens[tgt_lang]

        X_str = f"{self.bos_token}{src_token}{tgt_token}{X}{self.eos_token}" # <BOS><ES><EN>Hola mundo<EOS>
        y_str = f"{tgt_token}{y}" # <EN>Hello world

        encoder = self.tokenizer( # str -> Tokens: Dict
            X_str,
            max_length=self.seq_len, # 128
            padding="max_length", # sera hasta 128 tokens
            truncation=True, # Forzar 128
            return_attention_mask=True,
        )

        decoder = self.tokenizer( # str -> Tokens: Dict
            y_str,
            max_length=self.seq_len - 1,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )

        encoder_inputs = torch.tensor(encoder.input_ids, dtype=torch.int64) #input_ids = [0, 2, 3, ..., 1, -1, -1, -1, N]
        decoder_inputs = torch.cat( # decoder_inputs = [0, ..., ]
            [
                torch.tensor([self.tokenizer.convert_tokens_to_ids(self.bos_token)]),
                torch.tensor(decoder.input_ids, dtype=torch.int64),
            ],
            dim=0,
        )

        label = self.tokenizer( # shift 1
            f"{y_str}{self.eos_token}",
            max_length=self.seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]

        assert encoder_inputs.size(0) == self.seq_len
        assert decoder_inputs.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        pad_token = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(self.pad_token)], dtype=torch.int64
        )

        return {
            "encoder_input": encoder_inputs,
            "decoder_input": decoder_inputs,
            "encoder_mask": torch.tensor(encoder.attention_mask)
            .unsqueeze(0)
            .unsqueeze(0)
            .int(),
            "decoder_mask": (decoder_inputs != pad_token).unsqueeze(0).int()
            & causal_mask(decoder_inputs.size(0)),
            "label": label,
            "src_text": X,
            "tgt_text": y,
            "talk_id": item["talk_id"],
            "dir": item["dir"],
        }


def causal_mask(size: int) -> torch.Tensor:
    """Generate causal (autoregressive) attention mask for decoder.

    Creates a lower-triangular mask that prevents the decoder from attending to
    future positions during training. Each position can only attend to itself
    and previous positions.

    Args:
        size: Sequence length for the mask

    Returns:
        Boolean mask tensor of shape (1, size, size) where True indicates positions
        that can be attended to, and False indicates masked positions.

    Example:
        >>> mask = causal_mask(4)
        >>> mask.shape
        torch.Size([1, 4, 4])
        >>> mask[0]
        tensor([[1, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 1, 1]])
    """
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0
