import torch
from pandas import DataFrame
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast


class BilingualDataset(Dataset):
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

    def __getitem__(self, idx):
        item = self.df.iloc[idx]
        X = item["X"]
        y = item["y"]
        src_lang, tgt_lang = item["dir"].split("_to_", 2)
        src_token = self.lang_tokens[src_lang]
        tgt_token = self.lang_tokens[tgt_lang]

        X_str = f"{self.bos_token}{src_token}{tgt_token}{X}{self.eos_token}"
        y_str = f"{tgt_token}{y}"

        encoder = self.tokenizer(
            X_str,
            max_length=self.seq_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )

        decoder = self.tokenizer(
            y_str,
            max_length=self.seq_len - 1,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )

        encoder_inputs = torch.tensor(encoder.input_ids, dtype=torch.int64)
        decoder_inputs = torch.cat(
            [
                torch.tensor([self.tokenizer.convert_tokens_to_ids(self.bos_token)]),
                torch.tensor(decoder.input_ids, dtype=torch.int64),
            ],
            dim=0,
        )

        label = torch.cat(
            [
                torch.tensor(decoder.input_ids, dtype=torch.int64),
                torch.tensor([self.tokenizer.convert_tokens_to_ids(self.eos_token)]),
            ],
            dim=0,
        )

        assert encoder_inputs.size(0) == self.seq_len
        assert decoder_inputs.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        pad_token = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(self.pad_token)], dtype=torch.int64
        )

        return {
            "encoder_input": encoder_inputs,
            "decoder_input": decoder_inputs,
            "encoder_mask": torch.tensor(encoder.attention_mask).unsqueeze(0).unsqueeze(0).int(),
            "decoder_mask": (decoder_inputs != pad_token).unsqueeze(0).int()
            & causal_mask(decoder_inputs.size(0)),
            "label": label,
            "src_text": X,
            "tgt_text": y,
            "talk_id": item["talk_id"],
            "dir": item["dir"],
        }


def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=-1).type(torch.int)
    return mask == 0
