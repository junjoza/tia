from typing import Literal

from pydantic import BaseModel


class BaseConfigModel(BaseModel):
    path: str
    template: str
    corpus: str


class SpecialTokens(BaseModel):
    bos_token: str
    eos_token: str
    pad_token: str
    en_token: str
    es_token: str


class TokenizerConfig(BaseConfigModel):
    special_tokens: SpecialTokens


class MetricsConfig(BaseModel):
    path: str
    metrics: list[str]


class Config(BaseModel):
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
