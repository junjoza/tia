"""End-to-end translation using ONNX models (encoder + decoder).

Mirrors ete.py but runs inference via ONNX Runtime instead of PyTorch.
Useful for validating ONNX exports before deploying to the i.MX 95 NPU.

Usage:
    uv run python -m tia.ete_onnx en "Hello world"
    uv run python -m tia.ete_onnx es "Hola mundo"
    uv run python -m tia.ete_onnx en "Hello world" --stats
"""

import argparse
import csv
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from time import sleep

import numpy as np
import onnxruntime as ort
import torch
from colorama import Fore, Style

from tia.train.dataset import causal_mask
from tia.train.schema import Config
from tia.train.utils import get_tokenizer

DESC = """\
En → Es or Es → En translation (ONNX Runtime)
"""


@dataclass
class InferenceMetrics:
    time: datetime = ""
    src: str = ""
    target: str = ""
    device: str = "cpu"
    load_time: float = 0.0
    ttft: float = 0.0
    total_decode_time: float = 0.0
    output_tokens: int = 0
    input_tokens: int = 0

    @property
    def tps(self) -> float:
        if self.total_decode_time == 0:
            return 0.0
        return self.output_tokens / self.total_decode_time

    def save(self, csvfile: str) -> None:
        path = Path(csvfile)
        file_exists = path.exists()

        if not file_exists:
            path.parent.mkdir(parents=True, exist_ok=True)

        with open(csvfile, mode="a+", newline="", encoding="utf-8") as f:
            header = [field.name for field in fields(InferenceMetrics)]

            writer = csv.DictWriter(f, fieldnames=header)
            if not file_exists:
                writer.writeheader()
            writer.writerow(asdict(self))

    def __str__(self) -> str:
        return (
            f"InferenceMetrics(\n"
            f"  time={self.time},\n"
            f"  src='{self.src}', target='{self.target}',\n"
            f"  device='{self.device}',\n"
            f"  load_time={self.load_time:.4f}s,\n"
            f"  ttft={self.ttft:.4f}s,\n"
            f"  total_decode_time={self.total_decode_time:.4f}s,\n"
            f"  input_tokens={self.input_tokens}, "
            f"output_tokens={self.output_tokens},\n"
            f"  tps={self.tps:.2f} tokens/s\n"
            f")"
        )


# ────────────────────────────────────────────────────────────
# UTF-8 SAFE PRINTING
# ────────────────────────────────────────────────────────────


def fix_unicode(text: str) -> str:
    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\ufffd", "")

    cleaned = []
    for ch in text:
        if 0xD800 <= ord(ch) <= 0xDFFF:
            continue
        cleaned.append(ch)

    return "".join(cleaned)


def safe_decode(tokenizer, tok_id):
    try:
        txt = tokenizer.decode([tok_id], skip_special_tokens=True)
        txt.encode("utf-8")
        return fix_unicode(txt)
    except Exception:
        return ""


_utf8_buffer = ""


def safe_print_char(c: str):
    global _utf8_buffer
    _utf8_buffer += c
    try:
        _utf8_buffer.encode("utf-8")
        print(_utf8_buffer, end="", flush=True)
        _utf8_buffer = ""
    except UnicodeEncodeError:
        pass


# ────────────────────────────────────────────────────────────
# ONNX GREEDY DECODE
# ────────────────────────────────────────────────────────────
def greedy_decode_onnx(
    encoder_session: ort.InferenceSession,
    decoder_session: ort.InferenceSession,
    source: np.ndarray,
    source_mask: np.ndarray,
    max_len: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    tgt_lang_id: int,
    stream_output: bool = False,
    tokenizer=None,
    special_tokens=None,
):
    encoder_output = encoder_session.run(
        ["encoder_output"],
        {"encoder_input": source, "encoder_mask": source_mask},
    )[0]

    tokens = [bos_id, tgt_lang_id]
    finished = False

    if stream_output:
        yield None

    for i in range(max_len):
        decoder_input = np.array([tokens], dtype=np.int64)
        seq_len = len(tokens)
        causal = (np.triu(np.ones((1, seq_len, seq_len), dtype=np.int32), k=1) == 0).astype(np.int32)
        decoder_mask = causal

        logits = decoder_session.run(
            ["logits"],
            {
                "encoder_output": encoder_output,
                "encoder_mask": source_mask,
                "decoder_input": decoder_input,
                "decoder_mask": decoder_mask,
            },
        )[0]

        next_token = int(np.argmax(logits[0, -1]))

        if finished:
            next_token = pad_id

        if not finished:
            if next_token == eos_id:
                finished = True
            else:
                tokens.append(next_token)
                if stream_output:
                    if next_token not in {bos_id, eos_id, pad_id}:
                        yield next_token

        if finished:
            break


def ends_with_needs_period(text: str) -> bool:
    if not text:
        return False
    return text.strip()[-1].isalnum()


# ────────────────────────────────────────────────────────────
# MAIN ENTRY
# ────────────────────────────────────────────────────────────
def ete_onnx() -> None:
    parser = argparse.ArgumentParser(description=DESC)
    parser.add_argument(
        "lang", type=str, help="Text source language", choices=["en", "es"]
    )
    parser.add_argument("text", type=str, help="Text to translate to <lang>.")
    parser.add_argument("-s", "--stats", action="store_true", help="Print Stats")
    parser.add_argument(
        "--encoder",
        type=str,
        default="onnx_models/encoder.onnx",
        help="Path to encoder ONNX file",
    )
    parser.add_argument(
        "--decoder",
        type=str,
        default="onnx_models/decoder.onnx",
        help="Path to decoder ONNX file",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_0.5m_params.json",
        help="Path to config JSON file",
    )
    args = parser.parse_args()

    config = Config.model_validate_json(Path(args.config).read_bytes())
    special = config.tokenizer.special_tokens
    tokenizer = get_tokenizer(config)

    t_load_start = time.perf_counter()

    encoder_session = ort.InferenceSession(args.encoder)
    decoder_session = ort.InferenceSession(args.decoder)

    load_time = time.perf_counter() - t_load_start

    BOS = tokenizer.convert_tokens_to_ids(special.bos_token)
    EOS = tokenizer.convert_tokens_to_ids(special.eos_token)
    PAD = tokenizer.convert_tokens_to_ids(special.pad_token)
    EN = tokenizer.convert_tokens_to_ids(special.en_token)
    ES = tokenizer.convert_tokens_to_ids(special.es_token)

    device = encoder_session.get_providers()[0]

    sentences = [
        s.strip() for s in re.split(r"(?<!\d)\.(?!\d)", args.text) if s.strip()
    ]

    print(f"\n{Style.BRIGHT}{Fore.BLUE}<", end=" ")
    for sentence in sentences:
        for c in sentence:
            print(c, end="", flush=True)
            sleep(0.01)
        print(" ", end="", flush=True)

    print(f"\n{Fore.GREEN}>", end=" ")
    for sentence in sentences:
        if args.lang == "es":
            tgt_lang_id = EN
            text_in = (
                f"{special.bos_token}{special.es_token}{special.en_token}"
                f"{sentence}{special.eos_token}"
            )
        else:
            tgt_lang_id = ES
            text_in = (
                f"{special.bos_token}{special.en_token}{special.es_token}"
                f"{sentence}{special.eos_token}"
            )

        enc = tokenizer(
            text_in,
            max_length=config.seq_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )

        input_ids = np.array([enc.input_ids], dtype=np.int64)
        mask = np.array([[[[x for x in enc.attention_mask]]]], dtype=np.int32)

        metrics = InferenceMetrics(
            time=datetime.now(), src=sentence, load_time=load_time, device=device
        )
        metrics.input_tokens = sum(x != PAD for x in enc.input_ids)

        t_decode_start = time.perf_counter()
        t_first_token = None
        tokens = []

        for tok_id in greedy_decode_onnx(
            encoder_session,
            decoder_session,
            input_ids,
            mask,
            config.seq_len,
            BOS,
            EOS,
            PAD,
            tgt_lang_id,
            stream_output=True,
            tokenizer=tokenizer,
            special_tokens=special,
        ):
            now = time.perf_counter()

            if tok_id is None:
                continue

            if t_first_token is None:
                metrics.ttft = now - t_decode_start
                t_first_token = now

            text_piece = safe_decode(tokenizer, tok_id)
            for ch in text_piece:
                safe_print_char(ch)

            tokens.append(tok_id)
            metrics.output_tokens += 1

        final = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        metrics.target = final
        if ends_with_needs_period(final):
            print(". ", end="")
        else:
            print(" ", end="")
        metrics.total_decode_time = time.perf_counter() - t_decode_start
        metrics.save("inference-metrics.csv")

    print(Style.RESET_ALL)
    if args.stats:
        print(metrics)


if __name__ == "__main__":
    ete_onnx()
