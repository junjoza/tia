import argparse
import csv
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from time import sleep

import torch
from colorama import Fore, Style

from tia.train.dataset import causal_mask
from tia.train.schema import Config, HyperParams
from tia.train.utils import get_device, get_tokenizer
from tia.transformers.youtube import Transformer, build_transformer

DESC = """\
En → Es or Es → En translation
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
    """
    Clean any invalid Unicode or replacement characters coming from a tokenizer.
    This does NOT change the token IDs, only cleans the decoded string.
    """

    if not text:
        return ""

    # Normalize (fix broken compositions)
    text = unicodedata.normalize("NFC", text)

    # Remove Unicode replacement char "�"
    text = text.replace("\ufffd", "")

    # As last resort: remove surrogates and illegal codepoints
    cleaned = []
    for ch in text:
        # Skip UTF-16 surrogate range (invalid in UTF-8)
        if 0xD800 <= ord(ch) <= 0xDFFF:
            continue
        cleaned.append(ch)

    return "".join(cleaned)


def safe_decode(tokenizer, tok_id):
    """
    Decode a single token ID robustly:
    - tries tokenizer.decode()
    - verifies result is valid UTF-8
    - cleans errors instead of printing �
    """

    try:
        # Decode normally
        txt = tokenizer.decode([tok_id], skip_special_tokens=True)

        # Verify UTF-8 (may throw)
        txt.encode("utf-8")

        # Clean weird composition artifacts
        return fix_unicode(txt)

    except Exception:
        # Token produced invalid UTF-8 → skip it
        return ""


_utf8_buffer = ""


def safe_print_char(c: str):
    """Print UTF-8 safely, waiting for complete multibyte sequences."""
    global _utf8_buffer
    _utf8_buffer += c
    try:
        # If valid UTF-8, print and clear buffer
        _utf8_buffer.encode("utf-8")
        print(_utf8_buffer, end="", flush=True)
        _utf8_buffer = ""
    except UnicodeEncodeError:
        # Incomplete multibyte → wait for next character
        pass


# ────────────────────────────────────────────────────────────
# DECODE
# ────────────────────────────────────────────────────────────
def greedy_decode(
    model: Transformer,
    source: torch.Tensor,
    source_mask: torch.Tensor,
    max_len: int,
    device: torch.device,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    stream_output: bool = False,
    tokenizer=None,
    special_tokens=None,
):
    batch = source.size(0)
    assert batch == 1, "Greedy decode supports batch size = 1"

    encoder_output = model.encode(source, source_mask)

    decoder_input = torch.tensor([[bos_id]], device=device)
    finished = False

    if stream_output:
        yield None

    for _ in range(max_len):
        tgt_mask = causal_mask(decoder_input.size(1)).to(device)
        out = model.decode(encoder_output, source_mask, decoder_input, tgt_mask)
        logits = model.project(out[:, -1])
        next_token = torch.argmax(logits, dim=1)[0]

        if finished:
            next_token = pad_id

        decoder_input = torch.cat([decoder_input, next_token.view(1, 1)], dim=1)

        if not finished:
            if next_token.item() == eos_id:
                finished = True
            else:
                if stream_output:
                    tok_id = next_token.item()
                    if tok_id not in {bos_id, eos_id, pad_id}:
                        yield tok_id

        if finished:
            break

    if not stream_output:
        return decoder_input


def ends_with_needs_period(text: str) -> bool:
    if not text:
        return False
    return text.strip()[-1].isalnum()


# ────────────────────────────────────────────────────────────
# MAIN ENTRY
# ────────────────────────────────────────────────────────────
def ete() -> None:
    parser = argparse.ArgumentParser(description=DESC)
    parser.add_argument(
        "lang", type=str, help="Text source language", choices=["en", "es"]
    )
    parser.add_argument("text", type=str, help="Text to translate to <lang>.")
    parser.add_argument("-s", "--stats", action="store_true", help="Print Stats")
    args = parser.parse_args()

    # Load config
    config_file = Path("./config_0.5m_params.json")
    config = Config.model_validate_json(config_file.read_bytes())
    special = config.tokenizer.special_tokens
    tokenizer = get_tokenizer(config)

    device = get_device()

    # Load model
    ckpt = (
        "../tia_models/translation/mt-transformer-vanilla-transformer/"
        "tia_translation-20251202143652-0087-sacrebleu_0.4161.pt"
    )

    t_load_start = time.perf_counter()

    state = torch.load(ckpt, map_location=device)
    hyperparams = HyperParams(**state["hyperparams"])

    model = build_transformer(
        config.vocab_size,
        config.seq_len,
        device=device,
        **hyperparams.dict(),
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval().to(device)

    load_time = time.perf_counter() - t_load_start

    BOS = tokenizer.convert_tokens_to_ids(special.bos_token)
    EOS = tokenizer.convert_tokens_to_ids(special.eos_token)
    PAD = tokenizer.convert_tokens_to_ids(special.pad_token)

    # ───────────────────────────────────────────────
    # FIX: Do NOT split decimals (e.g., 0.87)
    # Splits only periods NOT surrounded by digits.
    # ───────────────────────────────────────────────
    sentences = [
        s.strip() for s in re.split(r"(?<!\d)\.(?!\d)", args.text) if s.strip()
    ]

    # ───────────────────────────────────────────────
    # PRINT INPUT
    # ───────────────────────────────────────────────
    print(f"\n{Style.BRIGHT}{Fore.BLUE}<", end=" ")
    for sentence in sentences:
        for c in sentence:
            print(c, end="", flush=True)
            sleep(0.01)
        print(" ", end="", flush=True)

    # ───────────────────────────────────────────────
    # PRINT OUTPUT STREAMING
    # ───────────────────────────────────────────────
    print(f"\n{Fore.GREEN}>", end=" ")
    for sentence in sentences:
        if args.lang == "es":
            text_in = (
                f"{special.bos_token}{special.es_token}{special.en_token}"
                f"{sentence}{special.eos_token}"
            )
        else:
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

        input_ids = torch.tensor(
            enc.input_ids, dtype=torch.int64, device=device
        ).unsqueeze(0)
        mask = (
            torch.tensor(enc.attention_mask, device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .unsqueeze(0)
        )

        metrics = InferenceMetrics(
            time=datetime.now(), src=args.text, load_time=load_time, device=str(device)
        )
        metrics.input_tokens += len(enc.input_ids)
        torch.mps.synchronize()
        t_decode_start = time.perf_counter()
        t_first_token = None
        tokens = []

        for tok_id in greedy_decode(
            model,
            input_ids,
            mask,
            config.seq_len,
            device,
            BOS,
            EOS,
            PAD,
            stream_output=True,
            tokenizer=tokenizer,
            special_tokens=special,
        ):
            now = time.perf_counter()

            if tok_id is None:
                continue

            # TTFT
            if t_first_token is None:
                metrics.ttft = now - t_decode_start
                t_first_token = now

            text_piece = tokenizer.decode([tok_id], skip_special_tokens=True)
            # if text_piece.strip():
            #     print(text_piece, end="", flush=True)
            # for ch in text_piece:
            #     safe_print_char(ch)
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

    print(Style.RESET_ALL)
    metrics.save("inference-metrics.csv")
    if args.stats:
        print(metrics)
