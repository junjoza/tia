import random
from typing import Literal

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tia.train.utils import get_console_width

from .params import TokenizerParams, en_params, es_params, merge_params
from .utils import (
    balance_tokenizers,
    count_chars_hf,
    get_training_corpus,
    save_parallel_dataset_in_shards,
)

SUPPORTED_LANG = ['en', 'es', 'all', 'merge']


def build_mt_tokenizer(en_dataset: str, es_dataset: str):
    print("Loading English dataset (streamig)...")
    en_ds = load_dataset(en_dataset, num_proc=10, split="train")

    print("Loading Spansih dataset (streamig)...")
    es_ds = load_dataset(es_dataset, split="train", num_proc=10)

    # Count char
    print("Counting chars in English dataset...")
    chars_en = count_chars_hf(en_ds)

    print("Counting chars in Spanish dataset...")
    chars_es = count_chars_hf(es_ds)

    print(f"EN chars: {chars_en:,}")
    print(f"ES chars: {chars_es:,}")

    target_chars = min(chars_en, chars_en)

    print(f"Target chars size: {target_chars:,}")

    print("Loading all EN lines...")
    en_sentences = [line.strip() for line in en_ds["text"] if line.strip()]

    print("Loading all ES lines...")
    es_sentences = [line.strip() for line in es_ds["text"] if line.strip()]

    random.shuffle(en_sentences)
    random.shuffle(es_sentences)

    print("Selecting balance sentences...")
    en_sentences, es_sentences = balance_tokenizers(
        en_sentences, es_sentences, target_size=target_chars
    )

    save_parallel_dataset_in_shards(
        en_sentences=en_sentences,
        es_sentences=es_sentences,
        output_dir="../tia_data/processed/spanish-vs-billion-llm-corpus",
        shard_size=250_000,
    )


def train_mt_tokeniers(
    language: Literal["all", "en", "es", "merge"], vocab_size
) -> None:
    width = get_console_width()
    en_params.vocab_size = vocab_size
    es_params.vocab_size = vocab_size
    merge_params.vocab_size = vocab_size
    match language:
        case "all":
            targets: list[TokenizerParams] = [en_params, es_params]
        case "en":
            targets: list[TokenizerParams] = [en_params]
        case "es":
            targets: list[TokenizerParams] = [es_params]
        case "merge":
            targets: list[TokenizerParams] = [merge_params]
        case _:
            raise KeyError(f"Unsopported Lnaugage {language}")

    for target in targets:
        print("=" * width)
        print(f"Taining {target.lang.upper()} tokenizer")
        ds = load_dataset(target.dataset, split='train')
        tokenizer = Tokenizer(models.BPE(byte_fallback=True))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

        trainer = trainers.BpeTrainer(
            vocab_size=target.vocab_size,
            special_tokens=target.special_tokens,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        tokenizer.train_from_iterator(
            get_training_corpus(ds, keys=target.key), trainer=trainer
        )

        print("Special Tokens:")
        for token in target.special_tokens:
            print(f" - `{token}` -> {tokenizer.token_to_id(token)}")

        tokenizer.decoder = decoders.ByteLevel()
        encode = tokenizer.encode(target.test_sentence)
        print("Complete Tokenization Pipeline Test")
        print(f"Sentence: {target.test_sentence}")
        print(f"Tokens: {encode.tokens}")
        print(f"IDs: {encode.ids}")
        print(f"Decode: {tokenizer.decode(encode.ids)}")
        print(
            f"Roundtrip ok? {'YES' if target.test_sentence == tokenizer.decode(encode.ids) else 'NO'}"
        )

        dataset = target.dataset.replace('/', '-')
        target_file = f"../tia_models/tokenizers/{dataset}-{target.vocab_size}-{target.lang}-bpe-tokenizer.json"
        tokenizer.save(target_file)
        print(f"Tokenizer saved to: {target_file}")
