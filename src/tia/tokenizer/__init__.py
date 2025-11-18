import random
import os

from datasets import load_dataset

from .utils import count_chars_hf, save_parallel_dataset_in_shards, balance_tokenizers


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

    print(f'Target chars size: {target_chars:,}')

    print('Loading all EN lines...')
    en_sentences = [line.strip() for line in en_ds['text'] if line.strip()]

    print('Loading all ES lines...')
    es_sentences = [line.strip() for line in es_ds['text'] if line.strip()]

    random.shuffle(en_sentences)
    random.shuffle(es_sentences)

    print('Selecting balance sentences...')
    en_sentences, es_sentences = balance_tokenizers(en_sentences, es_sentences, target_size=target_chars)


    save_parallel_dataset_in_shards(
        en_sentences=en_sentences,
        es_sentences=es_sentences,
        output_dir="../tia_data/processed/spanish-vs-billion-llm-corpus",
        shard_size=250_000,
    )
