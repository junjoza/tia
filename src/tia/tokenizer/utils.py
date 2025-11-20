import os
import random

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


def save_parallel_dataset_in_shards(
    en_sentences, es_sentences, output_dir="mt_dataset", shard_size=250_000
):
    """
    Guarda el dataset paralelo (en, es) en múltiples archivos Parquet pequeños.
    - en_sentences y es_sentences son listas del MISMO tamaño.
    - shard_size define cuántas filas van por archivo (aprox 200k ≈ 100MB dependiendo del tamaño promedio).
    """

    assert len(en_sentences) == len(es_sentences), (
        "EN end ES Must have the same size"
    )

    os.makedirs(output_dir, exist_ok=True)

    total = len(en_sentences)
    shard_id = 0

    for start in range(0, total, shard_size):
        end = min(start + shard_size, total)

        shard_en = en_sentences[start:end]
        shard_es = es_sentences[start:end]

        # Crear tabla Arrow
        table = pa.table({"en": shard_en, "es": shard_es})

        out_path = os.path.join(output_dir, f"train-{shard_id:03d}.parquet")
        pq.write_table(table, out_path)

        print(f"[MT] Saved shard {shard_id} → {out_path} ({end - start} filas)")
        shard_id += 1

    print("\n=== DONE ===")
    print("Shards saved:", output_dir)


def count_chars_hf(ds):
    """
    Count toal number of character in a streaming dataset
    assuming a 'text' field in each example.
    """
    total = 0
    for row in tqdm(ds, desc="Counting chars", total=len(ds)):
        total += len(row["text"])
    return total


def balance_tokenizers(
    en_sentences: list[str], es_sentences: list[str], target_size: int
) -> tuple[list[str], list[str]]:
    en_out, es_out = [], []
    en_acc = 0
    es_acc = 0

    with tqdm(total=target_size) as pbar:
        for en in en_sentences:
            if en_acc >= target_size:
                break
            en_out.append(en)
            en_acc += len(en)
            pbar.update(len(en))

    with tqdm(total=target_size) as pbar:
        for es in es_sentences:
            if es_acc >= target_size:
                break
            es_out.append(es)
            es_acc += len(es)
            pbar.update(len(es))

    length = min(len(en_out), len(es_out))
    en_out = en_out[:length]
    es_out = es_out[:length]

    return en_out, es_out

def get_training_corpus(ds, keys, batch_size: int = 1000):
    keys = keys if isinstance(keys, list) else [keys]
    for key in keys:
        for i in range(0, len(ds), batch_size):
            yield ds[i: i + batch_size][key]
