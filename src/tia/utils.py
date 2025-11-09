import itertools
import textwrap
from typing import Any, Dict, Iterable, Optional, Tuple

import pandas as pd
from pandas import DataFrame
from tqdm import tqdm
from transformers import TranslationPipeline


def translate(
    translator: TranslationPipeline, sentences: list[str], batch_size: int = 16
) -> list[str]:
    translations = []
    for i in tqdm(
        range(0, len(sentences), batch_size),
        desc=f"Translating {len(sentences)} sentences",
    ):
        batch = sentences[i : i + batch_size]
        translated = translator(batch, batch_size=batch_size)
        translations.extend(t["translation_text"] for t in translated)
    return translations


def normalize_doc(doc: str, indent=2) -> str:
    if not doc:
        return ""
    cleaned = textwrap.dedent(doc).strip()
    lines = cleaned.splitlines()
    return "\n".join(
        lines[0].lstrip() if i == 0 else " " * indent + lines[i].lstrip()
        for i in range(len(lines))
    )


def analyze_class(df: DataFrame, target_col: str, log=None) -> None:
    p = log if log else print
    p(f"=== ANALYSIS on feature '{target_col}' ===")
    p(f"Total samples: {len(df)}")
    p(f"Unique classes: {df[target_col].nunique()}")
    p(f"Classes: {sorted(df[target_col].unique().tolist())}")

    p("--- Distribution ---")
    value_counts = df[target_col].value_counts()
    total = len(df)

    for class_name, count in value_counts.items():
        percentage = (count / total) * 100
        p(f"'{class_name}': {count:>4} ({percentage:6.2f}%)")

    # Balance metrics
    max_count = value_counts.max()
    min_count = value_counts.min()
    balance_ratio = min_count / max_count

    p("--- Balance Analysis ---")
    p(f"Balance ratio: {balance_ratio:.3f}")
    p(f"Most frequent: '{value_counts.index[0]}' ({max_count} samples)")
    p(f"Least frequent: '{value_counts.index[-1]}' ({min_count} samples)")


def pair_frequency_analysis(
    df: pd.DataFrame,
    columns: Iterable[str],
    labels: Iterable[Any],
    remain_label: str = "others",
    index: str = "talk_id",
    new_names: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Compute frequencies for all possible pairs from `values` (values x values),
    return a DataFrame with every possible pair and their frequency, plus metrics.

    Args:
        df: DataFrame containing columns col_a and col_b
        columns: iterable of columns to analyze
        labels: iterable of main classes to preserve
        remain_label: label for all other classes

    Returns:
        (full_counts, metrics)
        full_counts: DataFrame with columns [col_a, col_b, freq]
        metrics: dict with summary statistics
    """
    # Ensure values is a list (so it can be reused multiple times)

    # Step 1: Normalize labels
    def normalize_labels(x):
        return x if x in labels else remain_label

    df = df.copy()
    df = df.reset_index()
    for col in columns:
        df[col] = df[col].apply(normalize_labels)

    # Step 2: Compute all possible combinations
    values_list = list(labels) + [remain_label]
    all_combinations = list(itertools.product(values_list, repeat=len(columns)))
    all_pairs = pd.DataFrame(all_combinations, columns=columns)

    # Step 3: Group and aggregate
    grouped = (
        df.groupby(columns)
        .agg(
            freq=(index, "count"),
            talks=(index, lambda x: ";".join(str(i) for i in sorted(x))),
        )
        .reset_index()
    )

    # Step 4: Merge to include zeros and tidy
    full_counts = (
        all_pairs.merge(grouped, on=columns, how="left")
        .fillna({"freq": 0})
        .astype({"freq": int})
        .sort_values(by=columns)
        .reset_index(drop=True)
    )

    # Step 5: Compute metrics
    total_pairs = full_counts["freq"].sum()
    non_zero = (full_counts["freq"] > 0).sum()
    zero = (full_counts["freq"] == 0).sum()

    metrics = {
        "columns": list(columns),
        "labels": list(labels),
        "remain_label": remain_label,
        "n_columns": len(columns),
        "n_combinations": len(all_pairs),
        "total_rows": len(df),
        "total_pairs": int(total_pairs),
        "non_zero_combinations": int(non_zero),
        "zero_combinations": int(zero),
        "non_zero_ratio": round(non_zero / len(all_combinations), 3),
        "mean_frequency": round(float(full_counts["freq"].mean()), 2),
        "max_frequency": int(full_counts["freq"].max()),
    }

    # Step 6: Rename if required:
    if new_names:
        full_counts = full_counts.rename(
            columns={old: new for old, new in zip(columns, new_names)}
        )

    return full_counts, metrics
