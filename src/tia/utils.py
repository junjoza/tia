import textwrap

from pandas import DataFrame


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
    p(f"=== ANALYSIS on feature '{target_col}'validate_columns ===")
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
