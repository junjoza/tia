import itertools
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import pandas as pd
from pandas import DataFrame
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm
from transformers import TranslationPipeline

from tia.languages import Langauge, get_langauge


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


def get_lang_from_file(lang: Optional[str], file: Optional[Path] = None) -> Langauge:
    """
    Determine the language from either a language code or filename.

    Args:
        lang: Language code (e.g., 'en', 'es')
        file: Path to file with language code in filename

    Returns:
        Language object with language metadata

    Raises:
        ValueError: If neither lang nor file is provided
    """
    if not lang and not file:
        raise ValueError("Please provided at least one argument")

    # Lang argument should be prefer
    if lang:
        return get_langauge(lang)

    # If not try to use the file provided
    lang = file.stem.split("_")[-1]
    return get_langauge(lang)


def infer_translation_from(row: pd.Series, src: str, tgt: str) -> str:
    """
    Infer translation direction based on language predictions.

    Args:
        row: DataFrame row with prediction columns
        src: Source language code
        tgt: Target language code

    Returns:
        Translation direction string (e.g., 'en_to_es')
    """
    pred_src = "pred_" + src
    pred_tgt = "pred_" + tgt

    s = src if row[pred_src] == src else tgt if row[pred_src] == tgt else "other"
    t = tgt if row[pred_tgt] == tgt else src if row[pred_tgt] == src else "other"
    return s + "_to_" + t


def detect_speaker_in_title(
    row: pd.Series, src_lang_name: str, tgt_lang_name: str, threshold: int = 70
) -> Optional[list[str]]:
    """
    Check if speaker name appears in title using fuzzy matching.

    Strategy:
    - Full name matching: precise for exact or near-exact names
    - Average word-by-word matching: captures partial but balanced matches
    - Uses best score between both approaches

    Args:
        row: DataFrame row with 'speaker' and title columns
        src_lang_name: Source language column name
        tgt_lang_name: Target language column name
        threshold: Minimum fuzzy match score (0-100) to consider a match

    Returns:
        List of matched columns with scores, or None if no matches
    """
    speaker_raw = str(row["speaker"]).strip()
    if not speaker_raw or speaker_raw.lower() == "nan":
        return None

    # Normalize name
    speaker_clean = speaker_raw.lower()
    speaker_words = [w for w in speaker_clean.split() if len(w) > 2]

    if not speaker_words:
        return None

    matched_cols = []

    # Check both language columns
    for col in [src_lang_name, tgt_lang_name]:
        title = str(row[col]).lower().strip()
        if not title or title == "nan":
            continue

        # --- Approach 1: Full name ---
        full_name_score = fuzz.partial_ratio(speaker_clean, title)
        best_score = full_name_score
        match_method = "full"

        # --- Approach 2: Word-by-word average ---
        word_scores = []
        for i, word in enumerate(speaker_words):
            score = fuzz.partial_ratio(word, title)

            # Slight boost for last name (often most distinctive)
            if i == len(speaker_words) - 1:
                score = min(100, score)

            word_scores.append(score)

        if word_scores:
            avg_score = sum(word_scores) / len(word_scores)
            if avg_score > best_score:
                best_score = avg_score
                match_method = f"avg:{','.join(speaker_words)}"

        # Record if above threshold
        if best_score >= threshold:
            matched_cols.append(f"{col}:{best_score:.2f}:{match_method}")

    return matched_cols if matched_cols else None


def decide_translation_action(row: pd.Series, src: str, tgt: str) -> str:
    """
    Decide whether s pair of sentences should be translated, used as-is, or dropped.

    Rules:
    - If the title has the speaker or is duplicated → "needs_translation"
    - If translation == "en_to_es" → "use_as_is" (quotes ignored)
    - For all other translations:
        - If has quotes → "drop"
        - Else → "needs_translation"

    Args:
        row: DataFrame row with translation metadata

    Returns:
        Action string: 'needs_translation', 'use_as_is', or 'drop'
    """
    t = str(row.get("translation", "")).strip().lower()
    dup = row.get("duplicate_title", False)
    speaker = row.get("has_speaker_in_title", False)
    quotes = row.get("has_quotation", False)

    # Universal condition: speaker or duplicate → always needs translation
    if speaker or (dup and not quotes):
        return "needs_translation"

    # Handle by translation type
    if t in (f"{src}_to_{tgt}", f"{src}_to_other", f"{tgt}_to_{tgt}"):
        # Valid direct translation, quotes ignored
        return "use_as_is"

    elif t in (
        f"{src}_to_{src}",
        f"{tgt}_to_{src}",
        f"{tgt}_to_other",
        f"other_to_{tgt}",
        f"other_to_{src}",
        "other_to_other",
    ):
        # For these, quotes are suspicious → drop
        if quotes:
            return "drop"
        return "needs_translation"

    else:
        # Unknown translation type → safest option
        return "needs_translation"


def determine_translation_direction(row: pd.Series, src: str, tgt: str) -> str:
    """
    Determine the final translation direction using refined heuristics.

    Analyzes translation patterns, language detection probabilities, and quality
    indicators to determine the correct translation direction (en_to_es, es_to_en,
    or drop).

    Args:
        row: DataFrame row with translation metadata
        src: Source language code
        tgt: Target language code

    Returns:
        Translation direction string or 'drop'
    """
    t = str(row["translation"]).strip().lower()
    speaker = row.get("has_speaker_in_title", False)
    action = row["action"]
    src_prob = row["prob_" + src]
    tgt_prob = row["prob_" + tgt]

    if action == "drop":
        return "drop"

    if t in (
        f"{src}_to_{tgt}",
        f"{src}_to_other",
        f"other_to_{tgt}",
    ):  # 97.93% will fall here
        return f"{src}_to_{tgt}"
    elif t == f"{src}_to_{src}":  # 0.77%
        # English seems to be OK and there is no contamination of the speaker
        if src_prob > 85.0 and tgt_prob > 85.0 and not speaker:
            return f"{src}_to_{tgt}"
        # Speaker contamination, better to drop
        if src_prob > 85.0 and tgt_prob > 85.0 and speaker:
            return "drop"
        # Src is good but tgt not let's drop. Might be bad quality src.
        if src_prob > 85.0 and tgt_prob < 50.0:
            return "drop"
        # src doesn't look godd
        if src_prob < 50:
            return "drop"
        return f"{src}_to_{tgt}"
    elif t == f"{tgt}_to_{tgt}":  # 0.61%
        if src_prob < 85.0:  # Not sure about es, probably it is English
            return f"{src}_to_{tgt}"
        return f"{tgt}_to_{src}"
    elif t == "other_to_other":
        if src_prob + tgt_prob < 75.0:  # Model is not sure about the other languages
            # better to drop, are not good quality strings.
            return "drop"
        return f"{src}_to_{tgt}"
    elif t == f"other_to_{src}":  # 0.08%
        # Model is not sure if it is indeed other language, so text might not be worth
        # to translate
        if src_prob < 50.0 and tgt_prob > 85.0:
            return "drop"
        return f"{src}_to_{tgt}"
    elif t in (f"{tgt}_to_other", f"{tgt}_to_{src}"):  # 0.06%
        return f"{tgt}_to_{src}"

    raise KeyError(f"Why {t}?")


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


def align_anaylis(md_df: DataFrame, src: str, tgt: str) -> None:
    avg_src = md_df[f"num_sentences_{src}"].mean()
    avg_tgt = md_df[f"num_sentences_{tgt}"].mean()
    avg_ratio = md_df["match_ratio"].mean()
    avg_diff = md_df["sentence_diff"].mean()
    perfect_matches = (md_df["sentence_diff"] == 0).sum()
    total = len(md_df)

    print("\n📊 Global Summary:")
    print(f"   • Total talks processed: {total}")
    print(f"   • Avg. English sentences: {avg_src:.2f}")
    print(f"   • Avg. Spanish sentences: {avg_tgt:.2f}")
    print(f"   • Avg. sentence difference: {avg_diff:.2f}")
    print(f"   • Avg. match ratio: {avg_ratio:.3f}")
    print(f"   • Perfectly aligned talks: {perfect_matches}/{total}")
    all_sentences = md_df[
        md_df[f"num_sentences_{src}"] == md_df[f"num_sentences_{tgt}"]
    ]
    all_sentences = all_sentences[f"num_sentences_{src}"].sum()
    print(f"   • Total sentences aligned: {all_sentences}/{md_df['num_paired'].sum()}")

    worst = md_df.sort_values("match_ratio").head(5)
    print("\n⚠️  Bottom 5 talks by match_ratio:")
    print(worst[["num_sentences_en", "num_sentences_es", "match_ratio", "topics"]])


def align_semantic(
    model: SentenceTransformer,
    src_sentences: list[str],
    tgt_sentences: list[str],
    threshold=0.65,
) -> list[tuple[str, str, float]]:
    emb_src = model.encode(src_sentences, convert_to_tensor=True)
    emb_tgt = model.encode(tgt_sentences, convert_to_tensor=True)

    sim_matrix = util.cos_sim(emb_src, emb_tgt)
    pairs = []
    used_tgt = set()

    for i, sim_row in enumerate(sim_matrix):
        j = int(sim_row.argmax())
        if j not in used_tgt and sim_row[j] >= threshold:
            pairs.append((src_sentences[i], tgt_sentences[j], float(sim_row[j])))
            used_tgt.add(j)
    return pairs


def add_missing_periods(text: str) -> str:
    # Insert '.' when lowercase → uppercase transition without punctuation
    return re.sub(r"(?<=[a-záéíóúñ])\s+(?=[A-ZÁÉÍÓÚÑ])", ". ", text)
