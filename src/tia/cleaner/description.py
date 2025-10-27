import re
from typing import Tuple, TypeAlias

import pandas as pd

CleanDesc: TypeAlias = Tuple[str, str, list[str], list[str]]

CLEAN_DESC_CREDITS_PAT = r"""
^(una)? ?((lee?cc?i[oó]n|lesson) ?(dada|de|por|realizada|impartida|:|creada|by)|direcci[oó]n|animaci[oó]n|dirigida|poema (interpretado|de|por)|charla de|Clase )
"""

CLEAN_DESC_URL_PAT = r"http[s]?:\/\/ed\.ted\.com\/lessons\/.*$"
CLEAN_DESC_TRANSL_STR = "Traducción realizada con el traductor www.DeepL.com/Translator"


def clean_credits(text: str) -> tuple[str, list[str]]:
    """
    Remove credit information enclosed in square brackets from text.

    Args:
        text: Input text with potential credits

    Returns:
        Tuple of (cleaned text, list of removed credit strings)
    """
    # Credits pattern
    pattern = r"[.!]\s*\[[^\]]+\]\.? ?$"

    removed = []
    # Find all credits in brackets
    m = re.findall(pattern, text)
    removed.extend(m)

    # Delete credits between square brackets
    text = re.sub(pattern, ".", text)
    return text, removed


def clean_en_desc(text: str) -> tuple[str, list[str]]:
    """
    Clean English descriptions by normalizing whitespace and removing credits.

    Args:
        text: Raw English description text

    Returns:
        Tuple of (cleaned text, list of removed strings)

    Raises:
        ValueError: If text is not a string
    """
    if not isinstance(text, str):
        raise ValueError("Text is not a <str>")
    text = re.sub(r"\s+", " ", text).strip()
    return clean_credits(text)


def clean_es_desc(text: str):
    """
    Clean Spanish descriptions by removing URLs, credits, and metadata.

    Applies language-specific patterns to remove:
    - TED URLs
    - Credit lines (lección de, dirección, animación, etc.)
    - Translation metadata
    - Meeting information

    Args:
        text: Raw Spanish description text

    Returns:
        Tuple of (cleaned text, list of removed strings)

    Raises:
        ValueError: If text is not a string
    """
    if not isinstance(text, str):
        raise ValueError("Text is not a <str>")
    cleaned = []
    removed = []

    lines = text.splitlines()

    if len(lines) == 1:
        text = re.sub(r"\s+", " ", text).strip()
        return clean_credits(text)

    for i, line in enumerate(lines):
        if len(line.strip()) == 0:
            continue

        # TED URL
        if (i == 0 or i == len(lines) - 1) and re.search(CLEAN_DESC_URL_PAT, line):
            removed.append(line)
            continue

        # Common credits pattern
        if re.search(CLEAN_DESC_CREDITS_PAT, line, re.IGNORECASE):
            removed.append(line)
            continue

        # Remove information about the translation.
        if line == CLEAN_DESC_TRANSL_STR:
            removed.append(line)
            continue

        # Remove information about the meeting
        if re.search(
            r"más información en: http[s]?:\/\/(www.)?ted\.com\/ted[x]?",
            line,
            re.IGNORECASE,
        ):
            removed.append(line)
            continue

        # Ends with a url
        if re.search(r"https?:.*$", line, re.IGNORECASE):
            removed.append(line)
            continue

        if (
            line == "Para ver la lección completa, visita:"
            or line == "Ver la lección completa:"
        ):
            removed.append(line)
            continue

        cleaned.append(line.strip())

    result = " ".join(cleaned)
    result, rm = clean_credits(result)
    removed.extend(rm)
    return result, removed


def description_cleaner(row: pd.Series, src_lang: str, tgt_lang: str) -> CleanDesc:
    """
    Clean bilingual description text using language-specific cleaning functions.

    Args:
        row: pandas Series containing source and target language text
        src_lang: Source language code
        tgt_lang: Target language code

    Returns:
        Tuple of (cleaned source text, cleaned target text, removed source list, removed target list)

    Raises:
        ValueError: If language is not supported
    """
    match src_lang:
        case str("en"):
            text_src, removed_src = clean_en_desc(row[src_lang])
        case _:
            raise ValueError(f"Source Language {src_lang} not supported")

    match tgt_lang:
        case str("es"):
            text_tgt, removed_tgt = clean_es_desc(row[tgt_lang])
        case _:
            raise ValueError(f"Target Language {tgt_lang} not supported")
    return text_src, text_tgt, removed_src, removed_tgt
