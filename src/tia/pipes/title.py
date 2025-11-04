import json
import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from pandas import DataFrame
from rapidfuzz import fuzz
from tqdm import tqdm

from tia.evaluators import LanguageValidator
from tia.languages import Langauge, get_langauge
from tia.pipes.core import Pipeline, step
from tia.utils import analyze_class, pair_frequency_analysis

tqdm.pandas()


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


class Title(Pipeline):
    """
    Pipeline for processing and analyzing bilingual TED Talk titles.

    This pipeline performs several quality checks on bilingual title data:
    - Merges source and target language datasets
    - Validates language correctness using language detection
    - Detects duplicate titles across languages
    - Identifies speaker names appearing in titles using fuzzy matching

    Attributes:
        logger: Logger instance for pipeline operations
        src_lang: Source language metadata
        tgt_lang: Target language metadata
        src_file: Path to source language CSV file
        tgt_file: Path to target language CSV file
        prefix: Output file prefix for intermediate results
        lang_val: Language validator with 0.65 probability threshold
        column: Name of the column containing title text
        index: Name of the column to use as unique identifier
    """

    def __init__(
        self,
        name,
        *,
        out_dir: Path,
        src_file: Path,
        tgt_file: Path,
        column: str,
        index: str = "talk_id",
        src_lang: Optional[str] = None,
        tgt_lang: Optional[str] = None,
        prefix: str = "title_pipe",
    ) -> None:
        """
        Initialize the Title pipeline.

        Args:
            name: Pipeline instance name
            out_dir: Directory for output files
            src_file: Path to source language CSV file
            tgt_file: Path to target language CSV file
            column: Column name containing title text
            index: Column name for unique identifier (default: "talk_id")
            src_lang: Source language code (e.g., 'en'). If None, inferred from filename
            tgt_lang: Target language code (e.g., 'es'). If None, inferred from filename
            prefix: Prefix for output filenames (default: "title_pipe")
        """
        # Logger
        self.logger = logging.getLogger(__name__)

        # Init Pipeline
        super().__init__(name, logger=self.logger)

        # Pipe files
        self.src_lang = get_lang_from_file(src_lang, src_file)
        self.tgt_lang = get_lang_from_file(src_lang, tgt_file)
        self.src_file = src_file
        self.tgt_file = tgt_file
        self.prefix = f"{out_dir}/{prefix}-{self.src_lang}_{self.tgt_lang}"
        self.lang_val = LanguageValidator(threashold=0.65)

        # DataFrame specifics
        self.column = column
        self.index = index

    def setup(self):
        """
        Configure file paths for all pipeline steps.

        Sets input and output files for each step in the processing pipeline
        """
        self.set_files(
            "merge_src_tgt_files",
            input_files=(str(self.src_file), str(self.tgt_file)),
            output_files=(f"{self.prefix}-1.0-merge_data.csv",),
        )

        self.set_files(
            "get_missing_langs",
            input_files=(f"{self.prefix}-1.0-merge_data.csv",),
            output_files=(
                f"{self.prefix}-2.0-metadata.csv",
                f"{self.prefix}-2.1-combination.csv",
            ),
        )

        self.set_files(
            "get_duplicates",
            input_files=(
                f"{self.prefix}-1.0-merge_data.csv",
                f"{self.prefix}-2.0-metadata.csv",
            ),
            output_files=(f"{self.prefix}-3.0-metadata.csv",),
        )

        self.set_files(
            "speaker_detection",
            input_files=(
                f"{self.prefix}-1.0-merge_data.csv",
                f"{self.prefix}-3.0-metadata.csv",
            ),
            output_files=(f"{self.prefix}-4.0-metadata.csv",),
        )

        # self.set_files(
        #     "transl_missing_tgt",
        #     input_files=(
        #         f"{self.prefix}-1.0-merge_data.csv",
        #         f"{self.prefix}-metadata.csv",
        #     ),
        #     output_files=(f"{self.prefix}-3.0-transl-miss-{self.tgt_lang.name}.csv",),
        # )

    @step(index=1)
    def merge_src_tgt_files(
        self, src_df: DataFrame, tgt_df=pd.DataFrame
    ) -> Tuple[DataFrame]:
        """
        Merge source and target language DataFrames on the index column.

        Args:
            src_df: Source language DataFrame
            tgt_df: Target language DataFrame

        Returns:
            Tuple containing the merged DataFrame
        """
        # Preprocess src language
        src = self.src_lang.name
        tgt = self.tgt_lang.name
        src_df = src_df[[self.column, self.index, "speaker_1"]]
        src_df = src_df.rename(columns={self.column: src, "speaker_1": "speaker"})
        src_df[src] = src_df[src].str.replace(r"\n", " ", regex=True)
        src_df[src] = src_df[src].str.replace(r"\s+", " ", regex=True)
        src_df[src] = src_df[src].str.strip()
        src_df = src_df.set_index(self.index)

        # Preprocess tgt language
        tgt_df = tgt_df[[self.column, self.index]]
        tgt_df = tgt_df.rename(columns={self.column: tgt})
        tgt_df[tgt] = tgt_df[tgt].str.replace(r"\n", " ", regex=True)
        tgt_df[tgt] = tgt_df[tgt].str.replace(r"\s+", " ", regex=True)
        tgt_df[tgt] = tgt_df[tgt].str.strip()
        tgt_df = tgt_df.set_index(self.index)

        return (
            pd.merge(src_df, tgt_df, left_index=True, right_index=True).sort_index(),
        )

    @step(index=2)
    def get_missing_langs(self, df: DataFrame) -> Tuple[DataFrame]:
        """
        Validate language correctness and detect translation direction.

        Uses language detection to verify that text in each language column
        matches the expected language. Creates probability and prediction columns
        for both source and target languages. Also determines the translation
        direction based on which language appears to be the original.

        Args:
            df: DataFrame with source and target language title columns

        Returns:
            Tuple containing metadata DataFrame with language validation results:
                - prob_{lang}: Detection probability for each language
                - pred_{lang}: Predicted language code for each text
                - translated_from: Inferred translation direction (e.g., 'en_to_es')
        """
        df = df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        prob_src = "prob_" + src
        pred_src = "pred_" + src
        prob_tgt = "prob_" + tgt
        pred_tgt = "pred_" + tgt

        df[[prob_src, pred_src]] = (
            df[src]
            .progress_apply(
                lambda text: self.lang_val.validate(text=text, expected=src)
            )
            .apply(pd.Series)
        )

        df[[prob_tgt, pred_tgt]] = (
            df[tgt]
            .progress_apply(
                lambda text: self.lang_val.validate(text=text, expected=tgt)
            )
            .apply(pd.Series)
        )

        def translated_from(row) -> str:
            """Infer translation direction based on language predictions."""
            s = (
                src
                if row[pred_src] == src
                else tgt
                if row[pred_src] == tgt
                else "other"
            )
            t = (
                tgt
                if row[pred_tgt] == tgt
                else src
                if row[pred_tgt] == src
                else "other"
            )
            return s + "_to_" + t

        df["translation"] = df.apply(translated_from, axis=1)
        analyze_class(df, "translation", log=self.logger.info)

        # Analysis
        full_counts, metrics = pair_frequency_analysis(
            df, columns=[pred_src, pred_tgt], labels=[src, tgt], new_names=['src', 'tgt']
        )
        self.logger.info("Pair frequency analysis")
        self.logger.info(f"Combination Table\n{full_counts[['src', 'tgt', "freq"]]}")
        self.logger.info(f"Metrics: {json.dumps(metrics, indent=2)}")
        return (df.drop(columns=[src, tgt, "speaker"]), full_counts)

    @step(index=3)
    def get_duplicates(self, df: DataFrame, md: DataFrame) -> tuple[DataFrame]:
        """
        Detect duplicate titles between source and target languages.

        Identifies cases where the title text is identical in both languages,
        which may indicate missing translation or copy-paste errors.

        Args:
            df: DataFrame with source and target language title columns
            md: Metadata DataFrame to store results

        Returns:
            Tuple containing updated metadata DataFrame with 'duplicate_title'
            boolean column indicating whether titles are identical
        """
        md = md.set_index(self.index)
        df = df.set_index(self.index)

        md["duplicate_title"] = df[self.src_lang.name] == df[self.tgt_lang.name]
        analyze_class(md, "duplicate_title", log=self.logger.info)
        return (md,)

    @step(index=4)
    def speaker_detection(self, df: DataFrame, md: DataFrame) -> tuple[DataFrame]:
        """
        Detect if speaker name appears in title using fuzzy matching.

        Uses a hybrid approach:
        1. First tries full speaker name (more precise)
        2. Then tries individual words (catches partial matches)
        3. Returns best match with highest score

        Args:
            df: DataFrame with title columns and speaker column
            md: Metadata DataFrame to store results

        Returns:
            Tuple containing updated metadata DataFrame
        """
        md = md.set_index(self.index)
        df = df.set_index(self.index)

        def speaker_in_title(row, threshold=70):
            """
            Check if speaker name appears in title using fuzzy matching.

            Strategy:
            - Full name matching: precise for exact or near-exact names
            - Average word-by-word matching: captures partial but balanced matches
            - Uses best score between both approaches

            Args:
                row: DataFrame row with 'speaker' and title columns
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

            # Wrap the column loop with tqdm
            for col in tqdm(
                [self.src_lang.name, self.tgt_lang.name], desc="Columns", leave=False
            ):
                title = str(row[col]).lower().strip()
                if not title or title == "nan":
                    continue

                # --- Approach 1: Full name ---
                full_name_score = fuzz.partial_ratio(speaker_clean, title)
                best_score = full_name_score
                match_method = "full"

                # --- Approach 2: Word-by-word average ---
                word_scores = []
                # tqdm for words
                for i, word in enumerate(
                    tqdm(speaker_words, desc="Words", leave=False)
                ):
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

        # Apply speaker detection
        self.logger.info("Detecting speaker names in titles...")
        md["speaker_in_title"] = df.progress_apply(speaker_in_title, axis=1)

        # Create boolean column for easy filtering
        md["has_speaker_in_title"] = md["speaker_in_title"].notna()

        # Log statistics
        matches = md["has_speaker_in_title"].sum()
        total = len(md)
        self.logger.info(
            f"Found speaker in title: {matches}/{total} ({matches / total * 100:.1f}%)"
        )

        return (md,)

    # @step(index=4)
    # def transl_missing_tgt(self, df: DataFrame, md_df: DataFrame) -> Tuple[DataFrame]:
    #     src = self.src_lang.name
    #     tgt = self.tgt_lang.name
    #
    #     df = df.set_index(self.index)
    #     md_df = md_df.set_index(self.index)
    #
    #     self.logger.debug(f"Instantiating {src} -> {tgt} Translator...")
    #     src2tgt = pipeline(
    #         "translation",
    #         model="facebook/nllb-200-distilled-1.3B",
    #         src_lang="eng_Latn",
    #         tgt_lang="spa_Latn",
    #         device="mps",
    #     )
    #     self.logger.debug("Translator ready.")
    #
    #     indices = md_df[~md_df["valid_" + tgt]].index
    #     sentences = df.loc[indices, src].tolist()
    #
    #     self.logger.info(f"Translating {len(indices)} sentences...")
    #     batch_size = 16
    #     tgt_sentences = []
    #     for i in tqdm(
    #         range(0, len(sentences), batch_size), desc=f"NLLB Translation: {src}->{tgt}"
    #     ):
    #         batch_en = sentences[i : i + batch_size]
    #         translations = src2tgt(batch_en, batch_size=batch_size)
    #         tgt_sentences.extend([t["translation_text"] for t in translations])
    #     df.loc[indices, tgt] = tgt_sentences
    #     self.logger.info("Done")
    #
    #     return (df.loc[indices],)
