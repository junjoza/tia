import json
import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from pandas import DataFrame
from rapidfuzz import fuzz
from tqdm import tqdm
from transformers import pipeline

from tia.evaluators import CometQE, LanguageValidator
from tia.languages import Langauge, get_langauge
from tia.pipes.core import Pipeline, step
from tia.utils import analyze_class, pair_frequency_analysis, translate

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

        self.set_files(
            "detect_quotes",
            input_files=(
                f"{self.prefix}-1.0-merge_data.csv",
                f"{self.prefix}-4.0-metadata.csv",
            ),
            output_files=(f"{self.prefix}-5.0-metadata.csv",),
        )

        self.set_files(
            "translation_action",
            input_files=(f"{self.prefix}-5.0-metadata.csv",),
            output_files=(f"{self.prefix}-6.0-metadata.csv",),
        )

        self.set_files(
            "get_translation_direction",
            input_files=(f"{self.prefix}-6.0-metadata.csv",),
            output_files=(f"{self.prefix}-7.0-metadata.csv",),
        )

        self.set_files(
            "translate",
            input_files=(
                f"{self.prefix}-1.0-merge_data.csv",
                f"{self.prefix}-7.0-metadata.csv",
            ),
            output_files=(
                f"{self.prefix}-{self.src_lang.name}_to_{self.tgt_lang.name}.csv",
            ),
        )

        self.update_step_args(
            "title_eval",
            f"{self.prefix}-{self.src_lang.name}_to_{self.tgt_lang.name}.csv",
        )
        self.set_files(
            "title_eval",
            output_files=(f"{self.prefix}-title_eval.csv",),
        )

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
            df,
            columns=[pred_src, pred_tgt],
            labels=[src, tgt],
            new_names=["src", "tgt"],
        )
        self.logger.info("Pair frequency analysis")
        self.logger.info(f"Combination Table\n{full_counts[['src', 'tgt', 'freq']]}")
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

    @step(index=5)
    def detect_quotes(self, df: DataFrame, md_df: DataFrame) -> Tuple[DataFrame]:
        """
        Detect presence of quotation marks in target language titles.

        Identifies titles containing various types of quotation marks (straight quotes,
        smart quotes, etc.) which may indicate quoted content or special formatting
        that could affect translation quality.

        Args:
            df: DataFrame with source and target language title columns
            md_df: Metadata DataFrame to store results

        Returns:
            Tuple containing updated metadata DataFrame with 'has_quotation'
            boolean column indicating presence of quotation marks in target titles
        """
        df = df.set_index(self.index)
        md_df = md_df.set_index(self.index)

        md_df["has_quotation"] = df[self.tgt_lang.name].apply(
            lambda txt: bool(re.search(r'["""]', txt))
        )
        return (md_df,)

    @step(index=6)
    def translation_action(self, md_df: DataFrame) -> Tuple[DataFrame]:
        """
        Determine action to take for each title pair (translate, use as-is, or drop).

        Applies business logic to decide whether each bilingual title pair should be:
        - Translated: Needs machine translation
        - Used as-is: Already correct, no translation needed
        - Dropped: Quality issues, should be excluded from dataset

        Decision rules:
        - Speaker name in title or duplicate → needs_translation
        - Valid en_to_es/en_to_other/es_to_es → use_as_is (quotes ignored)
        - Other translation types with quotes → drop
        - Other translation types without quotes → needs_translation

        Args:
            md_df: Metadata DataFrame with language validation and quality checks

        Returns:
            Tuple containing updated metadata DataFrame with 'action' column
            indicating recommended action for each title pair
        """
        md_df = md_df.set_index(self.index)

        def decision(row) -> str:
            """
            Decide whether a pair of sentences should be translated, used as-is, or dropped.

            Rules:
            - If the title has the speaker or is duplicated → "needs_translation"
            - If translation == "en_to_es" → "use_as_is" (quotes ignored)
            - For all other translations:
                - If has quotes → "drop"
                - Else → "needs_translation"
            """
            t = str(row.get("translation", "")).strip().lower()
            dup = row.get("duplicate_title", False)
            speaker = row.get("has_speaker_in_title", False)
            quotes = row.get("has_quotation", False)

            # Universal condition: speaker or duplicate → always needs translation
            if speaker or (dup and not quotes):
                return "needs_translation"

            # Handle by translation type
            match t:
                case "en_to_es" | "en_to_other" | "es_to_es":
                    # Valid direct translation, quotes ignored
                    return "use_as_is"

                case (
                    "en_to_en"
                    | "es_to_en"
                    | "es_to_other"
                    | "other_to_es"
                    | "other_to_en"
                    | "other_to_other"
                ):
                    # For these, quotes are suspicious → drop
                    if quotes:
                        return "drop"
                    return "needs_translation"

                case _:
                    # Unknown translation type → safest option
                    return "needs_translation"

        md_df["action"] = md_df.progress_apply(decision, axis=1)
        analyze_class(md_df, "action", self.logger.info)
        return (md_df,)

    @step(index=7)
    def get_translation_direction(self, md_df: DataFrame) -> Tuple[DataFrame]:
        """
        Determine the final translation direction using refined heuristics.

        Analyzes translation patterns, language detection probabilities, and quality
        indicators to determine the correct translation direction (en_to_es, es_to_en,
        or drop). Uses sophisticated rules to handle edge cases:

        - en_to_es/en_to_other/other_to_es (97.93%): Direct en→es translation
        - en_to_en (0.77%): Validates quality, checks speaker contamination
        - es_to_es (0.61%): Determines if actually English or Spanish source
        - other_to_other: Drops low-confidence cases, keeps high-confidence as en→es
        - other_to_en (0.08%): Drops if low source confidence
        - es_to_other/es_to_en (0.06%): Reverses to es→en

        Args:
            md_df: Metadata DataFrame with translation type, action, and probabilities

        Returns:
            Tuple containing updated metadata DataFrame with 'direction' column
            specifying final translation direction or 'drop' for low-quality pairs
        """
        md_df = md_df.set_index(self.index)
        src = self.src_lang.name
        tgt = self.tgt_lang.name

        def direction(row) -> str:
            t = str(row["translation"]).strip().lower()
            speaker = row.get("has_speaker_in_title", False)
            action = row["action"]
            src_prob = row["prob_" + src]
            tgt_prob = row["prob_" + tgt]

            if action == "drop":
                return "drop"

            match t:
                case (
                    "en_to_es" | "en_to_other" | "other_to_es"
                ):  # 97.93% will fall here
                    return "en_to_es"
                case "en_to_en":  # 0.77%
                    # English seems to be OK and there is no contamination of the speaker
                    if src_prob > 85.0 and tgt_prob > 85.0 and not speaker:
                        return "en_to_es"
                    # Speaker contamination, better to drop
                    if src_prob > 85.0 and tgt_prob > 85.0 and speaker:
                        return "drop"
                    # Src is good but tgt not let's drop. Might be bad quality src.
                    if src_prob > 85.0 and tgt_prob < 50.0:
                        return "drop"
                    # src doesn't look godd
                    if src_prob < 50:
                        return "drop"
                    return "en_to_es"
                case "es_to_es":  # 0.61%
                    if src_prob < 85.0:  # Not sure about es, probably it is English
                        return "en_to_es"
                    return "es_to_en"
                case "other_to_other":
                    if (
                        src_prob + tgt_prob < 75.0
                    ):  # Model is not sure about the other languages
                        # better to drop, are not good quality strings.
                        return "drop"
                    return "en_to_es"
                case "other_to_en":  # 0.08%
                    # Model is not sure if it is indeed other language, so text might not be worth
                    # to translate
                    if src_prob < 50.0 and tgt_prob > 85.0:
                        return "drop"
                    return "en_to_es"
                case "es_to_other" | "es_to_en":  # 0.06%
                    return "es_to_en"

        md_df["direction"] = md_df.apply(direction, axis=1)
        analyze_class(md_df, "direction", self.logger.info)
        return (md_df,)

    @step(index=8)
    def translate(self, df: DataFrame, md_df: DataFrame) -> Tuple[DataFrame]:
        """
        Execute machine translation for title pairs requiring translation.

        Filters the dataset based on previous quality checks and translation directions,
        then performs bidirectional translation using NLLB-200 models:
        - English → Spanish (eng_Latn → spa_Latn)
        - Spanish → English (spa_Latn → eng_Latn)

        The method:
        1. Drops pairs marked as 'drop' in action or direction
        2. Excludes pairs that can be used as-is
        3. Translates remaining pairs according to their determined direction
        4. Returns only source-target pairs without metadata columns

        Args:
            df: DataFrame with original bilingual title columns
            md_df: Metadata DataFrame with action and direction columns

        Returns:
            Tuple containing DataFrame with translated title pairs (source, target columns only)
        """
        md_df = md_df.set_index(self.index)
        df = df.set_index(self.index)
        src = self.src_lang.name
        tgt = self.tgt_lang.name

        self.logger.debug(f"Instantiating {src} -> {tgt} Translator...")
        src2tgt = pipeline(
            "translation",
            model="facebook/nllb-200-distilled-1.3B",
            src_lang="eng_Latn",
            tgt_lang="spa_Latn",
            device="mps",
        )
        self.logger.debug("Translator ready.")

        self.logger.debug(f"Instantiating {tgt} -> {src} Translator...")
        tgt2src = pipeline(
            "translation",
            model="facebook/nllb-200-distilled-1.3B",
            src_lang="spa_Latn",
            tgt_lang="eng_Latn",
            device="mps",
        )
        self.logger.debug("Translator ready.")

        # Drop unuseful sentences
        md_df = md_df[(md_df["action"] != "drop") & (md_df["direction"] != "drop")]
        # Get usefull sentences
        sentences_df = df.loc[md_df.index, :]
        # Merge metadata with translation pairl
        valid_sentences = pd.merge(
            sentences_df, md_df, left_index=True, right_index=True
        )
        # Remove translation which we are going to use 'as is'
        to_translate = valid_sentences[
            (valid_sentences["action"] != "use_as_is")
            | (
                (valid_sentences["action"] == "use_as_is")
                & (
                    ~valid_sentences["translation"].isin(
                        ["en_to_es", "other_to_es", "en_to_other"]
                    )
                )
            )
        ]
        self.logger.info(
            f"Dropped: {len(df) - len(md_df)} ({(len(df) - len(md_df)) / len(df) * 100:.2f}%)"
        )
        self.logger.info(
            f"md: {len(md_df)}, sentences: {len(sentences_df)} valid_sentences: {len(valid_sentences)}, to translate {len(to_translate)}"
        )

        src_to_tgt_sentences = to_translate[
            to_translate["direction"] == src + "_to_" + tgt
        ]
        self.logger.info(
            f"Sentences to translate from {src} to {tgt}: {len(src_to_tgt_sentences)}/{len(to_translate)}"
        )
        sentences = src_to_tgt_sentences[src].tolist()
        translations = translate(src2tgt, sentences)
        pair = [
            (s, t) for s, t in zip(src_to_tgt_sentences[src].tolist(), translations)
        ]
        valid_sentences.loc[src_to_tgt_sentences.index, [src, tgt]] = pair

        tgt_to_src_sentences = to_translate[
            to_translate["direction"] == tgt + "_to_" + src
        ]
        self.logger.info(
            f"Sentences to translate from {src} to {tgt}: {len(tgt_to_src_sentences)}/{len(to_translate)}"
        )
        sentences = tgt_to_src_sentences[src].tolist()
        translations = translate(tgt2src, sentences)
        pair = [
            (s, t) for s, t in zip(translations, tgt_to_src_sentences[src].tolist())
        ]
        valid_sentences.loc[tgt_to_src_sentences.index, [src, tgt]] = pair

        del src2tgt, tgt2src
        return (valid_sentences[[src, tgt]],)

    @step(
        index=9,
    )
    def title_eval(self, file: str) -> Tuple[pd.DataFrame]:
        """
        Evaluate translation quality using COMET-QE metrics.

        Applies the COMET-QE (Quality Estimation) model to score the quality of
        translated title pairs without requiring reference translations. This
        provides an automated quality assessment of the final bilingual dataset.

        The evaluation:
        - Loads the translated title pairs from the specified CSV file
        - Runs COMET-QE scoring on source-target pairs
        - Displays statistical summary of quality scores
        - Returns the DataFrame with quality scores appended

        Args:
            file: Path to CSV file containing translated title pairs
                  (from the translate step output)

        Returns:
            Tuple containing DataFrame with COMET-QE quality scores indexed by talk_id
        """
        evaluator = CometQE(
            csv_file=file,
            src=self.src_lang.name,
            mt=self.tgt_lang.name,
        )

        df = evaluator()

        evaluator.show_stats()

        return (df.set_index(self.index),)
