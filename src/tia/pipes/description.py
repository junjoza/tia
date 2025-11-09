import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import spacy

from tia.pipes.core import Pipeline, step
from tia.languages import get_langauge, Langauge
from tia.evaluators import LanguageValidator, CometQE
from tia.cleaner import description_cleaner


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


class Description(Pipeline):
    """
    Pipeline for processing and evaluating bilingual TED Talk descriptions.

    This pipeline merges source and target language files, cleans descriptions,
    segments sentences, aligns parallel text, and evaluates translation quality.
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
        prefix: str = "desc_pipe",
    ) -> None:
        """
        Initialize the Description pipeline.

        Args:
            out_dir: Output directory for intermediate files
            src_file: Path to source language CSV file
            tgt_file: Path to target language CSV file
            column: Name of the column containing descriptions
            index: Column name to use as DataFrame index
            src_lang: Source language code (optional, inferred from filename if not provided)
            tgt_lang: Target language code (optional, inferred from filename if not provided)
            prefix: Prefix for output filenames
        """

        # Logger
        self.logger = logging.getLogger()

        # Init Pipeline
        super().__init__(name, logger=self.logger)

        # Pipefiles
        self.src_lang = get_lang_from_file(src_lang, src_file)
        self.tgt_lang = get_lang_from_file(src_lang, tgt_file)
        self.src_file = src_file
        self.tgt_file = tgt_file
        self.prefix = f"{out_dir}/{prefix}-{self.src_lang}_{self.tgt_lang}"
        self.validator = LanguageValidator()

        # DataFrame specifics
        self.column = column
        self.index = index

    def setup(self):
        """
        Configure file paths for all pipeline steps.

        Sets input and output files for each step in the processing pipeline.
        """
        # Setup pipeline
        self.set_files(
            "merge_src_tgt_files",
            input_files=(
                str(self.src_file),
                str(self.tgt_file),
            ),
            output_files=(f"{self.prefix}-1.0-merge_data.csv",),
        )

        self.set_files(
            "cleanup_process",
            input_files=(f"{self.prefix}-1.0-merge_data.csv",),
            output_files=(
                f"{self.prefix}-2.0-cleaned_desc.csv",
                f"{self.prefix}-2.1-removed-sents",
            ),
        )

        self.set_files(
            "get_sents_stats",
            input_files=(f"{self.prefix}-2.0-cleaned_desc.csv",),
            output_files=(f"{self.prefix}-3.0-sents_stats.csv",),
        )

        self.set_files(
            "aligned_vs_not_aligned",
            output_files=(
                f"{self.prefix}-4.0-aligned.csv",
                f"{self.prefix}-4.1-not-aligned.csv",
            ),
        )

        self.update_step_args("evaluate_align_ds", f"{self.prefix}-4.0-aligned.csv")

        self.set_files(
            "evaluate_align_ds",
            output_files=(f"{self.prefix}-4.2-eval-aligned-cometqe.csv",),
        )

    @step(index=1)
    def merge_src_tgt_files(
        self, src_df: pd.DataFrame, tgt_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame]:
        """
        Merge source and target language DataFrames on the index column.

        Args:
            src_df: Source language DataFrame
            tgt_df: Target language DataFrame

        Returns:
            Tuple containing the merged DataFrame
        """
        # Preprocess src language
        src_df = src_df[[self.column, self.index]]
        src_df = src_df.rename(columns={self.column: self.src_lang.name})
        src_df = src_df.set_index(self.index)

        # Preprocess tgt language
        tgt_df = tgt_df[[self.column, self.index]]
        tgt_df = tgt_df.rename(columns={self.column: self.tgt_lang.name})
        tgt_df = tgt_df.set_index(self.index)

        return (
            pd.merge(src_df, tgt_df, left_index=True, right_index=True).sort_index(),
        )

    @step(index=2)
    def cleanup_process(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Clean description text by removing credits, URLs, and metadata.

        Args:
            df: DataFrame with source and target language descriptions

        Returns:
            Tuple of (cleaned DataFrame, removed content DataFrame)
        """
        cleaned_rows = []
        removed_rows = []
        src = self.src_lang.name
        tgt = self.tgt_lang.name

        for index, row in df.iterrows():
            src_text, tgt_text, src_removed, tgt_removed = description_cleaner(
                row, src, tgt
            )

            cleaned_rows.append(
                {
                    self.index: row[self.index],
                    src: src_text,
                    tgt: tgt_text,
                }
            )

            removed_rows.append(
                {
                    self.index: row[self.index],
                    f"n_{src}": len(src_removed) if src_removed else 0,
                    f"n_{tgt}": len(tgt_removed) if tgt_removed else 0,
                    src: src_removed if src_removed else None,
                    tgt: tgt_removed if tgt_removed else None,
                }
            )

        cleaned_df = pd.DataFrame(cleaned_rows).set_index(self.index)
        removed_df = pd.DataFrame(removed_rows).set_index(self.index)
        return (cleaned_df, removed_df)

    @step(index=3)
    def get_sents_stats(self, df: pd.DataFrame) -> Tuple[pd.DataFrame]:
        """
        Segment descriptions into sentences and compute statistics.

        Uses spaCy to split text into sentences and counts sentences in each language.

        Args:
            df: DataFrame with cleaned descriptions

        Returns:
            Tuple containing DataFrame with sentence lists and counts
        """
        df = df.set_index(self.index)
        src_sents = "sents_" + self.src_lang.name
        tgt_sents = "sents_" + self.tgt_lang.name
        n_srcs = "n_" + src_sents
        n_tgts = "n_" + tgt_sents
        spacy_tgt = spacy.load(self.tgt_lang.spacy)
        spacy_src = spacy.load(self.src_lang.spacy)

        df[src_sents] = df[self.src_lang.name].apply(
            lambda text: [s.text for s in spacy_src(text).sents]
        )
        df[tgt_sents] = df[self.tgt_lang.name].apply(
            lambda text: [s.text for s in spacy_tgt(text).sents]
        )

        df[n_srcs] = df[src_sents].str.len()
        df[n_tgts] = df[tgt_sents].str.len()
        df["diff"] = (df[n_srcs] - df[n_tgts]).abs()
        return (df,)

    @step(index=4, pull_data=True)
    def aligned_vs_not_aligned(self, df: pd.DataFrame) -> Tuple[pd.DataFrame]:
        """
        Split data into aligned and non-aligned sentence pairs.

        Aligned pairs have equal sentence counts in source and target languages.
        Aligned pairs are exploded into individual sentence pairs.

        Args:
            df: DataFrame with sentence statistics

        Returns:
            Tuple of (aligned sentence pairs DataFrame, non-aligned descriptions DataFrame)
        """
        src_sents = "sents_" + self.src_lang.name
        tgt_sents = "sents_" + self.tgt_lang.name
        n_srcs = "n_" + src_sents
        n_tgts = "n_" + tgt_sents

        df_aligned = df[df[n_srcs] == df[n_tgts]].copy()
        df_not_aligned = df[df[n_srcs] != df[n_tgts]].copy()

        self.logger.info(
            f"Aligned: {len(df_aligned)} | Not aligned: {len(df_not_aligned)} | Total: {len(df)}"
        )

        def explode_sentences(df: pd.DataFrame) -> pd.DataFrame:
            """
            Convert each sentence pair into a separate row.

            Args:
                df: DataFrame with lists of sentences per talk

            Returns:
                DataFrame with one row per sentence pair
            """
            rows = []
            for (
                talk_id,
                row,
            ) in df.iterrows():
                for i, (src, tgt) in enumerate(
                    zip(row[src_sents], row[tgt_sents]), start=1
                ):
                    rows.append(
                        {
                            self.index: f"{talk_id}_{i}",
                            self.src_lang.name: src,
                            self.tgt_lang.name: tgt,
                        }
                    )
            return pd.DataFrame(rows).set_index(self.index)

        return (explode_sentences(df_aligned), df_not_aligned)

    @step(
        5,
    )
    def evaluate_align_ds(self, file: str) -> Tuple[pd.DataFrame]:
        """
        Evaluate aligned sentence pairs using COMET-QE quality estimation.

        Args:
            file: Path to CSV file with aligned sentence pairs

        Returns:
            Tuple containing DataFrame with COMET-QE scores
        """
        evaluator = CometQE(
            csv_file=file,
            src=self.src_lang.name,
            mt=self.tgt_lang.name,
        )

        df = evaluator()

        evaluator.show_stats()

        return (df,)
