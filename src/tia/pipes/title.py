import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from pandas import DataFrame

from tia.evaluators import LanguageValidator
from tia.languages import Langauge, get_langauge
from tia.pipes.core import Pipeline, step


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
        self.lang_val = LanguageValidator()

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
            "validate_columns",
            input_files=(f"{self.prefix}-1.0-merge_data.csv",),
            output_files=(f"{self.prefix}-2.0-missing-lang.csv",),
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
    def validate_columns(self, df: DataFrame) -> Tuple[DataFrame]:
        src = self.src_lang.name
        tgt = self.tgt_lang.name
        miss_src = "missing_" + self.src_lang.name
        miss_tgt = "missing_" + self.tgt_lang.name
        df[miss_src] = df[src].apply(lambda text: not self.lang_val.validate(text=text, expected=src))
        df[miss_tgt] = df[src].apply(lambda text: not self.lang_val.validate(text=text, expected=tgt))

        def get_missing(row) -> Optional[str]:
            if not row[miss_src] and not row[miss_tgt]:
                return "none"
            if row[miss_src] and row[miss_tgt]:
                return "both"
            if row[miss_src] and not row[miss_tgt]:
                return src
            if not row[miss_src] and row[miss_tgt]:
                return tgt

            raise ValueError("Something on the validation went wrong!")

        df["missing"] = df.apply(get_missing, axis=1)
        return (df.drop(columns=[src, tgt]),)
