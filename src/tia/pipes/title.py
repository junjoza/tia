import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from pandas import DataFrame
from tqdm import tqdm
from transformers import pipeline

from tia.evaluators import LanguageValidator
from tia.languages import Langauge, get_langauge
from tia.pipes.core import Pipeline, step
from tia.utils import analyze_class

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
            output_files=(f"{self.prefix}-metadata.csv",),
        )

        self.set_files(
            "transl_missing_tgt",
            input_files=(
                f"{self.prefix}-1.0-merge_data.csv",
                f"{self.prefix}-metadata.csv",
            ),
            output_files=(f"{self.prefix}-3.0-transl-miss-{self.tgt_lang.name}.csv",),
        )

        self.set_files(
            "transl_missing_src",
            input_files=(
                f"{self.prefix}-1.0-merge_data.csv",
                f"{self.prefix}-metadata.csv",
            ),
            output_files=(f"{self.prefix}-4.0-transl-miss-{self.src_lang.name}.csv",),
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
        df = df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name
        valid_src = "valid_" + src
        valid_tgt = "valid_" + tgt
        prob_src = "prob_" + src
        prob_tgt = "prob_" + tgt
        pred_src = "pred_" + src
        pred_tgt = "pred_" + tgt

        df[[valid_src, prob_src, pred_src]] = (
            df[src]
            .progress_apply(lambda text: self.lang_val.validate(text=text, expected=src))
            .apply(pd.Series)
        )
        df[[valid_tgt, prob_tgt, pred_tgt]] = (
            df[tgt]
            .progress_apply(lambda text: self.lang_val.validate(text=text, expected=tgt))
            .apply(pd.Series)
        )

        def get_missing(row) -> str:
            if row[valid_src] and row[valid_tgt]:
                return "None"
            if not row[valid_src] and not row[valid_tgt]:
                return "Both"
            if not row[valid_src] and row[valid_tgt]:
                return src
            if row[valid_src] and not row[valid_tgt]:
                return tgt

            raise ValueError("Something on the validation went wrong!")

        df["missing"] = df.apply(get_missing, axis=1)
        analyze_class(df, "missing", log=self.logger.info)
        return (df.drop(columns=[src, tgt, "speaker"]),)

    @step(index=3)
    def transl_missing_tgt(self, df: DataFrame, md_df: DataFrame) -> Tuple[DataFrame]:
        src = self.src_lang.name
        tgt = self.tgt_lang.name

        df = df.set_index(self.index)
        md_df = md_df.set_index(self.index)

        self.logger.debug(f"Instantiating {src} -> {tgt} Translator...")
        src2tgt = pipeline(
            "translation",
            model="facebook/nllb-200-distilled-1.3B",
            src_lang="eng_Latn",
            tgt_lang="spa_Latn",
            device="mps",
        )
        self.logger.debug("Translator ready.")

        indices = md_df[md_df["missing"] == tgt].index
        sentences = df.loc[indices, src].tolist()

        self.logger.info(f"Translating {len(indices)} sentences...")
        batch_size=16
        tgt_sentences = []
        for i in tqdm(range(0,len(sentences), batch_size), desc=f"NLLB Translation: {src}->{tgt}"):
          batch_en = sentences[i:i+batch_size]
          translations = src2tgt(batch_en, batch_size=batch_size)
          tgt_sentences.extend([t["translation_text"] for t in translations])
        df.loc[indices, tgt] = tgt_sentences
        self.logger.info("Done")

        return (df.loc[indices],)

    @step(index=4)
    def transl_missing_src(self, df: DataFrame, md_df: DataFrame) -> Tuple[DataFrame]:
        src = self.src_lang.name
        tgt = self.tgt_lang.name

        df = df.set_index(self.index)
        md_df = md_df.set_index(self.index)

        self.logger.debug(f"Instantiating {src} -> {tgt} Translator...")
        tgt2src = pipeline(
            "translation",
            model="facebook/nllb-200-distilled-1.3B",
            src_lang="spa_Latn",
            tgt_lang="eng_Latn",
            device="mps",
        )
        self.logger.debug("Translator ready.")

        indices = md_df[md_df["missing"] == src].index
        sentences = df.loc[indices, tgt].tolist()

        self.logger.info(f"Translating {len(indices)} sentences...")
        batch_size=16
        tgt_sentences = []
        for i in tqdm(range(0,len(sentences), batch_size), desc=f"NLLB Translation: {src}->{tgt}"):
          batch_en = sentences[i:i+batch_size]
          translations = tgt2src(batch_en, batch_size=batch_size)
          tgt_sentences.extend([t["translation_text"] for t in translations])
        df.loc[indices, src] = tgt_sentences
        self.logger.info("Done")

        return (df.loc[indices],)
