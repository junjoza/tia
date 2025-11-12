import logging
from tqdm import tqdm
import re
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import spacy
from pandas import DataFrame
from sentence_transformers import SentenceTransformer

from tia.evaluators import LanguageValidator
from tia.pipes.core import Pipeline, step
from tia.utils import get_lang_from_file, align_anaylis, align_semantic, add_missing_periods


class Talk(Pipeline):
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
        prefix: str = "ted_talk_pipe",
    ) -> None:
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
        #Spacy
        self.spacy_tgt = spacy.load(self.tgt_lang.spacy)
        self.spacy_src = spacy.load(self.src_lang.spacy)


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
            "clean_text",
            input_files=(f"{self.prefix}-1.0-merge_data.csv",),
            output_files=(f"{self.prefix}-2.0-cleanup.csv",),
        )

        self.set_files(
            "align_ted_simple",
            input_files=(f"{self.prefix}-2.0-cleanup.csv",),
            output_files=(
                f"{self.prefix}-3.0-align_simple.csv",
                f"{self.prefix}-3.1-metadata.csv",
            ),
        )

        self.set_files(
            "align_ted_semantic",
            input_files=(f"{self.prefix}-2.0-cleanup.csv",),
            output_files=(
                f"{self.prefix}-4.0-align_simple.csv",
                f"{self.prefix}-4.1-metadata.csv",
            ),
        )

        self.set_files(
            "align_ted_simple_condt_punct",
            input_files=(f"{self.prefix}-2.0-cleanup.csv",),
            output_files=(
                f"{self.prefix}-5.0-align_simple.csv",
                f"{self.prefix}-5.1-metadata.csv",
            ),
        )


    @step(index=1)
    def merge_src_tgt_files(
        self, src_df: DataFrame, tgt_df=DataFrame
    ) -> Tuple[DataFrame]:
        src = self.src_lang.name
        tgt = self.tgt_lang.name

        # Preprocess src language
        src_df = src_df[[self.column, self.index]]
        src_df = src_df.rename(
            columns={
                self.column: src,
            }
        )
        src_df[src] = src_df[src].str.replace(r"\n", " ", regex=True)
        src_df[src] = src_df[src].str.replace(r"\s+", " ", regex=True)
        src_df[src] = src_df[src].str.strip()
        src_df = src_df.set_index(self.index)

        # Preprocess tgt language
        tgt_df = tgt_df[[self.column, self.index, 'topics']]
        tgt_df = tgt_df.rename(
            columns={
                self.column: tgt,
            }
        )
        tgt_df[tgt] = tgt_df[tgt].str.replace(r"\n", " ", regex=True)
        tgt_df[tgt] = tgt_df[tgt].str.replace(r"\s+", " ", regex=True)
        tgt_df[tgt] = tgt_df[tgt].str.strip()
        tgt_df = tgt_df.set_index(self.index)

        return (
            pd.merge(src_df, tgt_df, left_index=True, right_index=True).sort_index(),
        )

    @step(index=2)
    def clean_text(self, df: DataFrame) -> tuple[DataFrame]:
        df = df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        # Remove parenthetical content (line "(Laughter)" or "(Applause)")
        df[src] = df[src].apply(lambda text: re.sub("\([^)]*\)", '', text))
        df[tgt] = df[tgt].apply(lambda text: re.sub("\([^)]*\)", '', text))

        # Remove emojis and pictographs
        emoji_pattern = re.compile(
                "["
                  "\U0001F600-\U0001F64F"  # emoticons
                  "\U0001F300-\U0001F5FF"  # symbols & pictographs
                  "\U0001F680-\U0001F6FF"  # transport & map symbols
                  "\U0001F1E0-\U0001F1FF"  # flags
                  "\U00002700-\U000027BF"  # dingbats
                  "\U0001F900-\U0001F9FF"  # supplemental symbols
                  "\U00002600-\U000026FF"  # misc symbols
                  "\U00002B00-\U00002BFF"  # arrows and math symbols
                  "]+",
                flags=re.UNICODE
                )
        df[src] = df[src].apply(lambda text: emoji_pattern.sub("", text))
        df[tgt] = df[tgt].apply(lambda text: emoji_pattern.sub("", text))
        return (df,)

    @step(index=3)
    def align_ted_simple(self, df: DataFrame) -> tuple[DataFrame]:
        df = df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        def explode_sentences(df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, row in tqdm(df.iterrows(), total=len(df), desc='Aligning...'):
                src_txt = row[src]
                tgt_txt = row[tgt]
                topics = row['topics']

                src_sentences = [s.text for s in self.spacy_src(src_txt).sents]
                tgt_sentences = [s.text for s in self.spacy_tgt(tgt_txt).sents]

                num_src = len(src_sentences)
                num_tgt = len(tgt_sentences)
                min_len = min(num_src, num_tgt)

                for i in range(min_len):
                    all_pairs.append(
                        {
                            self.index: talk_id,
                            'pair_id': i,
                            src: src_sentences[i],
                            tgt: tgt_sentences[i],
                        }
                    )

                md.append(
                    {
                        self.index: talk_id,
                        f"num_sentences_{src}": num_src,
                        f"num_sentences_{tgt}": num_tgt,
                        "num_paired": min_len,
                        "sentence_diff": abs(num_src - num_tgt),
                        "match_ratio": min_len / max(num_src, num_tgt)
                        if max(num_src, num_tgt)
                        else 0,
                        'topics': topics,
                    }
                )

            return DataFrame(all_pairs).set_index(self.index), DataFrame(
                md
            ).set_index(self.index)

        df, md_df = explode_sentences(df)
        align_anaylis(md_df, src, tgt)
        return (df, md_df)

    @step(index=4)
    def align_ted_semantic(self, df: DataFrame) -> tuple[DataFrame, DataFrame]:
        df = df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name
        model = SentenceTransformer('sentence-transformers/LaBSE')

        def explode_sentences(df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, row in tqdm(df.iterrows(), total=len(df), desc='Aligning...'):
                src_txt = row[src]
                tgt_txt = row[tgt]
                topics = row['topics']

                # Split sentences
                src_sentences = [s.text for s in self.spacy_src(src_txt).sents]
                tgt_sentences = [s.text for s in self.spacy_tgt(tgt_txt).sents]

                pairs = align_semantic(model, src_sentences, tgt_sentences)
                for i, (src_s, tgt_s, score) in enumerate(pairs):
                    all_pairs.append({
                        self.index: talk_id,
                        'pair_id': f"{i:03d}",
                        src: src_s,
                        tgt: tgt_s,
                        'similarity': score
                        })

                md.append(
                    {
                        self.index: talk_id,
                        f"num_sentences_{src}": len(src_sentences),
                        f"num_sentences_{tgt}": len(tgt_sentences),
                        "num_paired": len(pairs),
                        "avg_similarity": sum(p[2] for p in pairs)/len(pairs) if pairs else 0,
                        'topics': topics
                    }
                )

            return DataFrame(all_pairs).set_index(self.index), DataFrame(
                md
            ).set_index(self.index)

        df, md_df = explode_sentences(df)
        return (df, md_df)

    @step(index=5)
    def align_ted_simple_condt_punct(self, df: DataFrame) -> tuple[DataFrame]:
        df = df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        def explode_sentences(df: DataFrame, ratio_threshold: float = 0.5) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, row in tqdm(df.iterrows(), total=len(df), desc='Aligning'):
                src_txt = row[src]
                tgt_txt = row[tgt]
                topics = row['topics']

                src_sentences = [s.text for s in self.spacy_src(src_txt).sents]
                tgt_sentences = [s.text for s in self.spacy_tgt(tgt_txt).sents]

                num_src = len(src_sentences)
                num_tgt = len(tgt_sentences)
                min_len = min(num_src, num_tgt)
                base_ratio = min_len / max(num_src, num_tgt) if max(num_src, num_tgt) else 0

                if base_ratio < ratio_threshold:
                    tgt_text_fixed = add_missing_periods(tgt_txt)
                    tgt_sentences_fixed = [s.text for s in self.spacy_tgt(tgt_text_fixed).sents]
                    added_ratio = (len(tgt_sentences_fixed) - len(tgt_sentences)) / max(len(tgt_sentences), 1)
                    # Use the fixed version only if it cleary helped
                    if len(tgt_sentences_fixed) > len(tgt_sentences):
                        tgt_sentences = tgt_sentences_fixed
                        num_tgt = len(tgt_sentences)
                        min_len = min(num_src, num_tgt)
                    else:
                        added_ratio = 0.0
                else:
                    added_ratio = 0.0

                for i in range(min_len):
                    all_pairs.append(
                        {
                            self.index: talk_id,
                            'pair_id': i,
                            src: src_sentences[i],
                            tgt: tgt_sentences[i],
                        }
                    )

                md.append(
                    {
                        self.index: talk_id,
                        f"num_sentences_{src}": num_src,
                        f"num_sentences_{tgt}": num_tgt,
                        "num_paired": min_len,
                        "sentence_diff": abs(num_src - num_tgt),
                        "match_ratio": min_len / max(num_src, num_tgt)
                        if max(num_src, num_tgt)
                        else 0,
                        'topics': topics,
                        "added_sentence_ratio": added_ratio
                    }
                )

            return DataFrame(all_pairs).set_index(self.index), DataFrame(
                md
            ).set_index(self.index)

        df, md_df = explode_sentences(df)
        align_anaylis(md_df, src, tgt)
        return (df, md_df)

