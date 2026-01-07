import logging
import re
from typing import Tuple

import pandas as pd
import spacy
from pandas import DataFrame
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from tia.evaluators import CometQE
from tia.pipes import Pipeline, step, PipeArgs
from tia.dataset.utils import (
    align_semantic_segments_adaptive,
)


class Talk(Pipeline):
    def __init__(
        self,
        name,
        *,
        ctx: PipeArgs,
        column: str,
        index: str = "talk_id",
        prefix: str = "ted_talk_pipe",
    ) -> None:
        self.logger = logging.getLogger(__name__)

        # Init Pipeline
        super().__init__(name, ctx=ctx, prefix=prefix, logger=self.logger)

        # DataFrame specifics
        self.column = column
        self.index = index
        # Spacy
        self.spacy_tgt = spacy.load(self.ctx.tgt_lang.spacy)
        self.spacy_src = spacy.load(self.ctx.src_lang.spacy)

    def setup(self):
        """
        Configure file paths for all pipeline steps.

        Sets input and output files for each step in the processing pipeline.
        """
        # Setup pipeline
        self.set_files(
            "merge_src_tgt_files",
            input_files=(
                str(self.ctx.src_file),
                str(self.ctx.tgt_file),
            ),
            output_files=(f"{self.prefix}-1.0-merge_data.csv",),
        )

        self.set_files(
            "clean_text",
            input_files=(f"{self.prefix}-1.0-merge_data.csv",),
            output_files=(
                f"{self.prefix}-2.0-cleanup.csv",
                f"{self.prefix}-2.0-{self.ctx.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.ctx.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
        )

        self.set_files(
            "align_multi_adaptive_merge_segments",
            input_files=(
                f"{self.prefix}-2.0-{self.ctx.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.ctx.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
            output_files=(
                f"{self.prefix}-3.0-align_simple.csv",
                f"{self.prefix}-3.1-metadata.csv",
            ),
        )

        self.update_step_args(
            "evaluate_align_ds", f"{self.prefix}-3.0-align_simple.csv"
        )

        self.set_files(
            "evaluate_align_ds",
            output_files=(f"{self.prefix}-3.2-eval-aligned-cometqe.csv",),
        )

        self.set_files(
            "final_cleanup",
            input_files=(f"{self.prefix}-3.2-eval-aligned-cometqe.csv",),
            output_files=(f"{self.prefix}-4.0-en_to_es.csv",),
        )

    @step(index=1)
    def merge_src_tgt_files(
        self, src_df: DataFrame, tgt_df=DataFrame
    ) -> Tuple[DataFrame]:
        src = self.ctx.src_lang.name
        tgt = self.ctx.tgt_lang.name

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
        tgt_df = tgt_df[[self.column, self.index, "topics"]]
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

        src = self.ctx.src_lang.name
        tgt = self.ctx.tgt_lang.name

        # Remove parenthetical content (line "(Laughter)" or "(Applause)")
        df[src] = df[src].apply(lambda text: re.sub("\([^)]*\)", "", text))
        df[tgt] = df[tgt].apply(lambda text: re.sub("\([^)]*\)", "", text))

        # Remove emojis and pictographs
        emoji_pattern = re.compile(
            "["
            "\U0001f600-\U0001f64f"  # emoticons
            "\U0001f300-\U0001f5ff"  # symbols & pictographs
            "\U0001f680-\U0001f6ff"  # transport & map symbols
            "\U0001f1e0-\U0001f1ff"  # flags
            "\U00002700-\U000027bf"  # dingbats
            "\U0001f900-\U0001f9ff"  # supplemental symbols
            "\U00002600-\U000026ff"  # misc symbols
            "\U00002b00-\U00002bff"  # arrows and math symbols
            "]+",
            flags=re.UNICODE,
        )
        df[src] = df[src].apply(lambda text: emoji_pattern.sub("", text))
        df[tgt] = df[tgt].apply(lambda text: emoji_pattern.sub("", text))

        def explode_sentences(df: DataFrame, target: str, model) -> DataFrame:
            all_pairs = []
            for talk_id, row in tqdm(
                df.iterrows(), total=len(df), desc=f"Exploding '{target}' Talks"
            ):
                text = row[target]
                sentences = [s.text for s in model(text).sents]

                for i in range(len(sentences)):
                    all_pairs.append(
                        {
                            self.index: talk_id,
                            "pair_id": i,
                            target: sentences[i],
                        }
                    )
            return DataFrame(all_pairs).set_index(self.index)

        exploded_src_df = explode_sentences(df, src, self.spacy_src)
        exploded_tgt_df = explode_sentences(df, tgt, self.spacy_tgt)
        topcis_df = pd.DataFrame(df["topics"])
        return (df, exploded_src_df, exploded_tgt_df, topcis_df)

    @step(index=3)
    def align_multi_adaptive_merge_segments(
        self, src_df: DataFrame, tgt_df: DataFrame, topics_df: DataFrame
    ) -> tuple[DataFrame]:
        topics_df = topics_df.set_index(self.index)

        src = self.ctx.src_lang.name
        tgt = self.ctx.tgt_lang.name

        merged_df = pd.merge(src_df, tgt_df, on=[self.index, "pair_id"], how="outer")

        src = self.ctx.src_lang.name
        tgt = self.ctx.tgt_lang.name
        model = SentenceTransformer("sentence-transformers/LaBSE")

        def align_sentences(merged_df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, group in tqdm(
                merged_df.groupby(self.index),
                total=len(topics_df),
                desc="Source",
                position=0,
            ):
                group_sorted = group.sort_values("pair_id").reset_index(drop=True)

                # Split sentences
                src_sentences = group_sorted[src].dropna().tolist()
                tgt_sentences = group_sorted[tgt].dropna().tolist()

                pairs, pairs_md = align_semantic_segments_adaptive(
                    model, src_sentences, tgt_sentences, drop_threshold=0, max_merge=5
                )
                for i, (src_s, tgt_s, score) in enumerate(pairs):
                    all_pairs.append(
                        {
                            self.index: talk_id,
                            "pair_id": f"{i:03d}",
                            src: src_s,
                            tgt: tgt_s,
                            "similarity": score,
                        }
                    )

                for pair_id, pair_md in enumerate(pairs_md):
                    pair_md.update({self.index: talk_id, "pair_id": pair_id})
                    md.append(pair_md)

            return DataFrame(all_pairs).set_index(self.index), DataFrame(md).set_index(
                self.index
            )

        df, md_df = align_sentences(merged_df)
        return (df, md_df)

    @step(
        4,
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
            src=self.ctx.src_lang.name,
            mt=self.ctx.tgt_lang.name,
        )

        df = evaluator()

        evaluator.show_stats()
        df = df.set_index(self.index)

        return (df,)

    @step(
        5,
    )
    def final_cleanup(self, df: DataFrame) -> Tuple[pd.DataFrame]:
        df = df.set_index(self.index)

        src = self.ctx.src_lang.name
        tgt = self.ctx.tgt_lang.name

        def my_clean(text: str) -> str:
            dashes = r"\-–—"
            text = re.sub(rf"[{dashes}]\s[{dashes}]", "", text)
            text = re.sub(r"\s{2,}", " ", text)
            text = re.sub(r"\s+([,.!?;:])", r"\1", text)
            return text.strip()

        df[src] = df[src].apply(my_clean)
        df[tgt] = df[tgt].apply(my_clean)
        return (df,)
