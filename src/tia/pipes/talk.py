import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import spacy
from pandas import DataFrame
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from tia.evaluators import CometQE, LanguageValidator
from tia.pipes.core import Pipeline, step
from tia.utils import (
    align_anaylis,
    align_semantic,
    align_semantic_segments_adaptive,
    align_semantic_segments_mutual_merge,
    get_lang_from_file,
)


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
        # Spacy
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
            output_files=(
                f"{self.prefix}-2.0-cleanup.csv",
                f"{self.prefix}-2.0-{self.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
        )

        self.set_files(
            "align_ted_simple",
            input_files=(
                f"{self.prefix}-2.0-{self.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
            output_files=(
                f"{self.prefix}-3.0-align_simple.csv",
                f"{self.prefix}-3.1-metadata.csv",
            ),
        )

        self.set_files(
            "align_ted_semantic",
            input_files=(
                f"{self.prefix}-2.0-{self.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
            output_files=(
                f"{self.prefix}-4.0-align_simple.csv",
                f"{self.prefix}-4.1-metadata.csv",
            ),
        )

        self.set_files(
            "align_merge_segments",
            input_files=(
                f"{self.prefix}-2.0-{self.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
            output_files=(
                f"{self.prefix}-5.0-align_simple.csv",
                f"{self.prefix}-5.1-metadata.csv",
            ),
        )
        self.set_files(
            "align_multi_merge_segments",
            input_files=(
                f"{self.prefix}-2.0-{self.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
            output_files=(
                f"{self.prefix}-6.0-align_simple.csv",
                f"{self.prefix}-6.1-metadata.csv",
            ),
        )

        self.set_files(
            "align_multi_adaptive_merge_segments",
            input_files=(
                f"{self.prefix}-2.0-{self.src_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-{self.tgt_lang.fullname}-cleanup.csv",
                f"{self.prefix}-2.1-topics.csv",
            ),
            output_files=(
                f"{self.prefix}-8.0-align_simple.csv",
                f"{self.prefix}-8.1-metadata.csv",
            ),
        )

        self.update_step_args(
            "evaluate_align_ds", f"{self.prefix}-8.0-align_simple.csv"
        )

        self.set_files(
            "evaluate_align_ds",
            output_files=(f"{self.prefix}-8.3-eval-aligned-cometqe.csv",),
        )

        self.set_files(
            "final_cleanup",
            input_files=(f"{self.prefix}-8.3-eval-aligned-cometqe.csv",),
            output_files=(
                f"{self.prefix}-9.0-en_to_es.csv",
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

        src = self.src_lang.name
        tgt = self.tgt_lang.name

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
    def align_ted_simple(
        self, src_df: DataFrame, tgt_df: DataFrame, topics_df: DataFrame
    ) -> tuple[DataFrame]:
        topics_df = topics_df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        merged = pd.merge(src_df, tgt_df, on=[self.index, "pair_id"], how="outer")

        def explode_sentences(merge_df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, group in tqdm(
                merge_df.groupby(self.index), total=len(topics_df), desc="Aligning..."
            ):
                group_sorted = group.sort_values("pair_id").reset_index(drop=True)
                topics = topics_df.loc[talk_id, "topics"]

                num_src = group_sorted[src].notna().sum()
                num_tgt = group_sorted[tgt].notna().sum()
                min_len = min(num_src, num_tgt)

                aligned_group = group_sorted.head(min_len)
                for _, row in aligned_group.iterrows():
                    all_pairs.append(
                        {
                            self.index: talk_id,
                            "pair_id": row["pair_id"],
                            src: row[src],
                            tgt: row[src],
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
                        "topics": topics,
                    }
                )

            return DataFrame(all_pairs).set_index(self.index), DataFrame(md).set_index(
                self.index
            )

        df, md_df = explode_sentences(merged)
        align_anaylis(md_df, src, tgt)
        return (df, md_df)

    @step(index=4)
    def align_ted_semantic(
        self, src_df: DataFrame, tgt_df: DataFrame, topics_df: DataFrame
    ) -> tuple[DataFrame, DataFrame]:
        topics_df = topics_df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name
        model = SentenceTransformer("sentence-transformers/LaBSE")
        merged_df = pd.merge(src_df, tgt_df, on=[self.index, "pair_id"], how="outer")

        def explode_sentences(merged_df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, group in tqdm(
                merged_df.groupby(self.index), total=len(topics_df), desc="Aligning..."
            ):
                # for talk_id, group in merged_df.groupby(self.index):
                group_sorted = group.sort_values("pair_id").reset_index(drop=True)
                topics = topics_df.loc[talk_id, "topics"]
                topics = topics_df.loc[talk_id, "topics"]

                # Split sentences
                src_sentences = group_sorted[src].dropna().tolist()
                tgt_sentences = group_sorted[tgt].dropna().tolist()

                pairs = align_semantic(model, src_sentences, tgt_sentences)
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

                md.append(
                    {
                        self.index: talk_id,
                        f"num_sentences_{src}": len(src_sentences),
                        f"num_sentences_{tgt}": len(tgt_sentences),
                        "num_paired": len(pairs),
                        "avg_similarity": sum(p[2] for p in pairs) / len(pairs)
                        if pairs
                        else 0,
                        "topics": topics,
                    }
                )

            return DataFrame(all_pairs).set_index(self.index), DataFrame(md).set_index(
                self.index
            )

        df, md_df = explode_sentences(merged_df)
        return (df, md_df)

    @step(index=5)
    def align_merge_segments(
        self, src_df: DataFrame, tgt_df: DataFrame, topics_df: DataFrame
    ) -> tuple[DataFrame]:
        topics_df = topics_df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        merged_df = pd.merge(src_df, tgt_df, on=[self.index, "pair_id"], how="outer")

        src = self.src_lang.name
        tgt = self.tgt_lang.name
        model = SentenceTransformer("sentence-transformers/LaBSE")

        def explode_sentences(merged_df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, group in tqdm(
                merged_df.groupby(self.index), total=len(topics_df), desc="Aligning..."
            ):
                group_sorted = group.sort_values("pair_id").reset_index(drop=True)
                topics = topics_df.loc[talk_id, "topics"]
                topics = topics_df.loc[talk_id, "topics"]

                # Split sentences
                src_sentences = group_sorted[src].dropna().tolist()
                tgt_sentences = group_sorted[tgt].dropna().tolist()

                pairs = align_semantic(model, src_sentences, tgt_sentences)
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

                md.append(
                    {
                        self.index: talk_id,
                        f"num_sentences_{src}": len(src_sentences),
                        f"num_sentences_{tgt}": len(tgt_sentences),
                        "num_paired": len(pairs),
                        "avg_similarity": sum(p[2] for p in pairs) / len(pairs)
                        if pairs
                        else 0,
                        "topics": topics,
                    }
                )

            return DataFrame(all_pairs).set_index(self.index), DataFrame(md).set_index(
                self.index
            )

        df, md_df = explode_sentences(merged_df)
        return (df, md_df)

    @step(index=6)
    def align_multi_merge_segments(
        self, src_df: DataFrame, tgt_df: DataFrame, topics_df: DataFrame
    ) -> tuple[DataFrame]:
        topics_df = topics_df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        merged_df = pd.merge(src_df, tgt_df, on=[self.index, "pair_id"], how="outer")

        src = self.src_lang.name
        tgt = self.tgt_lang.name
        model = SentenceTransformer("sentence-transformers/LaBSE")

        def explode_sentences(merged_df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, group in tqdm(
                merged_df.groupby(self.index), total=len(topics_df), desc="Aligning..."
            ):
                group_sorted = group.sort_values("pair_id").reset_index(drop=True)
                topics = topics_df.loc[talk_id, "topics"]
                topics = topics_df.loc[talk_id, "topics"]

                # Split sentences
                src_sentences = group_sorted[src].dropna().tolist()
                tgt_sentences = group_sorted[tgt].dropna().tolist()

                pairs, pairs_md = align_semantic_segments_mutual_merge(
                    model, src_sentences, tgt_sentences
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

        df, md_df = explode_sentences(merged_df)
        return (df, md_df)

    @step(index=7)
    def align_multi_adaptive_merge_segments(
        self, src_df: DataFrame, tgt_df: DataFrame, topics_df: DataFrame
    ) -> tuple[DataFrame]:
        topics_df = topics_df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        merged_df = pd.merge(src_df, tgt_df, on=[self.index, "pair_id"], how="outer")

        src = self.src_lang.name
        tgt = self.tgt_lang.name
        model = SentenceTransformer("sentence-transformers/LaBSE")

        def explode_sentences(merged_df: DataFrame) -> tuple[DataFrame, DataFrame]:
            all_pairs = []
            md = []

            for talk_id, group in tqdm(
                merged_df.groupby(self.index),
                total=len(topics_df),
                desc="Source",
                position=0,
            ):
                group_sorted = group.sort_values("pair_id").reset_index(drop=True)
                topics = topics_df.loc[talk_id, "topics"]
                topics = topics_df.loc[talk_id, "topics"]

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

            # Merge summary
            # if verbose:
            #     merged = [log for log in logs if log["type"] not in ("1→1", "discarded")]
            #     discarded = [log for log in logs if log["type"] == "discarded"]
            #     print("\nAlignment Summary:")
            #     print(f" - Total pairs: {len(pairs)}")
            #     print(f" - Merged pairs: {len(merged)} ({len(merged)/len(pairs)*100:.1f}%)")
            #     print(f" - Discarded pairs: {len(discarded)}")
            #
            # for e in merged[:10]:
            #     print(
            #         f"   • {e['type']} at src[{e['src_span'][0]}:{e['src_span'][1]}], "
            #         f"tgt[{e['tgt_span'][0]}:{e['tgt_span'][1]}] "
            #         f"(sim={e['similarity']})"
            #     )

            return DataFrame(all_pairs).set_index(self.index), DataFrame(md).set_index(
                self.index
            )

        df, md_df = explode_sentences(merged_df)
        return (df, md_df)

    @step(
        8,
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
        df = df.set_index(self.index)

        return (df,)

    @step(
        9,
    )
    def final_cleanup(self, df: DataFrame) -> Tuple[pd.DataFrame]:
        df = df.set_index(self.index)

        src = self.src_lang.name
        tgt = self.tgt_lang.name

        def my_clean(text: str) -> str:
            dashes = r"\-–—"
            text = re.sub(rf"[{dashes}]\s[{dashes}]", "", text)
            text = re.sub(r"\s{2,}", " ", text)
            text = re.sub(r"\s+([,.!?;:])", r"\1", text)
            return text.strip()

        df[src] = df[src].apply(my_clean)
        df[tgt] = df[tgt].apply(my_clean)
        return (df,)
