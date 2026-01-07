import logging
import sys
import time
from typing import Optional

import pandas as pd

from tia.train.utils import get_console_width

from tia.pipes import Pipeline, PipeArgs
from .description import Description
from .talk import Talk
from .title import Title


class DatasetBuilder:
    def __init__(
        self,
        src_csv: str,
        tgt_csv: str,
        src_lang: Optional[str] = None,
        tgt_lang: Optional[str] = None,
        log_dir: Optional[str] = None,
    ):
        """
        Initialize pipeline controller with common configuration.

        Args:
            src_csv: Source CSV file path
            tgt_csv: Target CSV file path
            src_lang: Source language (optional)
            tgt_lang: Target language (optional)
            log_dir: Directory for logging (optional)
        """
        self.logger = logging.getLogger(__name__)
        self.out_dir = log_dir
        ctx = PipeArgs(log_dir, src_csv, tgt_csv, src_lang=src_lang, tgt_lang=tgt_lang)

        self.title = Title(
            "title",
            ctx=ctx,
            column="title",
            index="talk_id",
        )
        self.desc = Description(
            "desc",
            ctx=ctx,
            column="title",
            index="talk_id",
        )
        self.talk = Talk(
            "talk",
            ctx=ctx,
            column="transcript",
            index="talk_id",
        )
        self.pipes: list[Pipeline] = [self.title, self.desc, self.talk]

    def __iter__(self):
        return iter(self.pipes)

    def run(self, target: str) -> None:
        """
        Run specific pipeline or all pipelines.

        Args:
            pipeline_type: 'title', 'desc', or 'all'
        """
        start_time = time.time()
        out_files = []

        try:
            for pipe in self:
                if target not in ["all", pipe.name]:
                    continue
                self.logger.info("=" * get_console_width())
                self.logger.info(f"Running pipe: '{pipe.name.upper()}'")
                self.logger.info("=" * get_console_width())
                pipe.setup()
                pipe.save_all_steps()
                pipe.visualize()
                pipe.run()
                out_files.append(*pipe.get_last_ouput())
        except Exception as e:
            self.logger.error(f"Pipeline execution failed: {e}")
            sys.exit(1)

        if target == "all":
            dfs = [pd.read_csv(out) for out in out_files]
            df = pd.concat(dfs)
            size = len(df)
            df = df[df["comet_qe"] >= 0.70]
            df = df[["talk_id", "en", "es", "comet_qe"]].sort_values(by="comet_qe")
            df.to_csv(f"{self.out_dir}/out.csv", index=False)
            self.logger.info(f"Saved {len(df):,}/{size:,} rows which are good for MT!")
            self.logger.info("Let do some TRAINING! :D")

        total_time = time.time() - start_time
        self.logger.info(f"Total execution time: {total_time:.2f} seconds")
