import argparse
import pandas as pd
import sys
import time
from typing import Optional
import logging

from tia.pipes.core import Pipeline

from .description import Description
from .title import Title
from .talk import Talk


class PipelineController:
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
        self.title = Title(
            "title",
            out_dir=log_dir,
            src_file=src_csv,
            tgt_file=tgt_csv,
            column='title',
            index='talk_id',
            src_lang=src_lang,
            tgt_lang=tgt_lang,
        )
        self.desc = Description(
            "desc",
            out_dir=log_dir,
            src_file=src_csv,
            tgt_file=tgt_csv,
            column='title',
            index='talk_id',
            src_lang=src_lang,
            tgt_lang=tgt_lang,
        )
        self.talk = Talk(
            "talk",
            out_dir=log_dir,
            src_file=src_csv,
            tgt_file=tgt_csv,
            column='transcript',
            index='talk_id',
            src_lang=src_lang,
            tgt_lang=tgt_lang,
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
                self.logger.info("="*80)
                self.logger.info(f"Running pipe: '{pipe.name.upper()}'")
                self.logger.info("="*80)
                pipe.setup()
                pipe.save_all_steps()
                pipe.visualize()
                pipe.run()
                out_files.append(*pipe.get_last_ouput())
        except Exception as e:
            self.logger.error(f"Pipeline execution failed: {e}")
            sys.exit(1)

        if target == 'all':
            dfs = [pd.read_csv(out) for out in out_files]
            df = pd.concat(dfs)
            size = len(df)
            df = df[df['comet_qe'] >= 0.70]
            df = df[['talk_id', 'en', 'es', 'comet_qe']].sort_values(by='comet_qe')
            df.to_csv(f'{self.out_dir}/out.csv', index=False)
            self.logger.info(f'Saved {len(df):,}/{size:,} rows which are good for MT!')
            self.logger.info("Let do some TRAINING! :D")

        total_time = time.time() - start_time
        self.logger.info(f"Total execution time: {total_time:.2f} seconds")


def main():
    parser = argparse.ArgumentParser(description="TIA Pipeline Controller")
    parser.add_argument("src_csv", help="Source CSV file path")
    parser.add_argument("tgt_csv", help="Target CSV file path")
    parser.add_argument("--src_lang", help="Source language", default=None)
    parser.add_argument("--tgt_lang", help="Target language", default=None)
    parser.add_argument(
        "-r",
        "--run",
        choices=["title", "desc", "all"],
        default="all",
        help="Select which pipeline(s) to run",
    )
    parser.add_argument("--log_dir", help="Directory for logging", default=None)

    args = parser.parse_args()

    controller = PipelineController(
        src_csv=args.src_csv,
        tgt_csv=args.tgt_csv,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        log_dir=args.log_dir,
    )

    controller.run_pipeline(args.run)


if __name__ == "__main__":
    main()

