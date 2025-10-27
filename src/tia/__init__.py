import os
import argparse

from logging import Logger
from pathlib import Path

from tia.logger import get_logger
from tia.pipes import Description

os.environ["TOKENIZERS_PARALLELISM"] = "true"


def setup_logger(log_dir: Path, log_level: str, save_progress: bool) -> Logger:
    """
    Set up and configure the logger for the application.

    Args:
        log_dir: Directory where log files will be stored
        log_level: Logging level (debug, info, warning, error, critical)
        save_progress: Whether to save logs to a file

    Returns:
        Configured Logger instance
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    filename = log_dir / "cleaner.log" if save_progress else None
    return get_logger(log_level, filename)


def main() -> None:
    """
    Main entry point for the TIA CLI application.

    Parses command-line arguments and runs the Description pipeline to clean
    and evaluate bilingual TED Talk descriptions.
    """
    parser = argparse.ArgumentParser(
        description="Clean 'Description column on Ted Talks"
    )
    parser.add_argument("src_csv", help="Source CSV file")
    parser.add_argument("tgt_csv", help="Target CSV file")
    parser.add_argument("src", help="Name of the source text colunn", nargs="?")
    parser.add_argument("tgt", help="Name of the translation column", nargs="?")
    parser.add_argument("--index", "-i", help="Id for CSVs", default="talk_id")
    parser.add_argument(
        "--log_dir",
        "-L",
        help="Logging directory",
        default=f"{__package__}_logs",
        type=str,
    )

    parser.add_argument("--column", "-c", help="Target column", default="description")
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Logging level for stdout",
        default="info",
    )
    parser.add_argument(
        "--save-progress",
        help="Save each CSV file and logs",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()
    log_level = args.log_level
    save_progress = args.save_progress
    log_dir = Path(args.log_dir)
    src_csv = Path(args.src_csv)
    tgt_csv = Path(args.tgt_csv)
    logger = setup_logger(log_dir, log_level, save_progress)
    logger.info("Logging setup successfully")

    pipe = Description(
        log_dir,
        src_csv,
        tgt_csv,
        args.column,
        args.index,
        src_lang=args.src,
        tgt_lang=args.tgt,
    )

    pipe.setup()
    pipe.save_all_steps()
    pipe.visualize()

    pipe.run()
