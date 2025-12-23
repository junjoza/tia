import warnings

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API",
)

from tia.train.train import Trainer
import argparse
import os
from logging import Logger
from pathlib import Path

from tia.logger import get_logger
from tia.pipes import PipelineController
from tia.tokenizer import build_mt_tokenizer, train_mt_tokeniers, SUPPORTED_LANG
from tia.train.train import Trainer
from tia.train.validate import validate_checkpoints
from tia.train.eval import evaluate_pred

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
    parser.add_argument(
        "-p",
        "--pipes",
        choices=["title", "desc", "talk", "all"],
        default="all",
        help="Select which pipeline(s) to run",
    )

    args = parser.parse_args()
    log_level = args.log_level
    save_progress = args.save_progress
    log_dir = Path(args.log_dir)
    src_csv = Path(args.src_csv)
    tgt_csv = Path(args.tgt_csv)
    logger = setup_logger(log_dir, log_level, save_progress)
    logger.info("Logging setup successfully")

    controller = PipelineController(
            src_csv=src_csv,
            tgt_csv=tgt_csv,
            src_lang=args.src,
            tgt_lang=args.tgt,
            log_dir=log_dir
            )
    controller.run(args.pipes)

def build_tokenizer_ds() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('en_dataset', help="HF dataset path for English")
    parser.add_argument('es_dataset', help="HF dataset path for Spanish")
    args = parser.parse_args()

    build_mt_tokenizer(args.en_dataset, args.es_dataset)

def train_tokenizers() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('language', type=str, help="Tokenizer to train", choices=SUPPORTED_LANG)
    parser.add_argument('vocab_size', type=int, help="Vocab_size")
    args = parser.parse_args()

    train_mt_tokeniers(args.language, args.vocab_size)

def train() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str, help="Configuration parameters")
    args = parser.parse_args()

    trainer = Trainer(Path(args.config))
    trainer.run()

def validate() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str, help="Config file")
    parser.add_argument('models_dir', type=str, help="Dir where models are stored.")
    parser.add_argument('logdir', type=str, help="TensorBoard LogDir.")
    args = parser.parse_args()

    config_path = Path(args.config)
    models_dir = Path(args.models_dir)
    logdir = Path(args.logdir)
    validate_checkpoints(config_path, models_dir, logdir)

def eval() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('models_dir', type=str, help="Dir where models are stored.")
    parser.add_argument('logdir', type=str, help="TensorBoard LogDir.")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    logdir = Path(args.logdir)
    evaluate_pred(models_dir, logdir)
