import logging
import sys
from pathlib import Path
from typing import Optional

from tia.formatter import ColoredFormatter, FMT


def get_logger(level: str, logfile: Optional[str] = None) -> logging.Logger:
    """
    Create and configure a logger with colored console output and optional file logging.

    Args:
        level: Logging level for console output (debug, info, warning, error, critical)
        logfile: Optional path to log file for DEBUG-level file logging

    Returns:
        Configured Logger instance with console and optional file handlers
    """
    old_factory = logging.getLogRecordFactory()

    def record_factory(*args, **kwargs):
        """
        Custom log record factory that adds color and reset attributes.

        Returns:
            Log record with color and reset attributes
        """
        record = old_factory(*args, **kwargs)
        record.reset = ""
        record.color = ""
        return record

    logging.setLogRecordFactory(record_factory)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # Keep everything, let handlers filter
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level.upper())
    handler.setFormatter(ColoredFormatter(FMT, add_color=True))
    root.addHandler(handler)

    if logfile:
        root.info("Enabling log files with DEBUG Level...")
        root.warn(
            f"Storing all CSV files to {Path(logfile).parent} this might consume a lot of memory"
        )
        file_handler = logging.FileHandler(logfile, mode="w")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(ColoredFormatter(FMT, add_color=False))
        root.addHandler(file_handler)

    return root
