import logging

import colorama
from colorama import Fore, Style

colorama.init()

FMT = "[%(color)s%(levelname)s%(reset)s] %(filename)s: %(message)s"
DATEFMT = "%d-%d-%Y %H:%M:%s"


class ColoredFormatter(logging.Formatter):
    """
    Custom formatter with colored log levels.
    """

    COLORS = {
        "DEBUG": Fore.CYAN,
        "INFO": Fore.GREEN,
        "WARNING": Fore.YELLOW,
        "ERROR": Fore.RED,
        "CRITICAL": Fore.RED + Style.BRIGHT,
    }

    def __init__(self, *args, add_color=False, **kwargs):
        """
        Initialize the colored formatter.

        Args:
            add_color: Whether to add ANSI color codes to output
            *args: Positional arguments passed to logging.Formatter
            **kwargs: Keyword arguments passed to logging.Formatter
        """
        super().__init__(*args, **kwargs)
        self.add_color = add_color

    def format(self, record):
        """
        Format a log record with optional color codes.

        Args:
            record: Log record to format

        Returns:
            Formatted log string with optional color codes
        """
        record.filename = record.filename.split(".")[0]

        record.color = self.COLORS[record.levelname] if self.add_color else ""
        record.reset = Style.RESET_ALL if self.add_color else ""

        return super().format(record)
