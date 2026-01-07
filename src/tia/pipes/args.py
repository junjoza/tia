from pathlib import Path
from typing import Optional

from tia.dataset.utils import (
    get_lang_from_file,
)


class PipeArgs:
    def __init__(
        self,
        out_dir: Path,
        src_file: Path,
        tgt_file: Path,
        src_lang: Optional[str] = None,
        tgt_lang: Optional[str] = None,
    ):
        self.src_lang = get_lang_from_file(src_lang, src_file)
        self.tgt_lang = get_lang_from_file(tgt_lang, tgt_file)
        self.src_file = src_file
        self.tgt_file = tgt_file
        self.out_dir = out_dir
