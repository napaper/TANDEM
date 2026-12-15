"""Console encoding of the command-line entry points.

Several messages carry symbols outside the legacy Windows code pages (check marks, arrows, the euro sign).
Under a stdout that is not UTF-8 (Git Bash with cp1252, a pipe or a redirection on Windows) printing them
raised ``UnicodeEncodeError`` and stopped the run. ``utf8_console()`` switches stdout and stderr to UTF-8
with ``errors="replace"`` at every entry point, and ``utf8_env()`` gives a child Python process the same
setting through its environment, so that a process started by the launcher prints the same way.
"""

from __future__ import annotations

import codecs
import os
import sys
from typing import Dict, Mapping, Optional

__all__ = ["utf8_console", "utf8_env"]


def _is_utf8(encoding: Optional[str]) -> bool:
    try:
        return codecs.lookup(encoding or "").name == "utf-8"
    except LookupError:
        return False


def utf8_console() -> None:
    """Reconfigure ``sys.stdout`` and ``sys.stderr`` to UTF-8 with ``errors="replace"``.

    A stream that already writes UTF-8 is left alone, so is a stream without ``reconfigure`` (a replaced
    stream of a test harness, for example)."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None or _is_utf8(getattr(stream, "encoding", None)):
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def utf8_env(base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Environment for a child Python process: ``base`` (default the current environment) with
    ``PYTHONUTF8=1`` and ``PYTHONIOENCODING=utf-8``."""
    env = dict(os.environ if base is None else base)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env
