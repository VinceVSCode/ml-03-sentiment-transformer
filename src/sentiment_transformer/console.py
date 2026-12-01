"""Console output that works on every platform."""

from __future__ import annotations

import sys


def use_utf8_output() -> None:
    """Print sentences with accents or dashes on a Windows console instead of failing, and
    show each line at once, also when the output goes to a file or a Docker log."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
