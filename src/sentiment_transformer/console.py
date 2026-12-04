"""Console output that works on every platform, and fits where the scripts run."""

from __future__ import annotations

import os
import sys

DEMO_URL = "http://127.0.0.1:7860"


def in_docker() -> bool:
    """Whether the scripts run in this project's Docker image, whose Dockerfile sets
    SENTIMENT_IN_DOCKER=1. Their messages then give the Docker commands."""
    return os.environ.get("SENTIMENT_IN_DOCKER") == "1"


def train_command() -> str:
    """The command that trains the models again, where the scripts run."""
    if in_docker():
        return "docker compose run --build --rm train python scripts/train.py"
    return "python scripts/train.py"


def use_utf8_output() -> None:
    """Print sentences with accents or dashes on a Windows console instead of failing, and
    show each line at once, also when the output goes to a file or a Docker log."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
