"""Reproduce the results: download (the first time), train both models, score them, report.

Usage: python scripts/train.py [--if-missing]

It works in the folder it is run from: SST-2 and the pretrained DistilBERT are kept in
data/ and models/pretrained/ there, the fine-tuned model goes to models/sentiment-distilbert/,
and the results to reports/. Run it from the project folder. The settings, including the
seed, are in src/sentiment_transformer/config.py.

If the run is stopped (Ctrl+C, or docker stop), the model as it is at that moment is saved in
models/sentiment-distilbert-interrupted/ instead. Only a complete run's model is used, by the
demo and by --if-missing; once there is one, the interrupted folder is deleted.

With --if-missing it does nothing when a complete run's model is already saved. docker compose
up uses it, so only the first run trains.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from collections.abc import Sequence

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sentiment_transformer.config import Settings, SettingsError  # noqa: E402
from sentiment_transformer.console import (  # noqa: E402
    DEMO_URL,
    in_docker,
    train_command,
    use_utf8_output,
)
from sentiment_transformer.data import DataError  # noqa: E402
from sentiment_transformer.metrics import METRICS  # noqa: E402
from sentiment_transformer.pipeline import run  # noqa: E402
from sentiment_transformer.saved_model import (  # noqa: E402
    has_interrupted_run,
    has_trained_model,
    keep_complete_only,
    shown,
)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train both models on SST-2, score them on the test set, write the reports."
    )
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="do nothing if a fine-tuned model is already in models/sentiment-distilbert/",
    )
    return parser.parse_args(list(argv))


# The usual exit code of a program stopped with Ctrl+C.
STOPPED = 130


def stop_like_ctrl_c(signum: int, frame: object) -> None:
    """Handle a stop request (docker stop, or Ctrl+C in docker compose up) like Ctrl+C, so
    a stopped run still saves its model."""
    raise KeyboardInterrupt


def main(argv: Sequence[str] = ()) -> int:
    arguments = parse_arguments(argv)
    use_utf8_output()
    previous = signal.signal(signal.SIGTERM, stop_like_ctrl_c)
    try:
        return train_and_report(arguments)
    except KeyboardInterrupt:
        print(
            "\nThe run was stopped before it finished. Only the model of a complete run, in "
            "models/sentiment-distilbert/, is used: by the demo, and by --if-missing to skip "
            f"training. To train again: {train_command()}",
            file=sys.stderr,
        )
        return STOPPED
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def next_step() -> str:
    """How to open the demo after training, where the script runs."""
    if in_docker():
        # docker compose up starts the demo service as soon as this script ends.
        return f"Next: the demo, at {DEMO_URL}. docker compose up starts it once training is done."
    return f"Next: python scripts/demo.py starts the demo; then go to {DEMO_URL}."


def train_and_report(arguments: argparse.Namespace) -> int:
    started = time.perf_counter()
    try:
        settings = Settings()
        keep_complete_only(settings)
        if arguments.if_missing and has_trained_model(settings.model_dir):
            print(
                "A fine-tuned model is already in models/sentiment-distilbert/, so training is "
                f"skipped.\nTo train again: {train_command()}"
            )
            return 0
        if has_interrupted_run(settings):
            print(
                "The last run was stopped before it finished. Its model, in "
                f"{shown(settings.interrupted_model_dir, settings)}, is not used; this run "
                "trains from the start and replaces it."
            )
        summary = run(settings)
    except (SettingsError, DataError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"\nOn the {summary['test_size']} test sentences:")
    print(f"{'model':<48}" + "".join(f"{name:>10}" for name in METRICS))
    for model in summary["models"]:
        print(
            f"{model['name']:<48}"
            + "".join(f"{model['test'][name]:>10.4f}" for name in METRICS)
        )
    print(
        "\nWrote reports/metrics.json, reports/metrics.md, reports/misclassified.md, "
        "reports/figures/comparison.png and the model in models/sentiment-distilbert/."
    )
    print(f"Done in {(time.perf_counter() - started) / 60:.1f} min.")
    print(next_step())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
