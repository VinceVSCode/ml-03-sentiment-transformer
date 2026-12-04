"""Open the demo: python scripts/demo.py, then go to http://127.0.0.1:7860

It needs the fine-tuned model, so run python scripts/train.py first. Run it from the
project folder. The page runs on your machine only; nothing is shared or uploaded.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sentiment_transformer.app import build_app  # noqa: E402
from sentiment_transformer.config import Settings, SettingsError  # noqa: E402
from sentiment_transformer.console import DEMO_URL, in_docker, use_utf8_output  # noqa: E402
from sentiment_transformer.predictor import ModelMissingError, load_predictor  # noqa: E402
from sentiment_transformer.saved_model import (  # noqa: E402
    has_interrupted_run,
    keep_complete_only,
    shown,
)
from sentiment_transformer.transformer import use_settings  # noqa: E402


def main() -> int:
    use_utf8_output()
    try:
        settings = Settings()
    except SettingsError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    use_settings(settings)
    keep_complete_only(settings)
    try:
        predict = load_predictor(settings.model_dir, settings.max_length)
    except ModelMissingError as error:
        print(f"Error: {error}", file=sys.stderr)
        if has_interrupted_run(settings):
            print(
                "The last training run was stopped before it finished. Its model, in "
                f"{shown(settings.interrupted_model_dir, settings)}, is not used: the demo "
                "uses only the model of a complete run.",
                file=sys.stderr,
            )
        return 1
    # Gradio reads GRADIO_SERVER_NAME and GRADIO_SERVER_PORT; by default only this computer
    # can open the page, at http://127.0.0.1:7860.
    if in_docker():
        # In the container Gradio listens on 0.0.0.0 and prints that address, which a
        # browser on Windows cannot open; Docker passes the page on at 127.0.0.1.
        print(
            f"The demo is starting. Open {DEMO_URL} in your browser; the 0.0.0.0 address "
            "below is the container's own."
        )
    build_app(predict).launch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
