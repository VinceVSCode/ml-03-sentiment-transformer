"""Loading the saved fine-tuned model, and predicting the sentiment of one sentence."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sentiment_transformer.config import LABELS
from sentiment_transformer.console import train_command
from sentiment_transformer.saved_model import has_trained_model
from sentiment_transformer.transformer import positive_probability

Predict = Callable[[str], dict[str, float]]


class ModelMissingError(FileNotFoundError):
    """Raised when there is no trained model to load yet."""


def load_predictor(model_dir: Path, max_length: int) -> Predict:
    """Return a function that maps a sentence to the probability of each sentiment."""
    if not has_trained_model(model_dir):
        raise ModelMissingError(
            f"no trained model in {model_dir}. Train it first: {train_command()}"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    def predict(text: str) -> dict[str, float]:
        positive = float(positive_probability(model, tokenizer, [text], max_length)[0])
        return {LABELS[1]: positive, LABELS[0]: 1.0 - positive}

    return predict
