"""Saving the fine-tuned model and loading it to predict one sentence."""

from __future__ import annotations

from pathlib import Path

import pytest

from sentiment_transformer.predictor import ModelMissingError, load_predictor
from sentiment_transformer.saved_model import has_trained_model
from sentiment_transformer.transformer import positive_probability, save


def test_a_saved_model_loads_and_predicts_one_sentence(model, tokenizer, tmp_path: Path) -> None:
    assert not has_trained_model(tmp_path / "saved")
    save(model, tokenizer, tmp_path / "saved")
    assert has_trained_model(tmp_path / "saved")
    predict = load_predictor(tmp_path / "saved", max_length=16)
    answer = predict("a great film")
    assert set(answer) == {"positive", "negative"}
    assert answer["positive"] + answer["negative"] == pytest.approx(1.0)
    expected = positive_probability(model, tokenizer, ["a great film"], 16)[0]
    assert answer["positive"] == pytest.approx(float(expected), abs=1e-5)


def test_loading_before_training_says_how_to_train(tmp_path: Path) -> None:
    with pytest.raises(ModelMissingError, match="python scripts/train.py"):
        load_predictor(tmp_path / "missing", max_length=16)
