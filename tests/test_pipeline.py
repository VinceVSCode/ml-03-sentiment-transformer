"""A whole run, with tiny data and the tiny model in place of the two downloads."""

from __future__ import annotations

import dataclasses
import json

import pytest

from sentiment_transformer import pipeline
from sentiment_transformer.config import Settings
from sentiment_transformer.data import Split
from sentiment_transformer.saved_model import has_trained_model


def fake_run(monkeypatch, split: Split, tokenizer, model) -> None:
    """Replace the two downloads with the test data and the tiny model."""
    test = Split(["a great film", "a dull film", "warm and great", "slow and dull"], [1, 0, 1, 0])
    monkeypatch.setattr(pipeline, "load_sst2", lambda settings: (split, test))
    monkeypatch.setattr(pipeline, "load_pretrained", lambda settings: (tokenizer, model))


def test_a_whole_run_trains_both_models_and_writes_every_report(
    monkeypatch, split: Split, tokenizer, model, settings: Settings
) -> None:
    fake_run(monkeypatch, split, tokenizer, model)
    lines: list[str] = []
    run_settings = dataclasses.replace(settings, train_size=8, min_df=1)
    summary = pipeline.run(run_settings, lines.append)

    names = [model["name"] for model in summary["models"]]
    assert names == [
        "TF-IDF + logistic regression",
        "TF-IDF + logistic regression, all phrases",
        "Fine-tuned distilbert-base-uncased",
    ]
    assert [model["trained_on"] for model in summary["models"]] == [8, 12, 8]
    assert summary["test_size"] == 4
    assert summary["dataset"]["train_sample"] == 8
    assert "root" not in summary["run"]["settings"]
    for model in summary["models"]:
        assert set(model["test"]) == {"precision", "recall", "f1", "accuracy"}
        assert sum(map(sum, model["confusion"])) == 4

    root = settings.root
    assert json.loads((root / "reports" / "metrics.json").read_text(encoding="utf-8")) == summary
    table = (root / "reports" / "metrics.md").read_text(encoding="utf-8")
    assert "| Fine-tuned distilbert-base-uncased | 8 phrases |" in table
    assert (root / "reports" / "figures" / "comparison.png").read_bytes()[:4] == b"\x89PNG"
    assert (root / "reports" / "misclassified.md").is_file()
    assert has_trained_model(root / "models" / "sentiment-distilbert")
    assert not (root / "models" / "sentiment-distilbert-interrupted").exists()
    assert any("Fine-tuning it on the 8 sampled sentences" in line for line in lines)


def test_with_all_the_data_there_is_one_baseline_row(
    monkeypatch, split: Split, tokenizer, model, settings: Settings
) -> None:
    fake_run(monkeypatch, split, tokenizer, model)
    summary = pipeline.run(settings, lambda line: None)
    assert len(summary["models"]) == 2


def test_a_run_stopped_during_fine_tuning_saves_the_model_under_the_interrupted_name(
    monkeypatch, split: Split, tokenizer, model, settings: Settings
) -> None:
    fake_run(monkeypatch, split, tokenizer, model)
    lines: list[str] = []

    def stop_at_step_two(line: str) -> None:
        lines.append(line)
        if "step 2/" in line:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        pipeline.run(settings, stop_at_step_two)
    assert has_trained_model(settings.interrupted_model_dir)
    assert not settings.model_dir.exists()
    assert not (settings.root / "reports" / "metrics.json").exists()
    assert lines[-3:] == [
        "  Stopped after step 2 of 60.",
        "Stopped. Saving the model as it is now in models/sentiment-distilbert-interrupted/ ...",
        "  Saved.",
    ]
