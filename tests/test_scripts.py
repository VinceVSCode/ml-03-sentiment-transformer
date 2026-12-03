"""The train and demo scripts, without downloading or starting a server."""

from __future__ import annotations

from pathlib import Path

import demo
import train
from sentiment_transformer.data import DataError


def test_the_demo_script_explains_that_the_model_must_be_trained_first(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    assert demo.main() == 1
    assert "Train it first: python scripts/train.py" in capsys.readouterr().err


def test_the_train_script_reports_a_data_problem_and_exits_with_1(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    def no_data(settings, log=print):
        raise DataError("could not load stanfordnlp/sst2")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", no_data)
    assert train.main() == 1
    assert "Error: could not load stanfordnlp/sst2" in capsys.readouterr().err


def test_the_train_script_with_if_missing_skips_training_when_a_model_is_saved(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    def must_not_train(settings, log=print):
        raise AssertionError("trained although a model was saved")

    saved = tmp_path / "models" / "sentiment-distilbert"
    saved.mkdir(parents=True)
    (saved / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", must_not_train)
    assert train.main(["--if-missing"]) == 0
    assert "training is skipped" in capsys.readouterr().out


def test_the_train_script_with_if_missing_trains_when_no_model_is_saved(
    monkeypatch, tmp_path: Path
) -> None:
    calls = []

    def no_data(settings, log=print):
        calls.append(settings)
        raise DataError("could not load stanfordnlp/sst2")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", no_data)
    assert train.main(["--if-missing"]) == 1
    assert len(calls) == 1
