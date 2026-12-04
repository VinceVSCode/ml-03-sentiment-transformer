"""The train and demo scripts, without downloading or starting a server."""

from __future__ import annotations

from pathlib import Path

import demo
import train
from sentiment_transformer.data import DataError


def fake_model_folder(folder: Path) -> None:
    """A folder that looks like a saved model: settings and weights (both empty)."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"")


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

    fake_model_folder(tmp_path / "models" / "sentiment-distilbert")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", must_not_train)
    assert train.main(["--if-missing"]) == 0
    assert "training is skipped" in capsys.readouterr().out


def test_the_train_script_deletes_an_interrupted_run_when_a_complete_model_is_saved(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    def must_not_train(settings, log=print):
        raise AssertionError("trained although a model was saved")

    fake_model_folder(tmp_path / "models" / "sentiment-distilbert")
    interrupted = tmp_path / "models" / "sentiment-distilbert-interrupted"
    fake_model_folder(interrupted)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", must_not_train)
    assert train.main(["--if-missing"]) == 0
    assert not interrupted.exists()
    out = capsys.readouterr().out
    assert "Deleted the interrupted run in models/sentiment-distilbert-interrupted/" in out
    assert "training is skipped" in out


def test_the_train_script_with_if_missing_trains_when_only_an_interrupted_run_is_saved(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    calls = []

    def no_data(settings, log=print):
        calls.append(settings)
        raise DataError("could not load stanfordnlp/sst2")

    fake_model_folder(tmp_path / "models" / "sentiment-distilbert-interrupted")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", no_data)
    assert train.main(["--if-missing"]) == 1
    assert len(calls) == 1
    assert "The last run was stopped before it finished" in capsys.readouterr().out


def test_the_demo_script_says_that_an_interrupted_run_is_not_used(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    fake_model_folder(tmp_path / "models" / "sentiment-distilbert-interrupted")
    monkeypatch.chdir(tmp_path)
    assert demo.main() == 1
    err = capsys.readouterr().err
    assert "Train it first: python scripts/train.py" in err
    assert "stopped before it finished" in err
    assert "models/sentiment-distilbert-interrupted/" in err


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
