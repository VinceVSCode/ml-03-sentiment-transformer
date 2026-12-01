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
