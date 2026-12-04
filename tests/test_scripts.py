"""The train and demo scripts, without downloading or starting a server."""

from __future__ import annotations

import signal
from pathlib import Path

import pytest

import demo
import train
from sentiment_transformer.data import DataError
from sentiment_transformer.metrics import METRICS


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


def test_a_stopped_run_exits_with_130_and_says_that_only_a_complete_model_is_used(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    def stopped(settings, log=print):
        raise KeyboardInterrupt

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", stopped)
    assert train.main() == 130
    err = capsys.readouterr().err
    assert "The run was stopped before it finished" in err
    assert "To train again: python scripts/train.py" in err


def test_a_stop_request_is_handled_like_ctrl_c_while_the_script_runs(
    monkeypatch, tmp_path: Path
) -> None:
    handlers = []

    def no_data(settings, log=print):
        handlers.append(signal.getsignal(signal.SIGTERM))
        raise DataError("could not load stanfordnlp/sst2")

    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", no_data)
    assert train.main() == 1
    assert handlers == [train.stop_like_ctrl_c]
    assert signal.getsignal(signal.SIGTERM) == before
    with pytest.raises(KeyboardInterrupt):
        train.stop_like_ctrl_c(signal.SIGTERM, None)


SUMMARY = {"test_size": 4, "models": [{"name": "a model", "test": dict.fromkeys(METRICS, 0.5)}]}


def finished(settings, log=print) -> dict:
    return SUMMARY


def test_after_training_the_script_says_how_to_open_the_demo(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "run", finished)
    assert train.main() == 0
    last_line = capsys.readouterr().out.rstrip().splitlines()[-1]
    assert last_line == "Next: python scripts/demo.py starts the demo; then go to http://127.0.0.1:7860."


def test_in_docker_the_train_script_gives_the_docker_commands(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENTIMENT_IN_DOCKER", "1")
    monkeypatch.setattr(train, "run", finished)
    assert train.main() == 0
    out = capsys.readouterr().out
    assert out.rstrip().splitlines()[-1] == (
        "Next: the demo, at http://127.0.0.1:7860. docker compose up starts it once training "
        "is done."
    )
    assert "python scripts/demo.py" not in out
    fake_model_folder(tmp_path / "models" / "sentiment-distilbert")
    assert train.main(["--if-missing"]) == 0
    assert (
        "To train again: docker compose run --build --rm train python scripts/train.py"
        in capsys.readouterr().out
    )


def test_in_docker_the_demo_script_says_which_address_to_open(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    launched = []

    class FakeApp:
        def launch(self) -> None:
            launched.append(True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENTIMENT_IN_DOCKER", "1")
    monkeypatch.setattr(demo, "load_predictor", lambda model_dir, max_length: lambda text: {})
    monkeypatch.setattr(demo, "build_app", lambda predict: FakeApp())
    assert demo.main() == 0
    assert launched == [True]
    assert "Open http://127.0.0.1:7860 in your browser" in capsys.readouterr().out
