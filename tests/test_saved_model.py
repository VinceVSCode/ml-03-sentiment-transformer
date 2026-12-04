"""Saving the model under the complete or the interrupted name, and keeping the complete one."""

from __future__ import annotations

from pathlib import Path

import pytest

from sentiment_transformer import saved_model
from sentiment_transformer.config import Settings
from sentiment_transformer.predictor import load_predictor
from sentiment_transformer.saved_model import (
    has_interrupted_run,
    has_trained_model,
    keep_complete_only,
    save_complete,
    save_interrupted,
    shown,
)


def fake_model_folder(folder: Path) -> None:
    """A folder that looks like a saved model: settings and weights (both empty)."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"")


def test_a_model_needs_its_settings_and_its_weights(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    assert not has_trained_model(folder)
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    assert not has_trained_model(folder)
    (folder / "model.safetensors").write_bytes(b"")
    assert has_trained_model(folder)


def test_a_complete_save_ends_under_the_complete_name_and_loads(
    model, tokenizer, settings: Settings
) -> None:
    save_complete(model, tokenizer, settings)
    assert has_trained_model(settings.model_dir)
    assert not has_interrupted_run(settings)
    predict = load_predictor(settings.model_dir, max_length=16)
    assert sum(predict("a great film").values()) == pytest.approx(1.0)


def test_a_complete_save_replaces_an_older_model_and_an_interrupted_run(
    model, tokenizer, settings: Settings
) -> None:
    fake_model_folder(settings.model_dir)
    (settings.model_dir / "older.txt").write_text("older", encoding="utf-8")
    fake_model_folder(settings.interrupted_model_dir)
    save_complete(model, tokenizer, settings)
    assert has_trained_model(settings.model_dir)
    assert not (settings.model_dir / "older.txt").exists()
    assert not has_interrupted_run(settings)


def test_a_stop_while_saving_leaves_the_files_under_the_interrupted_name(
    monkeypatch, model, tokenizer, settings: Settings
) -> None:
    def stopped_halfway(model, tokenizer, directory: Path) -> None:
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        raise KeyboardInterrupt

    monkeypatch.setattr(saved_model, "save", stopped_halfway)
    with pytest.raises(KeyboardInterrupt):
        save_complete(model, tokenizer, settings)
    assert (settings.interrupted_model_dir / "config.json").is_file()
    assert not settings.model_dir.exists()
    assert not has_trained_model(settings.model_dir)


def test_an_interrupted_save_replaces_an_older_interrupted_run(
    model, tokenizer, settings: Settings
) -> None:
    fake_model_folder(settings.interrupted_model_dir)
    (settings.interrupted_model_dir / "older.txt").write_text("older", encoding="utf-8")
    save_interrupted(model, tokenizer, settings)
    assert has_trained_model(settings.interrupted_model_dir)
    assert not (settings.interrupted_model_dir / "older.txt").exists()
    assert not settings.model_dir.exists()


def test_an_interrupted_run_is_deleted_once_a_complete_model_exists(settings: Settings) -> None:
    fake_model_folder(settings.model_dir)
    fake_model_folder(settings.interrupted_model_dir)
    lines: list[str] = []
    keep_complete_only(settings, lines.append)
    assert has_trained_model(settings.model_dir)
    assert not has_interrupted_run(settings)
    assert lines == [
        "Deleted the interrupted run in models/sentiment-distilbert-interrupted/: the complete "
        "model in models/sentiment-distilbert/ is used."
    ]


def test_an_interrupted_run_is_kept_while_there_is_no_complete_model(settings: Settings) -> None:
    fake_model_folder(settings.interrupted_model_dir)
    lines: list[str] = []
    keep_complete_only(settings, lines.append)
    assert has_interrupted_run(settings)
    assert lines == []


def test_a_folder_that_cannot_be_deleted_is_reported_and_kept(
    monkeypatch, settings: Settings
) -> None:
    def refuse(path: Path) -> None:
        raise PermissionError("read-only")

    fake_model_folder(settings.model_dir)
    fake_model_folder(settings.interrupted_model_dir)
    monkeypatch.setattr(saved_model, "remove_folder", refuse)
    lines: list[str] = []
    keep_complete_only(settings, lines.append)
    assert has_interrupted_run(settings)
    assert lines[0].startswith("Could not delete the interrupted run in models/")


def test_paths_are_shown_from_the_project_folder(settings: Settings, tmp_path: Path) -> None:
    assert shown(settings.model_dir, settings) == "models/sentiment-distilbert/"
    outside = tmp_path.parent / "elsewhere"
    assert shown(outside, settings) == str(outside)
