"""The settings and their checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from sentiment_transformer.config import Settings, SettingsError


def test_the_default_settings_are_valid_and_keep_files_under_the_root(tmp_path: Path) -> None:
    settings = Settings(root=tmp_path)
    assert settings.model_name == "distilbert/distilbert-base-uncased"
    assert settings.device == "cpu"
    assert settings.model_dir == tmp_path / "models" / "sentiment-distilbert"
    assert settings.reports_dir == tmp_path / "reports"


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 2.5}, "batch_size"),
        ({"train_size": 1}, "train_size"),
        ({"learning_rate": 0}, "learning_rate"),
        ({"warmup_share": 1.0}, "warmup_share"),
        ({"device": "gpu"}, "device"),
        ({"model_name": " "}, "model_name"),
        ({"max_threads": True}, "max_threads"),
        ({"expand_contractions": "yes"}, "expand_contractions"),
    ],
)
def test_a_setting_that_cannot_be_used_is_refused_by_name(changes: dict, named: str) -> None:
    with pytest.raises(SettingsError, match=named):
        Settings(**changes)


def test_every_problem_is_reported_at_once() -> None:
    with pytest.raises(SettingsError) as error:
        Settings(epochs=0, batch_size=0)
    assert "epochs" in str(error.value) and "batch_size" in str(error.value)
