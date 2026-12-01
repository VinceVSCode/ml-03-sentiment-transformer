"""Reading the SST-2 columns, drawing the training sample, and the download."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentiment_transformer import data
from sentiment_transformer.config import Settings
from sentiment_transformer.data import DataError, Split, sample, to_split


def test_columns_become_a_split_with_trimmed_sentences() -> None:
    split = to_split({"sentence": ["  a fine film ", "dull "], "label": [1, 0]}, "train")
    assert split.texts == ["a fine film", "dull"]
    assert split.labels == [1, 0]
    assert split.positive_share() == 0.5


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ({"sentence": ["fine"], "label": [-1]}, "label -1"),
        ({"sentence": ["   "], "label": [1]}, "empty sentence"),
        ({"text": ["fine"], "label": [1]}, "no column 'sentence'"),
        ({"sentence": [], "label": []}, "is empty"),
    ],
)
def test_rows_that_cannot_be_used_are_refused(rows: dict, message: str) -> None:
    with pytest.raises(DataError, match=message):
        to_split(rows, "test")


def test_a_split_needs_one_label_per_sentence() -> None:
    with pytest.raises(DataError, match="2 sentences but 1 labels"):
        Split(["a", "b"], [1])


def test_the_sample_is_the_same_for_the_same_seed_and_keeps_the_order(split: Split) -> None:
    first = sample(split, 5, seed=42)
    assert first == sample(split, 5, seed=42)
    assert first != sample(split, 5, seed=7)
    positions = [split.texts.index(text) for text in first.texts]
    assert positions == sorted(positions)
    assert all(split.labels[p] == label for p, label in zip(positions, first.labels, strict=True))


@pytest.mark.parametrize("size", [None, 12, 50])
def test_no_size_or_a_size_beyond_the_split_keeps_all_of_it(split: Split, size: int | None) -> None:
    assert sample(split, size, seed=1) is split


def test_load_sst2_reads_the_train_and_validation_splits(monkeypatch, tmp_path: Path) -> None:
    calls = []

    def fake_load_dataset(name, revision, cache_dir):
        calls.append((name, revision, cache_dir))
        table = {
            "train": {"sentence": ["good", "bad"], "label": [1, 0]},
            "validation": {"sentence": ["fine"], "label": [1]},
            "test": {"sentence": ["hidden"], "label": [-1]},
        }
        return {key: SimpleNamespace(to_dict=lambda rows=rows: rows) for key, rows in table.items()}

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    train, test = data.load_sst2(Settings(root=tmp_path))
    assert (len(train), len(test)) == (2, 1)
    assert calls[0][0] == "stanfordnlp/sst2"
    assert calls[0][2] == str(tmp_path / "data")


def test_a_failed_download_says_what_to_do(monkeypatch, tmp_path: Path) -> None:
    def offline(*args, **kwargs):
        raise ConnectionError("no network")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=offline))
    with pytest.raises(DataError, match="Check the internet connection"):
        data.load_sst2(Settings(root=tmp_path))
