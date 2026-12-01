"""The written reports: the misclassified sentences grouped by model, and the file."""

from __future__ import annotations

from pathlib import Path

from sentiment_transformer import reports


def test_mistakes_are_grouped_by_which_model_made_them() -> None:
    groups = reports.misclassified(
        texts=["ok film", "bad | film", "fine", "awful"],
        labels=[1, 0, 1, 0],
        baseline=[0.9, 0.8, 0.2, 0.1],
        transformer=[0.8, 0.6, 0.9, 0.7],
    )
    assert [row["sentence"] for row in groups["both"]] == ["bad | film"]
    assert [row["sentence"] for row in groups["baseline"]] == ["fine"]
    assert [row["sentence"] for row in groups["transformer"]] == ["awful"]
    assert groups["both"][0] == {
        "sentence": "bad | film",
        "label": "negative",
        "baseline_positive": 0.8,
        "transformer_positive": 0.6,
    }


def test_the_most_confident_mistakes_come_first() -> None:
    groups = reports.misclassified(["a", "b"], [1, 1], [0.9, 0.9], [0.4, 0.05])
    assert [row["sentence"] for row in groups["transformer"]] == ["b", "a"]


def test_the_mistakes_file_escapes_table_bars_and_says_none(tmp_path: Path) -> None:
    groups = reports.misclassified(["bad | film"], [0], [0.8], [0.6])
    path = tmp_path / "misclassified.md"
    reports.write_misclassified(groups, path)
    text = path.read_text(encoding="utf-8")
    assert "| bad \\| film | negative | 0.800 | 0.600 |" in text
    assert "## Only the baseline wrong (0)\n\nNone." in text
