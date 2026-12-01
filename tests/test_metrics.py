"""Predictions from probabilities, the four metrics and the confusion matrix."""

from __future__ import annotations

import pytest

from sentiment_transformer.metrics import confusion, predictions, score


def test_probabilities_become_predictions_at_one_half() -> None:
    assert predictions([0.1, 0.5, 0.9]) == [0, 1, 1]
    assert predictions([0.6], threshold=0.7) == [0]


def test_the_scores_count_positive_as_the_class_looked_for() -> None:
    labels = [1, 1, 1, 0, 0]
    predicted = [1, 1, 0, 1, 0]
    scores = score(labels, predicted)
    assert scores["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert scores["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert scores["f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert scores["accuracy"] == 0.6


def test_no_positive_prediction_scores_zero_instead_of_failing() -> None:
    assert score([1, 0], [0, 0])["precision"] == 0.0


def test_the_confusion_matrix_has_true_rows_and_predicted_columns() -> None:
    assert confusion([0, 0, 1, 1, 1], [0, 1, 0, 1, 1]) == [[1, 1], [1, 2]]
