"""Precision, recall and F1, with "positive" as the class being looked for.

- **Precision:** of the sentences a model called positive, the share that are positive.
- **Recall:** of the positive sentences, the share the model found.
- **F1:** the harmonic mean of the two; it is high only when both are high.

Accuracy is reported as well, because SST-2 is usually compared by accuracy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from sentiment_transformer.config import POSITIVE

METRICS = ("precision", "recall", "f1", "accuracy")


def predictions(positive_probability: Sequence[float], threshold: float = 0.5) -> list[int]:
    """1 (positive) where the probability is at least ``threshold``, else 0."""
    return [int(p >= threshold) for p in positive_probability]


def score(labels: Sequence[int], predicted: Sequence[int]) -> dict[str, float]:
    """The four metrics, rounded to four decimals."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, pos_label=POSITIVE, average="binary", zero_division=0
    )
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
    }


def confusion(labels: Sequence[int], predicted: Sequence[int]) -> list[list[int]]:
    """Counts as [[true negative, false positive], [false negative, true positive]]."""
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    return np.asarray(matrix).astype(int).tolist()
