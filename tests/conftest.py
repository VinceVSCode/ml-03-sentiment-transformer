"""Shared test fixtures. The tests download nothing: they use a few made-up sentences."""

from __future__ import annotations

import os

# Make any attempt to reach the Hugging Face Hub fail instead of downloading.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pytest  # noqa: E402

from sentiment_transformer.data import Split  # noqa: E402

POSITIVE_SENTENCES = [
    "a great and moving film",
    "wonderful acting and a great story",
    "funny , warm and great",
    "a moving , wonderful film",
    "great fun from start to end",
    "warm and wonderful",
]
NEGATIVE_SENTENCES = [
    "a dull and boring film",
    "terrible acting and a dull story",
    "boring , slow and terrible",
    "a dull , boring mess",
    "terrible from start to end",
    "slow and boring",
]


def tiny_split() -> Split:
    """Twelve short sentences, six of each sentiment, in mixed order."""
    texts, labels = [], []
    for positive, negative in zip(POSITIVE_SENTENCES, NEGATIVE_SENTENCES, strict=True):
        texts += [positive, negative]
        labels += [1, 0]
    return Split(texts, labels)


@pytest.fixture
def split() -> Split:
    return tiny_split()
