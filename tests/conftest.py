"""Shared test fixtures. The tests download nothing: they use a few made-up sentences,
a tokenizer built from a small word list, and a tiny DistilBERT with random weights."""

from __future__ import annotations

import os

# Make any attempt to reach the Hugging Face Hub fail instead of downloading.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# The messages for a run outside Docker, also if the tests run in a container.
os.environ.pop("SENTIMENT_IN_DOCKER", None)

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
from transformers import (  # noqa: E402
    DistilBertConfig,
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
)

from sentiment_transformer.config import Settings  # noqa: E402
from sentiment_transformer.data import Split  # noqa: E402
from sentiment_transformer.transformer import ID_TO_LABEL, LABEL_TO_ID  # noqa: E402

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
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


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


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings for a run that takes a second: small batches, a higher learning rate."""
    return Settings(
        root=tmp_path,
        train_size=None,
        batch_size=4,
        epochs=20,
        learning_rate=3e-3,
        warmup_share=0.0,
        max_length=16,
        max_threads=1,
        log_every=1,
    )


@pytest.fixture
def tokenizer() -> DistilBertTokenizer:
    """A WordPiece tokenizer whose vocabulary is the words of the test sentences."""
    words = sorted({word for text in tiny_split().texts for word in text.split()})
    tokens = SPECIAL_TOKENS + words + ["##s"]
    return DistilBertTokenizer(vocab={token: index for index, token in enumerate(tokens)})


@pytest.fixture
def model(tokenizer: DistilBertTokenizer) -> DistilBertForSequenceClassification:
    """A one-layer DistilBERT with random weights and a two-class head."""
    torch.manual_seed(0)
    config = DistilBertConfig(
        vocab_size=tokenizer.vocab_size,
        dim=16,
        n_layers=1,
        n_heads=2,
        hidden_dim=32,
        max_position_embeddings=32,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    return DistilBertForSequenceClassification(config)
