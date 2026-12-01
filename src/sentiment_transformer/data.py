"""Loading SST-2 and drawing the training sample that both models learn from."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sentiment_transformer.config import (
    DATASET_NAME,
    DATASET_REVISION,
    LABELS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    Settings,
)


class DataError(RuntimeError):
    """Raised when the dataset cannot be downloaded, read or used."""


@dataclass(frozen=True)
class Split:
    """Sentences and their labels (0 = negative, 1 = positive), in the same order."""

    texts: list[str]
    labels: list[int]

    def __post_init__(self) -> None:
        if len(self.texts) != len(self.labels):
            raise DataError(f"{len(self.texts)} sentences but {len(self.labels)} labels")

    def __len__(self) -> int:
        return len(self.texts)

    def positive_share(self) -> float:
        """The share of positive labels, from 0 to 1."""
        return sum(self.labels) / len(self.labels) if self.labels else 0.0


def to_split(rows: Mapping[str, Sequence[object]], name: str) -> Split:
    """Turn the columns of an SST-2 split into a ``Split``, checking every row."""
    try:
        sentences = rows["sentence"]
        labels = rows["label"]
    except KeyError as error:
        raise DataError(f"the {name} split has no column {error}") from error
    texts = []
    for position, sentence in enumerate(sentences):
        text = str(sentence).strip()
        if not text:
            raise DataError(f"row {position} of the {name} split has an empty sentence")
        texts.append(text)
    checked = []
    for position, label in enumerate(labels):
        if label not in range(len(LABELS)):
            raise DataError(
                f"row {position} of the {name} split has the label {label!r}; "
                "only 0 (negative) and 1 (positive) can be used"
            )
        checked.append(int(label))
    if not texts:
        raise DataError(f"the {name} split is empty")
    return Split(texts, checked)


def sample(split: Split, size: int | None, seed: int) -> Split:
    """Return ``size`` rows drawn at random with ``seed``, in their original order.

    ``None``, or a size of at least the whole split, returns the split unchanged.
    """
    if size is None or size >= len(split):
        return split
    chosen = sorted(random.Random(seed).sample(range(len(split)), size))
    return Split([split.texts[i] for i in chosen], [split.labels[i] for i in chosen])


def load_sst2(settings: Settings) -> tuple[Split, Split]:
    """Download SST-2 into data/ the first time, then return its training and test splits.

    The test split is SST-2's labeled validation split (its own test labels are hidden).
    """
    try:
        from datasets import load_dataset

        dataset = load_dataset(
            DATASET_NAME, revision=DATASET_REVISION, cache_dir=str(settings.data_dir)
        )
    except Exception as error:  # the network, the Hugging Face Hub or the files
        raise DataError(
            f"could not load {DATASET_NAME} from Hugging Face: {error}. "
            "Check the internet connection and run the command again."
        ) from error
    return (
        to_split(dataset[TRAIN_SPLIT].to_dict(), TRAIN_SPLIT),
        to_split(dataset[TEST_SPLIT].to_dict(), TEST_SPLIT),
    )
