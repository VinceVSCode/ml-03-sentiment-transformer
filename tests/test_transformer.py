"""Tokenization, batching, fine-tuning and prediction, with a tiny random DistilBERT."""

from __future__ import annotations

import math

import pytest
import torch

from sentiment_transformer.config import Settings
from sentiment_transformer.data import Split
from sentiment_transformer.transformer import (
    batches,
    encode,
    fine_tune,
    positive_probability,
    use_settings,
)


def test_encoding_adds_the_start_and_end_tokens_and_cuts_long_sentences(tokenizer) -> None:
    short, long = encode(tokenizer, ["great film", "great " * 40], max_length=8)
    assert short["input_ids"][0] == tokenizer.cls_token_id
    assert short["input_ids"][-1] == tokenizer.sep_token_id
    assert len(short["input_ids"]) == 4
    assert short["attention_mask"] == [1, 1, 1, 1]
    assert len(long["input_ids"]) == 8
    assert long["input_ids"][-1] == tokenizer.sep_token_id


def test_an_unknown_word_becomes_the_unknown_token(tokenizer) -> None:
    (row,) = encode(tokenizer, ["great zebra"], max_length=8)
    assert tokenizer.unk_token_id in row["input_ids"]


def test_a_batch_is_padded_to_its_longest_sentence(tokenizer) -> None:
    encoded = encode(tokenizer, ["great", "a great and moving film"], max_length=16)
    (batch,) = list(batches(tokenizer, encoded, [1, 0], batch_size=2))
    assert batch["input_ids"].shape == (2, 7)
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert batch["input_ids"][0, -1].item() == tokenizer.pad_token_id
    assert batch["labels"].tolist() == [1, 0]


def test_shuffling_is_the_same_for_the_same_seed(tokenizer, split: Split) -> None:
    encoded = encode(tokenizer, split.texts, max_length=16)

    def order(seed: int) -> list[int]:
        loader = batches(tokenizer, encoded, list(range(len(split))), 4, shuffle_seed=seed)
        return [label for batch in loader for label in batch["labels"].tolist()]

    assert order(3) == order(3)
    assert sorted(order(3)) == list(range(len(split)))


def test_use_settings_limits_the_threads() -> None:
    before = torch.get_num_threads()
    try:
        use_settings(Settings(max_threads=1))
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_fine_tuning_lowers_the_loss_and_learns_the_task(
    model, tokenizer, split: Split, settings: Settings
) -> None:
    use_settings(settings)
    lines: list[str] = []
    log = fine_tune(model, tokenizer, split, settings, lines.append)
    assert log.steps == math.ceil(len(split) / settings.batch_size) * settings.epochs
    assert len(log.epoch_losses) == settings.epochs
    assert log.epoch_losses[-1] < log.epoch_losses[0]
    assert lines[-1].startswith(f"  epoch {settings.epochs}/{settings.epochs}, step {log.steps}/")
    assert not model.training
    probability = positive_probability(model, tokenizer, split.texts, settings.max_length)
    assert probability.shape == (len(split),)
    assert ((probability >= 0) & (probability <= 1)).all()
    predicted = (probability >= 0.5).astype(int).tolist()
    assert sum(p == y for p, y in zip(predicted, split.labels, strict=True)) >= 10


def test_a_stop_during_fine_tuning_names_the_step_and_passes_the_stop_on(
    model, tokenizer, split: Split, settings: Settings
) -> None:
    lines: list[str] = []

    def stop_at_step_two(line: str) -> None:
        lines.append(line)
        if "step 2/" in line:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fine_tune(model, tokenizer, split, settings, stop_at_step_two)
    total = math.ceil(len(split) / settings.batch_size) * settings.epochs
    assert lines[-1] == f"  Stopped after step 2 of {total}."


def test_no_sentences_give_no_probabilities(model, tokenizer) -> None:
    assert positive_probability(model, tokenizer, [], max_length=16).shape == (0,)
