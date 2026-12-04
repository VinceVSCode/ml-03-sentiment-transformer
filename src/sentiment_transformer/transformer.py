"""Tokenization and fine-tuning of the transformer, with PyTorch and Hugging Face Transformers.

**Tokenization.** DistilBERT does not read words but token ids. Its tokenizer lowercases
the sentence and splits it into pieces from a fixed vocabulary of 30,522 entries
(WordPiece): common words stay whole, rare words are split, as in "un ##watch ##able".
It adds ``[CLS]`` at the start and ``[SEP]`` at the end, and cuts sentences longer than
``max_length`` tokens. The sentences of a batch are then padded to the longest one, and an
attention mask of 1s and 0s tells the model which positions are padding.

**Fine-tuning.** The pretrained DistilBERT already learned the language from a large
amount of English text. Two new, untrained layers on top of the ``[CLS]`` position, the
head, turn its output into two scores, negative and positive: ``pre_classifier`` maps its
768 numbers to 768 others, and ``classifier`` maps those to 2. All the weights are then
trained for a few epochs with a small learning rate, so the model keeps what it knew and
learns the task.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from sentiment_transformer.config import LABELS, MODEL_NAME, MODEL_REVISION, POSITIVE, Settings
from sentiment_transformer.data import Split

ID_TO_LABEL = dict(enumerate(LABELS))
LABEL_TO_ID = {label: index for index, label in ID_TO_LABEL.items()}


@dataclass(frozen=True)
class TrainingLog:
    """What happened during fine-tuning."""

    steps: int
    seconds: float
    epoch_losses: list[float]


def use_settings(settings: Settings) -> None:
    """Fix PyTorch's random seed and limit the CPU threads it uses."""
    torch.manual_seed(settings.seed)
    torch.set_num_threads(settings.max_threads)


def load_pretrained(settings: Settings) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Download (the first time) the pretrained tokenizer and model, with a new 2-class head."""
    revision = MODEL_REVISION if settings.model_name == MODEL_NAME else None
    options = {"cache_dir": str(settings.pretrained_dir), "revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(settings.model_name, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        settings.model_name,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        **options,
    )
    return tokenizer, model


def encode(
    tokenizer: PreTrainedTokenizerBase, texts: Sequence[str], max_length: int
) -> list[dict[str, list[int]]]:
    """Token ids and attention mask of each sentence, cut to ``max_length``, not padded yet."""
    encoded = tokenizer(list(texts), truncation=True, max_length=max_length)
    return [
        {"input_ids": ids, "attention_mask": mask}
        for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"], strict=True)
    ]


def batches(
    tokenizer: PreTrainedTokenizerBase,
    encoded: list[dict[str, list[int]]],
    labels: Sequence[int] | None,
    batch_size: int,
    shuffle_seed: int | None = None,
) -> DataLoader:
    """Batches padded to their longest sentence. With a seed, the order is shuffled each epoch."""
    rows: list[dict[str, object]] = (
        [dict(row, labels=label) for row, label in zip(encoded, labels, strict=True)]
        if labels is not None
        else list(encoded)
    )
    generator = None
    if shuffle_seed is not None:
        generator = torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        rows,
        batch_size=batch_size,
        shuffle=shuffle_seed is not None,
        generator=generator,
        collate_fn=DataCollatorWithPadding(tokenizer, return_tensors="pt"),
    )


def fine_tune(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train: Split,
    settings: Settings,
    log: Callable[[str], None] = print,
) -> TrainingLog:
    """Train all of the model's weights on the training sentences."""
    device = torch.device(settings.device)
    model.to(device)
    loader = batches(
        tokenizer,
        encode(tokenizer, train.texts, settings.max_length),
        train.labels,
        settings.batch_size,
        shuffle_seed=settings.seed,
    )
    total_steps = len(loader) * settings.epochs
    # Weight decay applies to the weight matrices, not to biases and layer norms.
    parameters = [p for p in model.parameters() if p.requires_grad]
    matrices = [p for p in parameters if p.ndim >= 2]
    others = [p for p in parameters if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": matrices, "weight_decay": settings.weight_decay},
            {"params": others, "weight_decay": 0.0},
        ],
        lr=settings.learning_rate,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, round(total_steps * settings.warmup_share), total_steps
    )

    model.train()
    started = time.perf_counter()
    step = 0
    epoch_losses = []
    try:
        for epoch in range(1, settings.epochs + 1):
            loss_sum, batch_count = 0.0, 0
            for batch in loader:
                loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                loss_sum += loss.item()
                batch_count += 1
                if step % settings.log_every == 0 or step == total_steps:
                    elapsed = time.perf_counter() - started
                    left = elapsed / step * (total_steps - step)
                    log(
                        f"  epoch {epoch}/{settings.epochs}, step {step}/{total_steps}: "
                        f"loss {loss_sum / batch_count:.4f}, {elapsed / 60:.1f} min so far, "
                        f"about {left / 60:.1f} min left"
                    )
            epoch_losses.append(round(loss_sum / batch_count, 4))
    except KeyboardInterrupt:
        # Ctrl+C, or a stop request that train.py turns into one.
        log(f"  Stopped after step {step} of {total_steps}.")
        raise
    model.eval()
    return TrainingLog(total_steps, round(time.perf_counter() - started, 1), epoch_losses)


def positive_probability(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    """The model's probability that each sentence is positive."""
    if not texts:
        return np.empty(0)
    model.eval()
    device = next(model.parameters()).device
    loader = batches(tokenizer, encode(tokenizer, texts, max_length), None, batch_size)
    chunks = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
            chunks.append(torch.softmax(logits, dim=-1)[:, POSITIVE].cpu().numpy())
    return np.concatenate(chunks)


def save(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, directory: Path) -> None:
    """Write the fine-tuned model and its tokenizer, ready for ``from_pretrained``."""
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
