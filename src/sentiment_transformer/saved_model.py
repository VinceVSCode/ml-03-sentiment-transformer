"""Where the fine-tuned model is kept: the model of a complete run, or of a stopped one.

Only a complete run's model, in ``models/sentiment-distilbert/``, is used: by the demo, and
by ``train.py --if-missing`` to decide that training can be skipped. A run that was stopped
before it finished keeps its model in ``models/sentiment-distilbert-interrupted/``, so the
folder name says what it is:

- Every save is written to the interrupted folder first, and renamed to the complete name
  only once every file is written. A run stopped while saving never leaves a half-written
  model under the complete name.
- A run stopped during training or scoring saves the model as it is at that moment there.

When both folders exist, the complete model is used and the interrupted folder is deleted.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

from sentiment_transformer.config import Settings
from sentiment_transformer.transformer import save


def has_trained_model(model_dir: Path) -> bool:
    """Whether ``model_dir`` holds a saved model: its ``config.json`` and its weights."""
    weights = (model_dir / SAFE_WEIGHTS_NAME, model_dir / SAFE_WEIGHTS_INDEX_NAME)
    return (model_dir / "config.json").is_file() and any(path.is_file() for path in weights)


def has_interrupted_run(settings: Settings) -> bool:
    """Whether a stopped run left its model in the interrupted folder."""
    return settings.interrupted_model_dir.exists()


def shown(path: Path, settings: Settings) -> str:
    """``path`` as the messages show it: from the project folder, ending in a slash."""
    try:
        return path.relative_to(settings.root).as_posix() + "/"
    except ValueError:
        return str(path)


def remove_folder(path: Path) -> None:
    """Delete the folder ``path`` and everything in it, if it exists."""
    if path.exists():
        shutil.rmtree(path)


def save_complete(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, settings: Settings
) -> None:
    """Save the model of a finished run under the complete name, replacing an older one.

    It is written to the interrupted folder first and renamed when every file is written.
    """
    writing = settings.interrupted_model_dir
    remove_folder(writing)
    save(model, tokenizer, writing)
    remove_folder(settings.model_dir)
    writing.rename(settings.model_dir)


def save_interrupted(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, settings: Settings
) -> None:
    """Save the model of a stopped run under the interrupted name, replacing an older one."""
    remove_folder(settings.interrupted_model_dir)
    save(model, tokenizer, settings.interrupted_model_dir)


def keep_complete_only(settings: Settings, log: Callable[[str], None] = print) -> None:
    """If a complete model is saved, delete the interrupted run's folder, if there is one."""
    interrupted = settings.interrupted_model_dir
    if not (interrupted.exists() and has_trained_model(settings.model_dir)):
        return
    try:
        remove_folder(interrupted)
    except OSError as error:
        log(f"Could not delete the interrupted run in {shown(interrupted, settings)}: {error}")
        return
    log(
        f"Deleted the interrupted run in {shown(interrupted, settings)}: the complete model in "
        f"{shown(settings.model_dir, settings)} is used."
    )
