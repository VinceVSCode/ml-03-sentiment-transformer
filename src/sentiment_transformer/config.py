"""Configuration: every setting of the project, in one place.

The defaults are chosen for a short run on a laptop CPU (2 cores, 8 GB of memory).
To train harder on a stronger machine, change the "transformer" block in ``Settings``
(for example ``train_size=None``, ``epochs=3``, ``device="cuda"``) and run the same
command.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- data --------------------------------------------------------------------

DATASET_NAME = "stanfordnlp/sst2"
# The dataset's version on the Hugging Face Hub (its last change, 2024-01-04), so a later
# change to it cannot change the results.
DATASET_REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
# SST-2 on Hugging Face keeps the labels of its test split hidden (all are -1), so the
# 872 labeled sentences of its validation split serve as the test set here.
TRAIN_SPLIT = "train"
TEST_SPLIT = "validation"
LABELS = ("negative", "positive")
POSITIVE = 1

# --- the pretrained transformer ------------------------------------------------

MODEL_NAME = "distilbert/distilbert-base-uncased"
# The model's version on the Hugging Face Hub, used only for MODEL_NAME.
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


class SettingsError(ValueError):
    """Raised when a value in ``Settings`` cannot be used. The message names the setting."""


@dataclass(frozen=True)
class Settings:
    """Settings of one run. The defaults are the ones the README results use."""

    seed: int = 42
    # Sentences sampled from SST-2's 67,349 training phrases (None = all of them).
    # Both models learn from the same sample.
    train_size: int | None = 4000

    # baseline: the cleaning step, TF-IDF features and logistic regression
    # Write out n't, 're, 've, 'll and 'm before TF-IDF (cleaning.py); False skips it.
    expand_contractions: bool = True
    ngram_max: int = 2
    min_df: int = 2
    logistic_c: float = 4.0
    logistic_max_iter: int = 1000

    # transformer: fine-tuning
    model_name: str = MODEL_NAME
    max_length: int = 64
    batch_size: int = 16
    epochs: int = 2
    learning_rate: float = 5e-5
    warmup_share: float = 0.1
    weight_decay: float = 0.01
    device: str = "cpu"
    # CPU limit: PyTorch uses at most this many threads.
    max_threads: int = 2
    # Print the running loss every this many training steps.
    log_every: int = 25

    root: Path = field(default_factory=Path.cwd)

    def __post_init__(self) -> None:
        problems = settings_problems(self)
        if problems:
            raise SettingsError("invalid settings in config.py: " + "; ".join(problems))

    @property
    def data_dir(self) -> Path:
        """Where the datasets library keeps the downloaded SST-2 files."""
        return self.root / "data"

    @property
    def pretrained_dir(self) -> Path:
        """Where the downloaded pretrained DistilBERT is kept."""
        return self.root / "models" / "pretrained"

    @property
    def model_dir(self) -> Path:
        """The fine-tuned model of a complete run and its tokenizer, as the demo loads them."""
        return self.root / "models" / "sentiment-distilbert"

    @property
    def interrupted_model_dir(self) -> Path:
        """The model of a run that was stopped before it finished. The demo does not use it."""
        return self.root / "models" / "sentiment-distilbert-interrupted"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.root / "reports" / "figures"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def settings_problems(settings: Settings) -> list[str]:
    """Return one sentence for each setting that cannot be used (empty if all are fine)."""
    problems = []
    minimums = {
        "seed": 0,
        "ngram_max": 1,
        "min_df": 1,
        "logistic_max_iter": 1,
        "max_length": 8,
        "batch_size": 1,
        "epochs": 1,
        "max_threads": 1,
        "log_every": 1,
    }
    for name, minimum in minimums.items():
        value = getattr(settings, name)
        if not _is_int(value) or value < minimum:
            problems.append(f"{name} is {value!r}, but must be a whole number of {minimum} or more")
    size = settings.train_size
    if size is not None and (not _is_int(size) or size < 2):
        problems.append(f"train_size is {size!r}, but must be None or a whole number of 2 or more")
    for name in ("logistic_c", "learning_rate"):
        value = getattr(settings, name)
        if not _is_number(value) or value <= 0:
            problems.append(f"{name} is {value!r}, but must be a number above 0")
    for name in ("warmup_share", "weight_decay"):
        value = getattr(settings, name)
        if not _is_number(value) or not 0 <= value < 1:
            problems.append(
                f"{name} is {value!r}, but must be a number from 0 up to (not including) 1"
            )
    if not isinstance(settings.expand_contractions, bool):
        problems.append(
            f"expand_contractions is {settings.expand_contractions!r}, but must be True or False"
        )
    if not isinstance(settings.model_name, str) or not settings.model_name.strip():
        problems.append(f"model_name is empty, but must name a model, such as {MODEL_NAME}")
    if settings.device not in ("cpu", "cuda", "mps"):
        problems.append(f"device is {settings.device!r}, but must be cpu, cuda or mps")
    return problems
