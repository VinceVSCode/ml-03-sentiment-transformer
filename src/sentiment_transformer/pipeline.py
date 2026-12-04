"""The whole run: load SST-2, train both models on the same sample, score them, write reports."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

from sentiment_transformer import reports
from sentiment_transformer.baseline import baseline_positive_probability, top_words, train_baseline
from sentiment_transformer.config import DATASET_NAME, DATASET_REVISION, Settings
from sentiment_transformer.data import Split, load_sst2, sample
from sentiment_transformer.metrics import confusion, predictions, score
from sentiment_transformer.saved_model import save_complete, save_interrupted, shown
from sentiment_transformer.transformer import (
    fine_tune,
    load_pretrained,
    positive_probability,
    use_settings,
)

BASELINE = "TF-IDF + logistic regression"


def model_result(name: str, trained_on: int, test: Split, probability: Sequence[float]) -> dict:
    predicted = predictions(probability)
    return {
        "name": name,
        "trained_on": trained_on,
        "test": score(test.labels, predicted),
        "confusion": confusion(test.labels, predicted),
    }


def settings_record(settings: Settings) -> dict[str, Any]:
    """The settings of the run, without the folder it ran in."""
    record = dataclasses.asdict(settings)
    record.pop("root")
    return record


def run(settings: Settings, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run everything and return the summary that is also written to reports/metrics.json."""
    use_settings(settings)

    log(f"Loading {DATASET_NAME} (downloaded into data/ the first time) ...")
    train_all, test = load_sst2(settings)
    train = sample(train_all, settings.train_size, settings.seed)
    log(
        f"  {len(train_all):,} training phrases, {len(train):,} of them sampled; "
        f"{len(test)} test sentences"
    )

    log(f"Training the baseline ({BASELINE}) ...")
    baseline = train_baseline(train, settings)
    baseline_probability = baseline_positive_probability(baseline, test.texts)
    models = [model_result(BASELINE, len(train), test, baseline_probability)]
    if len(train) < len(train_all):
        # The same baseline with all the training data, to show what more data does for it.
        everything = train_baseline(train_all, settings)
        models.append(
            model_result(
                f"{BASELINE}, all phrases",
                len(train_all),
                test,
                baseline_positive_probability(everything, test.texts),
            )
        )

    log(f"Loading the pretrained {settings.model_name} (downloaded the first time) ...")
    tokenizer, model = load_pretrained(settings)
    log(
        "  A load report may list the two new layers of the head (pre_classifier, classifier)\n"
        "  as MISSING and the unused pretraining layers as UNEXPECTED. That is expected: the\n"
        "  new layers are trained next."
    )
    log(f"Fine-tuning it on the {len(train):,} sampled sentences ...")
    try:
        training = fine_tune(model, tokenizer, train, settings, log)
        transformer_probability = positive_probability(
            model, tokenizer, test.texts, settings.max_length
        )
    except KeyboardInterrupt:
        # A stopped run keeps its model under the interrupted name; the demo does not use it.
        log(
            "Stopped. Saving the model as it is now in "
            f"{shown(settings.interrupted_model_dir, settings)} ..."
        )
        save_interrupted(model, tokenizer, settings)
        log("  Saved.")
        raise
    short_name = settings.model_name.split("/")[-1]
    models.append(
        model_result(f"Fine-tuned {short_name}", len(train), test, transformer_probability)
    )
    save_complete(model, tokenizer, settings)

    summary: dict[str, Any] = {
        "dataset": {
            "name": DATASET_NAME,
            "revision": DATASET_REVISION,
            "train_phrases": len(train_all),
            "train_sample": len(train),
            "train_sample_positive_share": round(train.positive_share(), 4),
            "test_positive_share": round(test.positive_share(), 4),
        },
        "test_size": len(test),
        "models": models,
        "fine_tuning": dataclasses.asdict(training),
        "baseline_top_words": top_words(baseline),
        "run": {
            "device": settings.device,
            "max_threads": settings.max_threads,
            "settings": settings_record(settings),
        },
    }
    reports.write_json(summary, settings.reports_dir / "metrics.json")
    reports.write_markdown(summary, settings.reports_dir / "metrics.md")
    reports.plot_comparison(summary, settings.figures_dir / "comparison.png")
    mistakes = reports.misclassified(
        test.texts, test.labels, baseline_probability, transformer_probability
    )
    reports.write_misclassified(mistakes, settings.reports_dir / "misclassified.md")
    return summary
