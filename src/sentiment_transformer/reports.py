"""The written results: metrics.json, metrics.md, the comparison figure, misclassified.md."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draw to files only, with no window

import matplotlib.pyplot as plt  # noqa: E402

from sentiment_transformer.config import LABELS  # noqa: E402
from sentiment_transformer.metrics import METRICS  # noqa: E402


def write_json(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def metrics_table(summary: dict[str, Any]) -> str:
    """The comparison as a Markdown table, one row per model."""
    header = "| Model | Trained on | " + " | ".join(name.capitalize() for name in METRICS) + " |"
    lines = [header, "|---|---|" + "---:|" * len(METRICS)]
    for model in summary["models"]:
        scores = model["test"]
        cells = " | ".join(f"{scores[name]:.3f}" for name in METRICS)
        lines.append(f"| {model['name']} | {model['trained_on']:,} phrases | {cells} |")
    return "\n".join(lines)


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    run = summary["run"]
    training = summary["fine_tuning"]
    text = f"""# Results

Written by `python scripts/train.py`. Scored on the {summary["test_size"]} labeled sentences of
SST-2's validation split, which no model saw while training. "Positive" is the class
being looked for in precision, recall and F1.

{metrics_table(summary)}

Fine-tuning: {training["steps"]} steps in {training["seconds"] / 60:.1f} minutes on
{run["device"]}, {run["max_threads"]} threads. Training loss per epoch:
{", ".join(f"{loss:.4f}" for loss in training["epoch_losses"])}.

Settings: {json.dumps(run["settings"])}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def plot_comparison(summary: dict[str, Any], path: Path) -> None:
    """Bars of the four metrics per model, and each model's confusion matrix."""
    models = summary["models"]
    figure, axes = plt.subplots(
        1,
        1 + len(models),
        figsize=(5 + 3.2 * len(models), 4.2),
        width_ratios=[2] + [1] * len(models),
    )
    bars = axes[0]
    width = 0.8 / len(models)
    colors = ["#9aa5b1", "#5b7a99", "#d9822b"]
    for position, model in enumerate(models):
        offsets = [i + (position - (len(models) - 1) / 2) * width for i in range(len(METRICS))]
        values = [model["test"][name] for name in METRICS]
        bars.bar(offsets, values, width, label=model["name"], color=colors[position % len(colors)])
    bars.set_xticks(range(len(METRICS)), [name.capitalize() for name in METRICS])
    lowest = min(model["test"][name] for model in models for name in METRICS)
    bars.set_ylim(max(0.0, lowest - 0.1), 1.0)
    bars.set_title(f"On {summary['test_size']} test sentences")
    bars.legend(loc="upper left", fontsize=8)
    bars.grid(axis="y", alpha=0.3)

    for axis, model in zip(axes[1:], models, strict=True):
        matrix = model["confusion"]
        axis.imshow(matrix, cmap="Blues")
        middle = max(map(max, matrix)) / 2
        for row in range(2):
            for column in range(2):
                value = matrix[row][column]
                color = "white" if value > middle else "black"  # readable on dark and light
                axis.text(column, row, str(value), ha="center", va="center", color=color)
        axis.set_xticks([0, 1], LABELS)
        axis.set_yticks([0, 1], LABELS)
        axis.set_xlabel("predicted")
        axis.set_ylabel("true")
        axis.set_title(model["name"], fontsize=9)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def misclassified(
    texts: Sequence[str],
    labels: Sequence[int],
    baseline: Sequence[float],
    transformer: Sequence[float],
) -> dict[str, list[dict[str, Any]]]:
    """Test sentences that one or both models got wrong, the most confident mistakes first."""
    groups: dict[str, list[dict[str, Any]]] = {"both": [], "transformer": [], "baseline": []}
    for text, label, p_base, p_tran in zip(texts, labels, baseline, transformer, strict=True):
        base_wrong = int(p_base >= 0.5) != label
        tran_wrong = int(p_tran >= 0.5) != label
        if not (base_wrong or tran_wrong):
            continue
        group = "both" if base_wrong and tran_wrong else "transformer" if tran_wrong else "baseline"
        groups[group].append(
            {
                "sentence": text,
                "label": LABELS[label],
                "baseline_positive": round(float(p_base), 3),
                "transformer_positive": round(float(p_tran), 3),
            }
        )
    for group, rows in groups.items():
        key = "baseline_positive" if group == "baseline" else "transformer_positive"
        rows.sort(key=lambda row: abs(row[key] - 0.5), reverse=True)
    return groups


def write_misclassified(groups: dict[str, list[dict[str, Any]]], path: Path) -> None:
    titles = {
        "both": "Both models wrong",
        "transformer": "Only the fine-tuned model wrong",
        "baseline": "Only the baseline wrong",
    }
    parts = [
        "# Misclassified test sentences",
        "",
        "Written by `python scripts/train.py`. The numbers are each model's probability that",
        "the sentence is positive; 0.5 or more means it predicted positive. In each group the",
        "most confident mistakes come first. The baseline here is the one trained on the same",
        "sample as the fine-tuned model.",
        "",
        "This file stays on your machine (git ignores it): the sentences are SST-2's, whose",
        "authors state no licence, so the repository quotes only a few of them.",
    ]
    for group, title in titles.items():
        rows = groups[group]
        parts += ["", f"## {title} ({len(rows)})", ""]
        if not rows:
            parts.append("None.")
            continue
        parts += ["| Sentence | True | Baseline | Fine-tuned |", "|---|---|---:|---:|"]
        parts += [
            f"| {_cell(row['sentence'])} | {row['label']} | {row['baseline_positive']:.3f} "
            f"| {row['transformer_positive']:.3f} |"
            for row in rows
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
