"""The TF-IDF and logistic regression baseline."""

from __future__ import annotations

from sentiment_transformer.baseline import (
    baseline_positive_probability,
    build_baseline,
    top_words,
    train_baseline,
)
from sentiment_transformer.config import Settings
from sentiment_transformer.data import Split


def test_the_baseline_uses_the_settings() -> None:
    pipeline = build_baseline(Settings(ngram_max=3, min_df=1, logistic_c=0.5))
    assert pipeline.named_steps["tfidf"].ngram_range == (1, 3)
    assert pipeline.named_steps["logistic"].C == 0.5


def test_the_baseline_learns_the_words_of_each_sentiment(split: Split) -> None:
    model = train_baseline(split, Settings(min_df=1))
    probability = baseline_positive_probability(model, ["a great film", "a boring film"])
    assert probability[0] > 0.5 > probability[1]
    assert all(0 <= p <= 1 for p in probability)
    words = top_words(model, count=3)
    assert "great" in [entry["word"] for entry in words["positive"]]
    assert "boring" in [entry["word"] for entry in words["negative"]]
    assert words["positive"][0]["weight"] > 0 > words["negative"][0]["weight"]
