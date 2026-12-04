"""The baseline: TF-IDF word features and logistic regression, with scikit-learn.

TF-IDF turns each sentence into a long vector with one value per word (and per pair
of neighbouring words): high for words that are frequent in the sentence but rare in
the other sentences. Logistic regression then learns one weight per word. The model
sees which words appear, not their order, so "not good" is only as negative as the
pair "not good" was in the training sentences.

The words come from scikit-learn's default tokenizer, which keeps only runs of two or
more letters or digits. One-letter words such as "a" are never features, and neither is
the "n't" that SST-2 writes apart ("is n't"): the apostrophe splits it into "n" and "t".
"not" and "no" are features.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sentiment_transformer.config import POSITIVE, Settings
from sentiment_transformer.data import Split


def build_baseline(settings: Settings) -> Pipeline:
    """An untrained TF-IDF and logistic regression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, settings.ngram_max),
                    min_df=settings.min_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "logistic",
                LogisticRegression(
                    C=settings.logistic_c,
                    max_iter=settings.logistic_max_iter,
                    random_state=settings.seed,
                ),
            ),
        ]
    )


def train_baseline(train: Split, settings: Settings) -> Pipeline:
    """Fit the baseline on the training sentences."""
    model = build_baseline(settings)
    model.fit(train.texts, train.labels)
    return model


def baseline_positive_probability(model: Pipeline, texts: list[str]) -> np.ndarray:
    """The baseline's probability that each sentence is positive."""
    column = list(model.classes_).index(POSITIVE)
    return model.predict_proba(texts)[:, column]


def top_words(model: Pipeline, count: int = 10) -> dict[str, list[dict[str, float | str]]]:
    """The words and word pairs with the strongest weights, for each sentiment."""
    words = model.named_steps["tfidf"].get_feature_names_out()
    weights = model.named_steps["logistic"].coef_[0]
    if list(model.classes_).index(POSITIVE) == 0:
        weights = -weights
    order = np.argsort(weights)
    return {
        "positive": [
            {"word": str(words[i]), "weight": round(float(weights[i]), 3)}
            for i in order[::-1][:count]
        ],
        "negative": [
            {"word": str(words[i]), "weight": round(float(weights[i]), 3)} for i in order[:count]
        ],
    }
