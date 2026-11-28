"""TF-IDF + logistic regression baseline with C chosen by the same LOFO folds as the probe."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from glassbox_ml.data.schema import TRAINING_FAMILIES, Record
from glassbox_ml.selection import CvResult, assign_folds, best_c, cross_validate


@dataclass(frozen=True)
class TfidfSettings:
    word_ngrams: tuple[int, int]
    char_ngrams: tuple[int, int]
    max_features: int


class TfidfFitConfig(Protocol):
    seed: int
    c_grid: tuple[float, ...]
    max_iter: int
    target_fpr: float
    tfidf: TfidfSettings


@dataclass(frozen=True)
class TfidfFit:
    vectorizer: FeatureUnion
    model: LogisticRegression
    c_value: float
    grid: dict[float, CvResult]

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.decision_function(self.vectorizer.transform(texts))


def tfidf_vectorizer(settings: TfidfSettings) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=settings.word_ngrams,
                    max_features=settings.max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=settings.char_ngrams,
                    max_features=settings.max_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def _fit(
    texts: Sequence[str], labels: np.ndarray, c_value: float, config: TfidfFitConfig
) -> tuple[FeatureUnion, LogisticRegression]:
    vectorizer = tfidf_vectorizer(config.tfidf)
    matrix = vectorizer.fit_transform(texts)
    model = LogisticRegression(C=c_value, max_iter=config.max_iter, random_state=config.seed)
    return vectorizer, model.fit(matrix, labels)


def fit_tfidf_lofo(
    records: Sequence[Record], texts: Sequence[str], labels: np.ndarray, config: TfidfFitConfig
) -> TfidfFit:
    """Choose C by leave-one-family-out CV on training records, then refit on all of them."""
    folds = assign_folds(records, TRAINING_FAMILIES, config.seed)

    def fit_score(training: np.ndarray, held_out: np.ndarray, c_value: float) -> np.ndarray:
        vectorizer, model = _fit(
            [texts[index] for index in training], labels[training], c_value, config
        )
        return model.decision_function(vectorizer.transform([texts[i] for i in held_out]))

    grid = {
        c_value: cross_validate(fit_score, labels, folds, c_value, config.target_fpr)
        for c_value in config.c_grid
    }
    c_value = best_c(grid)
    vectorizer, model = _fit(texts, labels, c_value, config)
    return TfidfFit(vectorizer, model, c_value, grid)
