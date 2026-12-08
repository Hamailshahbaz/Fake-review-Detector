"""TF-IDF + Logistic Regression building blocks.

Shared by the category model (Stage 1) and the baseline backend of the fake model (Stage 2),
so the vectorizer / classifier settings live in exactly one place (config.yaml).
"""
import numpy as np
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

from src.utils import FAKE_LABEL, GENUINE_LABEL

def build_vectorizer(cfg: dict, language: str) -> TfidfVectorizer:
    params = dict(cfg["tfidf"])
    params.update((cfg.get("tfidf_overrides") or {}).get(language, {}))
    params["ngram_range"] = tuple(params["ngram_range"])
    return TfidfVectorizer(**params)


def make_logreg(params: dict, seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=params.get("C", 1.0),
        max_iter=params.get("max_iter", 1000),
        class_weight=params.get("class_weight"),
        random_state=seed,
    )


def fit_logreg(X, y, params: dict, seed: int) -> LogisticRegression:
    return make_logreg(params, seed).fit(X, y)


def positive_scores(clf: LogisticRegression, X, positive=FAKE_LABEL):
    """P(positive class) for each row."""
    return clf.predict_proba(X)[:, list(clf.classes_).index(positive)]


def select_f1_threshold(y_true, probabilities) -> float:
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
        pos_label=FAKE_LABEL,
    )
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], np.finfo(float).eps)
    )
    best_score = f1_scores.max()
    best_indices = np.flatnonzero(np.isclose(f1_scores, best_score))
    best_index = min(
        best_indices,
        key=lambda idx: abs(thresholds[idx] - 0.5),
    )
    return float(thresholds[best_index])


def apply_threshold(probabilities, threshold: float):
    return np.where(
        np.asarray(probabilities) >= threshold,
        FAKE_LABEL,
        GENUINE_LABEL,
    )
