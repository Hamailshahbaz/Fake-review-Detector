"""TF-IDF + Logistic Regression building blocks.

Shared by the category model (Stage 1) and the baseline backend of the fake model (Stage 2),
so the vectorizer / classifier settings live in exactly one place (config.yaml).
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.utils import FAKE_LABEL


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
