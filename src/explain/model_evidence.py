"""Evidence from the saved models (no retraining needed).

lr_word_contributions: for the TF-IDF + Logistic Regression models, how much each word pushed the
review towards fake (+) or genuine (-). Works for text-only and category-aware models, including
the category x word interaction block. (SHAP / Captum for transformers can be added here later.)

occlusion_word_contributions: model-agnostic fallback for the transformer models. It removes one word
at a time, re-scores the review with the real model, and reports how much the fake probability moved.

word_evidence: picks the right one for a loaded FakeModel. Both return the same dict layout.
"""
from __future__ import annotations

import re

import numpy as np

from src.utils import FAKE_LABEL

_FEATURE_NAMES: dict[int, np.ndarray] = {}   # vectorizer id -> feature names (building them is slow)


def _feature_names(vectorizer) -> np.ndarray:
    key = id(vectorizer)
    if key not in _FEATURE_NAMES:
        _FEATURE_NAMES[key] = np.asarray(vectorizer.get_feature_names_out())
    return _FEATURE_NAMES[key]


def lr_word_contributions(model, text: str, category: str | None = None, top_n: int = 8) -> dict:
    """contribution of word j = tfidf_j * (w_j + w_{category,j}); logit = sum + category bias + intercept."""
    clf = model.clf
    assert list(clf.classes_)[1] == FAKE_LABEL, "coef_ must belong to the fake class"
    coef = clf.coef_[0]
    X = model.vectorizer.transform([text]).tocsr()
    d = X.shape[1]
    idx, vals = X.indices, X.data

    weights = coef[idx].copy()
    cat_bias = 0.0
    if model.use_category:
        k = model.categories.index(str(category)) if str(category) in model.categories else None
        if k is not None:
            K = len(model.categories)
            cat_bias = float(coef[d + k])
            if model.interactions:
                weights += coef[d + K + k * d + idx]
    contrib = vals * weights
    logit = float(contrib.sum() + cat_bias + clf.intercept_[0])

    words = _feature_names(model.vectorizer)[idx]
    order = np.argsort(contrib)
    pairs = lambda sel: [(str(words[i]), float(contrib[i])) for i in sel]
    return {
        "method": "word weights",
        "score": float(1 / (1 + np.exp(-logit))),
        "logit": logit,
        "intercept": float(clf.intercept_[0]),
        "category_effect": cat_bias,
        "towards_fake": pairs([i for i in order[::-1][:top_n] if contrib[i] > 0]),
        "towards_genuine": pairs([i for i in order[:top_n] if contrib[i] < 0]),
    }


def occlusion_word_contributions(model, text: str, category: str | None = None, top_n: int = 8,
                                 max_words: int = 60, min_effect: float = 0.005) -> dict:
    """Leave-one-word-out importance: contribution = P(fake | full) - P(fake | word removed).

    Positive = the word pushed the review towards fake. Works for any FakeModel (used for transformers).
    Reviews longer than `max_words` words are only probed on their first `max_words` words to stay fast.
    """
    from src.models.fake_model import predict_fake_score

    spans = [m for m in re.finditer(r"\S+", text) if re.search(r"\w", m.group())][:max_words]
    variants = [text] + [(text[: m.start()] + " " + text[m.end():]).strip() for m in spans]
    cats = [category] * len(variants) if model.use_category else None
    scores = predict_fake_score(model, variants, cats)
    full = scores[0]

    totals: dict[str, float] = {}
    for m, s in zip(spans, scores[1:]):
        word = re.sub(r"^\W+|\W+$", "", m.group().lower())
        if word:
            totals[word] = totals.get(word, 0.0) + (full - s)
    ranked = sorted(((w, float(c)) for w, c in totals.items() if abs(c) >= min_effect), key=lambda x: x[1])
    return {
        "method": "word removal",
        "score": float(full),
        "logit": None,
        "intercept": None,
        "category_effect": 0.0,
        "towards_fake": [p for p in ranked[::-1][:top_n] if p[1] > 0],
        "towards_genuine": [p for p in ranked[:top_n] if p[1] < 0],
    }


def word_evidence(model, text: str, category: str | None = None, top_n: int = 8, max_words: int = 60) -> dict:
    """Exact weights for TF-IDF + LR models, word-removal importance for transformers."""
    if model.backend == "baseline":
        return lr_word_contributions(model, text, category, top_n)
    return occlusion_word_contributions(model, text, category, top_n, max_words)