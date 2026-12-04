"""Evidence from the saved models (no retraining needed).

lr_word_contributions: for the TF-IDF + Logistic Regression models, how much each word pushed the
review towards fake (+) or genuine (-). Works for text-only and category-aware models, including
the category x word interaction block. (SHAP / Captum for transformers can be added here later.)
"""
from __future__ import annotations

import numpy as np

from src.utils import FAKE_LABEL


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

    words = np.asarray(model.vectorizer.get_feature_names_out())[idx]
    order = np.argsort(contrib)
    pairs = lambda sel: [(str(words[i]), float(contrib[i])) for i in sel]
    return {
        "score": float(1 / (1 + np.exp(-logit))),
        "logit": logit,
        "intercept": float(clf.intercept_[0]),
        "category_effect": cat_bias,
        "towards_fake": pairs([i for i in order[::-1][:top_n] if contrib[i] > 0]),
        "towards_genuine": pairs([i for i in order[:top_n] if contrib[i] < 0]),
    }
