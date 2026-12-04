"""Stage 1: predict the product category from the review text."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from src.models.baseline import build_vectorizer, fit_logreg, make_logreg
from src.utils import load_config, path_from, set_seed


@dataclass
class CategoryModel:
    language: str
    vectorizer: Any
    clf: Any
    val_metrics: dict = field(default_factory=dict)

    @property
    def classes(self) -> list:
        return list(self.clf.classes_)


def category_model_dir(cfg: dict, language: str) -> Path:
    return path_from(cfg, "models_dir") / language / "category"


def train_category_model(train_df, val_df, language, config=None) -> CategoryModel:
    cfg = config or load_config()
    set_seed(cfg["seed"])
    vectorizer = build_vectorizer(cfg, language)
    X_train = vectorizer.fit_transform(train_df["text"])
    clf = fit_logreg(X_train, train_df["category"], cfg["category_model"], cfg["seed"])
    model = CategoryModel(language, vectorizer, clf)
    if val_df is not None:
        model.val_metrics = evaluate_category_model(model, val_df)
    return model


def predict_category(model: CategoryModel, texts):
    """Returns (predicted_categories, probabilities[n_texts, n_categories])."""
    probs = model.clf.predict_proba(model.vectorizer.transform(list(texts)))
    return model.clf.classes_[probs.argmax(axis=1)], probs


def evaluate_category_model(model: CategoryModel, df) -> dict:
    pred, _ = predict_category(model, df["text"])
    return {
        "accuracy": accuracy_score(df["category"], pred),
        "macro_f1": f1_score(df["category"], pred, average="macro"),
    }


def out_of_fold_categories(train_df, language, config=None) -> np.ndarray:
    """Predicted category for every TRAIN review, each from a model that never saw it.

    Use these (instead of gold categories) to train Stage 2 so it learns from realistic,
    sometimes-wrong categories. The vectorizer is refit inside each fold (no leakage).
    """
    cfg = config or load_config()
    pipe = make_pipeline(build_vectorizer(cfg, language),
                         make_logreg(cfg["category_model"], cfg["seed"]))
    cv = StratifiedKFold(n_splits=cfg["category_model"].get("oof_folds", 5),
                         shuffle=True, random_state=cfg["seed"])
    return cross_val_predict(pipe, train_df["text"], train_df["category"], cv=cv)


def save_category_model(model: CategoryModel, directory) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "category_model.joblib")


def load_category_model(directory) -> CategoryModel:
    path = Path(directory) / "category_model.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/02_train_category.py first.")
    return joblib.load(path)
