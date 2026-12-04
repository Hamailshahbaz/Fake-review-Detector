"""Stage 2: fakeness score from text (+ category).

Training uses the TRUE category by default (or out-of-fold predicted ones, see config
`fake_model.category_source`). Inference uses the category PREDICTED by Stage 1.
This mismatch is intentional; scripts/04_evaluate.py also scores with true categories
("oracle") so you can measure how much Stage-1 mistakes hurt Stage 2.

Public API (matches the README):
    train_fake_model(train_df, val_df, language, use_category, backend, config)
    predict_fake_score(model, texts, categories) -> list[float] in [0, 1]
    classify(scores, threshold) -> ["fake" | "genuine", ...]
Train both use_category=False and use_category=True for the text-only vs category-aware comparison.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import scipy.sparse as sp

from src.evaluate.metrics import binary_metrics, select_f1_threshold
from src.models.baseline import build_vectorizer, fit_logreg, positive_scores
from src.utils import FAKE_LABEL, GENUINE_LABEL, LABEL_NAMES, load_config, path_from, set_seed

BACKENDS = ("baseline", "transformer")


@dataclass
class FakeModel:
    language: str
    backend: str
    use_category: bool
    threshold: float = 0.5
    categories: list = field(default_factory=list)   # category classes seen in training
    interactions: bool = True
    max_length: int = 256
    batch_size: int = 32
    val_metrics: dict = field(default_factory=dict)
    vectorizer: Any = None   # baseline only
    clf: Any = None          # baseline only
    model_dir: str | None = None  # transformer only (HF files live here)

    @property
    def variant(self) -> str:
        return variant_name(self.backend, self.use_category)


def variant_name(backend: str, use_category: bool) -> str:
    return f"{backend}_{'category' if use_category else 'text'}"


def fake_model_dir(cfg: dict, language: str, backend: str, use_category: bool) -> Path:
    return path_from(cfg, "models_dir") / language / variant_name(backend, use_category)


def fake_model_exists(directory) -> bool:
    d = Path(directory)
    return (d / "fake_model.joblib").is_file() or (d / "meta.json").is_file()


# ---------------------------------------------------------------- features (baseline)
def _with_category(X, categories, classes, interactions: bool):
    """[tfidf | one-hot(category) | tfidf x category blocks]. Unknown categories -> all zeros."""
    X = sp.csr_matrix(X)
    n, d = X.shape
    k = len(classes)
    index = {c: i for i, c in enumerate(classes)}
    cat_idx = np.array([index.get(str(c), -1) for c in categories])
    known = np.flatnonzero(cat_idx >= 0)
    onehot = sp.csr_matrix((np.ones(len(known)), (known, cat_idx[known])), shape=(n, k))
    blocks = [X, onehot]
    if interactions:
        coo = X.tocoo()
        c = cat_idx[coo.row]
        keep = c >= 0
        blocks.append(sp.csr_matrix(
            (coo.data[keep], (coo.row[keep], c[keep] * d + coo.col[keep])), shape=(n, k * d)))
    return sp.hstack(blocks).tocsr()


def _require_categories(model: FakeModel, categories, n: int):
    if not model.use_category:
        return None
    if categories is None or len(categories) != n:
        raise ValueError("This model is category-aware: pass one category per text.")
    return list(categories)


# ---------------------------------------------------------------- train / predict
def train_fake_model(train_df, val_df, language, use_category=True, backend="baseline",
                     config=None, train_categories=None, val_categories=None,
                     output_dir=None) -> FakeModel:
    """train_df / val_df have columns text, label, category.

    train_categories: categories to train with (default: true ones; pass out-of-fold predictions
                      for realistic training).
    val_categories:   categories used to tune the threshold (pass Stage-1 PREDICTIONS so tuning
                      matches inference; default: true ones). Threshold is tuned on VALIDATION only.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    cfg = config or load_config()
    set_seed(cfg["seed"])
    fcfg = cfg["fake_model"]
    tcfg = fcfg["transformer"]

    train_cats = list(train_df["category"] if train_categories is None else train_categories)
    val_cats = list(val_df["category"] if val_categories is None else val_categories)
    model = FakeModel(
        language=language, backend=backend, use_category=use_category,
        categories=sorted(set(map(str, train_df["category"]))) if use_category else [],
        interactions=bool(fcfg["baseline"].get("interactions", True)),
        max_length=tcfg["max_length"], batch_size=tcfg["eval_batch_size"],
    )

    if backend == "baseline":
        model.vectorizer = build_vectorizer(cfg, language)
        X_train = model.vectorizer.fit_transform(train_df["text"])
        X_val = model.vectorizer.transform(val_df["text"])
        if use_category:
            X_train = _with_category(X_train, train_cats, model.categories, model.interactions)
            X_val = _with_category(X_val, val_cats, model.categories, model.interactions)
        model.clf = fit_logreg(X_train, train_df["label"], fcfg["baseline"], cfg["seed"])
        val_scores = positive_scores(model.clf, X_val)
    else:
        from src.models.transformer import predict_transformer, train_transformer
        out = Path(output_dir) if output_dir else fake_model_dir(cfg, language, backend, use_category)
        model.model_dir = str(out)
        train_transformer(
            train_df["text"], train_df["label"], val_df["text"], val_df["label"],
            model_name=tcfg["model_names"][language], tcfg=tcfg, output_dir=out, seed=cfg["seed"],
            train_categories=train_cats if use_category else None,
            val_categories=val_cats if use_category else None,
        )
        val_scores = predict_transformer(out, val_df["text"], val_cats if use_category else None,
                                         model.max_length, model.batch_size)

    thr = fcfg.get("threshold", "tune")
    model.threshold = select_f1_threshold(val_df["label"], val_scores) if thr == "tune" else float(thr)
    model.val_metrics = binary_metrics(val_df["label"], val_scores, model.threshold)
    return model


def predict_fake_score(model: FakeModel, texts, categories=None) -> list[float]:
    texts = list(texts)
    cats = _require_categories(model, categories, len(texts))
    if model.backend == "baseline":
        X = model.vectorizer.transform(texts)
        if model.use_category:
            X = _with_category(X, cats, model.categories, model.interactions)
        scores = positive_scores(model.clf, X)
    else:
        from src.models.transformer import predict_transformer
        scores = predict_transformer(model.model_dir, texts, cats, model.max_length, model.batch_size)
    return [float(s) for s in scores]


def classify(scores, threshold: float = 0.5) -> list[str]:
    return [LABEL_NAMES[FAKE_LABEL] if s >= threshold else LABEL_NAMES[GENUINE_LABEL] for s in scores]


# ---------------------------------------------------------------- save / load
def save_fake_model(model: FakeModel, directory) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    if model.backend == "baseline":
        joblib.dump(model, d / "fake_model.joblib")
    else:  # HF files are already in `d`; store the small wrapper settings next to them
        meta = {k: v for k, v in model.__dict__.items() if k not in ("vectorizer", "clf", "model_dir")}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")


def load_fake_model(directory) -> FakeModel:
    d = Path(directory)
    if (d / "fake_model.joblib").is_file():
        return joblib.load(d / "fake_model.joblib")
    if (d / "meta.json").is_file():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        return FakeModel(**meta, model_dir=str(d))
    raise FileNotFoundError(f"No saved fake model in {d}. Run scripts/03_train_fake.py first.")
