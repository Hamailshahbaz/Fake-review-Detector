"""Metrics, F1 threshold tuning, per-category scores, confusion-matrix plot."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from src.utils import FAKE_LABEL, GENUINE_LABEL


def binary_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    """y_true: 0/1 (1 = fake). scores: fakeness in [0, 1]."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)
    try:
        auc = roc_auc_score(y_true, scores)
    except ValueError:  # only one class present
        auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
        "threshold": float(threshold),
    }


def select_f1_threshold(y_true, scores) -> float:
    """Threshold with the best F1 (ties -> closest to 0.5). Use on VALIDATION data only."""
    y_true = np.asarray(y_true).astype(int)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / np.maximum(p + r, np.finfo(float).eps)
    best = np.flatnonzero(np.isclose(f1, f1.max()))
    return float(thresholds[min(best, key=lambda i: abs(thresholds[i] - 0.5))])


def per_category_metrics(df: pd.DataFrame, scores, threshold: float = 0.5) -> pd.DataFrame:
    """One row per TRUE category: n, fake_rate, accuracy, precision, recall, f1."""
    scores = np.asarray(scores, dtype=float)
    labels = df["label"].to_numpy()
    rows = []
    for cat, idx in df.groupby("category").indices.items():
        y, s = labels[idx], scores[idx]
        pred = (s >= threshold).astype(int)
        rows.append({
            "category": cat, "n": len(idx), "fake_rate": y.mean(),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n{title}\n" + "-" * len(title))
    for name, value in metrics.items():
        print(f"{name:>10}: {value:.4f}")


def save_confusion_matrix(y_true, scores, threshold: float, title: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    y_pred = (np.asarray(scores) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[GENUINE_LABEL, FAKE_LABEL])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Genuine", "Fake"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
