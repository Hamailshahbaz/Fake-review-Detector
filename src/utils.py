"""Shared helpers: config, seeds, logging, dataset loading, small file helpers."""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

FAKE_LABEL = 1
GENUINE_LABEL = 0
LABEL_NAMES = {FAKE_LABEL: "fake", GENUINE_LABEL: "genuine"}
SPLITS = ("train", "val", "test")

_TEXT_LABELS = {
    "fake": FAKE_LABEL, "deceptive": FAKE_LABEL, "spam": FAKE_LABEL,
    "cg": FAKE_LABEL,                       # Salminen: computer-generated
    "genuine": GENUINE_LABEL, "real": GENUINE_LABEL, "truthful": GENUINE_LABEL,
    "or": GENUINE_LABEL,                    # Salminen: original
}


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    return logging.getLogger(name)


log = get_logger("utils")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_from(cfg: dict, key: str) -> Path:
    """Resolve cfg['paths'][key] relative to the project root."""
    return ROOT / cfg["paths"][key]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path: str | Path) -> None:
    def _default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Cannot serialise {type(o)}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)


def _to_binary(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        out = series.astype(int)
    else:
        out = series.astype(str).str.strip().str.lower().map(_TEXT_LABELS)
        if out.isna().any():
            bad = sorted(series[out.isna()].astype(str).unique())[:5]
            raise ValueError(
                f"Unknown label values {bad}. Use 0/1 (1 = fake) or fake/genuine, "
                "or extend _TEXT_LABELS in src/utils.py."
            )
        out = out.astype(int)
    if not set(out.unique()) <= {FAKE_LABEL, GENUINE_LABEL}:
        raise ValueError("Label column must contain only 0 (genuine) and 1 (fake).")
    return out


def _pick(raw: pd.DataFrame, candidates, what: str, required: bool = True):
    if isinstance(candidates, str):
        candidates = [candidates]
    for c in candidates:
        if c in raw.columns:
            return c
    if required:
        raise KeyError(f"No {what} column found. Looked for {list(candidates)}; file has "
                       f"{list(raw.columns)}. Add yours to `columns:` in config.yaml.")
    return None


def split_path(language: str, split: str, cfg: dict) -> Path:
    loc = cfg["languages"][language]
    return ROOT / loc["dir"] / f"{loc['prefix']}_{split}.csv"


def load_split(language: str, split: str, cfg: dict) -> pd.DataFrame:
    """Load a split CSV and return STANDARD columns: text, label (1 = fake), category."""
    path = split_path(language, split, cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Check `languages:` in config.yaml / run scripts/01_prepare_data.py."
        )
    raw = pd.read_csv(path)
    cols = cfg["columns"]
    text_candidates = list(cols["text"]) if isinstance(cols["text"], (list, tuple)) else [cols["text"]]
    if "review_text" not in text_candidates:
        text_candidates.append("review_text")

    text_col = _pick(raw, text_candidates, "text")
    label_col = _pick(raw, cols["label"], "label")
    cat_col = _pick(raw, cols["category"], "category", required=False)

    df = pd.DataFrame({
        "text": raw[text_col].fillna("").astype(str),
        "label": _to_binary(raw[label_col]),
    })
    if cat_col:
        df["category"] = raw[cat_col].fillna("unknown").astype(str).str.strip().str.lower()
    else:
        log.warning("%s has no category column; using category='unknown'.", path.name)
        df["category"] = "unknown"
    return df[df["text"].str.strip() != ""].reset_index(drop=True)


def warn_if_overlap(train: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    """Identical reviews in train AND val/test inflate scores - flag them."""
    n = int(other["text"].str.strip().str.lower().isin(set(train["text"].str.strip().str.lower())).sum())
    if n:
        log.warning("%d of %d %s reviews also appear in train (data leakage). "
                    "Drop duplicates before splitting in 01_prepare_data.py.", n, len(other), name)
