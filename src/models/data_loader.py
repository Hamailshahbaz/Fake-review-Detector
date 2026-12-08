"""Load English review splits or create them from the repository's raw data."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.clean import clean_opspam, clean_salminen  # noqa: E402
from src.data.load import load_opspam, load_salminen  # noqa: E402
from src.data.split import split_data  # noqa: E402

SPLIT_NAMES = ("train", "val", "test")
REQUIRED_COLUMNS = {"review_text", "category", "label"}


def _validate_split(frame, split_name, source):
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{source} is missing required columns: "
            f"{', '.join(sorted(missing))}"
        )
    if frame.empty:
        raise ValueError(f"{source} is empty.")

    frame = frame.loc[:, ["review_text", "category", "label"]].copy()
    if frame[["review_text", "category", "label"]].isna().any().any():
        raise ValueError(f"{source} contains missing values.")
    labels = pd.to_numeric(frame["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{source} labels must be 0 (genuine) or 1 (fake).")

    frame["review_text"] = frame["review_text"].astype(str)
    frame["category"] = frame["category"].astype(str)
    frame["label"] = labels.astype(int)
    return frame.reset_index(drop=True)


def _read_saved_splits():
    candidates = [
        PROJECT_ROOT / "data" / "processed",
        PROJECT_ROOT / "data" / "processed" / "processed",
    ]
    for data_dir in candidates:
        paths = {
            split: data_dir / f"en_{split}.csv"
            for split in SPLIT_NAMES
        }
        if all(path.is_file() for path in paths.values()):
            return tuple(
                _validate_split(
                    pd.read_csv(paths[split]),
                    split,
                    paths[split],
                )
                for split in SPLIT_NAMES
            )
    return None


def _prepare_splits():
    raw_dir = PROJECT_ROOT / "data" / "raw"
    required_files = (
        raw_dir / "fake reviews dataset.csv",
        raw_dir / "deceptive-opinion.csv",
    )
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "English train/validation/test CSVs were not found, and raw "
            f"English data is missing:\n{missing_list}"
        )

    english_reviews = pd.concat(
        [
            clean_salminen(load_salminen(raw_dir)),
            clean_opspam(load_opspam(raw_dir)),
        ],
        ignore_index=True,
    )
    english_reviews = english_reviews.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)
    train, val, test = split_data(english_reviews)
    data_dir = PROJECT_ROOT / "data" / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    for split_name, frame in zip(SPLIT_NAMES, (train, val, test)):
        path = data_dir / f"en_{split_name}.csv"
        frame.to_csv(path, index=False)
        print(f"Saved English {split_name} data to: {path}")
    return tuple(
        _validate_split(frame, split_name, f"generated English {split_name}")
        for split_name, frame in zip(SPLIT_NAMES, (train, val, test))
    )


def load_datasets():
    """Return English train, validation, and test DataFrames."""
    saved_splits = _read_saved_splits()
    if saved_splits is not None:
        return saved_splits
    print("English split CSVs not found; preparing splits from data/raw.")
    return _prepare_splits()


def create_tfidf_features(
    train_df,
    val_df,
    test_df,
    settings=None,
):
    """Fit TF-IDF on training reviews and transform validation and test reviews."""
    vectorizer = TfidfVectorizer(**(settings or {
        "lowercase": True,
        "strip_accents": "unicode",
        "ngram_range": (1, 2),
        "max_features": 100000,
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
    }))
    train_text = train_df["review_text"].fillna("").astype(str)
    val_text = val_df["review_text"].fillna("").astype(str)
    test_text = test_df["review_text"].fillna("").astype(str)
    X_train = vectorizer.fit_transform(train_text)
    return (
        vectorizer,
        X_train,
        vectorizer.transform(val_text),
        vectorizer.transform(test_text),
    )
