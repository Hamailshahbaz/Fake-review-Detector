"""Persistent model-result caches and evaluation artifact writers."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import PROJECT_DIR

RESULTS_DIR = PROJECT_DIR / "saved_results"


def dataset_fingerprint(named_frames):
    digest = hashlib.sha256()
    for name, frame in named_frames:
        digest.update(str(name).encode("utf-8"))
        digest.update(
            pd.util.hash_pandas_object(frame, index=True)
            .to_numpy()
            .tobytes()
        )
    return digest.hexdigest()


def create_cache_signature(data_hash, settings, source_files):
    digest = hashlib.sha256()
    digest.update(str(data_hash).encode("utf-8"))
    digest.update(
        json.dumps(settings, sort_keys=True, default=str).encode("utf-8")
    )
    for source in source_files:
        source = Path(source)
        digest.update(str(source.name).encode("utf-8"))
        if source.is_file():
            digest.update(source.read_bytes())
    return digest.hexdigest()


def _cache_path(name):
    return RESULTS_DIR / name / "cache.joblib"


def load_cached_result(name, signature):
    cache_path = _cache_path(name)
    if not cache_path.is_file():
        return None
    cached = joblib.load(cache_path)
    if cached.get("signature") != signature:
        return None
    return cached["result"]


def save_cached_result(name, signature, result):
    cache_path = _cache_path(name)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"signature": signature, "result": result}, cache_path)


def save_dataframe(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        json.dump(value, output, indent=2, default=_json_default)


def save_result_artifacts(name, metrics, predictions):
    result_dir = RESULTS_DIR / name
    result_dir.mkdir(parents=True, exist_ok=True)
    write_json(result_dir / "metrics.json", metrics)
    save_dataframe(result_dir / "predictions.csv", predictions)
