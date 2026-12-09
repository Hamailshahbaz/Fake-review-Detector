"""THE glue: batch of reviews -> category -> fakeness score -> label -> explanation.

Both the batch scripts (scripts/05_run_explanations.py) and the Streamlit app call this module,
so predictions and explanations are identical everywhere.

FIXED output contract (one dict per review, same order as the input):
    {"category": str, "fake_score": float, "label": "fake"|"genuine", "explanation": str}
plus extra keys that are always present for real runs (additive, safe to ignore):
    review, language, category_confidence, threshold, close_call, model,
    evidence_method, top_words {towards_fake, towards_genuine}, cues [{name, direction, label, detail}],
    explanation_source ("llm" | "template")

Two stages so a UI can show the verdict first and the explanation a moment later:
    score_reviews(...)    language -> models -> category + fake score + label   (fast)
    explain_results(...)  word evidence + linguistic cues + explanation text    (slower)
    run_pipeline(...)     both in one call
    analyze_review(...)   run_pipeline for a single review

Model files (checkpoints are NOT in GitHub):
    * If a model folder is missing under `paths.models_dir`, only that folder is fetched from the
      Hugging Face Hub with snapshot_download(allow_patterns=[...], local_dir=models_dir).
    * Repo id: env HF_REPO_ID > config `hf_repo_id` > hamailshahbaz/fake-review-detector-models.
      Token (only for private repos): env HF_TOKEN.
    * To fit Streamlit Community Cloud's ~2.7 GB RAM, only `runtime.max_loaded_languages` (default 1)
      language bundles are kept in memory; loading another language evicts the least recently used one first.

Set the env var FAKE_REVIEW_DUMMY=1 to get fixed dummy results without any trained model.
"""
from __future__ import annotations

import gc
import logging
import os
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, NamedTuple

from src.explain.generate import build_explanation, decision_margin, resolve_settings, select_words
from src.explain.linguistic_cues import cue_details, describe_cues
from src.explain.model_evidence import word_evidence
from src.models.category_model import category_model_dir, load_category_model, predict_category
from src.models.fake_model import (
    classify,
    fake_model_dir,
    fake_model_exists,
    load_fake_model,
    predict_fake_score,
)
from src.utils import load_config

log = logging.getLogger("pipeline")

USE_DUMMY = os.getenv("FAKE_REVIEW_DUMMY") == "1"

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_REPO_ID = "hamailshahbaz/fake-review-detector-models"

# Training-only state that inference never needs; skipping it saves download time and disk.
_HF_IGNORE_SUFFIXES = ("optimizer.pt", "scheduler.pt", "rng_state*.pth")

# Best first. Each entry is (backend, uses_category). The first one that loads and runs is used.
MODEL_PREFERENCE = [
    ("transformer", True),
    ("transformer", False),
    ("baseline", True),
    ("baseline", False),
]


class ModelBundle(NamedTuple):
    language: str
    category_model: object
    fake_model: object

    @property
    def name(self) -> str:
        return self.fake_model.variant


# language -> bundle, least recently used first. Size is capped by runtime.max_loaded_languages.
_BUNDLES: "OrderedDict[str, ModelBundle]" = OrderedDict()
_LOCK = threading.RLock()            # guards _BUNDLES / loading
_DL_LOCK = threading.Lock()          # one Hub download at a time
_REPO_FILES: dict[str, list[str]] = {}   # repo id -> file list (cached after the first successful call)
_CFG: dict | None = None


def get_config() -> dict:
    global _CFG
    if _CFG is None:
        _CFG = load_config()
    return _CFG


# --------------------------------------------------------------------------- text + language
def normalize_text(text) -> str:
    """Same normalisation as training (scripts/01 -> clean_dataframe): collapse whitespace, strip."""
    return re.sub(r"\s+", " ", str(text if text is not None else "")).strip()


# Common Roman Urdu function words that are NOT everyday English words.
_UR_WORDS = {
    "hai", "hain", "nahi", "nahin", "ka", "ki", "ke", "ko", "se", "ye", "yeh", "wo", "woh", "bohat", "bahut",
    "acha", "achi", "achha", "kya", "mein", "aur", "lekin", "magar", "tha", "thi", "kar", "kiya", "bhi",
    "mera", "meri", "mere", "apne", "liye", "tou", "kuch", "sab", "bilkul", "maine", "hum", "ap", "aap",
    "zabardast", "paisa", "wasool", "behtareen", "kharab", "istemal", "bekar", "shukriya", "abhi", "bas",
}


def detect_language(text: str) -> str:
    """'ur' (Roman Urdu) or 'en'. Simple rule: share of Roman Urdu function words."""
    tokens = re.findall(r"[a-z]+", str(text).lower())
    if not tokens:
        return "en"
    hits = sum(1 for t in tokens if t in _UR_WORDS)
    return "ur" if hits >= 2 and hits / len(tokens) >= 0.15 else "en"


# --------------------------------------------------------------------------- Hugging Face Hub
def hf_repo_id(cfg: dict | None = None) -> str:
    """HF_REPO_ID env var > config `hf_repo_id` > built-in default."""
    cfg = cfg or get_config()
    return os.getenv("HF_REPO_ID") or cfg.get("hf_repo_id") or DEFAULT_HF_REPO_ID


def _models_root(cfg: dict) -> Path:
    p = Path(cfg.get("paths", {}).get("models_dir", "models"))
    return p if p.is_absolute() else ROOT / p


def _rel_to_models(directory: Path, cfg: dict) -> Path:
    """Folder path relative to models_dir, e.g. en/transformer_cat (this is also its path inside the HF repo)."""
    root = _models_root(cfg)
    try:
        return directory.resolve().relative_to(root.resolve())
    except ValueError:
        parts = directory.parts
        if root.name in parts:                       # fall back to "everything after the last models/"
            i = len(parts) - 1 - parts[::-1].index(root.name)
            if parts[i + 1:]:
                return Path(*parts[i + 1:])
        raise RuntimeError(f"Model folder {directory} is not inside the models directory {root}.")


def _repo_files(repo_id: str) -> list[str] | None:
    """File list of the Hub repo (cached). None when it cannot be listed - the caller then just tries to download."""
    if repo_id in _REPO_FILES:
        return _REPO_FILES[repo_id]
    try:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(repo_id, token=os.getenv("HF_TOKEN") or None)
    except Exception as e:
        log.warning("could not list files of HF repo %s (%s)", repo_id, e)
        return None
    _REPO_FILES[repo_id] = files
    return files


def ensure_local(directory, cfg: dict, is_ready: Callable[[Path], bool]) -> bool:
    """Make sure `directory` (a model folder under models_dir) exists locally; download just that folder if not.

    Returns True when the folder is ready afterwards, False when the Hub has nothing for it.
    Raises RuntimeError when a download was needed but failed.
    """
    directory = Path(directory)
    if is_ready(directory):
        return True

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError("Model files are missing locally and `huggingface_hub` is not installed "
                           "(add it to requirements.txt).") from e

    repo_id = hf_repo_id(cfg)
    rel = _rel_to_models(directory, cfg).as_posix()
    prefix = rel + "/"
    files = _repo_files(repo_id)
    if files is not None and not any(f.startswith(prefix) for f in files):
        return False                                 # this variant was never uploaded

    with _DL_LOCK:
        if is_ready(directory):                      # another thread/session finished it meanwhile
            return True
        log.info("downloading %s from Hugging Face repo %s ...", rel, repo_id)
        try:
            snapshot_download(
                repo_id=repo_id,
                allow_patterns=[prefix + "*"],
                ignore_patterns=[prefix + "*" + s for s in _HF_IGNORE_SUFFIXES],
                local_dir=str(_models_root(cfg)),
                token=os.getenv("HF_TOKEN") or None,
            )
        except Exception as e:
            raise RuntimeError(f"Could not download '{rel}' from Hugging Face repo '{repo_id}' ({e}). "
                               "Check the repo id and, for a private repo, HF_TOKEN.") from e
    return is_ready(directory)


def _dir_has_files(directory: Path) -> bool:
    return directory.is_dir() and any(directory.iterdir())


# --------------------------------------------------------------------------- model loading
def _evict(keep: int) -> None:
    """Drop least recently used bundles until at most `keep` remain, then give the memory back."""
    dropped = False
    while len(_BUNDLES) > keep:
        lang, _ = _BUNDLES.popitem(last=False)
        log.info("[%s] unloaded to free memory", lang)
        dropped = True
    if dropped:
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def unload_models() -> None:
    """Free every loaded bundle (the next request reloads from local files)."""
    with _LOCK:
        _evict(0)


def load_models(language: str, cfg: dict | None = None) -> ModelBundle:
    """Category model + the best working fake-review model for a language.

    Missing files are fetched from the Hugging Face Hub (only the folders needed). At most
    `runtime.max_loaded_languages` (default 1) bundles stay in memory; others are evicted before loading.
    """
    cfg = cfg or get_config()
    with _LOCK:
        if language in _BUNDLES:
            _BUNDLES.move_to_end(language)
            return _BUNDLES[language]
        if language not in cfg["languages"]:
            raise RuntimeError(f"Unsupported language '{language}'. Use one of {list(cfg['languages'])}.")

        # 1) files first (a failed download must not throw away a bundle that works)
        cat_dir = Path(category_model_dir(cfg, language))
        try:
            if not ensure_local(cat_dir, cfg, _dir_has_files):
                raise FileNotFoundError(f"{cat_dir} (not in Hugging Face repo '{hf_repo_id(cfg)}' either)")
            # 2) make room, then load
            max_loaded = max(1, int(cfg.get("runtime", {}).get("max_loaded_languages", 1)))
            _evict(max_loaded - 1)
            category_model = load_category_model(cat_dir)
        except FileNotFoundError as e:
            raise RuntimeError(f"Category model for '{language}' is missing: {e}") from e

        warm_category = str(category_model.classes[0])
        errors = []
        for backend, use_category in MODEL_PREFERENCE:
            directory = Path(fake_model_dir(cfg, language, backend, use_category))
            try:
                if not ensure_local(directory, cfg, fake_model_exists):
                    continue
                model = load_fake_model(directory)
                # warm-up: surfaces a missing torch/transformers now and speeds up the first request
                predict_fake_score(model, ["warm up"], [warm_category] if model.use_category else None)
            except Exception as e:  # fall through to the next best model
                errors.append(f"{directory.name}: {e}")
                continue
            _BUNDLES[language] = ModelBundle(language, category_model, model)
            log.info("[%s] using %s (threshold %.3f)", language, model.variant, model.threshold)
            return _BUNDLES[language]

        del category_model
        gc.collect()
        detail = " | ".join(errors) if errors else "no fake_model.joblib / meta.json found"
        raise RuntimeError(f"No usable fake-review model for '{language}' ({detail}).")


# --------------------------------------------------------------------------- stage 1+2: predictions
def _dummy(review: str, language: str) -> dict:
    return {"category": "electronics", "fake_score": 0.5, "label": "genuine",
            "explanation": "DUMMY result - real models not connected yet.",
            "review": review, "language": language, "category_confidence": 0.0, "threshold": 0.5,
            "close_call": True, "model": "dummy", "evidence_method": "", "top_words": {"towards_fake": [], "towards_genuine": []},
            "cues": [], "explanation_source": "template"}


def score_reviews(reviews, language: str | None = None, cfg: dict | None = None) -> list[dict]:
    """Category + fake score + label for every review (explanation left empty).

    language=None -> detected per review. Reviews are grouped by language so each model sees one batch.
    (With a single-slot cache, a mixed-language batch loads the languages one after the other.)
    """
    cfg = cfg or get_config()
    near = resolve_settings(cfg)["near_threshold"]
    texts = [normalize_text(r) for r in reviews]
    langs = [language or detect_language(t) for t in texts]
    if USE_DUMMY:
        return [_dummy(t, l) for t, l in zip(texts, langs)]

    results: list[dict | None] = [None] * len(texts)
    for lang in dict.fromkeys(langs):                      # unique, keeps first-seen order
        idx = [i for i, l in enumerate(langs) if l == lang]
        bundle = load_models(lang, cfg)
        batch = [texts[i] for i in idx]
        fake_model = bundle.fake_model

        cats, probs = predict_category(bundle.category_model, batch)
        cats = [str(c) for c in cats]
        scores = predict_fake_score(fake_model, batch, cats if fake_model.use_category else None)
        labels = classify(scores, fake_model.threshold)

        for j, i in enumerate(idx):
            results[i] = {
                "category": cats[j],
                "fake_score": float(scores[j]),
                "label": labels[j],
                "explanation": "",
                "review": batch[j],
                "language": lang,
                "category_confidence": float(probs[j].max()),
                "threshold": float(fake_model.threshold),
                "close_call": decision_margin(scores[j], fake_model.threshold) < near,
                "model": bundle.name,
                "evidence_method": "",
                "top_words": {"towards_fake": [], "towards_genuine": []},
                "cues": [],
                "explanation_source": "",
            }
    return results


# --------------------------------------------------------------------------- stage 3: explanations
def explain_results(results: list[dict], mode: str | None = None, api_key: str | None = None,
                    cfg: dict | None = None) -> list[dict]:
    """Fill in word evidence, linguistic cues and the explanation text (in place; also returned).

    mode: "auto" | "llm" | "template" (default: config `explain.mode`). Never raises because of
    explanation problems - the worst case is a template explanation without word evidence.
    """
    cfg = cfg or get_config()
    settings = resolve_settings(cfg)
    n = len(results)

    for r in results:
        if r.get("model") == "dummy":
            continue
        bundle = load_models(r["language"], cfg)
        fake_model = bundle.fake_model
        cat_for_model = r["category"] if fake_model.use_category else None

        try:
            evidence = word_evidence(fake_model, r["review"], cat_for_model,
                                     settings["evidence_top_n"], settings["occlusion_max_words"])
        except Exception as e:
            log.warning("word evidence failed (%s); continuing without it", e)
            evidence = {"method": "", "towards_fake": [], "towards_genuine": []}

        cues = describe_cues(cue_details(r["review"], r["category"]))
        out = build_explanation(r["review"], r["category"], r["fake_score"], r["label"], evidence, cues,
                                threshold=r["threshold"], settings=settings, mode=mode,
                                api_key=api_key, batch_size=n)

        r["explanation"] = out["text"]
        r["explanation_source"] = out["source"]
        r["evidence_method"] = evidence.get("method", "")
        top_n = settings["evidence_top_n"]
        r["top_words"] = {"towards_fake": [list(p) for p in select_words(evidence.get("towards_fake"), top_n)],
                          "towards_genuine": [list(p) for p in select_words(evidence.get("towards_genuine"), top_n)]}
        r["cues"] = cues
    return results


# --------------------------------------------------------------------------- public entry points
def run_pipeline(reviews, language: str | None = None, with_explanations: bool = True,
                 mode: str | None = None, api_key: str | None = None) -> list[dict]:
    """reviews: list[str]. Returns list[dict] in the format documented at the top of this file."""
    results = score_reviews(reviews, language)
    if with_explanations:
        explain_results(results, mode=mode, api_key=api_key)
    return results


def analyze_review(text: str, language: str | None = None, mode: str | None = None,
                   api_key: str | None = None) -> dict:
    return run_pipeline([text], language, mode=mode, api_key=api_key)[0]