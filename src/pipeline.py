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

Set the env var FAKE_REVIEW_DUMMY=1 to get fixed dummy results without any trained model.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from typing import NamedTuple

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


_BUNDLES: dict[str, ModelBundle] = {}
_LOCK = threading.RLock()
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


# --------------------------------------------------------------------------- model loading
def load_models(language: str, cfg: dict | None = None) -> ModelBundle:
    """Category model + the best working fake-review model for a language (cached per process)."""
    cfg = cfg or get_config()
    with _LOCK:
        if language in _BUNDLES:
            return _BUNDLES[language]
        if language not in cfg["languages"]:
            raise RuntimeError(f"Unsupported language '{language}'. Use one of {list(cfg['languages'])}.")

        try:
            category_model = load_category_model(category_model_dir(cfg, language))
        except FileNotFoundError as e:
            raise RuntimeError(f"Category model for '{language}' is missing: {e}") from e

        warm_category = str(category_model.classes[0])
        errors = []
        for backend, use_category in MODEL_PREFERENCE:
            directory = fake_model_dir(cfg, language, backend, use_category)
            if not fake_model_exists(directory):
                continue
            try:
                model = load_fake_model(directory)
                # warm-up: surfaces a missing torch/transformers now and speeds up the first request
                predict_fake_score(model, ["warm up"], [warm_category] if model.use_category else None)
            except Exception as e:  # fall through to the next best model
                errors.append(f"{directory.name}: {e}")
                continue
            _BUNDLES[language] = ModelBundle(language, category_model, model)
            log.info("[%s] using %s (threshold %.3f)", language, model.variant, model.threshold)
            return _BUNDLES[language]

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