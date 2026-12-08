"""Turn evidence into a short, readable explanation.

Two writers share the same evidence (top words, linguistic cues, score vs. threshold):

  explain(...)            deterministic template - always available, never calls the network.
  llm_explain(...)        optional, fast LLM rewrite through any OpenAI-compatible endpoint
                          (default: Groq free tier). Tight timeout, short answers, in-memory cache,
                          and a cooldown so a slow or failing API is skipped for a while.
  build_explanation(...)  the one entry point the pipeline calls. Tries the LLM when allowed and
                          falls back to the template on ANY problem (no key, timeout, HTTP error,
                          empty/contradictory answer). Returns {"text": str, "source": "llm"|"template"}.

Mode (config `explain.mode`, env EXPLAIN_MODE, or the `mode` argument):
  auto      LLM if an API key is configured (and the batch is small), otherwise template   [default]
  llm       like auto, but ignores the small-batch limit
  template  never use the LLM

The LLM only receives the evidence listed above (no raw review text), so it cannot invent reasons.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from src.explain.linguistic_cues import CUES

log = logging.getLogger("explain")

DEFAULTS = {
    "mode": "auto",
    "near_threshold": 0.20,      # decision margin below this = "close call" (0 = on the threshold, 1 = score 0 or 1)
    "top_words": 3,              # words quoted in the explanation
    "evidence_top_n": 8,         # words kept per direction in the evidence
    "occlusion_max_words": 60,   # transformer evidence: words probed per review
    "llm": {
        "provider": "groq",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "api_key_env": "GROQ_API_KEY",
        "timeout_s": 4.0,        # hard deadline per call
        "max_tokens": 110,
        "temperature": 0.2,
        "cooldown_s": 60,        # skip the LLM for this long after a failure/timeout
        "cache_size": 512,
        "max_batch": 10,         # in `auto` mode, larger batches use the template
    },
}


def resolve_settings(cfg: dict | None = None) -> dict:
    """DEFAULTS <- config.yaml `explain:` section <- env overrides."""
    settings = copy.deepcopy(DEFAULTS)
    user = (cfg or {}).get("explain") or {}
    for key, value in user.items():
        if isinstance(value, dict) and isinstance(settings.get(key), dict):
            settings[key].update(value)
        else:
            settings[key] = value
    if os.getenv("EXPLAIN_MODE"):
        settings["mode"] = os.environ["EXPLAIN_MODE"]
    if os.getenv("EXPLAIN_LLM_MODEL"):
        settings["llm"]["model"] = os.environ["EXPLAIN_LLM_MODEL"]
    return settings


# --------------------------------------------------------------------------- shared helpers
def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _quote(words: list[str]) -> str:
    return _join([f"'{w}'" for w in words])


def _norm_cues(cues) -> list[dict]:
    """Accept names, {name: detail}, or the dicts produced by describe_cues()."""
    out = []
    if isinstance(cues, dict):
        cues = [{"name": k, "detail": v} for k, v in cues.items()]
    for c in cues or []:
        if isinstance(c, str):
            c = {"name": c}
        name = c.get("name")
        if name not in CUES:
            continue
        direction, label, phrase = CUES[name]
        out.append({"name": name, "direction": c.get("direction", direction),
                    "label": c.get("label", label), "phrase": c.get("phrase", phrase),
                    "detail": c.get("detail", "")})
    return out


def decision_margin(score: float, threshold: float) -> float:
    """How decisive a score is: 0 = exactly on the threshold, 1 = as far away as possible (0 or 1).

    Relative to the room on that side of the threshold, so a tuned threshold of 0.93 and a score
    of 0.99 is NOT a close call.
    """
    room = (1 - threshold) if score >= threshold else threshold
    return abs(score - threshold) / room if room > 0 else 1.0


def select_words(pairs, k: int) -> list[tuple[str, float]]:
    """Readable top-k (word, weight): single words first, then non-overlapping phrases."""
    pairs = [tuple(p) for p in (pairs or [])]
    chosen, used = [], set()
    for want_phrases in (False, True):
        for word, weight in pairs:
            tokens = set(word.split())
            if len(chosen) >= k:
                break
            if (len(tokens) > 1) != want_phrases or tokens & used:
                continue
            chosen.append((word, weight))
            used |= tokens
    return chosen


def _top_words(evidence: dict, side: str, k: int) -> list[str]:
    return [w for w, _ in select_words((evidence or {}).get(side), k)]


# --------------------------------------------------------------------------- template writer
def explain(text, category, score, label, model_evidence, cues, threshold: float = 0.5,
            near_threshold: float = 0.10, top_words: int = 3) -> str:
    """Deterministic 1-3 sentence explanation built from words, cues and the score."""
    is_fake = label == "fake"
    side, other = ("towards_fake", "towards_genuine") if is_fake else ("towards_genuine", "towards_fake")
    close = decision_margin(score, threshold) < near_threshold
    pct = round(score * 100)

    head = f"Flagged as fake (fake probability {pct}%)" if is_fake else f"Looks genuine (fake probability {pct}%)"
    head += " - but it is a close call, so treat it with caution." if close else "."

    cue_list = _norm_cues(cues)
    supporting = [c["phrase"] for c in cue_list if c["direction"] == label][:2]
    words = _top_words(model_evidence, side, top_words)

    parts = []
    if words:
        verb = "push" if len(words) > 1 else "pushes"
        lead = "Words like" if len(words) > 1 else "The word"
        parts.append(f"{lead} {_quote(words)} {verb} the score {'up' if is_fake else 'towards genuine'}")
    if supporting:
        parts.append(f"the review shows {_join(supporting)}")
    if parts:
        body = parts[0][0].upper() + parts[0][1:]
        if len(parts) == 2:
            body += f", and {parts[1]}"
        body += "."
    else:
        body = "No single word or style cue stood out; the overall wording pattern drove the score."

    sentences = [head, body]
    if close:
        pulling = _top_words(model_evidence, other, 2)
        opposing = [c["phrase"] for c in cue_list if c["direction"] != label][:1]
        bits = ([f"{_quote(pulling)} {'pulls' if len(pulling) == 1 else 'pull'} the other way"] if pulling else []) + \
               ([f"it also shows {opposing[0]}"] if opposing else [])
        if bits:
            sentences.append(("On the other side, " if parts else "However, ") + _join(bits) + ".")
    return " ".join(sentences)


# --------------------------------------------------------------------------- LLM writer
_CACHE: "OrderedDict[str, str]" = OrderedDict()
_STATE = {"cooldown_until": 0.0}
_LOCK = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="explain-llm")

SYSTEM_PROMPT = (
    "You explain the output of a fake-review detector to a shopper. Use ONLY the evidence given; "
    "never invent reasons. Write at most 2 short plain-English sentences, no lists, no markdown, "
    "no mention of models, weights or probabilities beyond the verdict. If the case is a close "
    "call, say so honestly."
)


def _evidence_block(category, score, label, threshold, close, model_evidence, cues, top_words) -> str:
    cue_list = _norm_cues(cues)
    lines = [
        f"Verdict: {label} (fake probability {round(score * 100)}%, decision threshold {threshold:.2f})"
        + (" - close call" if close else ""),
        f"Predicted category: {category}",
        "Words pushing towards fake: " + (", ".join(_top_words(model_evidence, "towards_fake", top_words)) or "none"),
        "Words pushing towards genuine: " + (", ".join(_top_words(model_evidence, "towards_genuine", top_words)) or "none"),
        "Style cues: " + ("; ".join(
            f"{c['phrase']} ({c['direction']}-leaning" + (f", {c['detail']}" if c["detail"] else "") + ")"
            for c in cue_list) or "none"),
    ]
    return "\n".join(lines)


def _cache_get(key):
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    return None


def _cache_put(key, value, size):
    with _LOCK:
        _CACHE[key] = value
        _CACHE.move_to_end(key)
        while len(_CACHE) > size:
            _CACHE.popitem(last=False)


def _post(url, headers, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_llm_text(raw: str, label: str, close: bool) -> str | None:
    text = re.sub(r"\s+", " ", (raw or "")).strip().strip('"').strip()
    if not (20 <= len(text) <= 500):
        return None
    low = text.lower()
    if not close:   # reject answers that contradict the verdict
        if label == "fake" and re.search(r"\b(looks|appears|seems|is|likely)\s+(a\s+)?genuine\b", low):
            return None
        if label == "genuine" and re.search(r"\b(flagged as|looks|appears|seems|is|likely)\s+(a\s+)?fake\b", low):
            return None
    return text


def llm_available(settings: dict, api_key: str | None) -> bool:
    return bool(api_key) and time.monotonic() >= _STATE["cooldown_until"]


def llm_explain(category, score, label, model_evidence, cues, threshold, settings, api_key) -> str | None:
    """One tightly-bounded LLM call. Returns the text, or None (caller falls back to the template)."""
    llm = settings["llm"]
    close = decision_margin(score, threshold) < settings["near_threshold"]
    evidence = _evidence_block(category, score, label, threshold, close, model_evidence, cues, settings["top_words"])
    key = hashlib.sha1(f"{llm['model']}|{evidence}".encode("utf-8")).hexdigest()

    cached = _cache_get(key)
    if cached is not None:
        return cached

    url = llm["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}",
               "User-Agent": "fake-review-detector/1.0"}
    payload = {
        "model": llm["model"],
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": "Evidence:\n" + evidence + "\n\nExplain the verdict."}],
        "max_tokens": int(llm["max_tokens"]),
        "temperature": float(llm["temperature"]),
    }
    timeout = float(llm["timeout_s"])
    future = _POOL.submit(_post, url, headers, payload, timeout)
    try:
        data = future.result(timeout=timeout)
        text = _clean_llm_text(data["choices"][0]["message"]["content"], label, close)
        if text is None:
            log.warning("LLM answer rejected (empty, too long or contradicting the verdict)")
            return None
        _cache_put(key, text, int(llm["cache_size"]))
        return text
    except FutureTimeout:
        log.warning("LLM explanation timed out after %.1fs - using template for %ds", timeout, llm["cooldown_s"])
    except Exception as e:  # network error, HTTP 4xx/5xx, bad JSON ...
        log.warning("LLM explanation failed (%s) - using template for %ds", e, llm["cooldown_s"])
    with _LOCK:
        _STATE["cooldown_until"] = time.monotonic() + float(llm["cooldown_s"])
    return None


# --------------------------------------------------------------------------- entry point
def build_explanation(text, category, score, label, model_evidence, cues, threshold: float = 0.5,
                      settings: dict | None = None, mode: str | None = None,
                      api_key: str | None = None, batch_size: int = 1) -> dict:
    """LLM when allowed and healthy, template otherwise. Always returns {"text", "source"}."""
    settings = settings or resolve_settings()
    mode = (mode or settings["mode"] or "auto").lower()
    api_key = api_key or os.getenv(settings["llm"]["api_key_env"])

    use_llm = mode in ("auto", "llm") and llm_available(settings, api_key)
    if use_llm and mode == "auto" and batch_size > int(settings["llm"]["max_batch"]):
        use_llm = False   # keep big batch runs fast and inside free-tier rate limits
    if use_llm:
        out = llm_explain(category, score, label, model_evidence, cues, threshold, settings, api_key)
        if out:
            return {"text": out, "source": "llm"}

    return {"text": explain(text, category, score, label, model_evidence, cues, threshold,
                            settings["near_threshold"], settings["top_words"]),
            "source": "template"}