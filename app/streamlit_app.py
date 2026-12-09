"""Fake Review Detector - Streamlit UI.

Run from the project root:
    streamlit run app/streamlit_app.py

The user only picks a language (en / ur) and pastes a review. Everything else - model choice,
thresholds, explanation mode - is handled by src/pipeline.py and config.yaml:
  * verdict + category appear first (fast),
  * then the explanation: a short LLM-written text when an API key is configured and the API answers
    quickly (GROQ_API_KEY env var or Streamlit secret), otherwise a deterministic rule-based text built
    from the key words, model evidence and writing cues.

Model files are not in GitHub: the first request for a language downloads just that language's folders
from the Hugging Face Hub (HF_REPO_ID / HF_TOKEN from env vars or Streamlit secrets; see src/pipeline.py).
Only one language is kept in memory at a time to stay within Streamlit Community Cloud's RAM limit.
"""
from __future__ import annotations

import os
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src import pipeline

# --------------------------------------------------------------------------- constants
LANGUAGES = {"en": "English", "ur": "Roman Urdu"}
PLACEHOLDERS = {
    "en": "Paste a product review here...",
    "ur": "Yahan product review paste karein...",
}
MAX_CHARS = 3000
MAX_WORD_CHIPS = 5

METHOD_NOTES = {
    "word weights": "Word influence comes from the model's learned weights.",
    "word removal": "Word influence is measured by removing each word and re-scoring the review.",
}

CSS = """
<style>
.stApp {
  background-image:
    radial-gradient(1200px 520px at 8% -10%, rgba(167,139,250,0.16), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(196,181,253,0.12), transparent 55%);
  background-attachment: fixed;
}
footer { visibility: hidden; }
.block-container { max-width: 780px; padding-top: 3rem; padding-bottom: 3rem; }

.fr-hero { text-align: center; margin-bottom: 1.6rem; }
.fr-hero h1 { font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 0.35rem 0; padding: 0; }
.fr-hero h1 span { color: #8b5cf6; }
.fr-hero p { margin: 0; opacity: 0.68; font-size: 1.02rem; }

.stTextArea textarea { border-radius: 14px; font-size: 1rem; line-height: 1.55; }
.stTextArea textarea:focus { border-color: #8b5cf6; box-shadow: 0 0 0 1px #8b5cf6; }

.stButton > button { width: 100%; border-radius: 12px; font-weight: 600; padding: 0.6rem 1rem; }
.stButton > button[kind="primary"] { background: #8b5cf6; border: 1px solid #8b5cf6; color: #fff; }
.stButton > button[kind="primary"]:hover { background: #7c3aed; border-color: #7c3aed; color: #fff; }

.fr-card {
  border-radius: 18px;
  padding: 1.25rem 1.4rem 1.3rem 1.4rem;
  border: 1px solid rgba(167,139,250,0.35);
  background: rgba(167,139,250,0.10);
  height: 100%;
}
.fr-card.fr-fake { border-color: rgba(244,114,182,0.45); background: rgba(244,114,182,0.10); }
.fr-card.fr-genuine { border-color: rgba(52,211,153,0.45); background: rgba(52,211,153,0.10); }
.fr-label { font-size: 0.74rem; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase; opacity: 0.62; }
.fr-value { font-size: 1.7rem; font-weight: 700; letter-spacing: -0.01em; margin: 0.25rem 0 0.15rem 0; line-height: 1.2; }
.fr-sub { font-size: 0.92rem; opacity: 0.72; margin-bottom: 0.85rem; }
.fr-bar { height: 7px; border-radius: 999px; background: rgba(127,127,127,0.20); overflow: hidden; }
.fr-bar > span { display: block; height: 100%; border-radius: 999px; background: #a78bfa; }
.fr-fake .fr-bar > span { background: #f472b6; }
.fr-genuine .fr-bar > span { background: #34d399; }

.fr-explain {
  margin-top: 1rem;
  border-radius: 18px;
  padding: 1.25rem 1.4rem 1.2rem 1.4rem;
  border: 1px solid rgba(167,139,250,0.35);
  background: rgba(167,139,250,0.07);
}
.fr-explain-head { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; }
.fr-badge {
  font-size: 0.7rem; font-weight: 600; letter-spacing: 0.04em; padding: 0.18rem 0.6rem; border-radius: 999px;
  border: 1px solid rgba(167,139,250,0.5); background: rgba(167,139,250,0.16);
}
.fr-explain-text { font-size: 1.02rem; line-height: 1.6; margin: 0.55rem 0 0.2rem 0; }
.fr-group { margin-top: 0.95rem; }
.fr-group-title { font-size: 0.78rem; font-weight: 600; opacity: 0.62; margin-bottom: 0.4rem; }
.fr-chips { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.fr-chip {
  font-size: 0.88rem; padding: 0.22rem 0.7rem; border-radius: 999px;
  border: 1px solid rgba(167,139,250,0.45); background: rgba(167,139,250,0.14);
}
.fr-chip.fr-chip-fake { border-color: rgba(244,114,182,0.5); background: rgba(244,114,182,0.13); }
.fr-chip.fr-chip-genuine { border-color: rgba(52,211,153,0.5); background: rgba(52,211,153,0.13); }
.fr-foot { font-size: 0.76rem; opacity: 0.55; margin-top: 1rem; }
.fr-note { text-align: center; font-size: 0.8rem; opacity: 0.55; margin-top: 1.4rem; }
</style>
"""


# --------------------------------------------------------------------------- html helpers
def esc(value) -> str:
    """HTML-escape, and neutralise '$' so Streamlit's markdown never starts a LaTeX span."""
    return escape(str(value)).replace("$", "&#36;")


def pretty_category(name: str) -> str:
    return name.replace("_", " ").strip().title()


def card_html(kind: str, label: str, value: str, sub: str, pct: float) -> str:
    """One complete, self-contained card (no tag is opened in one call and closed in another)."""
    width = max(0.0, min(100.0, pct * 100))
    return (
        f'<div class="fr-card fr-{esc(kind)}">'
        f'<div class="fr-label">{esc(label)}</div>'
        f'<div class="fr-value">{esc(value)}</div>'
        f'<div class="fr-sub">{esc(sub)}</div>'
        f'<div class="fr-bar"><span style="width:{width:.0f}%"></span></div>'
        f"</div>"
    )


def chips_group_html(title: str, chips: list[tuple[str, str, str]]) -> str:
    """chips: (text, css modifier, tooltip). Returns '' when there is nothing to show."""
    if not chips:
        return ""
    items = "".join(
        f'<span class="fr-chip {esc(mod)}" title="{esc(tip)}">{esc(text)}</span>' for text, mod, tip in chips
    )
    return f'<div class="fr-group"><div class="fr-group-title">{esc(title)}</div><div class="fr-chips">{items}</div></div>'


def explanation_html(result: dict) -> str:
    badge = "AI-written" if result.get("explanation_source") == "llm" else "Rule-based"
    words = result.get("top_words", {})
    fake_chips = [(w, "fr-chip-fake", f"{c:+.2f}") for w, c in words.get("towards_fake", [])[:MAX_WORD_CHIPS]]
    genuine_chips = [(w, "fr-chip-genuine", f"{c:+.2f}") for w, c in words.get("towards_genuine", [])[:MAX_WORD_CHIPS]]
    cue_chips = [
        (c["label"], "fr-chip-fake" if c["direction"] == "fake" else "fr-chip-genuine", c.get("detail", ""))
        for c in result.get("cues", [])
    ]
    note = METHOD_NOTES.get(result.get("evidence_method", ""), "")
    foot = f'<div class="fr-foot">{esc(note)}</div>' if (note and (fake_chips or genuine_chips)) else ""
    return (
        '<div class="fr-explain">'
        f'<div class="fr-explain-head"><span class="fr-label">Why this prediction</span><span class="fr-badge">{esc(badge)}</span></div>'
        f'<div class="fr-explain-text">{esc(result.get("explanation", ""))}</div>'
        + chips_group_html("Words pushing towards fake", fake_chips)
        + chips_group_html("Words pushing towards genuine", genuine_chips)
        + chips_group_html("Writing cues", cue_chips)
        + foot
        + "</div>"
    )


def render_verdict(result: dict) -> None:
    is_fake = result["label"] == "fake"
    close = " \u00b7 close call" if result.get("close_call") else ""
    verdict = card_html(
        kind="fake" if is_fake else "genuine",
        label="Verdict",
        value="Fake review" if is_fake else "Genuine review",
        sub=f"Fake probability {result['fake_score'] * 100:.0f}%{close}",
        pct=result["fake_score"],
    )
    category = card_html(
        kind="category",
        label="Predicted category",
        value=pretty_category(result["category"]),
        sub=f"Confidence {result['category_confidence'] * 100:.0f}%",
        pct=result["category_confidence"],
    )
    left, right = st.columns(2, gap="medium")
    left.markdown(verdict, unsafe_allow_html=True)
    right.markdown(category, unsafe_allow_html=True)


# --------------------------------------------------------------------------- config
def secret_api_key() -> str | None:
    """Optional: API key from Streamlit secrets (the pipeline already reads the GROQ_API_KEY env var)."""
    if os.getenv("GROQ_API_KEY"):
        return None
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets.toml
        return None


def export_hf_settings() -> None:
    """Optional: let Streamlit secrets provide HF_TOKEN / HF_REPO_ID (env vars win; src/pipeline.py reads the env)."""
    for key in ("HF_TOKEN", "HF_REPO_ID"):
        if os.getenv(key):
            continue
        try:
            value = st.secrets.get(key)
        except Exception:  # no secrets.toml
            value = None
        if value:
            os.environ[key] = str(value)


@st.cache_resource(show_spinner="Loading models (the first run for a language downloads its files, which can take a few minutes)...",
                   max_entries=1)
def ensure_models(language: str) -> str:
    """Download (if needed) and load the models for one language; returns the model name.

    The heavy objects live in src/pipeline.py, which keeps a single language in RAM. This cache only
    remembers that the language is ready across reruns (max_entries=1 mirrors that single slot), so it
    never holds a second copy of the models. Exceptions are not cached, so a failed download is retried.
    """
    return pipeline.load_models(language).name


# --------------------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="Fake Review Detector", page_icon="🔍", layout="centered")
    export_hf_settings()
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="fr-hero"><h1>Fake Review <span>Detector</span></h1>'
        "<p>Paste a review to see whether it looks fake or genuine, its product category, and why.</p></div>",
        unsafe_allow_html=True,
    )

    language = st.radio(
        "Language",
        options=list(LANGUAGES),
        format_func=lambda code: f"{LANGUAGES[code]} ({code})",
        horizontal=True,
    )
    text = st.text_area(
        "Review",
        placeholder=PLACEHOLDERS[language],
        height=170,
        max_chars=MAX_CHARS,
    )
    clicked = st.button("Analyze review", type="primary")

    if not clicked:
        return
    if not text.strip():
        st.warning("Please enter a review first.")
        return

    # 1) verdict + category (fast) - shown immediately
    try:
        ensure_models(language)          # first use of a language: download + load (spinner is built in)
        with st.spinner("Analyzing..."):
            results = pipeline.score_reviews([text], language)
    except RuntimeError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Something went wrong while analyzing the review: {e}")
        return

    st.write("")
    render_verdict(results[0])

    # 2) explanation (LLM when configured and fast, otherwise rule-based) - never blocks the verdict
    try:
        with st.spinner("Explaining..."):
            result = pipeline.explain_results(results, api_key=secret_api_key())[0]
        st.markdown(explanation_html(result), unsafe_allow_html=True)
    except Exception as e:
        st.info(f"The verdict above is ready, but the explanation could not be generated ({e}).")

    st.markdown(
        '<div class="fr-note">Automated prediction - treat it as a signal, not a verdict.</div>',
        unsafe_allow_html=True,
    )


main()