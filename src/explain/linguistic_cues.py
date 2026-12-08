"""Simple writing-style cues (no model needed).

Each cue is a small rule that returns a short piece of evidence (or None). Cues come in two
directions: red flags that lean fake, and authenticity signals that lean genuine, so a "genuine"
verdict can be explained too. Word lists mix English and Roman Urdu, so the same rules work for
both languages.

Thresholds (all deliberately simple):
  exaggerated_praise    >= 2 distinct superlatives, or >= 3 superlative hits, or >= 3 "!",
                        or >= 2 ALL-CAPS words
  generic_phrasing      >= 1 stock phrase ("highly recommend", "value for money", ...)
  lacks_product_detail  no digits/units, review shorter than 60 words, and it already
                        has generic phrasing or exaggerated praise
  repetitive_phrasing   a word (>= 4 letters) used >= 3 times, a bigram used >= 2 times,
                        or lexical variety < 0.55 on >= 15 words
  uniform_structure     >= 4 sentences whose lengths vary by < 20% (coefficient of variation)
  category_mismatch     no keyword of the predicted category, but >= 2 keywords of another one
  specific_details      >= 2 numbers/units, or 1 number/unit in a review of >= 25 words
  balanced_tone         a contrast/caveat word ("but", "however", "lekin", ...) in >= 12 words

Public API:
  get_cues(text, category)     -> list of triggered cue names
  cue_details(text, category)  -> {cue name: short evidence string}
  describe_cues(details)       -> list of dicts (name, direction, label, phrase, detail)
"""
from __future__ import annotations

import re
from collections import Counter
from statistics import mean, pstdev

# name -> (direction, short label shown in the UI, phrase used in "The review shows <phrase>.")
CUES = {
    "exaggerated_praise": ("fake", "Exaggerated praise", "exaggerated praise"),
    "generic_phrasing": ("fake", "Generic phrasing", "generic, stock phrasing"),
    "lacks_product_detail": ("fake", "No concrete details", "praise with no concrete product details"),
    "repetitive_phrasing": ("fake", "Repetitive wording", "repetitive wording"),
    "uniform_structure": ("fake", "Uniform sentences", "unusually uniform sentence lengths"),
    "category_mismatch": ("fake", "Off-topic for category", "content that does not fit its predicted category"),
    "specific_details": ("genuine", "Specific details", "specific details such as numbers or measurements"),
    "balanced_tone": ("genuine", "Balanced tone", "a balanced tone that mentions a drawback"),
}

_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?")

SUPERLATIVES = {
    "best", "amazing", "perfect", "awesome", "excellent", "fantastic", "incredible", "outstanding",
    "flawless", "wonderful", "greatest", "superb", "brilliant", "phenomenal", "unbelievable",
    "fabulous", "stunning", "obsessed",
    # Roman Urdu
    "behtareen", "bohtareen", "zabardast", "shandaar", "kamaal", "kamal", "lajawab", "bemisaal", "umda", "mast",
}
SUPERLATIVE_PHRASES = ("best ever", "must buy", "life changing", "five stars", "5 stars", "number one", "no 1")

GENERIC_PHRASES = (
    "highly recommend", "highly recommended", "great product", "good product", "nice product",
    "must buy", "love it", "works great", "works perfectly", "good quality", "great quality",
    "value for money", "worth every penny", "worth the money", "buy it", "five stars", "5 stars",
    "very happy", "very satisfied", "exceeded my expectations",
    # Roman Urdu
    "paisa wasool", "paisa wasul", "zabardast product", "acha product", "achi quality",
    "sab ko recommend", "bilkul recommend",
)

UNITS = {
    "inch", "inches", "cm", "mm", "kg", "lb", "lbs", "oz", "gb", "mb", "tb", "mah", "watt", "watts",
    "hour", "hours", "hrs", "day", "days", "week", "weeks", "month", "months", "year", "years",
    "minute", "minutes", "mins", "ml", "liter", "litre", "gram", "grams", "mp", "hz", "fps",
}

CONTRAST = {
    "but", "however", "although", "though", "except", "unfortunately", "downside", "wish",
    "lekin", "magar", "albatta", "afsos", "bas",
}

STOPWORDS = {
    "this", "that", "with", "have", "very", "from", "they", "their", "there", "were", "been", "will",
    "would", "could", "your", "what", "when", "also", "just", "than", "then", "them", "these", "those",
    "about", "into", "only", "some", "more", "much", "like", "really", "which", "while", "where",
    "yeh", "hai", "hain", "nahi", "aur", "kar", "liye", "bhi", "tha", "thi", "kuch", "mein", "bohat", "bahut",
}

ALLCAPS_OK = {"USB", "HDMI", "LED", "LCD", "DVD", "USA", "FBI", "GPS", "SSD", "HDD", "NFC", "RAM", "CPU", "GPU"}

# Keywords per category family; matched against the category name (e.g. "home and kitchen").
CATEGORY_KEYWORDS = {
    "electronics": {"battery", "charger", "screen", "usb", "bluetooth", "cable", "laptop", "headphones",
                    "camera", "speaker", "wifi", "charging", "hdmi", "monitor", "tablet"},
    "book": {"author", "chapter", "novel", "plot", "reading", "pages", "story", "ebook", "kindle"},
    "kindle": {"author", "chapter", "novel", "plot", "reading", "pages", "story", "ebook", "kindle"},
    "hotel": {"hotel", "room", "rooms", "staff", "lobby", "breakfast", "reception", "stay", "stayed", "suite", "concierge"},
    "pet": {"dog", "cat", "puppy", "kitten", "pet", "leash", "collar", "litter", "treats"},
    "toy": {"toy", "toys", "kids", "child", "daughter", "puzzle", "lego", "play", "game"},
    "clothing": {"shirt", "dress", "shoes", "fabric", "jeans", "jacket", "sleeves", "wore", "wear", "fit", "size"},
    "sport": {"gym", "workout", "bike", "hiking", "camping", "fitness", "tent", "running", "yoga", "exercise"},
    "movie": {"movie", "film", "actor", "acting", "scene", "director", "episode", "series", "dvd", "cast"},
    "tool": {"drill", "tool", "tools", "screwdriver", "wrench", "blade", "saw", "hammer", "install", "installed"},
    "kitchen": {"kitchen", "cook", "cooking", "pan", "pot", "blender", "knife", "vacuum", "coffee", "mattress", "sheets"},
}


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _phrases_in(joined: str, phrases) -> list[str]:
    return [p for p in phrases if f" {p} " in joined]


def _category_family(category: str | None) -> str | None:
    cat = (category or "").lower()
    for key in CATEGORY_KEYWORDS:
        if key in cat:
            return key
    return None


def cue_details(text: str, category: str | None = None) -> dict[str, str]:
    """Run every rule; return {cue name: short evidence} for the cues that fired (fixed order)."""
    text = text or ""
    tokens = _tokens(text)
    n = len(tokens)
    if n == 0:
        return {}
    joined = " " + " ".join(tokens) + " "
    found: dict[str, str] = {}

    # exaggerated praise
    sup_hits = [w for w in tokens if w in SUPERLATIVES] + _phrases_in(joined, SUPERLATIVE_PHRASES)
    caps = [w for w in re.findall(r"\b[A-Z]{3,}\b", text) if w not in ALLCAPS_OK]
    if len(set(sup_hits)) >= 2 or len(sup_hits) >= 3:
        found["exaggerated_praise"] = ", ".join(sorted(set(sup_hits))[:3])
    elif text.count("!") >= 3:
        found["exaggerated_praise"] = "repeated exclamation marks"
    elif len(caps) >= 2:
        found["exaggerated_praise"] = "ALL-CAPS words"

    # generic phrasing
    generic = _phrases_in(joined, GENERIC_PHRASES)
    if generic:
        found["generic_phrasing"] = ", ".join(generic[:2])

    # specifics (numbers / units)
    spec_count = sum(1 for w in tokens if w.isdigit() or w in UNITS)

    # praise without details
    if spec_count == 0 and n < 60 and ("generic_phrasing" in found or "exaggerated_praise" in found):
        found["lacks_product_detail"] = "no numbers or measurements"

    # repetition
    content = [w for w in tokens if len(w) >= 4 and w not in STOPWORDS and not w.isdigit()]
    word, count = Counter(content).most_common(1)[0] if content else ("", 0)
    bigrams = Counter(
        (a, b) for a, b in zip(tokens, tokens[1:]) if not (a in STOPWORDS and b in STOPWORDS) and len(a) + len(b) >= 6
    )
    (bg, bg_count) = bigrams.most_common(1)[0] if bigrams else (("", ""), 0)
    if count >= 3:
        found["repetitive_phrasing"] = f"'{word}' used {count} times"
    elif bg_count >= 2:
        found["repetitive_phrasing"] = f"'{bg[0]} {bg[1]}' repeated"
    elif n >= 15 and len(set(tokens)) / n < 0.55:
        found["repetitive_phrasing"] = "low word variety"

    # uniform sentence structure
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(_tokens(s)) >= 2]
    if len(sentences) >= 4:
        lengths = [len(_tokens(s)) for s in sentences]
        if mean(lengths) > 0 and pstdev(lengths) / mean(lengths) < 0.20:
            found["uniform_structure"] = f"{len(sentences)} sentences of near-identical length"

    # category mismatch
    family = _category_family(category)
    if family and n >= 8:
        token_set = set(tokens)
        own_hits = token_set & CATEGORY_KEYWORDS[family]
        if not own_hits:
            for other, words in CATEGORY_KEYWORDS.items():
                if words is CATEGORY_KEYWORDS[family] or words == CATEGORY_KEYWORDS[family]:
                    continue
                hits = token_set & words
                if len(hits) >= 2:
                    found["category_mismatch"] = f"mentions {', '.join(sorted(hits)[:2])}"
                    break

    # authenticity signals
    if spec_count >= 2 or (spec_count >= 1 and n >= 25):
        found["specific_details"] = f"{spec_count} number/measurement mention(s)"
    contrast = [w for w in tokens if w in CONTRAST]
    if contrast and n >= 12:
        found["balanced_tone"] = f"caveat word '{contrast[0]}'"

    return {name: found[name] for name in CUES if name in found}


def get_cues(text: str, category: str | None = None) -> list[str]:
    """Names of the cues that fired for this review."""
    return list(cue_details(text, category))


def describe_cues(details: dict[str, str]) -> list[dict]:
    """Attach direction / label / phrase to each triggered cue (what the pipeline and UI consume)."""
    out = []
    for name, detail in details.items():
        direction, label, phrase = CUES[name]
        out.append({"name": name, "direction": direction, "label": label, "phrase": phrase, "detail": detail})
    return out