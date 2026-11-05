"""Simple writing-style red flags (no model needed).  (Owner: Member C)

Each cue is a small function returning True/False (or a number). Ideas from the proposal:
- generic_phrasing(text)      : "great product, highly recommend" with no details
- repetitive_phrasing(text)   : same words or sentences repeated
- exaggerated_praise(text)    : many superlatives / "best ever", lots of "!!!"
- lacks_product_detail(text)  : no numbers, features, or specific nouns
- uniform_structure(text)     : very regular sentence lengths
- category_mismatch(text, category) : text talks about something else than the category
TODO: write these, then get_cues(text, category) -> list of triggered cue names.
Keep thresholds simple and document them in docs/notes.md.
"""


def get_cues(text, category):
    raise NotImplementedError
