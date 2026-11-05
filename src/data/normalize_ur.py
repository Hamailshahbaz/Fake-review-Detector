"""Roman Urdu spelling normalization.  (Owner: Member A)

Problem: Roman Urdu has no standard spelling ("acha", "achha", "accha" are the same word).
Fix: map all variants to ONE spelling so the model sees fewer, cleaner words.

TODO:
- build_variant_map(ruwv_dict) : turn the RUWV-NSR variant list into {variant: standard}.
- normalize_roman_urdu(text, variant_map) : replace every known variant in the text.
- Extra simple rules (optional): squeeze repeated letters ("bohtttt" -> "boht").
"""


def build_variant_map(ruwv_dict):
    raise NotImplementedError


def normalize_roman_urdu(text, variant_map):
    raise NotImplementedError
