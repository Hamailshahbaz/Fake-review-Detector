"""Load each raw dataset into ONE common format.  (Owner: Member A)

Common columns: id, text, category, label, language, source
  label: 0 = genuine, 1 = fake
  language: "en" or "ur"   (ur = Roman Urdu)

Datasets and what to do with each:
- Salminen (English, 40k): has text, category, label (OR = original, CG = computer generated), rating.
- OpSpam (English, 1.6k hotel reviews): fake vs truthful. Set category = "hotel".
- UCI Roman Urdu: only SENTIMENT labels, NOT fake/genuine. Use it for Roman Urdu text
  statistics, normalization and maybe pretraining. Do NOT treat sentiment as fake labels!
- RUWV-NSR: spelling-variant list for Roman Urdu normalization (used in normalize_ur.py).

TODO: write load_salminen(), load_opspam(), load_uci_roman_urdu(), load_ruwv_nsr(),
each returns a pandas DataFrame in the common format (except RUWV: returns a dict of
variant -> standard spelling).
"""


import os
import pandas as pd


def load_salminen(raw_dir):
    return pd.read_csv(os.path.join(raw_dir, "fake reviews dataset.csv"))


def load_opspam(raw_dir):
    return pd.read_csv(os.path.join(raw_dir, "deceptive-opinion.csv"))


def load_uci_roman_urdu(raw_dir):
    raise NotImplementedError


def load_ruwv_nsr(raw_dir):
    raise NotImplementedError
