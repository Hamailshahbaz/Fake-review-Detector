"""Make synthetic Roman Urdu fake/genuine reviews with an LLM.  (Owner: Member A)

Why: no good public Roman Urdu FAKE review dataset exists, so we translate/transliterate
English reviews into informal, code-mixed Roman Urdu and CARRY OVER category + label.

TODO:
- build_prompt(english_review) : ask for informal, code-mixed Roman Urdu, same meaning, same tone.
- translate_batch(df_english, n_samples) : call the OpenAI API (key from .env), save to data/synthetic/.
  Add retries + save progress often so a crash does not lose paid work.
- sample_for_manual_check(df, n=100) : random sample saved as CSV; team reads it to check
  meaning and label consistency (record the result in docs/notes.md).
IMPORTANT: always set source = "synthetic" so we can report real vs synthetic results separately.
"""


def build_prompt(english_review):
    raise NotImplementedError


def translate_batch(df_english, n_samples):
    raise NotImplementedError


def sample_for_manual_check(df, n=100):
    raise NotImplementedError
