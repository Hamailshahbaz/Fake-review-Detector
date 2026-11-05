"""Cross-lingual check.  (Owner: Member C, with Member B)

TODO: run_cross_lingual(train_lang, test_lang)
- Train on English -> test on Roman Urdu, and the reverse.
- Only works with a multilingual model (XLM-R / mBERT). TF-IDF will do badly - report it anyway.
- Roman Urdu test data = synthetic set, so interpret results with care (say it in the report).
"""


def run_cross_lingual(train_lang, test_lang, config=None):
    raise NotImplementedError
