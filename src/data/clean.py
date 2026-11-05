"""Basic text cleaning.  (Owner: Member A)

TODO: clean_text(text, for_transformer=False)
- Always: remove URLs, extra spaces, weird symbols, HTML leftovers.
- If for_transformer is False (TF-IDF models): also lowercase.
- If for_transformer is True: do MINIMAL cleaning (transformers have their own tokenizer
  and like natural text, keep case and punctuation).
- clean_dataframe(df, for_transformer=False): apply to df["text"], drop empty rows
  and exact duplicates.
"""


def clean_text(text, for_transformer=False):
    raise NotImplementedError


def clean_dataframe(df, for_transformer=False):
    raise NotImplementedError
