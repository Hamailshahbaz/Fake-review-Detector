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


def clean_salminen(df):
    df = df.drop(columns=["rating"])
    df["category"] = df["category"].str.replace("_5", "", regex=False)
    df["category"] = df["category"].str.replace("_", " ").str.lower()
    df = df.rename(columns={"text_": "review_text"})
    df = df[["review_text", "category", "label"]]
    df["label"] = df["label"].map({"CG": 1, "OR": 0})
    return clean_dataframe(df)


def clean_opspam(df):
    df = df.drop(columns=["hotel", "polarity", "source"])
    df = df.rename(columns={"text": "review_text", "deceptive": "label"})
    df["category"] = "hotels"
    df = df[["review_text", "category", "label"]]
    df["label"] = df["label"].map({"deceptive": 1, "truthful": 0})
    return clean_dataframe(df)


def clean_dataframe(df):
    df["review_text"] = df["review_text"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["review_text"]).reset_index(drop=True)
    return df
