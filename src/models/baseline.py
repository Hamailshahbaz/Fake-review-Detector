"""Baseline: TF-IDF + Logistic Regression.  (Owner: Member B)

Why first: trains in seconds, gives a full working system early, and its coefficients
are easy to turn into explanations.

TODO:
- build_features(word ngrams + char ngrams) using sklearn TfidfVectorizer + FeatureUnion.
- train_baseline(train_df, target="label"|"category", use_category=False)
  * use_category=True: add the category as extra input (one-hot) -> "category-aware" model.
- predict_proba(model, df) -> fakeness scores.
- save_model / load_model with joblib (into models/).
Use the SAME code for the category task (target="category") and the fake task.
"""


def train_baseline(train_df, target="label", use_category=False, config=None):
    raise NotImplementedError


def predict_proba(model, df):
    raise NotImplementedError


def save_model(model, path):
    raise NotImplementedError


def load_model(path):
    raise NotImplementedError
