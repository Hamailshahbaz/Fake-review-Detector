"""Stage 2: fakeness score from text + category.  (Owner: Member B)

Training uses the TRUE category. Inference uses the category PREDICTED by Stage 1.
(This mismatch is intentional; measure how much Stage-1 mistakes hurt Stage 2.)

TODO:
- train_fake_model(train_df, val_df, language, use_category=True, backend="baseline"|"transformer")
  * Always also train use_category=False -> this gives the "text-only vs category-aware" comparison.
- predict_fake_score(model, texts, categories) -> list of floats in [0, 1].
- classify(scores, threshold) -> "fake" / "genuine". Tune threshold on VALIDATION data only.
"""


def train_fake_model(train_df, val_df, language, use_category=True, backend="baseline", config=None):
    raise NotImplementedError


def predict_fake_score(model, texts, categories):
    raise NotImplementedError


def classify(scores, threshold=0.5):
    raise NotImplementedError
