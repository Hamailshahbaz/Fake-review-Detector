"""Stage 1: predict the product category from review text.  (Owner: Member B)

TODO:
- train_category_model(train_df, val_df, language, backend="baseline"|"transformer")
- predict_category(model, texts) -> list of category strings.
- Evaluate separately with accuracy + macro-F1 (use src/evaluate/metrics.py).
Note: Roman Urdu data has no category labels except the synthetic set (categories carried
over from English). Decide in docs/notes.md how Roman Urdu category prediction is trained.
"""


def train_category_model(train_df, val_df, language, backend="baseline", config=None):
    raise NotImplementedError


def predict_category(model, texts):
    raise NotImplementedError
