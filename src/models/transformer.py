"""Shared transformer fine-tuning code.  (Owner: Member B)

One training function used for BOTH languages and BOTH stages, only the model name changes
(DistilBERT/RoBERTa for English, XLM-R/mBERT for Roman Urdu; names come from config.yaml).

TODO:
- make_dataset(df, tokenizer, use_category) : tokenize text. For the category-aware model,
  put the category in front of the text, e.g. "[electronics] <review text>".
- fine_tune(train_df, val_df, model_name, num_labels, config) : HuggingFace Trainer;
  pick the best epoch by validation F1.
- predict_proba(model, tokenizer, df) : returns probabilities (fakeness score = prob of class 1).
- save/load checkpoints in models/ (NOT in GitHub; share through Drive).
Tip: develop on a tiny subset locally, run the full training on Colab/Kaggle GPU.
"""


def make_dataset(df, tokenizer, use_category=False):
    raise NotImplementedError


def fine_tune(train_df, val_df, model_name, num_labels, config):
    raise NotImplementedError


def predict_proba(model, tokenizer, df):
    raise NotImplementedError
