"""Evidence taken from the model itself.  (Owner: Member C)

TODO:
- lr_top_features(model, text, k=5) : which words/char n-grams pushed the score toward
  fake or genuine (coefficient x feature value). Easy and fast.
- transformer_attributions(model, tokenizer, text, k=5) : token importance using SHAP or Captum.
  Slower, so make it work on one review at a time first.
Return a list like [("amazing", +0.31), ("battery", -0.12), ...].
"""


def lr_top_features(model, text, k=5):
    raise NotImplementedError


def transformer_attributions(model, tokenizer, text, k=5):
    raise NotImplementedError
