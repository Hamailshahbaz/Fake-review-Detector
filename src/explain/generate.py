"""Turn evidence into a short, readable explanation.  (Owner: Member C)

TODO: explain(text, category, score, label, model_evidence, cues) -> str
Example output:
  "Flagged as fake (0.91). Words like 'amazing' and 'perfect' push the score up, the review
   has no product details, and uses very repeated praise."
Rules: 1-2 sentences, plain English, mention only the top 2-3 pieces of evidence,
and be honest when the score is close to the threshold ("not sure").
Template-based first (reliable). An LLM-written version is optional.
"""


def explain(text, category, score, label, model_evidence, cues):
    raise NotImplementedError
