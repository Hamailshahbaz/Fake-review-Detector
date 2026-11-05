"""OPTIONAL extra baseline: ask an LLM to judge reviews with no training.  (Owner: Member B)

TODO (only if time allows):
- build_prompt(review, category) : "Is this review fake or genuine? Answer with a score 0-1."
- zero_shot_score(texts, categories) : call the API, parse the number, handle bad outputs.
- Use a small test sample only (API costs money). Save outputs so you never pay twice.
"""


def zero_shot_score(texts, categories):
    raise NotImplementedError
