"""THE glue: batch of reviews -> category -> fakeness score -> label -> explanation.

Everyone depends on this file, so the output format is FIXED:
    {"category": str, "fake_score": float, "label": "fake"|"genuine", "explanation": str}

Right now it returns DUMMY results so Member C can build the Streamlit app today.
Set USE_DUMMY = False once the real models are saved in models/.

TODO (real version):
1. detect language (simple rule: Roman Urdu word list, or a tiny classifier) -> pick models.
2. clean + normalize text.
3. Stage 1: predict_category.
4. Stage 2: predict_fake_score using the PREDICTED category; apply threshold.
5. explanation: model evidence + linguistic cues -> explain().
6. return a list of dicts (one per review, same order as input).
"""

USE_DUMMY = True


def run_pipeline(reviews, language=None):
    """reviews: list[str]. Returns list[dict] in the fixed format above."""
    if USE_DUMMY:
        return [
            {
                "category": "electronics",
                "fake_score": 0.5,
                "label": "genuine",
                "explanation": "DUMMY result - real models not connected yet.",
            }
            for _ in reviews
        ]
    raise NotImplementedError
