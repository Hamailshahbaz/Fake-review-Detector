"""Quick safety checks. Run with: pytest

TODO: keep adding small tests, e.g.
- pipeline returns one result per input review
- every result has the 4 required keys and fake_score is between 0 and 1
- clean_text removes URLs
- split has no overlap between train and test
"""
from src.pipeline import run_pipeline


def test_pipeline_output_format():
    out = run_pipeline(["great product", "acha hai"])
    assert len(out) == 2
    for r in out:
        assert set(r) == {"category", "fake_score", "label", "explanation"}
        assert 0 <= r["fake_score"] <= 1
