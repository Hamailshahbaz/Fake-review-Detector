#!/usr/bin/env python
"""Step 5: generate explanations for a sample and build the human-rating sheet.

Picks ~N test reviews (half correctly predicted, half wrongly predicted when enough errors exist),
runs them through src/pipeline.py, and writes results/human_eval/{lang}_explanations.csv with the columns
review, label, score, explanation, clarity(1-5), correctness(1-5), usefulness(1-5)
(+ context columns). Each teammate fills in the three rating columns.

  python scripts/05_run_explanations.py --language en --n 50
  python scripts/05_run_explanations.py --language both --explain template   # deterministic (default)
  python scripts/05_run_explanations.py --language en --explain auto         # use the LLM if GROQ_API_KEY is set
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.pipeline import explain_results, get_config, score_reviews
from src.utils import LABEL_NAMES, get_logger, load_split, path_from

log = get_logger("05_run_explanations")

RATING_COLUMNS = ["clarity(1-5)", "correctness(1-5)", "usefulness(1-5)"]


def pick_sample(correct: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Indices: up to n/2 wrong predictions, the rest correct ones, shuffled."""
    rng = np.random.default_rng(seed)
    wrong_idx, right_idx = np.flatnonzero(~correct), np.flatnonzero(correct)
    n_wrong = min(len(wrong_idx), n // 2)
    n_right = min(len(right_idx), n - n_wrong)
    picked = np.concatenate([rng.choice(wrong_idx, n_wrong, replace=False),
                             rng.choice(right_idx, n_right, replace=False)])
    rng.shuffle(picked)
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", choices=["en", "ur", "both"], default="en")
    ap.add_argument("--n", type=int, default=50, help="number of reviews per language")
    ap.add_argument("--explain", choices=["template", "auto", "llm"], default="template")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = get_config()
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    out_dir = path_from(cfg, "results_dir") / "human_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    for lang in (["en", "ur"] if args.language == "both" else [args.language]):
        test = load_split(lang, "test", cfg)
        log.info("[%s] scoring %d test reviews ...", lang, len(test))
        scored = score_reviews(test["text"].tolist(), lang, cfg)          # fast: no explanations yet
        predicted = np.array([r["label"] == "fake" for r in scored])
        correct = predicted == (test["label"].to_numpy() == 1)

        picked = pick_sample(correct, args.n, seed)
        sample = [scored[i] for i in picked]
        log.info("[%s] explaining %d reviews (%d wrong predictions) ...", lang, len(sample), int((~correct[picked]).sum()))
        explain_results(sample, mode=args.explain, cfg=cfg)

        rows = []
        for i, r in zip(picked, sample):
            rows.append({
                "review": r["review"],
                "label": r["label"],
                "score": round(r["fake_score"], 4),
                "explanation": r["explanation"],
                **{c: "" for c in RATING_COLUMNS},
                "true_label": LABEL_NAMES[int(test["label"].iloc[i])],
                "correct": bool(correct[i]),
                "category": r["category"],
                "language": lang,
                "model": r["model"],
                "explanation_source": r["explanation_source"],
                "top_words_fake": ", ".join(w for w, _ in r["top_words"]["towards_fake"][:3]),
                "top_words_genuine": ", ".join(w for w, _ in r["top_words"]["towards_genuine"][:3]),
                "cues": ", ".join(c["name"] for c in r["cues"]),
            })
        path = out_dir / f"{lang}_explanations.csv"
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        log.info("[%s] wrote %s", lang, path)


if __name__ == "__main__":
    main()