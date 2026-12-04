#!/usr/bin/env python
"""Evaluate every saved model on the TEST set (the only place test data is scored).

Writes to results/: metrics/{lang}_comparison.csv, metrics/{lang}_per_category.csv,
metrics/{lang}_{model}_test_predictions.csv, figures/{lang}_{model}_confusion.png
Category-aware models are scored with Stage-1 PREDICTED categories (real use) and, for
reference, with TRUE categories ("oracle") to show how much Stage-1 errors cost.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate.metrics import binary_metrics, per_category_metrics, save_confusion_matrix
from src.models.category_model import category_model_dir, load_category_model, predict_category
from src.models.fake_model import (
    BACKENDS, classify, fake_model_dir, fake_model_exists, load_fake_model,
    predict_fake_score, variant_name,
)
from src.utils import get_logger, load_config, load_split, path_from, warn_if_overlap

log = get_logger("04_evaluate")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", choices=["en", "ur", "both"], default="en")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    results = path_from(cfg, "results_dir")
    (results / "metrics").mkdir(parents=True, exist_ok=True)

    for lang in (["en", "ur"] if args.language == "both" else [args.language]):
        test = load_split(lang, "test", cfg)
        warn_if_overlap(load_split(lang, "train", cfg), test, "test")
        cat_dir = category_model_dir(cfg, lang)
        pred_cats = None
        stage1_acc = float("nan")
        if (cat_dir / "category_model.joblib").is_file():
            pred_cats, _ = predict_category(load_category_model(cat_dir), test["text"])
            stage1_acc = float((pred_cats == test["category"].to_numpy()).mean())
            log.info("[%s] Stage-1 test category accuracy: %.4f", lang, stage1_acc)

        rows, per_cat = [], {}
        for backend in BACKENDS:
            for use_category in (False, True):
                name = variant_name(backend, use_category)
                d = fake_model_dir(cfg, lang, backend, use_category)
                if not fake_model_exists(d):
                    continue
                if use_category and pred_cats is None:
                    log.warning("[%s] %s skipped: no category model (run 02 first)", lang, name)
                    continue
                model = load_fake_model(d)
                cats = list(pred_cats) if use_category else None
                scores = predict_fake_score(model, test["text"], cats)
                thr = model.threshold
                rows.append({"model": name, "categories": "predicted" if use_category else "none",
                             **binary_metrics(test["label"], scores, thr)})
                per_cat[name] = per_category_metrics(test, scores, thr).set_index("category")["f1"]

                pred_df = test.assign(predicted_category=pred_cats if use_category else "",
                                      fake_score=scores, predicted_label=classify(scores, thr))
                pred_df.to_csv(results / "metrics" / f"{lang}_{name}_test_predictions.csv", index=False)
                save_confusion_matrix(test["label"], scores, thr, f"{lang} {name}",
                                      results / "figures" / f"{lang}_{name}_confusion.png")

                if use_category:  # oracle: gold categories
                    oracle = predict_fake_score(model, test["text"], list(test["category"]))
                    rows.append({"model": name, "categories": "true (oracle)",
                                 **binary_metrics(test["label"], oracle, thr)})

        if not rows:
            log.warning("[%s] no trained fake models found. Run scripts/03_train_fake.py", lang)
            continue
        comparison = pd.DataFrame(rows)
        comparison.insert(0, "stage1_category_acc", stage1_acc)
        comparison.to_csv(results / "metrics" / f"{lang}_comparison.csv", index=False)
        pd.DataFrame(per_cat).rename_axis("category").to_csv(results / "metrics" / f"{lang}_per_category.csv")

        print(f"\n=== [{lang}] TEST RESULTS ===")
        print(comparison.drop(columns="stage1_category_acc").round(4).to_string(index=False))
        print(f"\n=== [{lang}] PER-CATEGORY F1 ===")
        print(pd.DataFrame(per_cat).round(3).to_string())


if __name__ == "__main__":
    main()
