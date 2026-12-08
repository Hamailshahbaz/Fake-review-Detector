#!/usr/bin/env python
"""Stage 1: train the product-category model (TF-IDF + Logistic Regression).

  python scripts/02_train_category.py --language en
  python scripts/02_train_category.py --language ur
  python scripts/02_train_category.py --language both

Saves models/{lang}/category/category_model.joblib and
results/metrics/{lang}_category.json (validation metrics only; test is scored in 04).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate.metrics import print_metrics
from src.models.category_model import (
    category_model_dir, save_category_model, train_category_model,
)
from src.utils import get_logger, load_config, load_split, path_from, save_json, warn_if_overlap

log = get_logger("02_train_category")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", choices=["en", "ur", "both"], default="en")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    for lang in (["en", "ur"] if args.language == "both" else [args.language]):
        train = load_split(lang, "train", cfg)
        val = load_split(lang, "val", cfg)
        warn_if_overlap(train, val, "val")
        log.info("[%s] training category model on %d reviews, %d categories ...",
                 lang, len(train), train["category"].nunique())
        model = train_category_model(train, val, lang, config=cfg)
        out_dir = category_model_dir(cfg, lang)
        save_category_model(model, out_dir)
        save_json(model.val_metrics, path_from(cfg, "results_dir") / "metrics" / f"{lang}_category.json")
        print_metrics(f"[{lang}] category - VALIDATION", model.val_metrics)
        log.info("[%s] saved -> %s", lang, out_dir)

    log.info("Done. Next: python scripts/03_train_fake.py --language %s", args.language)


if __name__ == "__main__":
    main()