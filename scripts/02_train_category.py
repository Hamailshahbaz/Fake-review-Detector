#!/usr/bin/env python
"""Stage 1: train the category model.   python scripts/02_train_category.py --language en"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.category_model import (
    category_model_dir, evaluate_category_model, save_category_model, train_category_model,
)
from src.utils import get_logger, load_config, load_split, path_from, save_json

log = get_logger("02_train_category")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--language", choices=["en", "ur", "both"], default="en")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    for lang in (["en", "ur"] if args.language == "both" else [args.language]):
        train, val, test = (load_split(lang, s, cfg) for s in ("train", "val", "test"))
        log.info("[%s] train=%d val=%d test=%d | %d categories",
                 lang, len(train), len(val), len(test), train["category"].nunique())

        model = train_category_model(train, val, lang, cfg)
        test_metrics = evaluate_category_model(model, test)
        save_category_model(model, category_model_dir(cfg, lang))
        save_json({"validation": model.val_metrics, "test": test_metrics},
                  path_from(cfg, "results_dir") / "metrics" / f"{lang}_category.json")

        log.info("[%s] category  val acc=%.4f macroF1=%.4f | test acc=%.4f macroF1=%.4f",
                 lang, model.val_metrics["accuracy"], model.val_metrics["macro_f1"],
                 test_metrics["accuracy"], test_metrics["macro_f1"])


if __name__ == "__main__":
    main()
