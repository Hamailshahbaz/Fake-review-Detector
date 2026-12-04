#!/usr/bin/env python
"""Stage 2: train the fake-review models (text-only AND category-aware).

  python scripts/03_train_fake.py --language en                       # baseline, both variants
  python scripts/03_train_fake.py --language en --backend both        # + DistilBERT / XLM-R
  python scripts/03_train_fake.py --language en --category-source oof # train on realistic categories
Needs Stage 1 first (scripts/02_train_category.py) for the category-aware variant.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate.metrics import print_metrics
from src.models.category_model import (
    category_model_dir, load_category_model, out_of_fold_categories, predict_category,
)
from src.models.fake_model import (
    fake_model_dir, fake_model_exists, save_fake_model, train_fake_model, variant_name,
)
from src.utils import get_logger, load_config, load_split, path_from, save_json, warn_if_overlap

log = get_logger("03_train_fake")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", choices=["en", "ur", "both"], default="en")
    ap.add_argument("--backend", choices=["baseline", "transformer", "both"], default="baseline")
    ap.add_argument("--variants", choices=["text", "category", "both"], default="both")
    ap.add_argument("--category-source", choices=["true", "oof"], default=None,
                    help="categories used to TRAIN stage 2 (default: config fake_model.category_source)")
    ap.add_argument("--force", action="store_true", help="retrain even if a saved model exists")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = args.category_source or str(cfg["fake_model"].get("category_source", "true"))
    backends = ["baseline", "transformer"] if args.backend == "both" else [args.backend]
    variants = {"text": [False], "category": [True], "both": [False, True]}[args.variants]

    for lang in (["en", "ur"] if args.language == "both" else [args.language]):
        train, val, _ = (load_split(lang, s, cfg) for s in ("train", "val", "test"))
        warn_if_overlap(train, val, "val")
        train_cats = val_cats = None
        if True in variants:
            cat_model = load_category_model(category_model_dir(cfg, lang))
            val_cats, _ = predict_category(cat_model, val["text"])   # tune threshold the way inference works
            if source == "oof":
                log.info("[%s] computing out-of-fold categories for training...", lang)
                train_cats = out_of_fold_categories(train, lang, cfg)

        for backend in backends:
            for use_category in variants:
                name = variant_name(backend, use_category)
                out_dir = fake_model_dir(cfg, lang, backend, use_category)
                if fake_model_exists(out_dir) and not args.force:
                    log.info("[%s] %s already trained -> skipping (use --force to retrain)", lang, name)
                    continue

                log.info("[%s] training %s ...", lang, name)
                model = train_fake_model(
                    train, val, lang, use_category=use_category, backend=backend, config=cfg,
                    train_categories=train_cats if use_category else None,
                    val_categories=val_cats if use_category else None,
                    output_dir=out_dir,
                )
                save_fake_model(model, out_dir)
                if backend == "transformer":   # background sample for SHAP at explanation time
                    train.sample(min(100, len(train)), random_state=cfg["seed"])[["text", "category"]] \
                         .to_csv(out_dir / "shap_background.csv", index=False)
                save_json(model.val_metrics,
                          path_from(cfg, "results_dir") / "metrics" / f"{lang}_{name}_val.json")
                print_metrics(f"[{lang}] {name} - VALIDATION", model.val_metrics)

    log.info("Done. Next: python scripts/04_evaluate.py --language %s", args.language)


if __name__ == "__main__":
    main()
