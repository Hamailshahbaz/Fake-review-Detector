"""Train the existing review models on the synthetic Roman Urdu splits."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))

from baseline_model import (  # noqa: E402
    apply_threshold,
    evaluate_binary,
    run_baseline_model,
    select_f1_threshold,
)
from category_aware_model import (  # noqa: E402
    combine_text_and_category_features,
    run_category_aware_model,
)
from category_model import run_category_model  # noqa: E402
from config import FAKE_LABEL, GENUINE_LABEL  # noqa: E402

PROJECT_ROOT = MODEL_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_DIR = PROJECT_ROOT / "models" / "roman_urdu"
TFIDF_SETTINGS = {
    "lowercase": True,
    "strip_accents": "unicode",
    "ngram_range": (1, 2),
    "max_features": 100000,
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
}
MODEL_SETTINGS = {
    "baseline": {"model": "LogisticRegression", "max_iter": 1000, "seed": 42},
    "category": {"model": "LogisticRegression", "max_iter": 2000, "seed": 42},
    "category-aware": {
        "model": "LogisticRegression",
        "max_iter": 1000,
        "seed": 42,
    },
    "transformer": {
        "model": "xlm-roberta-base",
        "max_length": 256,
        "batch_size": 16,
        "learning_rate": 2e-5,
        "epochs": 3,
        "seed": 42,
    },
}


def load_roman_urdu_datasets(data_dir=DATA_DIR):
    """Load and validate the pre-split Roman Urdu CSV datasets."""
    datasets = {}
    for split in ("train", "val", "test"):
        path = Path(data_dir) / f"ru_{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Roman Urdu {split} split not found: {path}")
        frame = pd.read_csv(path)
        required_columns = {"review_text", "category", "label"}
        missing_columns = required_columns.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{path} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        if frame.empty:
            raise ValueError(f"Roman Urdu {split} split is empty: {path}")
        if frame[list(required_columns)].isna().any().any():
            raise ValueError(f"Roman Urdu {split} split contains missing values.")

        labels = pd.to_numeric(frame["label"], errors="raise")
        if not labels.isin([GENUINE_LABEL, FAKE_LABEL]).all():
            raise ValueError(
                f"{path} labels must be {GENUINE_LABEL} (genuine) or "
                f"{FAKE_LABEL} (fake)."
            )
        frame = frame.copy()
        frame["review_text"] = frame["review_text"].astype(str)
        frame["category"] = frame["category"].astype(str)
        frame["label"] = labels.astype(int)
        datasets[split] = frame
    return datasets


def _prediction_frame(frame, predictions, probabilities=None):
    result = pd.DataFrame({
        "review_text": frame["review_text"].values,
        "true_label": frame["label"].map({
            GENUINE_LABEL: "Genuine",
            FAKE_LABEL: "Fake",
        }).values,
        "predicted_label": pd.Series(predictions).map({
            GENUINE_LABEL: "Genuine",
            FAKE_LABEL: "Fake",
        }).values,
    })
    if probabilities is not None:
        result["fake_probability"] = probabilities
    return result


def _save_metrics(metrics):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for model_name, model_metrics in metrics.items():
        metrics_path = OUTPUT_DIR / f"{model_name.replace('-', '_')}_metrics.json"
        with metrics_path.open("w", encoding="utf-8") as output:
            json.dump(model_metrics, output, indent=2)
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2)


def _build_model_comparisons(metrics):
    models = {
        "Model 1 - Text Only": metrics["baseline"]["test"],
        "Model 3 - Category Aware": metrics["category-aware"]["test"],
        "Model 4 - XLM-R": metrics["transformer"]["test"],
    }
    model_comparison = pd.DataFrame(models)
    text_category_comparison = pd.DataFrame({
        "Text Only": metrics["baseline"]["test"],
        "Text + Category": metrics["category-aware"]["test"],
    })
    return model_comparison, text_category_comparison


def _dataset_fingerprint(data):
    digest = hashlib.sha256()
    for split in ("train", "val", "test"):
        digest.update(split.encode("utf-8"))
        digest.update(
            pd.util.hash_pandas_object(data[split], index=True)
            .to_numpy()
            .tobytes()
        )
    return digest.hexdigest()


def _cache_signature(data_hash, name, settings):
    digest = hashlib.sha256()
    digest.update(data_hash.encode("utf-8"))
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    source_files = [
        Path(__file__),
        MODEL_DIR / "baseline_model.py",
        MODEL_DIR / "category_model.py",
        MODEL_DIR / "category_aware_model.py",
    ]
    for source in source_files:
        if source.is_file():
            digest.update(source.name.encode("utf-8"))
            digest.update(source.read_bytes())
    return f"{name}-{digest.hexdigest()}"


def _load_cached_result(name, signature, force_retrain):
    if force_retrain:
        return None
    cache_path = OUTPUT_DIR / "cache" / f"{name}.joblib"
    if not cache_path.is_file():
        return None
    cached = joblib.load(cache_path)
    if cached.get("signature") != signature:
        return None
    print(f"Reusing saved Roman Urdu {name} model.")
    return cached["result"]


def _save_cached_result(name, signature, result):
    cache_dir = OUTPUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"signature": signature, "result": result},
        cache_dir / f"{name}.joblib",
    )


def _save_transformer_state_dict(model_dir, model=None):
    import torch

    if model is None:
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir)
        )
    weights_path = model_dir / "model.pth"
    torch.save(model.state_dict(), weights_path)
    print(f"PyTorch state dict saved to: {weights_path}")


def _get_tfidf_features(data, data_hash, force_retrain):
    signature = _cache_signature(
        data_hash,
        "tfidf",
        {"settings": TFIDF_SETTINGS},
    )
    vectorizer_path = OUTPUT_DIR / "tfidf_vectorizer.joblib"
    cache_path = OUTPUT_DIR / "cache" / "tfidf_vectorizer.joblib"
    vectorizer = None
    if not force_retrain and cache_path.is_file():
        cached = joblib.load(cache_path)
        if cached.get("signature") == signature:
            vectorizer = cached["vectorizer"]
            print("Reusing saved Roman Urdu TF-IDF vectorizer.")

    if vectorizer is None:
        vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
        vectorizer.fit(data["train"]["review_text"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"signature": signature, "vectorizer": vectorizer},
            cache_path,
        )
        joblib.dump(vectorizer, vectorizer_path)

    return (
        vectorizer.transform(data["train"]["review_text"]),
        vectorizer.transform(data["val"]["review_text"]),
        vectorizer.transform(data["test"]["review_text"]),
    )


def _tune_binary_model(result, val_labels, test_labels, name):
    threshold = select_f1_threshold(val_labels, result[2])
    val_predictions = apply_threshold(result[2], threshold)
    test_predictions = apply_threshold(result[4], threshold)
    val_metrics = evaluate_binary(
        val_labels,
        val_predictions,
        result[2],
        f"{name} - VALIDATION (F1-TUNED)",
    )
    test_metrics = evaluate_binary(
        test_labels,
        test_predictions,
        result[4],
        f"{name} - TEST (F1-TUNED)",
    )
    return threshold, val_predictions, test_predictions, val_metrics, test_metrics


def _train_transformer(data, output_dir, data_hash, force_retrain):
    settings = MODEL_SETTINGS["transformer"]
    signature = _cache_signature(data_hash, "transformer", settings)
    model_dir = output_dir / "transformer"
    cache_path = output_dir / "cache" / "transformer.joblib"

    if (
        not force_retrain
        and (model_dir / "config.json").is_file()
        and (model_dir / "tokenizer_config.json").is_file()
        and cache_path.is_file()
    ):
        cached = joblib.load(cache_path)
        if cached.get("signature") == signature:
            print("Reusing saved best Roman Urdu XLM-R checkpoint.")
            if not (model_dir / "model.pth").is_file():
                _save_transformer_state_dict(model_dir)
            threshold = cached["decision_threshold"]
            val_probabilities = cached["validation_probabilities"]
            test_probabilities = cached["test_probabilities"]
            val_predictions = apply_threshold(val_probabilities, threshold)
            test_predictions = apply_threshold(test_probabilities, threshold)
            _prediction_frame(
                data["test"],
                test_predictions,
                test_probabilities,
            ).to_csv(output_dir / "transformer_test_predictions.csv", index=False)
            return {
                "validation": cached["validation_metrics"],
                "test": cached["test_metrics"],
                "decision_threshold": threshold,
                "model": str(model_dir),
            }

    import torch
    import transformers
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        set_seed,
    )

    class ReviewDataset(Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = np.asarray(labels, dtype=np.int64)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {
                name: torch.tensor(values[index])
                for name, values in self.encodings.items()
            }
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
            return item

    model_name = settings["model"]
    max_length = settings["max_length"]
    batch_size = settings["batch_size"]
    seed = settings["seed"]
    set_seed(seed)
    train, val, test = (data[key] for key in ("train", "val", "test"))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={GENUINE_LABEL: "Genuine", FAKE_LABEL: "Fake"},
        label2id={"Genuine": GENUINE_LABEL, "Fake": FAKE_LABEL},
    )

    def dataset(frame):
        encodings = tokenizer(
            frame["review_text"].tolist(),
            truncation=True,
            max_length=max_length,
        )
        return ReviewDataset(encodings, frame["label"])

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probabilities = torch.softmax(
            torch.tensor(logits),
            dim=1,
        ).numpy()[:, FAKE_LABEL]
        predictions = (probabilities >= 0.5).astype(int)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions, zero_division=0),
        }

    use_cuda = torch.cuda.is_available()
    try:
        training_args = transformers.TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=3,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            fp16=use_cuda,
            save_total_limit=1,
            report_to="none",
            seed=seed,
        )
    except TypeError:
        training_args = transformers.TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            evaluation_strategy="epoch",
            save_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=3,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            fp16=use_cuda,
            save_total_limit=1,
            report_to="none",
            seed=seed,
        )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset(train),
        eval_dataset=dataset(val),
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError(
            "XLM-R training completed without selecting a validation checkpoint."
        )

    def probabilities(frame):
        logits = trainer.predict(dataset(frame)).predictions
        return torch.softmax(torch.tensor(logits), dim=1).numpy()[:, FAKE_LABEL]

    val_probabilities = probabilities(val)
    test_probabilities = probabilities(test)
    threshold = select_f1_threshold(val["label"], val_probabilities)
    val_predictions = apply_threshold(val_probabilities, threshold)
    test_predictions = apply_threshold(test_probabilities, threshold)
    val_metrics = evaluate_binary(
        val["label"],
        val_predictions,
        val_probabilities,
        "XLM-R - VALIDATION (F1-TUNED)",
    )
    test_metrics = evaluate_binary(
        test["label"],
        test_predictions,
        test_probabilities,
        "XLM-R - TEST (F1-TUNED)",
    )
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    _save_transformer_state_dict(model_dir, trainer.model)
    _prediction_frame(test, test_predictions, test_probabilities).to_csv(
        output_dir / "transformer_test_predictions.csv",
        index=False,
    )
    result = {
        "validation": val_metrics,
        "test": test_metrics,
        "decision_threshold": threshold,
        "model": str(model_dir),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "signature": signature,
            "decision_threshold": threshold,
            "validation_probabilities": val_probabilities,
            "test_probabilities": test_probabilities,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        cache_path,
    )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Train fake-review models on the synthetic Roman Urdu splits."
    )
    parser.add_argument(
        "--model",
        choices=["baseline", "category", "category-aware", "transformer", "all"],
        default="all",
        help="Model to train (default: all; transformer fine-tunes XLM-R).",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore saved Roman Urdu models and train the selected model(s) again.",
    )
    args = parser.parse_args()
    data = load_roman_urdu_datasets()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, frame in data.items():
        print(f"Roman Urdu {split}: {frame.shape}")
    data_hash = _dataset_fingerprint(data)

    metrics = {}
    category_result = None

    if args.model in ("baseline", "category", "category-aware", "all"):
        X_train, X_val, X_test = _get_tfidf_features(
            data,
            data_hash,
            args.force_retrain,
        )

    if args.model == "baseline" or args.model == "all":
        signature = _cache_signature(
            data_hash,
            "baseline",
            {"model": MODEL_SETTINGS["baseline"], "tfidf": TFIDF_SETTINGS},
        )
        baseline_result = _load_cached_result(
            "baseline",
            signature,
            args.force_retrain,
        )
        if baseline_result is None:
            baseline_result = run_baseline_model(
                X_train,
                data["train"]["label"],
                X_val,
                data["val"]["label"],
                X_test,
                data["test"]["label"],
                model_path=OUTPUT_DIR / "baseline_model.joblib",
            )
            _save_cached_result("baseline", signature, baseline_result)
        else:
            joblib.dump(
                baseline_result[0],
                OUTPUT_DIR / "baseline_model.joblib",
            )
        threshold, _, test_pred, val_metrics, test_metrics = (
            _tune_binary_model(
                baseline_result,
                data["val"]["label"],
                data["test"]["label"],
                "Roman Urdu baseline",
            )
        )
        metrics["baseline"] = {
            "validation": val_metrics,
            "test": test_metrics,
            "decision_threshold": threshold,
        }
        _prediction_frame(
            data["test"], test_pred, baseline_result[4]
        ).to_csv(OUTPUT_DIR / "baseline_test_predictions.csv", index=False)

    if args.model in ("category", "category-aware", "all"):
        signature = _cache_signature(
            data_hash,
            "category",
            {"model": MODEL_SETTINGS["category"], "tfidf": TFIDF_SETTINGS},
        )
        category_result = _load_cached_result(
            "category",
            signature,
            args.force_retrain,
        )
        if category_result is None:
            category_result = run_category_model(
                X_train,
                data["train"]["category"],
                X_val,
                data["val"]["category"],
                X_test,
                model_path=OUTPUT_DIR / "category_model.joblib",
            )
            _save_cached_result("category", signature, category_result)
        else:
            joblib.dump(
                category_result[0],
                OUTPUT_DIR / "category_model.joblib",
            )
        category_metrics = {
            "validation": category_result[4]["validation"],
            "train_oof": category_result[4]["train_oof"],
            "test": {
                "Accuracy": accuracy_score(
                    data["test"]["category"],
                    category_result[3],
                ),
                "Macro F1": f1_score(
                    data["test"]["category"],
                    category_result[3],
                    average="macro",
                ),
            },
        }
        print(
            "CATEGORY MODEL - TEST RESULTS: "
            f"accuracy={category_metrics['test']['Accuracy']:.4f}, "
            f"macro F1={category_metrics['test']['Macro F1']:.4f}"
        )
        metrics["category"] = category_metrics
        pd.DataFrame({
            "review_text": data["test"]["review_text"].values,
            "true_category": data["test"]["category"].values,
            "predicted_category": category_result[3],
        }).to_csv(OUTPUT_DIR / "category_test_predictions.csv", index=False)

    if args.model in ("category-aware", "all"):
        if category_result is None:
            raise RuntimeError("The category model is required for category-aware training.")
        encoder, X_train_combined, X_val_combined, X_test_combined = (
            combine_text_and_category_features(
                X_train,
                X_val,
                X_test,
                category_result[1],
                category_result[2],
                category_result[3],
                category_result[5],
                category_result[6],
                category_result[7],
                category_result[0].classes_,
            )
        )
        encoder_path = OUTPUT_DIR / "category_encoder.joblib"
        joblib.dump(encoder, encoder_path)
        signature = _cache_signature(
            data_hash,
            "category-aware",
            {"model": MODEL_SETTINGS["category-aware"], "tfidf": TFIDF_SETTINGS},
        )
        aware_result = _load_cached_result(
            "category-aware",
            signature,
            args.force_retrain,
        )
        if aware_result is None:
            aware_result = run_category_aware_model(
                X_train_combined,
                data["train"]["label"],
                X_val_combined,
                data["val"]["label"],
                X_test_combined,
                data["test"]["label"],
                model_path=OUTPUT_DIR / "category_aware_model.joblib",
            )
            _save_cached_result("category-aware", signature, aware_result)
        else:
            joblib.dump(
                aware_result[0],
                OUTPUT_DIR / "category_aware_model.joblib",
            )
        threshold, _, test_pred, val_metrics, test_metrics = _tune_binary_model(
            aware_result,
            data["val"]["label"],
            data["test"]["label"],
            "Roman Urdu category-aware",
        )
        metrics["category-aware"] = {
            "validation": val_metrics,
            "test": test_metrics,
            "decision_threshold": threshold,
        }
        aware_frame = _prediction_frame(
            data["test"], test_pred, aware_result[4]
        )
        aware_frame.insert(1, "true_category", data["test"]["category"].values)
        aware_frame.insert(2, "predicted_category", category_result[3])
        aware_frame.to_csv(
            OUTPUT_DIR / "category_aware_test_predictions.csv",
            index=False,
        )

    if args.model in ("transformer", "all"):
        metrics["transformer"] = _train_transformer(
            data,
            OUTPUT_DIR,
            data_hash,
            args.force_retrain,
        )

    comparison_models = {"baseline", "category-aware", "transformer"}
    if comparison_models.issubset(metrics):
        model_comparison, text_category_comparison = (
            _build_model_comparisons(metrics)
        )
        print("\nROMAN URDU TEST-SET MODEL COMPARISON")
        print(model_comparison.round(4).to_string())
        print("\nROMAN URDU TEXT-ONLY VS CATEGORY-AWARE")
        print(
            text_category_comparison.round(6)
            .rename_axis("Metric")
            .reset_index()
            .to_string(index=False)
        )
        model_comparison.rename_axis("Metric").reset_index().to_csv(
            OUTPUT_DIR / "model_comparison.csv",
            index=False,
        )
        text_category_comparison.rename_axis("Metric").reset_index().to_csv(
            OUTPUT_DIR / "text_only_vs_category_aware.csv",
            index=False,
        )

    _save_metrics(metrics)
    print(f"Roman Urdu models and results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
