import argparse
import shutil

import joblib
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    set_seed,
)

from baseline_model import evaluate_binary
from category_aware_model import combine_text_and_category_split
from config import FAKE_LABEL, GENUINE_LABEL, PROJECT_DIR
from data_loader import load_datasets
from result_cache import (
    create_cache_signature,
    dataset_fingerprint,
    load_cached_result,
    save_cached_result,
    save_result_artifacts,
)


class FakeReviewDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(value[idx])
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(
            int(self.labels[idx]),
            dtype=torch.long,
        )
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probabilities = torch.softmax(
        torch.tensor(logits),
        dim=1,
    ).numpy()[:, FAKE_LABEL]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
    }


def logits_to_predictions(logits):
    probabilities = torch.softmax(
        torch.tensor(logits),
        dim=1,
    ).numpy()[:, FAKE_LABEL]
    predictions = np.where(
        probabilities >= 0.5,
        FAKE_LABEL,
        GENUINE_LABEL,
    )
    return predictions, probabilities


def evaluate_transformer_test(y_true, predictions, probabilities):
    metrics = evaluate_binary(
        y_true,
        predictions,
        probabilities,
        "DISTILBERT - FINAL TEST RESULTS",
    )
    return metrics


def plot_transformer_confusion_matrix(y_true, predictions):
    from sklearn.metrics import ConfusionMatrixDisplay
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[GENUINE_LABEL, FAKE_LABEL],
        display_labels=["Genuine", "Fake"],
        cmap="Blues",
        ax=axis,
    )
    axis.set_title("DistilBERT - Test Confusion Matrix")
    figure.tight_layout()
    plt.show()


def predict_transformer_probabilities(
    model,
    tokenizer,
    review_texts,
    max_length,
    batch_size,
):
    encodings = tokenizer(
        review_texts,
        truncation=True,
        max_length=max_length,
    )
    dataset = FakeReviewDataset(
        encodings,
        np.full(len(review_texts), GENUINE_LABEL, dtype=np.int64),
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collator,
        pin_memory=use_cuda,
    )
    probabilities = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels")
            batch = {
                name: tensor.to(device, non_blocking=use_cuda)
                for name, tensor in batch.items()
            }
            logits = model(**batch).logits
            batch_probabilities = torch.softmax(logits, dim=1)[:, FAKE_LABEL]
            probabilities.extend(batch_probabilities.cpu().numpy())

    return np.asarray(probabilities)


def evaluate_model(y_true, predictions, probabilities):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1 Score": f1_score(y_true, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
    }


def build_model_comparison(
    en_test,
    transformer_predictions,
    transformer_probabilities,
):
    y_test = en_test["label"].astype(int).values
    tfidf_vectorizer = joblib.load(
        PROJECT_DIR / "english_tfidf_vectorizer.pkl"
    )
    baseline_model = joblib.load(
        PROJECT_DIR / "english_logistic_regression.pkl"
    )
    category_model = joblib.load(
        PROJECT_DIR / "english_category_model.pkl"
    )
    category_encoder = joblib.load(
        PROJECT_DIR / "english_category_encoder.pkl"
    )
    category_aware_model = joblib.load(
        PROJECT_DIR / "english_category_aware_model.pkl"
    )

    X_test_tfidf = tfidf_vectorizer.transform(
        en_test["review_text"].fillna("").astype(str)
    )
    baseline_probabilities = baseline_model.predict_proba(X_test_tfidf)[
        :, list(baseline_model.classes_).index(FAKE_LABEL)
    ]
    baseline_predictions = (baseline_probabilities >= 0.5).astype(int)

    test_categories = category_model.predict(X_test_tfidf)
    test_category_probabilities = category_model.predict_proba(X_test_tfidf)
    X_test_combined = combine_text_and_category_split(
        X_test_tfidf,
        test_categories,
        test_category_probabilities,
        category_encoder,
    )
    aware_probabilities = category_aware_model.predict_proba(
        X_test_combined
    )[:, list(category_aware_model.classes_).index(FAKE_LABEL)]
    aware_predictions = (aware_probabilities >= 0.5).astype(int)

    comparison = pd.DataFrame({
        "Model 1 - Text Only": evaluate_model(
            y_test,
            baseline_predictions,
            baseline_probabilities,
        ),
        "Model 3 - Category Aware": evaluate_model(
            y_test,
            aware_predictions,
            aware_probabilities,
        ),
        "Model 4 - DistilBERT": evaluate_model(
            y_test,
            transformer_predictions,
            transformer_probabilities,
        ),
    })
    print(comparison.round(4).to_string())
    return comparison


MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
MODEL_DIR = PROJECT_DIR / "final_distilbert_fake_review"
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
NUM_TRAIN_EPOCHS = 3
WEIGHT_DECAY = 0.01
SEED = 42


def train_transformer_model(
    model_name=MODEL_NAME,
    max_length=MAX_LENGTH,
    output_dir=None,
    force_retrain=False,
):
    free_disk_gb = shutil.disk_usage(PROJECT_DIR).free / (1024 ** 3)
    minimum_disk_gb = 4
    if free_disk_gb < minimum_disk_gb:
        raise RuntimeError(
            f"Not enough disk space to download and run DistilBERT. "
            f"Only {free_disk_gb:.2f} GB is available on C:, "
            f"but at least {minimum_disk_gb} GB is recommended. "
            "Free at least 4 GB, especially from the Windows cache or Downloads "
            "folder, then run the command again."
        )

    set_seed(SEED)
    en_train, en_val, en_test = load_datasets()
    data_hash = dataset_fingerprint([
        ("train", en_train),
        ("validation", en_val),
        ("test", en_test),
    ])
    settings = {
        "model_name": model_name,
        "max_length": max_length,
        "num_labels": 2,
        "learning_rate": LEARNING_RATE,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "fp16": torch.cuda.is_available(),
    }
    signature = create_cache_signature(
        data_hash,
        settings,
        [
            PROJECT_DIR / "transformer_model.py",
            PROJECT_DIR / "baseline_model.py",
            PROJECT_DIR / "data_loader.py",
            PROJECT_DIR / "config.py",
        ],
    )

    cached_result = None
    if force_retrain:
        print("Force retraining transformer.")
    elif (
        (MODEL_DIR / "config.json").is_file()
        and (MODEL_DIR / "tokenizer_config.json").is_file()
    ):
        cached_result = load_cached_result("transformer", signature)
    elif (PROJECT_DIR / "saved_results" / "transformer" / "cache.joblib").exists():
        print("Saved transformer model files are missing; training again.")

    if cached_result is not None:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR)
        )
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        predictions = cached_result["test_predictions"]
        probabilities = cached_result["test_probabilities"]
        validation_results = cached_result["validation_metrics"]
        test_metrics = cached_result["test_metrics"]

        print("SAVED VALIDATION RESULTS")
        print("------------------------")
        for metric, value in validation_results.items():
            if isinstance(value, (int, float)):
                print(f"{metric}: {value:.4f}")
        evaluate_transformer_test(
            en_test["label"].astype(int).values,
            predictions,
            probabilities,
        )
        plot_transformer_confusion_matrix(
            en_test["label"].astype(int).values,
            predictions,
        )
        predictions_frame = _transformer_predictions_frame(
            en_test,
            predictions,
            probabilities,
        )
        save_result_artifacts(
            "transformer",
            {"validation": validation_results, "test": test_metrics},
            predictions_frame,
        )
        return {
            "trainer": None,
            "model": model,
            "tokenizer": tokenizer,
            "en_test": en_test,
            "test_predictions": predictions,
            "test_probabilities": probabilities,
            "model_dir": MODEL_DIR,
            "validation_metrics": validation_results,
            "test_metrics": test_metrics,
        }

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={
            GENUINE_LABEL: "Genuine",
            1: "Fake",
        },
        label2id={
            "Genuine": GENUINE_LABEL,
            "Fake": 1,
        },
    )

    train_encodings = tokenizer(
        en_train["review_text"].fillna("").astype(str).tolist(),
        truncation=True,
        max_length=max_length,
    )
    val_encodings = tokenizer(
        en_val["review_text"].fillna("").astype(str).tolist(),
        truncation=True,
        max_length=max_length,
    )
    test_encodings = tokenizer(
        en_test["review_text"].fillna("").astype(str).tolist(),
        truncation=True,
        max_length=max_length,
    )

    train_dataset = FakeReviewDataset(
        train_encodings,
        en_train["label"].astype(int),
    )
    val_dataset = FakeReviewDataset(
        val_encodings,
        en_val["label"].astype(int),
    )
    test_dataset = FakeReviewDataset(
        test_encodings,
        en_test["label"].astype(int),
    )

    TrainingArguments = transformers.TrainingArguments
    checkpoint_dir = output_dir or PROJECT_DIR / "distilbert_fake_review"
    try:
        training_args = TrainingArguments(
            output_dir=str(checkpoint_dir),
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=TRAIN_BATCH_SIZE,
            per_device_eval_batch_size=EVAL_BATCH_SIZE,
            num_train_epochs=NUM_TRAIN_EPOCHS,
            weight_decay=WEIGHT_DECAY,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            fp16=settings["fp16"],
            logging_steps=100,
            save_total_limit=1,
            report_to="none",
            seed=SEED,
        )
    except TypeError:
        training_args = TrainingArguments(
            output_dir=str(checkpoint_dir),
            evaluation_strategy="epoch",
            save_strategy="epoch",
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=TRAIN_BATCH_SIZE,
            per_device_eval_batch_size=EVAL_BATCH_SIZE,
            num_train_epochs=NUM_TRAIN_EPOCHS,
            weight_decay=WEIGHT_DECAY,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            fp16=settings["fp16"],
            logging_steps=100,
            save_total_limit=1,
            report_to="none",
            seed=SEED,
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting DistilBERT fine-tuning...")
    trainer.train()

    best_checkpoint = trainer.state.best_model_checkpoint
    if best_checkpoint is None:
        raise RuntimeError(
            "DistilBERT training completed without selecting a best checkpoint."
        )
    best_metric = trainer.state.best_metric
    print("Selected best checkpoint:", best_checkpoint)
    if best_metric is not None:
        print(f"Best validation F1: {best_metric:.4f}")

    print("BEST VALIDATION RESULTS")
    print("------------------------")
    val_results = trainer.evaluate()
    for metric, value in val_results.items():
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")

    test_output = trainer.predict(test_dataset)
    predictions, probabilities = logits_to_predictions(test_output.predictions)
    y_test = en_test["label"].astype(int).values
    test_metrics = evaluate_transformer_test(
        y_test,
        predictions,
        probabilities,
    )
    plot_transformer_confusion_matrix(y_test, predictions)

    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    print("Best DistilBERT model weights saved to:", MODEL_DIR)

    predictions_frame = _transformer_predictions_frame(
        en_test,
        predictions,
        probabilities,
    )
    saved_results = {
        "test_predictions": predictions,
        "test_probabilities": probabilities,
        "validation_metrics": val_results,
        "test_metrics": test_metrics,
    }
    save_cached_result("transformer", signature, saved_results)
    save_result_artifacts(
        "transformer",
        {"validation": val_results, "test": test_metrics},
        predictions_frame,
    )

    return {
        "trainer": trainer,
        "model": trainer.model,
        "tokenizer": tokenizer,
        "en_test": en_test,
        "test_predictions": predictions,
        "test_probabilities": probabilities,
        "model_dir": MODEL_DIR,
        "best_checkpoint": best_checkpoint,
        "validation_metrics": val_results,
        "test_metrics": test_metrics,
    }


def _transformer_predictions_frame(en_test, predictions, probabilities):
    return pd.DataFrame({
        "review_text": en_test["review_text"].fillna("").astype(str),
        "true_label": en_test["label"].astype(int).map({
            GENUINE_LABEL: "Genuine",
            FAKE_LABEL: "Fake",
        }).values,
        "predicted_label": pd.Series(predictions).map({
            GENUINE_LABEL: "Genuine",
            FAKE_LABEL: "Fake",
        }).values,
        "fake_probability": probabilities,
    })


def main():
    parser = argparse.ArgumentParser(
        description="Train or reuse the fine-tuned transformer model."
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--reuse",
        dest="force_retrain",
        action="store_false",
        default=False,
        help="Reuse saved transformer results when data/settings match (default)",
    )
    cache_group.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore saved transformer results and train again",
    )
    args = parser.parse_args()
    train_transformer_model(force_retrain=args.force_retrain)


if __name__ == "__main__":
    main()
