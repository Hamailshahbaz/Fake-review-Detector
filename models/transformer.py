"""Fine-tune / run a Hugging Face transformer (DistilBERT, XLM-R, ...) for fake-review scoring.

Category-awareness: when categories are given, each example is encoded as a text PAIR
(category, review) so the model sees the category next to the text.
Imported lazily by fake_model.py, so the baseline works without torch installed.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    Trainer, TrainingArguments, set_seed,
)

from src.utils import FAKE_LABEL, GENUINE_LABEL

_LOADED: dict[str, tuple] = {}  # model_dir -> (tokenizer, model, device)


class _Encoded(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings, self.labels = encodings, labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


def _encode(tokenizer, texts, categories, max_length):
    texts = [str(t) for t in texts]
    if categories is None:
        return tokenizer(texts, truncation=True, max_length=max_length)
    return tokenizer([str(c) for c in categories], texts,
                     truncation="only_second", max_length=max_length)


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = softmax(logits, axis=1)[:, FAKE_LABEL]
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan"),
    }


def train_transformer(train_texts, train_labels, val_texts, val_labels, model_name, tcfg,
                      output_dir, seed=42, train_categories=None, val_categories=None):
    """Fine-tune and save the BEST epoch (by validation F1) to `output_dir`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = output_dir / "_checkpoints"
    set_seed(seed)
    _LOADED.pop(str(output_dir), None)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2,
        id2label={GENUINE_LABEL: "genuine", FAKE_LABEL: "fake"},
        label2id={"genuine": GENUINE_LABEL, "fake": FAKE_LABEL},
    )
    max_length = tcfg["max_length"]
    train_ds = _Encoded(_encode(tokenizer, train_texts, train_categories, max_length), list(train_labels))
    val_ds = _Encoded(_encode(tokenizer, val_texts, val_categories, max_length), list(val_labels))

    kwargs = dict(
        output_dir=str(checkpoints),
        save_strategy="epoch",
        learning_rate=float(tcfg["learning_rate"]),
        per_device_train_batch_size=tcfg["train_batch_size"],
        per_device_eval_batch_size=tcfg["eval_batch_size"],
        num_train_epochs=tcfg["epochs"],
        weight_decay=tcfg["weight_decay"],
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        save_total_limit=1,
        report_to="none",
        seed=seed,
    )
    try:
        args = TrainingArguments(eval_strategy="epoch", **kwargs)
    except TypeError:  # older transformers
        args = TrainingArguments(evaluation_strategy="epoch", **kwargs)

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=_compute_metrics)
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    best = trainer.state.best_metric
    shutil.rmtree(checkpoints, ignore_errors=True)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"best_val_f1": best}


def _load(model_dir):
    key = str(model_dir)
    if key not in _LOADED:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(key)
        model = AutoModelForSequenceClassification.from_pretrained(key).to(device).eval()
        _LOADED[key] = (tokenizer, model, device)
    return _LOADED[key]


def predict_transformer(model_dir, texts, categories=None, max_length=256, batch_size=32):
    """P(fake) for every text (numpy array)."""
    tokenizer, model, device = _load(model_dir)
    ds = _Encoded(_encode(tokenizer, list(texts), None if categories is None else list(categories), max_length))
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=DataCollatorWithPadding(tokenizer))
    out = []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out.append(torch.softmax(model(**batch).logits, dim=1)[:, FAKE_LABEL].cpu().numpy())
    return np.concatenate(out) if out else np.array([])
