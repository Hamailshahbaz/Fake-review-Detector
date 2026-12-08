import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    CLASSIFICATION_THRESHOLD,
    FAKE_LABEL,
    GENUINE_LABEL,
    PROJECT_DIR,
)


def evaluate_binary(y_true, y_pred, probabilities, title):
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true,
            y_pred,
            pos_label=FAKE_LABEL,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            pos_label=FAKE_LABEL,
            zero_division=0,
        ),
        "F1 Score": f1_score(y_true, y_pred, pos_label=FAKE_LABEL),
        "ROC-AUC": roc_auc_score(
            (y_true == FAKE_LABEL).astype(int),
            probabilities,
        ),
    }

    print(title)
    print("-" * len(title))
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print()
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[GENUINE_LABEL, FAKE_LABEL],
            target_names=["Genuine", "Fake"],
            zero_division=0,
        )
    )
    return metrics


def plot_confusion_matrix(y_true, y_pred, title):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[GENUINE_LABEL, FAKE_LABEL],
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Genuine", "Fake"],
        yticklabels=["Genuine", "Fake"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def select_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
        pos_label=FAKE_LABEL,
    )
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], np.finfo(float).eps)
    )
    best_score = f1_scores.max()
    best_indices = np.flatnonzero(np.isclose(f1_scores, best_score))
    best_index = min(
        best_indices,
        key=lambda index: abs(thresholds[index] - 0.5),
    )
    return float(thresholds[best_index])


def apply_threshold(probabilities, threshold):
    return np.where(
        np.asarray(probabilities) >= threshold,
        FAKE_LABEL,
        GENUINE_LABEL,
    )


def train_baseline_model(X_train_tfidf, y_train):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)
    return model


def predict_fake_probabilities(model, features):
    fake_index = list(model.classes_).index(FAKE_LABEL)
    probabilities = model.predict_proba(features)[:, fake_index]
    predictions = np.where(
        probabilities >= CLASSIFICATION_THRESHOLD,
        FAKE_LABEL,
        GENUINE_LABEL,
    )
    return predictions, probabilities


def run_baseline_model(X_train_tfidf, y_train, X_val_tfidf, y_val,
                       X_test_tfidf, y_test, model_path=None):
    model = train_baseline_model(X_train_tfidf, y_train)

    val_predictions, val_probabilities = predict_fake_probabilities(
        model, X_val_tfidf
    )
    val_metrics = evaluate_binary(
        y_val,
        val_predictions,
        val_probabilities,
        "BASELINE MODEL - VALIDATION RESULTS",
    )

    test_predictions, test_probabilities = predict_fake_probabilities(
        model, X_test_tfidf
    )
    test_metrics = evaluate_binary(
        y_test,
        test_predictions,
        test_probabilities,
        "BASELINE MODEL - FINAL TEST RESULTS",
    )

    joblib.dump(
        model,
        model_path or PROJECT_DIR / "english_logistic_regression.pkl",
    )
    return model, val_predictions, val_probabilities, test_predictions, test_probabilities, val_metrics, test_metrics

