"""Generate compact plots from saved English model evaluation artifacts."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import PROJECT_DIR

RESULTS_DIR = PROJECT_DIR / "saved_results"
FIGURES_DIR = RESULTS_DIR / "figures"


def _read_metrics(model_name):
    metrics_path = RESULTS_DIR / model_name / "metrics.json"
    if not metrics_path.is_file():
        return None
    with metrics_path.open("r", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def generate_result_figures(
    model_names,
    comparison=None,
    include_category_metrics=False,
):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures = []

    if comparison is not None and not comparison.empty:
        figure, axis = plt.subplots(figsize=(9, 5))
        comparison.plot(kind="bar", ax=axis)
        axis.set_ylabel("Score")
        axis.set_title("English Model Comparison")
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=0)
        figure.tight_layout()
        path = FIGURES_DIR / "model_comparison.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        figures.append(path)

    metric_rows = []
    for model_name in model_names:
        metrics = _read_metrics(model_name)
        if not metrics:
            continue
        for split in ("validation", "test"):
            split_metrics = metrics.get(split)
            if not isinstance(split_metrics, dict):
                continue
            for metric, value in split_metrics.items():
                if isinstance(value, (int, float)):
                    metric_rows.append({
                        "Model": model_name,
                        "Split": split,
                        "Metric": metric,
                        "Score": value,
                    })

    if metric_rows:
        frame = pd.DataFrame(metric_rows)
        frame["Metric"] = frame["Split"].str.title() + " " + frame["Metric"]
        figure, axis = plt.subplots(figsize=(10, 5))
        frame.pivot(
            index="Metric",
            columns="Model",
            values="Score",
        ).plot(kind="bar", ax=axis, alpha=0.8)
        axis.set_ylabel("Score")
        axis.set_title("English Validation and Test Metrics")
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        path = FIGURES_DIR / "model_metrics.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        figures.append(path)

    if include_category_metrics:
        category_metrics = _read_metrics("category")
        validation = (
            category_metrics.get("validation", {})
            if category_metrics
            else {}
        )
        values = {
            name: value
            for name, value in validation.items()
            if isinstance(value, (int, float))
        }
        if values:
            figure, axis = plt.subplots(figsize=(6, 4))
            axis.bar(values.keys(), values.values())
            axis.set_ylim(0, 1)
            axis.set_ylabel("Score")
            axis.set_title("English Category Classifier Validation")
            figure.tight_layout()
            path = FIGURES_DIR / "category_metrics.png"
            figure.savefig(path, dpi=150)
            plt.close(figure)
            figures.append(path)

    return figures
