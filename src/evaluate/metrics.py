"""Core metrics.  (Owner: Member C)

TODO:
- compute_metrics(y_true, y_score, threshold) -> dict with accuracy, precision, recall,
  F1, ROC-AUC.
- plot_confusion_matrix(y_true, y_pred, path) and plot_roc(y_true, y_score, path)
  -> save images into results/figures/.
- category_metrics(y_true, y_pred) : accuracy + macro-F1 for Stage 1.
- save every run with save_json() into results/metrics/ (model, language, seed, scores).
F1 and ROC-AUC matter more than accuracy (fake reviews may be a minority in real life).
"""


def compute_metrics(y_true, y_score, threshold=0.5):
    raise NotImplementedError


def plot_confusion_matrix(y_true, y_pred, path):
    raise NotImplementedError


def plot_roc(y_true, y_score, path):
    raise NotImplementedError


def category_metrics(y_true, y_pred):
    raise NotImplementedError
