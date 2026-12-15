"""Segmentation metrics from a confusion matrix indexed by class id (classes.py, upstream numbering).

Labels are class ids 1..K, or BACKGROUND (0, no label), which is left out. Predictions are any uint8:
an id 1..K is that class; BACKGROUND, NO_DATA or any other value means "no class" and is an error.
The confusion matrix has shape (K+1, K+1), rows = true, columns = predicted: row 0 stays empty, and
column 0 holds every labelled pixel predicted as no class.

Metric names follow the conventions shared by the case studies. `precision`, `recall`, `f1_macro` and `iou` are macro averages
over the classes with true pixels in the evaluated pixels; a class the model never learnt (absent from
the train years) is one of them when it occurs, and scores 0. An excluded class never occurs.
"""
import numpy as np
import pandas as pd

from classes import BACKGROUND


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """(K+1, K+1) int64 counts by class id, K = n_classes; rows = true, columns = predicted (0 = no class).

    y_true, y_pred: uint8 arrays of the same shape. Pixels with y_true == BACKGROUND are skipped.
    """
    k = n_classes
    t, p = np.asarray(y_true).ravel().astype(np.int64), np.asarray(y_pred).ravel().astype(np.int64)
    assert t.shape == p.shape, f"shape mismatch {t.shape} vs {p.shape}"
    keep = t != BACKGROUND
    t, p = t[keep], p[keep]
    assert (t <= k).all(), "y_true holds ids above n_classes"
    p = np.where(p <= k, p, BACKGROUND)                 # NO_DATA and unknown ids: no class
    return np.bincount(t * (k + 1) + p, minlength=(k + 1) ** 2).reshape(k + 1, k + 1)


def per_class_scores(cm: np.ndarray) -> pd.DataFrame:
    """One row per class id 1..K: tp, fp, fn, support (true pixels) and precision, recall, f1, iou.

    A score whose denominator is 0 is 0. Counts are kept so that any subset of classes
    (e.g. crop classes only) can be re-aggregated later from the saved table.
    """
    tp = np.diag(cm)[1:].astype(np.float64)
    support = cm[1:].sum(axis=1).astype(np.float64)
    fp = cm[:, 1:].sum(axis=0) - tp
    fn = support - tp                                    # includes pixels predicted as no class

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    return pd.DataFrame({
        "class_id": np.arange(1, cm.shape[0]), "tp": tp, "fp": fp, "fn": fn, "support": support,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(tp, tp + fp + fn),
    })


def summarize(cm: np.ndarray) -> dict[str, float]:
    """overall_accuracy over all labelled pixels and the macro precision / recall / f1_macro / iou over
    the classes with true pixels (module docstring)."""
    per = per_class_scores(cm)
    present = per.support > 0
    out = {"overall_accuracy": float(np.trace(cm[1:, 1:]) / cm.sum())}
    for name, col in (("precision", "precision"), ("recall", "recall"), ("f1_macro", "f1"), ("iou", "iou")):
        out[name] = float(per.loc[present, col].mean())
    return out
