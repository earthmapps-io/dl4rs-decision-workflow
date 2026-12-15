"""Confusion matrix and per-class scores used by src/bootstrap.py (scripts/paired_bootstrap.py).

Taken over from an earlier version of the Crop-FM code with its class ids 0..K-1 and the two special
values UNSEEN_INDEX and IGNORE_INDEX below, not upstream's ids with background 0: `to_bootstrap_ids`
translates ours so that the scores equal those of src/metrics/scores.py (metrics.csv), as fractions
instead of %.

Labels are class ids 0..K-1 plus UNSEEN_INDEX (labelled, class in no train year) and
IGNORE_INDEX (no label, excluded). Predictions are ids 0..K-1; any other value means "no
prediction" and is an error. The confusion matrix therefore has shape (K+1, K+1): row K holds all
pixels of unseen classes, column K all pixels without a prediction.
"""
import numpy as np
import pandas as pd

UNSEEN_INDEX = 254  # labelled with a class that occurs in no train year (always an error)
IGNORE_INDEX = 255  # no label: left out
BACKGROUND = 0  # upstream's class id of background (src/metrics/scores.py)


def to_bootstrap_ids(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Our labels and predictions (upstream's ids, 0 = background) -> ids 0..K-1 of this module, K = 21.

    As src/metrics/scores.py, background is not scored and a crop pixel predicted as background is left
    out (both become IGNORE_INDEX); every other id moves down by one (Spring Cereals 1 -> 0).
    """
    leave_out = (y_true == BACKGROUND) | (y_pred == BACKGROUND)
    return np.where(leave_out, IGNORE_INDEX, y_true - 1).astype(np.uint8), np.where(leave_out, 0, y_pred - 1).astype(np.uint8)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """(K+1, K+1) int64 counts; rows = true (K = unseen class), columns = predicted (K = none).

    y_true, y_pred: uint8 arrays of the same shape. Pixels with y_true == IGNORE_INDEX are skipped.
    """
    k = n_classes
    t, p = np.asarray(y_true).ravel().astype(np.int64), np.asarray(y_pred).ravel().astype(np.int64)
    assert t.shape == p.shape, f"shape mismatch {t.shape} vs {p.shape}"
    keep = t != IGNORE_INDEX
    t, p = t[keep], p[keep]
    assert ((t < k) | (t == UNSEEN_INDEX)).all(), "y_true holds ids outside the class map"
    t = np.where(t == UNSEEN_INDEX, k, t)
    p = np.where(p < k, p, k)
    return np.bincount(t * (k + 1) + p, minlength=(k + 1) ** 2).reshape(k + 1, k + 1)


def per_class_scores(cm: np.ndarray) -> pd.DataFrame:
    """One row per class id: tp, fp, fn, support (true pixels) and precision, recall, f1, iou.

    A score whose denominator is 0 is 0. Counts are kept so that any subset of classes
    (e.g. crop classes only) can be re-aggregated later from the saved table.
    """
    k = cm.shape[0] - 1
    tp = np.diag(cm)[:k].astype(np.float64)
    support = cm[:k].sum(axis=1).astype(np.float64)
    fp = cm[:, :k].sum(axis=0) - tp          # includes unseen-class pixels predicted as this class
    fn = support - tp

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    return pd.DataFrame({
        "class_id": np.arange(k), "tp": tp, "fp": fp, "fn": fn, "support": support,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(tp, tp + fp + fn),
    })
