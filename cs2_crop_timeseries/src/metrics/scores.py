"""Scores of a run, all computed from one confusion matrix with one rule for averaging classes.

What it does: reads the test confusion matrix that upstream writes (`test_metrics.pkl` in the run
folder: rows = reference class, columns = predicted class, class 0 = background) and computes the
overall accuracy, IoU, F1, precision and recall per class and averaged over classes. Calibration scores
(ECE, NLL, Brier) cannot be derived from a confusion matrix; they are read from `test_metrics.json`.
Validation scores are read from the training log (trainlog.json) at the tested (best) epoch: upstream's
overall accuracy, mean IoU and micro IoU, which use the same definitions as the test scores here, and
val_f1_macro, which src/training.py adds from each validation confusion matrix with the rule below.

Metric names (one name per quantity, in every file):
    overall_accuracy   correct pixels / labelled pixels
    iou_macro          mean IoU over classes          iou_micro   summed TP / (TP + FP + FN)
    f1_macro           mean F1 over classes           precision_macro, recall_macro: likewise
    iou, f1, precision, recall                        per class
    ece, nll, brier                                   calibration (from upstream's test)

Why not use the F1 upstream already writes:
- `test_F1` in test_metrics.json is a macro F1 computed per batch over all 22 class ids and then averaged
  over batches. A class absent from a batch scores 0, and background (removed from the reference) always
  scores 0, so the value is too low and depends on the batch size: models with small batches (TSViT, 2
  tiles) score lower than models with large ones (UNet2D, 16 tiles) at equal quality.
- overall.json averages IoU over the classes that occur in the test year, but F1, precision and recall
  over all classes, scoring a class without reference pixels (Rice, excluded from training) as 0.

The rule used here, for every class-averaged score: the mean over the classes that have reference
pixels in the test set. A class without any (Rice) has no score and is not counted. Overall accuracy
and iou_macro are then exactly upstream's (`test_accuracy`, `test_IoU`).

As upstream, the background row and column are removed before anything is computed: background pixels
are not evaluated, and a crop pixel predicted as background is left out too. `background_predicted`
(%) reports how many crop pixels that concerns, so the effect can be checked.

Scores are in % (0 to 100). Only numpy and pandas are needed, so a notebook can load this file directly.
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

BACKGROUND = 0  # class id of background (labels.ignore_index in configs/base.yaml)


def load_confusion(run_dir: str) -> np.ndarray:
    """The test confusion matrix of a run: (classes, classes) pixel counts, rows = reference class."""
    with open(os.path.join(run_dir, "test_metrics.pkl"), "rb") as f:
        return np.asarray(pickle.load(f), dtype=np.float64)


def _crop_counts(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Confusion matrix without background, and the class ids of its rows."""
    ids = np.array([c for c in range(cm.shape[0]) if c != BACKGROUND])
    return cm[np.ix_(ids, ids)], ids


def class_scores(cm: np.ndarray, names: dict[int, str] | None = None) -> pd.DataFrame:
    """Per class: reference pixels, iou, f1, precision, recall (%). NaN for a class without reference pixels."""
    counts, ids = _crop_counts(cm)
    tp = np.diag(counts)
    predicted, reference = counts.sum(axis=0), counts.sum(axis=1)
    fp, fn = predicted - tp, reference - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        table = pd.DataFrame({
            "reference_pixels": reference,
            "iou": 100 * tp / (tp + fp + fn),
            "f1": 100 * 2 * tp / (2 * tp + fp + fn),
            "precision": 100 * np.where(predicted > 0, tp / np.where(predicted > 0, predicted, 1), 0.0),
            "recall": 100 * tp / reference,
        }, index=pd.Index(ids, name="class_id"))
    table.loc[reference == 0, ["iou", "f1", "precision", "recall"]] = np.nan  # nothing to score
    if names is not None:
        table.insert(0, "class", [names.get(int(c), "?") for c in ids])
    return table


def summary_scores(cm: np.ndarray) -> dict[str, float]:
    """overall_accuracy, iou_micro and the class-averaged scores (%), plus how many classes were averaged."""
    counts, _ = _crop_counts(cm)
    per_class = class_scores(cm)
    scored = per_class.reference_pixels > 0
    tp = np.diag(counts).sum()
    errors = counts.sum() - tp  # every wrong pixel is one false positive and one false negative
    crop_rows = cm[np.arange(cm.shape[0]) != BACKGROUND]
    return {
        "overall_accuracy": float(100 * tp / counts.sum()),
        "iou_micro": float(100 * tp / (tp + 2 * errors)),  # summed TP / (TP + FP + FN), as upstream's global IoU
        "iou_macro": float(per_class.iou[scored].mean()),
        "f1_macro": float(per_class.f1[scored].mean()),
        "precision_macro": float(per_class.precision[scored].mean()),
        "recall_macro": float(per_class.recall[scored].mean()),
        "n_classes": int(scored.sum()),
        "background_predicted": float(100 * crop_rows[:, BACKGROUND].sum() / crop_rows.sum()),
    }


def scores_on_test(run_dir: str) -> dict[str, float]:
    """summary_scores of a run's test, plus its calibration scores."""
    scores = summary_scores(load_confusion(run_dir))
    with open(os.path.join(run_dir, "test_metrics.json")) as f:
        logged = json.load(f)
    for key in ("ECE", "NLL", "Brier"):
        scores[key.lower()] = logged[f"test_{key}"]
    return scores


def scores_on_validation(run_dir: str) -> dict[str, float]:
    """Validation scores at the tested (best) epoch, from the training log (see above)."""
    with open(os.path.join(run_dir, "test_metrics.json")) as f:
        best_epoch = json.load(f)["best_epoch"]
    with open(os.path.join(run_dir, "trainlog.json")) as f:
        epoch = json.load(f)[str(best_epoch)]
    return {"overall_accuracy": epoch["val_accuracy"], "iou_macro": epoch["val_IoU"],
            "iou_micro": epoch["val_global_IoU"], "f1_macro": epoch["val_f1_macro"]}


def compute_record(run_dir: str) -> dict[str, float]:
    """Cost of a run: trainable parameters, training hours (train and validation epochs), epochs trained
    (fewer than max_epochs when early stopping ended training), tested epoch."""
    with open(os.path.join(run_dir, "conf.json")) as f:
        conf = json.load(f)
    with open(os.path.join(run_dir, "trainlog.json")) as f:
        log = json.load(f)
    with open(os.path.join(run_dir, "test_metrics.json")) as f:
        tested = json.load(f)
    seconds = sum(e.get("train_epoch_time", 0) + e.get("val_epoch_time", 0) for e in log.values())
    return {"n_params": conf["N_params"], "train_hours": seconds / 3600, "epochs": len(log), "max_epochs": conf["epochs"],
            "best_epoch": tested["best_epoch"], "test_minutes": tested["test_epoch_time"] / 60}


def metrics_rows(run_dir: str, seed: int, splits: tuple[str, ...] = ("test", "val")) -> list[dict]:
    """Rows (seed, split, metric, value) of metrics.csv for one finished seed of a run, for these splits.

    With splits=("val",) the test confusion matrix and test scores are not even read.
    """
    scores = {"test": scores_on_test, "val": scores_on_validation}
    return [{"seed": seed, "split": s, "metric": k, "value": v} for s in splits for k, v in scores[s](run_dir).items()]


def class_rows(run_dir: str, seed: int, names: dict[int, str]) -> list[dict]:
    """Rows (seed, split, class_id, class, metric, value) of the per-class test scores of one seed."""
    table = class_scores(load_confusion(run_dir), names).reset_index()
    return [{"seed": seed, "split": "test", "class_id": int(r.class_id), "class": r["class"], "metric": m,
             "value": r[m]} for _, r in table.iterrows() for m in ("reference_pixels", "iou", "f1", "precision", "recall")]
