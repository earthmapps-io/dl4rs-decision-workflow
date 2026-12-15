"""Evaluate saved predictions of one run on one split. Used by evaluate.py and by train.py, so
every model is scored by the same code.

A run folder holds one folder per leave-one-year-out fold (results/<run_id>/test_<year>/, train.py);
the functions here take such a fold folder, whose config.json gives the year of each split.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from classes import load_class_table
from config import BASE
from data import TileDataset
from metrics import confusion_matrix, per_class_scores, summarize

# The val metric that picks the best epoch of a run (train.py), its map seed and ranks runs (configs/base.yaml).
SELECTION_METRIC = BASE["selection_metric"]


def replace_rows(path: Path, new: pd.DataFrame) -> None:
    """Write `new` to the csv, replacing existing rows of the same seed and split."""
    if path.exists():
        old = pd.read_csv(path)
        key = new[["seed", "split"]].drop_duplicates().iloc[0]
        old = old[~((old.seed == key.seed) & (old.split == key.split))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def split_year(run_dir: Path, split: str) -> int:
    """The year of `split` (val or test) in the fold of `run_dir`, from its config.json."""
    cfg = json.loads((run_dir / "config.json").read_text())
    assert "fold_years" in cfg, f"{run_dir} is not a fold folder (results/<run_id>/test_<year>)"
    (year,) = cfg["fold_years"][split]
    return year


def fold_dirs(path: Path) -> list[Path]:
    """The fold folders of a run folder, in fold order, or [path] if `path` is a fold folder itself."""
    if "fold" in json.loads((path / "config.json").read_text()):
        return [path]
    folds = sorted(d for d in path.glob("test_*") if (d / "config.json").exists())
    assert folds, f"no fold folders (test_<year>/config.json) in {path}"
    return folds


def evaluate_run(run_dir: Path, split: str, seed: int, data_dir: Path,
                 n_tiles: int | None = None) -> tuple[dict[str, float], dict[str, int]]:
    """Score <run_dir>/predictions_<split>_seed<seed>.npy against the labels of that split's year in the
    fold of `run_dir` (a fold folder).

    Writes/updates metrics.csv (seed, split, metric, value) and per_class.csv in `run_dir`.
    n_tiles: evaluate only the first n tiles (smoke tests). Returns (scores, counts).
    """
    year = split_year(run_dir, split)
    table = load_class_table()
    y_true = TileDataset([year], data_dir, n_tiles).y
    y_pred = np.load(run_dir / f"predictions_{split}_seed{seed}.npy")
    assert y_pred.shape == y_true.shape, f"predictions {y_pred.shape} != labels {y_true.shape}"

    cm = confusion_matrix(y_true, y_pred, len(table))
    scores = summarize(cm)

    key = {"seed": seed, "split": split}
    replace_rows(run_dir / "metrics.csv",
                 pd.DataFrame([{**key, "metric": m, "value": v} for m, v in scores.items()]))
    per_class = per_class_scores(cm).merge(table, on="class_id")
    replace_rows(run_dir / "per_class.csv", per_class.assign(**key)[list(key) + list(per_class.columns)])
    counts = {"year": year, "labelled_pixels": int(cm.sum()), "no_class_predicted_pixels": int(cm[:, 0].sum())}
    return scores, counts


def write_seed_summary(run_dir: Path, split: str, seeds: list[int]) -> pd.DataFrame:
    """Mean and std of every metric over `seeds` on `split`, from the rows of metrics.csv.

    Writes <run_dir>/metrics_summary.csv (split, metric, mean, std, n_seeds, seeds), replacing the
    rows of this split. The std is over the seeds (ddof=0, as in rank_runs). Every seed must
    already be scored on this split (evaluate_run).
    """
    m = pd.read_csv(run_dir / "metrics.csv")
    m = m[(m.split == split) & m.seed.isin(seeds)]
    assert set(m.seed) == set(seeds), f"{split}: seeds {sorted(set(seeds) - set(m.seed))} are not scored yet"
    grouped = m.groupby("metric", sort=False).value
    summary = pd.DataFrame({"split": split, "mean": grouped.mean(), "std": grouped.std(ddof=0),
                            "n_seeds": len(seeds), "seeds": " ".join(map(str, sorted(seeds)))})
    summary = summary.rename_axis("metric").reset_index()[["split", "metric", "mean", "std", "n_seeds", "seeds"]]
    path = run_dir / "metrics_summary.csv"
    if path.exists():
        old = pd.read_csv(path)
        summary = pd.concat([old[old.split != split], summary], ignore_index=True)
    summary.to_csv(path, index=False)
    return summary[summary.split == split]


def best_seed(run_dir: Path) -> tuple[int, float]:
    """The seed of a run with the highest val SELECTION_METRIC (ties: the lowest seed), and that value.

    Only val rows count, so the test year never influences which model is used.
    """
    m = pd.read_csv(run_dir / "metrics.csv")
    m = m[(m.split == "val") & (m.metric == SELECTION_METRIC)].sort_values(["value", "seed"], ascending=[False, True])
    assert len(m), f"{run_dir}: no val {SELECTION_METRIC} rows in metrics.csv (score val with evaluate.py first)"
    return int(m.seed.iloc[0]), float(m.value.iloc[0])


def rank_runs(results_dir: Path, split: str = "val", pattern: str = "*") -> pd.DataFrame:
    """One row per run folder matching `pattern` (glob): mean and std of SELECTION_METRIC over its
    seeds on `split`, best first.

    Choose the configuration on the val split only; never rank on test.
    """
    rows = []
    for path in sorted(results_dir.glob(f"{pattern}/metrics.csv")):
        m = pd.read_csv(path)
        m = m[(m.split == split) & (m.metric == SELECTION_METRIC)]
        if len(m):
            rows.append({"run_id": path.parent.name, "n_seeds": len(m), f"{SELECTION_METRIC}_mean": m.value.mean(),
                         f"{SELECTION_METRIC}_std": m.value.std(ddof=0)})
    return pd.DataFrame(rows).sort_values(f"{SELECTION_METRIC}_mean", ascending=False).reset_index(drop=True)
