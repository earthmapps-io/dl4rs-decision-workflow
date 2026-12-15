"""Write the metrics of every finished run: results/<run_id>/metrics.csv and its companions.

Run from the case-study folder, after training (and after copying the runs back, if they were trained
elsewhere):
    python scripts/evaluate.py                 # validation scores only, of every run id under results/
    python scripts/evaluate.py E10.2_test_2021 E10.1_test_2021   # only these run ids
    python scripts/evaluate.py --split test    # also the test scores: only once every decision is made
    python scripts/evaluate.py --smoke         # the smoke-test runs under results/smoke/

Validation first, test last. Every decision (which settings, which runs, what to look at next) is made
on validation scores (2024); the test year (2025) is looked at once, at the end. `--split val` (the
default) therefore never reads a test score, writes none and prints none:
    metrics.csv            seed, split, metric, value   validation scores at the tested epoch, incl. macro F1
    compute.csv            seed, n_params, train_hours, epochs, max_epochs, best_epoch, test_minutes
    metrics_per_class.csv  not written (it holds per-class test scores); a stale one is removed
`--split test` writes everything:
    metrics.csv            the validation rows, plus test scores from the confusion matrix and calibration
                           (src/metrics/scores.py)
    metrics_per_class.csv  seed, split, class_id, class, metric, value   per-class test scores
    compute.csv            as above
Every file is rewritten from the run folders, so it always matches them. It also prints the mean and
standard deviation over seeds of the chosen split, the month the E1.0b sweep selects on validation
scores once all its runs are done.
Upstream's own files in each seed folder (test_metrics.json, overall.json) also hold test scores: do not
open them before the end either.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the case-study folder, so `import src` works

from src.common import class_tables, repo_path  # noqa: E402  (after the path is set)
from src.metrics.scores import class_rows, compute_record, metrics_rows  # noqa: E402
from src.training import BASE, month_from_sweep  # noqa: E402


def finished_seeds(run_root: Path) -> dict[int, Path]:
    """{seed: folder} of the seeds of a run id whose test has been written."""
    return {int(d.name.removeprefix("seed")): d for d in sorted(run_root.glob("seed*"))
            if (d / "test_metrics.json").exists()}


def evaluate(run_root: Path, names: dict[int, str], split: str) -> pd.DataFrame | None:
    """Write the csv files of one run id for split "val" or "test" (see the docstring); returns its metrics
    table, or None without finished seeds."""
    seeds = finished_seeds(run_root)
    if not seeds:
        return None
    splits = ("val",) if split == "val" else ("val", "test")
    metrics = pd.DataFrame([r for s, d in seeds.items() for r in metrics_rows(str(d), s, splits)])
    metrics.to_csv(run_root / "metrics.csv", index=False)
    per_class = run_root / "metrics_per_class.csv"
    if split == "test":
        pd.DataFrame([r for s, d in seeds.items() for r in class_rows(str(d), s, names)]).to_csv(per_class, index=False)
    else:
        per_class.unlink(missing_ok=True)  # per-class test scores: not on disk while deciding on validation
    pd.DataFrame([{"seed": s, **compute_record(str(d))} for s, d in seeds.items()]).to_csv(
        run_root / "compute.csv", index=False)
    return metrics


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("run_ids", nargs="*", help="run ids to evaluate (default: all)")
    cli.add_argument("--split", choices=["val", "test"], default="val",
                     help="val (default): validation scores only, no test score read, written or shown; "
                          "test: also the test scores, once every decision is made")
    cli.add_argument("--smoke", action="store_true", help="evaluate the smoke-test runs instead")
    a = cli.parse_args()

    root = repo_path(BASE["paths"]["runs"]) / ("smoke" if a.smoke else "")
    run_roots = [root / r for r in a.run_ids] if a.run_ids else sorted(
        d for d in root.iterdir() if (d / "config.json").exists())
    names = {i: name for name, i in class_tables()[0]["lv2"].items()}

    # validation has no calibration scores (upstream's validation pass does not keep them per epoch)
    shown = ["overall_accuracy", "iou_macro", "f1_macro"] + (["ece"] if a.split == "test" else [])
    print(f"Scores on the {'TEST' if a.split == 'test' else 'validation'} year of each run's fold "
          f"({2025 if a.split == 'test' else 2024}, except the leave-one-year-out runs E10.x), "
          "mean ± std over the finished seeds")
    for run_root in run_roots:
        metrics = evaluate(run_root, names, a.split)
        if metrics is None:
            print(f"{run_root.name}: no finished seed")
            continue
        chosen = metrics[(metrics.split == a.split) & metrics.metric.isin(shown)]
        summary = chosen.groupby("metric").value.agg(["mean", "std", "count"]).reindex(shown)
        print(f"{run_root.name} ({a.split}, {summary['count'].iloc[0]} seeds): " + ", ".join(
            f"{m} {r['mean']:.2f} ± {r['std']:.2f}" for m, r in summary.iterrows()))

    if not a.smoke:
        try:
            month, scores = month_from_sweep("E1.0b")
            print(f"E1.0b selects month {month} (validation mIoU by month: "
                  + ", ".join(f"{m}: {v:.1f}" for m, v in scores.items()) + ")")
        except RuntimeError as e:
            print(f"E1.0b month not selected yet: {e}")


if __name__ == "__main__":
    main()
