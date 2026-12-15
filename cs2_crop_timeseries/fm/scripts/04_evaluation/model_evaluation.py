"""Model evaluation of two experiments over all leave-one-year-out folds.

  A1. One confusion matrix per experiment, test year and seed on the labelled pixels of the test
      year (the labels and rules of evaluation.evaluate_run; checked against metrics.csv), and per
      fold the val year and the epoch each seed kept (train.py: history_seed<s>.csv, the first epoch
      with the best val selection_metric; import_cs2_run.py: best_epoch of case study 2).
  A2. Per class F1, precision and recall; macro F1 over the classes with true pixels.
  A3. Per test year: macro F1 per seed, their mean, min and max.
  A4. Pooled: macro F1 of the confusion matrix summed over all years and seeds. 95% interval from a
      bootstrap over years and seeds: per sample, draw the years with replacement and one seed per
      drawn year, sum those matrices, macro F1; percentile interval. Paired difference A - B: the
      same drawn years for both experiments, the seeds drawn independently per experiment.
      Corrected t-test of Nadeau and Bengio (2003) over the seed-mean yearly macro F1 of each
      experiment and over their paired yearly differences: the variance of the mean is
      (1 / J + n_test / n_train) s^2 instead of s^2 / J, as the J folds share training years. Every year
      has the same tiles, so n_test / n_train = 1 test year / 3 train years; df = J - 1. This is for the
      mean of the yearly scores, the bootstrap for the pooled matrix.
      The intervals cover which years (and seeds) were observed, not the choice of pixels.

Run with the task-specific model as A to get the difference Task - FM of the specification.

Usage:
    python scripts/04_evaluation/model_evaluation.py --run-a results/<tsvit_run> --run-b results/<aef_run> \\
        --name-a TSViT --name-b AEF
Output (in --out-dir, default results/comparisons/model_evaluation_<run_a>__vs__<run_b>/):
    confusion_matrices.npz  per experiment name: (years, seeds, K+1, K+1) int64, rows = true, columns =
                            predicted (0 = no class); test_years, seeds_<name>
    per_seed.csv            experiment, fold, test_year, val_year, seed, best_epoch, f1_macro, iou,
                            precision, recall (macro)
    per_year.csv            experiment, test_year, val_year, f1_macro_mean, f1_macro_min, f1_macro_max
    pooled.csv              experiment, f1_macro, ci_low, ci_high (bootstrap), t_mean, t_low, t_high
                            (corrected t interval)
    difference.csv          f1_macro_a, f1_macro_b, difference (A - B), ci_low, ci_high, share_a_better
                            (bootstrap); t_mean, t_low, t_high, t, p (corrected t-test, two-sided)
    corrected_t_test.csv    metric (f1_macro, iou, precision, recall), quantity (experiment name, or difference =
                            A - B paired by year), mean, low, high; t and p for the difference
    per_class_pooled.csv    experiment, class_id, name, support, tp, fp, fn, precision, recall, f1
    bootstrap_draws.csv     replicate, years, seeds_a, seeds_b, f1_macro_a, f1_macro_b, difference
    model_evaluation.json   settings
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bootstrap import percentile_interval  # noqa: E402
from classes import load_class_table  # noqa: E402
from config import DATA_DIR  # noqa: E402
from data import TileDataset  # noqa: E402
from evaluation import fold_dirs  # noqa: E402
from metrics import confusion_matrix, per_class_scores, summarize  # noqa: E402
from pooled_evaluation import corrected_t_test, macro_f1, pooled_bootstrap, year_seed_draws  # noqa: E402

METRICS = ("f1_macro", "iou", "precision", "recall")        # macro averages, names of metrics.csv


def best_epoch(fold_dir: Path, seed: int) -> int:
    """The epoch whose model a seed kept: from the fold config (imported runs) or from the training history."""
    cfg = json.loads((fold_dir / "config.json").read_text())
    if "best_epoch" in cfg:
        return int(cfg["best_epoch"][str(seed)])
    history = pd.read_csv(fold_dir / f"history_seed{seed}.csv")
    # train.py keeps the first epoch with the highest val selection_metric
    return int(history.epoch[history[f"val_{cfg['selection_metric']}"].idxmax()])


def experiment_matrices(run_dir: Path, name: str, labels: dict[int, np.ndarray],
                        n_classes: int) -> tuple[np.ndarray, list[int], pd.DataFrame]:
    """(confusion matrices (years, seeds, K+1, K+1), seeds, per-seed table) of one run on its test years."""
    seeds = sorted(json.loads((run_dir / "config.json").read_text())["seed"])
    cms, rows = [], []
    for fold_dir in fold_dirs(run_dir):
        years = json.loads((fold_dir / "config.json").read_text())["fold_years"]
        (test_year,), (val_year,) = years["test"], years["val"]
        metrics = pd.read_csv(fold_dir / "metrics.csv")
        per_seed = []
        for seed in seeds:
            cm = confusion_matrix(labels[test_year], np.load(fold_dir / f"predictions_test_seed{seed}.npy"), n_classes)
            f1 = float(macro_f1(cm))
            saved = metrics[(metrics.split == "test") & (metrics.seed == seed) & (metrics.metric == "f1_macro")].value
            assert len(saved) == 1 and abs(saved.iloc[0] - f1) < 1e-9, f"{fold_dir} seed {seed}: {f1} vs metrics.csv"
            per_seed.append(cm)
            rows.append({"experiment": name, "fold": fold_dir.name, "test_year": test_year, "val_year": val_year,
                         "seed": seed, "best_epoch": best_epoch(fold_dir, seed), **{m: summarize(cm)[m] for m in METRICS}})
        cms.append(per_seed)
    return np.array(cms), seeds, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-a", type=Path, required=True, help="run folder with fold folders test_<year>/")
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--name-a", required=True, help="short name of experiment A, e.g. TSViT")
    parser.add_argument("--name-b", required=True)
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap samples")
    parser.add_argument("--seed", type=int, default=0, help="seed of the bootstrap draws")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    names, runs = (args.name_a, args.name_b), (args.run_a, args.run_b)
    assert [f.name for f in fold_dirs(args.run_a)] == [f.name for f in fold_dirs(args.run_b)], "different folds"
    table = load_class_table()
    k = len(table)
    test_years = [json.loads((f / "config.json").read_text())["fold_years"]["test"][0] for f in fold_dirs(args.run_a)]
    labels = {y: TileDataset([y], DATA_DIR).y for y in test_years}     # same labels as evaluation.evaluate_run

    cms, seeds, per_seed = {}, {}, []
    for name, run in zip(names, runs):
        cms[name], seeds[name], rows = experiment_matrices(run, name, labels, k)
        per_seed.append(rows)
    per_seed = pd.concat(per_seed, ignore_index=True)
    assert len(seeds[names[0]]) == len(seeds[names[1]]), "the experiments have different numbers of seeds"
    per_year = (per_seed.groupby(["experiment", "test_year", "val_year"], sort=False).f1_macro
                .agg(f1_macro_mean="mean", f1_macro_min="min", f1_macro_max="max").reset_index())

    # A4: pooled matrix, bootstrap over years and seeds, corrected t-test over the yearly seed means
    n_train = {len(json.loads((f / "config.json").read_text())["fold_years"]["train"])
               for run in runs for f in fold_dirs(run)}
    assert len(n_train) == 1, f"folds with different numbers of train years: {n_train}"
    ratio = 1 / n_train.pop()                                # n_test / n_train, one test year per fold
    yearly = {n: per_year[per_year.experiment == n].set_index("test_year").f1_macro_mean.loc[test_years].to_numpy()
              for n in names}
    years_idx, seeds_idx = year_seed_draws(len(test_years), len(seeds[names[0]]), args.n_boot, 2,
                                           np.random.default_rng(args.seed))
    point, boot, pooled, per_class = {}, {}, [], []
    for e, name in enumerate(names):
        total = cms[name].sum(axis=(0, 1))
        point[name] = float(macro_f1(total))
        boot[name] = pooled_bootstrap(cms[name], years_idx, seeds_idx[e])
        lo, hi = percentile_interval(boot[name], args.confidence)
        t = corrected_t_test(yearly[name], ratio, args.confidence)
        pooled.append({"experiment": name, "f1_macro": point[name], "ci_low": lo, "ci_high": hi,
                       "t_mean": t["mean"], "t_low": t["low"], "t_high": t["high"]})
        scores = per_class_scores(total).merge(table, on="class_id").drop(columns="iou")
        per_class.append(scores.assign(experiment=name)[["experiment", "class_id", "name", "support", "tp", "fp",
                                                          "fn", "precision", "recall", "f1"]])
    diff = boot[names[0]] - boot[names[1]]
    lo, hi = percentile_interval(diff, args.confidence)
    t = corrected_t_test(yearly[names[0]] - yearly[names[1]], ratio, args.confidence)
    difference = pd.DataFrame([{"experiment_a": names[0], "experiment_b": names[1], "f1_macro_a": point[names[0]],
                                "f1_macro_b": point[names[1]], "difference": point[names[0]] - point[names[1]],
                                "ci_low": lo, "ci_high": hi, "share_a_better": float((diff > 0).mean()),
                                "t_mean": t["mean"], "t_low": t["low"], "t_high": t["high"], "t": t["t"], "p": t["p"]}])

    # the corrected t-test for every metric, on the seed means per year
    t_rows = []
    for metric in METRICS:
        by_year = per_seed.pivot_table(index="test_year", columns="experiment", values=metric, aggfunc="mean")
        for name in names:
            res = corrected_t_test(by_year[name], ratio, args.confidence)
            t_rows.append({"metric": metric, "quantity": name, **{key: res[key] for key in ("mean", "low", "high")}})
        t_rows.append({"metric": metric, "quantity": "difference",
                       **corrected_t_test(by_year[names[0]] - by_year[names[1]], ratio, args.confidence)})
    t_table = pd.DataFrame(t_rows)

    def labels_of(idx, values):
        return [" ".join(str(values[i]) for i in row) for row in idx]

    draws = pd.DataFrame({"replicate": np.arange(args.n_boot), "years": labels_of(years_idx, test_years),
                          "seeds_a": labels_of(seeds_idx[0], seeds[names[0]]),
                          "seeds_b": labels_of(seeds_idx[1], seeds[names[1]]),
                          "f1_macro_a": boot[names[0]], "f1_macro_b": boot[names[1]], "difference": diff})

    out = args.out_dir or ROOT / "results" / "comparisons" / f"model_evaluation_{args.run_a.name}__vs__{args.run_b.name}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "confusion_matrices.npz", test_years=np.array(test_years),
                        **cms, **{f"seeds_{n}": np.array(seeds[n]) for n in names})
    per_seed.to_csv(out / "per_seed.csv", index=False)
    per_year.to_csv(out / "per_year.csv", index=False)
    pd.DataFrame(pooled).to_csv(out / "pooled.csv", index=False)
    difference.to_csv(out / "difference.csv", index=False)
    t_table.to_csv(out / "corrected_t_test.csv", index=False)
    pd.concat(per_class, ignore_index=True).to_csv(out / "per_class_pooled.csv", index=False)
    draws.to_csv(out / "bootstrap_draws.csv", index=False)
    (out / "model_evaluation.json").write_text(json.dumps({
        "run_a": args.run_a.name, "run_b": args.run_b.name, "name_a": names[0], "name_b": names[1],
        "difference": "A - B", "test_years": test_years, "seeds": {n: seeds[n] for n in names},
        "metric": "macro F1 over the classes with true pixels (absent classes left out, never-predicted ones 0)",
        "pooled": "confusion matrix summed over all test years and seeds",
        "bootstrap": "years with replacement, the same for both experiments; one seed per drawn year, drawn "
                     "independently per experiment; matrices summed; percentile interval",
        "n_boot": args.n_boot, "bootstrap_seed": args.seed, "confidence": args.confidence,
        "t_test": f"corrected t-test (Nadeau and Bengio 2003) over the {len(test_years)} seed-mean yearly macro F1 "
                  f"(difference: paired by year), variance (1/J + n_test/n_train) s^2, df = {len(test_years) - 1}",
        "n_test_over_n_train": ratio,
        "not_in_the_intervals": ["the choice of pixels within a year", "errors in the LNF reference labels"]},
        indent=2))

    print(per_year.to_string(index=False, float_format="%.4f"))
    for r in pooled:
        print(f"{r['experiment']:<6} pooled f1_macro {r['f1_macro']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]  "
              f"corrected t {r['t_mean']:.4f} [{r['t_low']:.4f}, {r['t_high']:.4f}]")
    d = difference.iloc[0]
    print(f"{names[0]} - {names[1]}: {d.difference:+.4f} [{d.ci_low:+.4f}, {d.ci_high:+.4f}], "
          f"{names[0]} better in {d.share_a_better:.1%} of the samples")
    print(f"corrected t-test on the yearly differences: {d.t_mean:+.4f} [{d.t_low:+.4f}, {d.t_high:+.4f}], "
          f"t = {d['t']:.2f}, p = {d['p']:.2g}")
    print(t_table.to_string(index=False, float_format="%.4f", na_rep=""))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
