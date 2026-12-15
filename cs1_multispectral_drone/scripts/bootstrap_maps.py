"""Map-level scores of the runs, recomputed from their saved map files, with bootstrap intervals over 25 m cells and
paired differences between models.

    python scripts/bootstrap_maps.py --results $CS1_RESULTS_ROOT --split test --cell-factor 1 2 4      # the paper
    python scripts/bootstrap_maps.py --results $CS1_RESULTS_ROOT --split val

Input: every run folder in --results that holds `threshold.json` and the map files of the split
(`matches_<split>.parquet`, `counts_<split>_<target>.csv`, `metrics.csv`), written by the training scripts or
`evaluate.py --split val` (val) and by `evaluate.py` (test), for Tree-Task and Tree-FM alike. No model is run and
nothing in a run folder is written.
Method (src/detection/map_scores.py):
1. every run is scored again from its files and refused unless it gives the scores of its metrics.csv, both targets,
   to 1e-9. All runs must have the same map settings and merge rule (threshold.json);
2. per run and area: AP, and at the run's frozen threshold precision, recall, F1, count bias, count ratio and the mean
   absolute count error per 25 m cell;
3. the cells of each area (or squares of --cell-factor × --cell-factor cells: 2 = 50 m) are drawn with replacement,
   --n-boot times, seeded by --seed, the area, the split and the unit size: the same draws for every model, seed and
   fold. Per sample, an experiment's score is the mean over its seeds, and the mean of the areas is taken per sample.
   Percentile intervals. Every run of a fold and area must have been scored on the same cells and trees;
4. pairs (src/detection/experiments.py): MS − RGB, RGB + MS − MS and RGB + MS − RGB for every model size with the
   three inputs; the runs with the frozen DINOv3 backbone against D-FINE-S on RGB; and every --pair A B.

Two kinds of uncertainty, side by side and never added up: the interval (which cells of the area are scored, for the
trained weights) and the spread between seeds (`seed_std`; for the mean of the areas of a pair, `seed_se`, the
standard error of the difference from the seeds alone, √(Σ_k (s_A,k² / n_A + s_B,k² / n_B)) / K over the K areas).
Neither covers other areas. No test statistic is computed.

The mean of areas is over the (fold, area) pairs of the split: on held-out maps the four areas, one per fold; on
validation maps the three training areas of each fold, so that every area counts three times.

Output in --out (default <results>/summary_maps), <t> = target, <u> = unit side in m:
    map_runs_<split>.csv                    one row per run, target and area (`all`: the whole region, as stored)
    map_summary_<split>_<t>.csv             per experiment and metric: mean of areas, worst area, and pooled over the
                                            areas from summed counts per seed index (mean, min, max over the seeds)
    map_bootstrap_<split>_<t>_cell<u>.csv   experiment, fold, area (`mean` = mean of areas), seed ("mean" = mean over
                                            seeds), metric, estimate, ci_low, ci_high, boot_std, seed_std, n_seeds,
                                            n_units, n_gt
    map_paired_<split>_<t>_cell<u>.csv      experiment_a, experiment_b, fold, area, metric, estimate_a, estimate_b,
                                            difference (A − B), ci_low, ci_high, share_a_better, seed_std_a,
                                            seed_std_b; for the mean of areas also n_areas, areas_a_better, seed_se
    map_bootstrap_<split>.json              the settings, the runs and the pairs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection.bootstrap import interval_row, paired_row  # noqa: E402
from src.detection.experiments import default_pairs, experiment_name  # noqa: E402
from src.detection.map_scores import (METRICS, TARGETS, area_scores, cell_draws, check_stored,  # noqa: E402
                                      region_scores, replicate, unit_of_cells)

LOWER_IS_WORSE = {"ap", "precision", "recall", "f1"}


def fold_number(fold: str) -> int:
    return int(fold[1:])


def run_identity(folder: Path) -> dict:
    """run_id, version, tag, experiment (`experiments.experiment_name`), fold and seed, from the run's config.json."""
    cfg = json.loads((folder / "config.json").read_text())["config"]
    return {"run_id": folder.name, "version": cfg["version"], "tag": cfg.get("tag") or "",
            "experiment": experiment_name(cfg), "fold": cfg["split"]["fold"], "seed": int(cfg["seed"])}


def find_runs(results: Path, split: str) -> pd.DataFrame:
    """One row per run folder with a frozen threshold and the match file of `split`: identity, folder, threshold,
    map settings and merge rule. Refuses two runs of one experiment, fold and seed, and mixed map settings."""
    rows = []
    for folder in sorted(p for p in results.iterdir() if p.is_dir()):
        if not all((folder / name).exists() for name in ("config.json", "threshold.json", f"matches_{split}.parquet")):
            continue
        frozen = json.loads((folder / "threshold.json").read_text())
        rows.append({**run_identity(folder), "folder": folder, "threshold": float(frozen["threshold"]),
                     "settings": frozen["map_settings_sha256"], "merge": json.dumps(frozen["merge"], sort_keys=True),
                     "cell_m": float(frozen["map_settings"]["count_cell_m"])})
    runs = pd.DataFrame(rows)
    if runs.empty:
        raise SystemExit(f"no run in {results} with threshold.json and matches_{split}.parquet")
    twice = runs[runs.duplicated(["experiment", "fold", "seed"], keep=False)]
    if len(twice):
        raise SystemExit("more than one run of the same experiment, fold and seed: " + ", ".join(sorted(twice.run_id)))
    for key in ("settings", "merge", "cell_m"):
        if runs[key].nunique() > 1:
            raise SystemExit(f"the runs were mapped with different {key}: {runs.groupby(key).run_id.first().to_dict()}")
    return runs


def stored_scores(folder: Path, split: str, seed: int, target: str) -> dict:
    """metric → value of one split and target in a run's metrics.csv, without the target prefix."""
    metrics = pd.read_csv(folder / "metrics.csv")
    metrics = metrics[metrics.split == split]
    if metrics.metric.duplicated().any():
        raise SystemExit(f"{folder.name}: metrics.csv holds the {split} scores twice")
    if (metrics.seed != seed).any():
        raise SystemExit(f"{folder.name}: metrics.csv was written by another seed than the run's {seed}")
    prefix = f"{target}_"
    return {m[len(prefix):]: float(v) for m, v in zip(metrics.metric, metrics.value) if m.startswith(prefix)}


def score_run(run, split: str, targets: list[str], factors: list[int], n_boot: int, seed: int) -> tuple:
    """One run from its files: (rows of map_runs, {(target, factor, area): {metric: (n_boot,)}}, {(target, area):
    (cells, trees)} to check that runs of a fold were scored alike, {(target, factor, area): n_units})."""
    matches = pd.read_parquet(run.folder / f"matches_{split}.parquet")
    ident = {k: getattr(run, k) for k in ("run_id", "experiment", "version", "tag", "fold", "seed")}
    rows, samples, scored_on, n_units = [], {}, {}, {}
    for target in TARGETS:                          # both targets are checked; the bootstrap is of `targets`
        counts = pd.read_csv(run.folder / f"counts_{split}_{target}.csv")
        mine, areas = region_scores(matches, counts, split, target, run.threshold)
        try:
            check_stored(mine, stored_scores(run.folder, split, run.seed, target), f"{run.run_id} {split} {target}")
        except ValueError as e:
            raise SystemExit(str(e)) from None
        n_gt, count = mine["n_gt"], mine["count_pred"]
        rows.append(ident | {"split": split, "target": target, "area": "all", "threshold": run.threshold,
                             "n_gt": n_gt, "tp": mine["tp_loc"], "fp": mine["fp_loc"], "fn": mine["fn_loc"],
                             "count_pred": count, "n_cells": int((counts.kind == "cell").sum()), "ap": mine["ap_loc"],
                             "precision": mine["precision_loc"], "recall": mine["recall_loc"], "f1": mine["f1_loc"],
                             "count_bias": count - n_gt, "count_ratio": count / n_gt if n_gt else float("nan"),
                             "count_mae": mine["count_mae_units"]})
        for area, am in areas.items():
            rows.append(ident | {"split": split, "target": target, "area": area, "threshold": run.threshold,
                                 **area_scores(am, run.threshold)})
            trees = tuple(sorted(matches[(matches.region == split) & (matches.target == target)
                                         & (matches.kind == "tree") & (matches.aoi == area)].record_id))
            scored_on[(target, area)] = (tuple(am.cells), trees)
            if target in targets:
                for factor in factors:
                    weights = cell_draws(am, run.cell_m, factor, n_boot, seed, split)
                    samples[(target, factor, area)] = replicate(am, weights, run.threshold)
                    n_units[(target, factor, area)] = int(unit_of_cells(am.cells, factor).max()) + 1
    return rows, samples, scored_on, n_units


def seed_summary(points: dict, samples: dict) -> dict:
    """{seeds, point, samples, seed_std} of one experiment on one (fold, area): seed → scores, plus "mean" over the
    seeds, taken per sample (the seeds share the draws)."""
    seeds = sorted(points)
    point = dict(points) | {"mean": {m: float(np.mean([points[s][m] for s in seeds])) for m in METRICS}}
    sample = dict(samples) | {"mean": {m: np.mean([samples[s][m] for s in seeds], axis=0) for m in METRICS}}
    std = {m: float(np.std([points[s][m] for s in seeds], ddof=1)) if len(seeds) > 1 else float("nan") for m in METRICS}
    return {"seeds": seeds, "point": point, "samples": sample, "seed_std": std}


def bootstrap(runs: pd.DataFrame, rows: pd.DataFrame, samples: dict, n_units: dict, target: str, factor: int,
              confidence: float, pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The interval table and the paired table of one target and unit size (see the module text)."""
    part = rows[(rows.target == target) & (rows.area != "all")]
    folds = sorted(runs.fold.unique(), key=fold_number)
    scored = {}                                     # (experiment, fold, area) → seed_summary
    for (experiment, fold, area), group in part.groupby(["experiment", "fold", "area"]):
        points = {int(r.seed): {m: getattr(r, m) for m in METRICS} for r in group.itertuples()}
        draws = {int(r.seed): samples[(r.run_id, target, factor, area)] for r in group.itertuples()}
        scored[(experiment, fold, area)] = seed_summary(points, draws)
    meta = {(r.fold, r.area): {"n_units": n_units[(r.run_id, target, factor, r.area)], "n_gt": int(r.n_gt)}
            for r in part.itertuples()}
    table, paired = [], []
    for experiment in sorted(part.experiment.unique()):
        keys = sorted((f, a) for e, f, a in scored if e == experiment)
        for fold, area in keys:
            s = scored[(experiment, fold, area)]
            for key in [*s["seeds"], "mean"]:
                for m in METRICS:
                    table.append({"experiment": experiment, "fold": fold, "area": area, "seed": key, "metric": m,
                                  **interval_row(s["point"][key][m], s["samples"][key][m], confidence),
                                  "seed_std": s["seed_std"][m] if key == "mean" else float("nan"),
                                  "n_seeds": len(s["seeds"]) if key == "mean" else 1, **meta[(fold, area)]})
        if sorted({f for f, _ in keys}, key=fold_number) == folds:   # the mean of the areas, per sample
            for m in METRICS:
                table.append({"experiment": experiment, "fold": "mean", "area": "mean", "seed": "mean", "metric": m,
                              **interval_row(np.mean([scored[(experiment, *k)]["point"]["mean"][m] for k in keys]),
                                             np.mean([scored[(experiment, *k)]["samples"]["mean"][m] for k in keys],
                                                     axis=0), confidence),
                              "seed_std": float("nan"),
                              "n_seeds": min(len(scored[(experiment, *k)]["seeds"]) for k in keys),
                              "n_units": sum(meta[k]["n_units"] for k in keys),
                              "n_gt": sum(meta[k]["n_gt"] for k in keys)})
    for a, b in pairs:
        keys = sorted((f, ar) for e, f, ar in scored if e == a and (b, f, ar) in scored)
        for fold, area in keys:
            sa, sb = scored[(a, fold, area)], scored[(b, fold, area)]
            for m in METRICS:
                paired.append({"experiment_a": a, "experiment_b": b, "fold": fold, "area": area, "metric": m,
                               **paired_row(sa["point"]["mean"][m], sa["samples"]["mean"][m],
                                            sb["point"]["mean"][m], sb["samples"]["mean"][m], confidence),
                               "seed_std_a": sa["seed_std"][m], "seed_std_b": sb["seed_std"][m]})
        if keys and sorted({f for f, _ in keys}, key=fold_number) == folds:
            for m in METRICS:
                sa, sb = ([scored[(x, *k)] for k in keys] for x in (a, b))
                est_a, est_b = (np.array([s["point"]["mean"][m] for s in ss]) for ss in (sa, sb))
                var = sum(x["seed_std"][m] ** 2 / len(x["seeds"]) + y["seed_std"][m] ** 2 / len(y["seeds"])
                          for x, y in zip(sa, sb))
                paired.append({"experiment_a": a, "experiment_b": b, "fold": "mean", "area": "mean", "metric": m,
                               **paired_row(float(est_a.mean()), np.mean([s["samples"]["mean"][m] for s in sa], axis=0),
                                            float(est_b.mean()), np.mean([s["samples"]["mean"][m] for s in sb], axis=0),
                                            confidence),
                               "seed_std_a": float("nan"), "seed_std_b": float("nan"), "n_areas": len(keys),
                               "areas_a_better": int((est_a > est_b).sum()), "seed_se": float(np.sqrt(var) / len(keys))})
    return pd.DataFrame(table), pd.DataFrame(paired)


def worst(values: pd.Series, metric: str) -> str:
    """The (fold, area) with the worst seed-mean value: lowest for AP, precision, recall and F1, largest absolute error
    for the count bias and mean absolute error, farthest from 1 for the count ratio."""
    if metric in LOWER_IS_WORSE:
        return values.idxmin()
    if metric == "count_ratio":
        return (values - 1).abs().idxmax()
    return values.abs().idxmax()


def summary(rows: pd.DataFrame, target: str) -> pd.DataFrame:
    """Per experiment and metric: mean of the areas and worst area (of the seed means), and the scores pooled over
    the areas from summed counts, per seed index, with mean, min and max over the seeds (no AP: it needs one ranking
    of all detections)."""
    part = rows[(rows.target == target) & (rows.area != "all")]
    out = []
    for experiment, e in part.groupby("experiment"):
        means = e.groupby(["fold", "area"])[list(METRICS)].mean()
        per_seed = e.groupby("seed")[["tp", "fp", "n_gt", "count_pred"]].sum()
        complete = e.groupby("seed").size() == len(means)            # seed indices scored in every area
        p = per_seed[complete.reindex(per_seed.index).to_numpy()]
        pooled = {"precision": p.tp / (p.tp + p.fp), "recall": p.tp / p.n_gt, "f1": 2 * p.tp / (p.tp + p.fp + p.n_gt),
                  "count_ratio": p.count_pred / p.n_gt, "count_bias": p.count_pred - p.n_gt}
        for m in METRICS:
            row = {"experiment": experiment, "metric": m, "n_areas": len(means), "mean_of_areas": float(means[m].mean())}
            if means[m].notna().any():           # a score can be undefined everywhere (precision without detections)
                fold, area = worst(means[m], m)
                row |= {"worst": float(means.loc[(fold, area), m]), "worst_area": f"{fold} {area}"}
            if m in pooled and len(p):
                row |= {"pooled_mean": float(pooled[m].mean()), "pooled_min": float(pooled[m].min()),
                        "pooled_max": float(pooled[m].max()), "pooled_seeds": len(p)}
            out.append(row)
    return pd.DataFrame(out)


def show(table: pd.DataFrame, paired: pd.DataFrame, metric: str, split: str) -> None:
    """Print the seed means of one metric: (fold, area) as rows, experiments as columns, then the pairs."""
    part = table[(table.seed.astype(str) == "mean") & (table.metric == metric)]
    if part.empty:
        return
    cells = part.assign(where=part.fold + " " + part.area,
                        cell=[f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]" for r in part.itertuples()])
    wide = cells.pivot(index="where", columns="experiment", values="cell")
    order = sorted((w for w in wide.index if w != "mean mean"), key=lambda w: (fold_number(w.split()[0]), w))
    print(f"\n{metric}, {split} maps: mean over seeds [95 % interval over cells]\n"
          f"{wide.loc[order + [w for w in wide.index if w == 'mean mean']].to_string()}")
    rows = paired[(paired.metric == metric) & (paired.fold == "mean")] if len(paired) else paired
    for r in rows.itertuples():
        print(f"  {r.experiment_a}  minus  {r.experiment_b}: {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
              f" (seed SE {r.seed_se:.3f}; A higher in {int(r.areas_a_better)} of {int(r.n_areas)} areas)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="a folder of run folders")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--targets", nargs="+", choices=list(TARGETS), default=["common"],
                    help="the targets bootstrapped (both are always checked against metrics.csv)")
    ap.add_argument("--cell-factor", type=int, nargs="+", default=[1],
                    help="unit side in cells (1 = 25 m cells, 2 = 50 m); several values give one set of files each")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap samples")
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap draws")
    ap.add_argument("--confidence", type=float, default=0.95, help="confidence level of the intervals")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                    help="two experiment names (as in the tables), compared as A − B; may be given several times")
    ap.add_argument("--out", type=Path, help="default: <results>/summary_maps")
    args = ap.parse_args()
    runs = find_runs(args.results, args.split)
    experiments = sorted(runs.experiment.unique())
    unknown = sorted({name for pair in args.pair for name in pair} - set(experiments))
    if unknown:
        raise SystemExit(f"--pair names no mapped experiment: {unknown}. Mapped: {experiments}")
    pairs = list(dict.fromkeys(default_pairs(experiments) + [tuple(pair) for pair in args.pair]))
    rows, samples, n_units, first = [], {}, {}, {}
    for run in runs.itertuples():
        r, s, scored_on, units = score_run(run, args.split, args.targets, args.cell_factor, args.n_boot, args.seed)
        for key, value in scored_on.items():
            seen = first.setdefault((run.fold, *key), (run.run_id, value))
            if seen[1] != value:
                raise SystemExit(f"{run.run_id} and {seen[0]} ({run.fold}, {key}) were not scored on the same cells "
                                 "and trees: they cannot be resampled together")
        rows += r
        samples |= {(run.run_id, *k): v for k, v in s.items()}
        n_units |= {(run.run_id, *k): v for k, v in units.items()}
        print(f"{run.run_id}: scores reproduced from the files", flush=True)
    rows = pd.DataFrame(rows)
    out = args.out or args.results / "summary_maps"
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / f"map_runs_{args.split}.csv", index=False)
    cell_m = float(runs.cell_m.iloc[0])
    for target in args.targets:
        summary(rows, target).to_csv(out / f"map_summary_{args.split}_{target}.csv", index=False)
        for factor in args.cell_factor:
            side = f"{cell_m * factor:g}"
            table, paired = bootstrap(runs, rows, samples, n_units, target, factor, args.confidence, pairs)
            table.to_csv(out / f"map_bootstrap_{args.split}_{target}_cell{side}.csv", index=False)
            paired.to_csv(out / f"map_paired_{args.split}_{target}_cell{side}.csv", index=False)
            print(f"\n===== {target}, units of {side} m, {args.n_boot} samples =====")
            for metric in ("f1", "ap", "count_ratio"):
                show(table, paired, metric, args.split)
    (out / f"map_bootstrap_{args.split}.json").write_text(json.dumps(
        {"split": args.split, "targets": args.targets, "cell_factor": args.cell_factor, "cell_m": cell_m,
         "n_boot": args.n_boot, "seed": args.seed, "confidence": args.confidence, "pairs": pairs,
         "map_settings_sha256": runs["settings"].iloc[0], "merge": json.loads(runs["merge"].iloc[0]),
         "runs": sorted(runs.run_id)}, indent=1))
    print(f"\n{len(runs)} runs; every score reproduced from the saved files. The interval covers the choice of cells "
          f"within the scored areas, not other areas and not training randomness (seed_std, seed_se).\n→ {out}")


if __name__ == "__main__":
    main()
