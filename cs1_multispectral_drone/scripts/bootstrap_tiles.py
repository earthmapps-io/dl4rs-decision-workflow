"""Bootstrap intervals of the tile-level scores, and paired differences between models, fold by fold.

    python scripts/bootstrap_tiles.py --matches <results>/matches --block-tiles 5 1 10      # the paper
    python scripts/bootstrap_tiles.py --matches <results>/matches --pair "dfine_rgb_v1 l" "dfine_rgb_v1 s"

Input: the saved matches of the runs, Tree-Task and Tree-FM alike (scripts/export_matches.py;
src/detection/match_files.py). No model is run. Method (src/detection/bootstrap.py):
1. the non-overlapping tiles of a fold and split are grouped in blocks of `--block-tiles` × `--block-tiles` tiles
   (5 = about 25 m; 1 = single tiles). All runs of the fold must have been scored on the same tiles and reference
   boxes, or they are refused;
2. the blocks are drawn with replacement within each area, `--n-boot` times, seeded by `--seed` and the area: one
   set of draws for every model and seed of the fold and split, and the same draws for an area's validation tiles
   in every fold that trains on that area;
3. per sample: AP, and precision / recall / F1 at each run's own frozen validation threshold; the score of an
   experiment is the mean over its seeds, taken per sample;
4. percentile interval of the samples (2.5th and 97.5th percentiles for 95 %); for two experiments, the interval of
   their difference per sample.
The estimate is the score of all tiles. It is checked against the score stored with the matches.

Two kinds of uncertainty, reported side by side and never added up: the interval (the choice of evaluation blocks
within the scored area, for the trained weights) and `seed_std` (the standard deviation between seeds: training
randomness). Neither covers other areas or errors of the reference.

The fold `mean` is the mean of the folds, each resampled within its own area(s): an interval for these areas, not
for a new one. On validation the folds share areas, and with them their draws. With four held-out areas there is no
bootstrap over areas, so every fold has its own line. For a pair, `folds_a_better` counts the folds in which A scores
higher. No test statistic is computed.

Pairs that need no option (src/detection/experiments.py): MS − RGB, RGB + MS − MS and RGB + MS − RGB for every model
size with the three inputs, and the runs with the frozen DINOv3 backbone against D-FINE-S on RGB.

Output in `--out` (default: <matches>/../summary_tiles), <b> = block size in tiles:
    bootstrap_block<b>.csv   experiment, fold, split, seed ("mean" = mean over the seeds), metric, estimate, ci_low,
                             ci_high, boot_std, seed_std, n_seeds, n_units, n_tiles, n_gt
    paired_block<b>.csv      experiment_a, experiment_b, fold, split, metric, estimate_a, estimate_b, difference
                             (A − B), ci_low, ci_high, share_a_better, seed_std_a, seed_std_b, and for the fold
                             `mean`: n_folds, folds_a_better
    bootstrap_block<b>.json  the settings, and tiles and blocks per fold and split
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
from src.detection.bootstrap import (METRICS, area_weights, block_strata, interval_row, paired_row,  # noqa: E402
                                     replicate_scores, scores, tile_blocks, units_of)
from src.detection.experiments import default_pairs  # noqa: E402
from src.detection.match_files import exported_runs, read_info, read_split  # noqa: E402


def fold_number(fold: str) -> int:
    return int(fold[1:])


def load_runs(matches: Path) -> pd.DataFrame:
    """One row per exported run: folder, run_id, experiment, fold, seed, threshold, and the stored scores per split
    (`stored`: split → {ap, f1, …})."""
    rows = []
    for folder in exported_runs(matches):
        info = read_info(folder)
        rows.append({"folder": folder, "run_id": info["run_id"], "experiment": info["experiment"], "fold": info["fold"],
                     "seed": info["seed"], "threshold": info["threshold"], "stored": info["splits"]})
    runs = pd.DataFrame(rows)
    twice = runs[runs.duplicated(["experiment", "fold", "seed"], keep=False)] if len(runs) else runs
    if len(twice):
        raise SystemExit("more than one run of the same experiment, fold and seed: " + ", ".join(sorted(twice.run_id)))
    return runs


def fold_samples(runs: pd.DataFrame, split: str, block_tiles: int, n_boot: int, seed: int) -> tuple[dict, dict, dict]:
    """The runs of one fold on one split, all on the same draws: ({run_id: its scores on all tiles}, {run_id: {metric:
    (n_boot,) samples}}, {n_tiles, n_units, n_gt}). Refuses runs that were not scored on the same tiles and
    reference boxes."""
    point, samples, first, weights, meta = {}, {}, None, None, {}
    key = ["tile_id", "box", "tree_idx"]
    for run in runs.itertuples():
        tiles, reference, matched = read_split(run.folder, split)
        tiles = tiles.sort_values("tile_id").reset_index(drop=True)
        scored_on = (tiles.tile_id.tolist(), reference[key].sort_values(key).reset_index(drop=True))
        if first is None:
            first = (run.run_id, *scored_on)
            blocks = tile_blocks(tiles, block_tiles)
            # seeded by area, not by fold: an area's validation tiles get the same draws in every fold that holds them
            weights = area_weights(block_strata(tiles, blocks), n_boot, seed, ("val", "test").index(split), block_tiles)
            meta = {"n_tiles": len(tiles), "n_units": int(blocks.max()) + 1, "n_gt": len(reference)}
        elif scored_on[0] != first[1] or not scored_on[1].equals(first[2]):
            raise SystemExit(f"{run.run_id} and {first[0]} ({split}) were not scored on the same tiles and reference "
                             "boxes: their scores cannot be resampled together")
        units = units_of(tiles, reference, matched, blocks)
        point[run.run_id] = scores(units, run.threshold)
        stored = run.stored[split]
        for metric in ("ap", "f1"):
            if not np.isclose(point[run.run_id][metric], stored[metric], rtol=0, atol=1e-9, equal_nan=True):
                raise SystemExit(f"{run.run_id} {split} {metric}: {point[run.run_id][metric]} from the tables, "
                                 f"{stored[metric]} stored with them (export the run again)")
        samples[run.run_id] = replicate_scores(units, weights, run.threshold)
    return point, samples, meta


def experiment_scores(runs: pd.DataFrame, point: dict, samples: dict) -> dict:
    """Per experiment of one fold and split: {"seeds": [...], "point": {seed or "mean": {metric: value}},
    "samples": {seed or "mean": {metric: (n_boot,)}}, "seed_std": {metric: value}}. The mean over seeds is taken
    per sample (the seeds share the draws)."""
    out = {}
    for experiment, part in runs.groupby("experiment"):
        part = part.sort_values("seed")
        p = {int(r.seed): point[r.run_id] for r in part.itertuples()}
        s = {int(r.seed): samples[r.run_id] for r in part.itertuples()}
        p["mean"] = {m: float(np.mean([p[k][m] for k in s])) for m in METRICS}
        s["mean"] = {m: np.mean([s[k][m] for k in list(s)], axis=0) for m in METRICS}
        std = {m: float(np.std([p[k][m] for k in p if k != "mean"], ddof=1)) if len(part) > 1 else float("nan")
               for m in METRICS}
        out[experiment] = {"seeds": sorted(k for k in p if k != "mean"), "point": p, "samples": s, "seed_std": std}
    return out


def bootstrap(runs: pd.DataFrame, split: str, block_tiles: int, n_boot: int, seed: int, confidence: float,
              pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The interval table, the paired table and the units per fold of one split (see the module text)."""
    runs = runs[[split in stored for stored in runs.stored]]
    folds = sorted(runs.fold.unique(), key=fold_number)
    per_fold, meta = {}, {}
    for fold in folds:
        part = runs[runs.fold == fold]
        point, samples, meta[fold] = fold_samples(part, split, block_tiles, n_boot, seed)
        per_fold[fold] = experiment_scores(part, point, samples)
    rows, paired = [], []
    experiments = sorted({e for scored in per_fold.values() for e in scored})
    for experiment in experiments:
        have = [fold for fold in folds if experiment in per_fold[fold]]
        for fold in have:
            scored = per_fold[fold][experiment]
            for key in [*scored["seeds"], "mean"]:
                for m in METRICS:
                    rows.append({"experiment": experiment, "fold": fold, "split": split, "seed": key, "metric": m,
                                 **interval_row(scored["point"][key][m], scored["samples"][key][m], confidence),
                                 "seed_std": scored["seed_std"][m] if key == "mean" else float("nan"),
                                 "n_seeds": len(scored["seeds"]) if key == "mean" else 1, **meta[fold]})
        if have == folds and len(folds) > 1:              # the mean of the folds, each resampled within its area(s)
            for m in METRICS:
                estimate = float(np.mean([per_fold[f][experiment]["point"]["mean"][m] for f in folds]))
                values = np.mean([per_fold[f][experiment]["samples"]["mean"][m] for f in folds], axis=0)
                rows.append({"experiment": experiment, "fold": "mean", "split": split, "seed": "mean", "metric": m,
                             **interval_row(estimate, values, confidence), "seed_std": float("nan"),
                             "n_seeds": min(len(per_fold[f][experiment]["seeds"]) for f in folds),
                             "n_tiles": sum(meta[f]["n_tiles"] for f in folds),
                             "n_units": sum(meta[f]["n_units"] for f in folds),
                             "n_gt": sum(meta[f]["n_gt"] for f in folds)})
    for a, b in pairs:
        have = [fold for fold in folds if a in per_fold[fold] and b in per_fold[fold]]
        for fold in have:
            sa, sb = per_fold[fold][a], per_fold[fold][b]
            for m in METRICS:
                paired.append({"experiment_a": a, "experiment_b": b, "fold": fold, "split": split, "metric": m,
                               **paired_row(sa["point"]["mean"][m], sa["samples"]["mean"][m],
                                            sb["point"]["mean"][m], sb["samples"]["mean"][m], confidence),
                               "seed_std_a": sa["seed_std"][m], "seed_std_b": sb["seed_std"][m]})
        if have == folds and len(folds) > 1:
            for m in METRICS:
                est = {x: [per_fold[f][x]["point"]["mean"][m] for f in folds] for x in (a, b)}
                val = {x: np.mean([per_fold[f][x]["samples"]["mean"][m] for f in folds], axis=0) for x in (a, b)}
                diffs = np.array(est[a]) - np.array(est[b])
                paired.append({"experiment_a": a, "experiment_b": b, "fold": "mean", "split": split, "metric": m,
                               **paired_row(float(np.mean(est[a])), val[a], float(np.mean(est[b])), val[b], confidence),
                               "seed_std_a": float("nan"), "seed_std_b": float("nan"), "n_folds": len(folds),
                               "folds_a_better": int((diffs > 0).sum())})
    return pd.DataFrame(rows), pd.DataFrame(paired), meta


def show(table: pd.DataFrame, paired: pd.DataFrame, metric: str) -> None:
    """Print the mean-over-seeds rows of one metric: folds as rows, experiments as columns, and the pairs. The
    standard deviation between seeds stands next to every interval: the interval does not hold it."""
    def spread(*stds: float) -> str:
        return "" if any(np.isnan(s) for s in stds) else " ±" + " / ".join(f"{s:.3f}" for s in stds)
    part = table[(table.seed.astype(str) == "mean") & (table.metric == metric)]
    for split, rows in part.groupby("split", sort=False):
        text = rows.assign(cell=[f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]{spread(r.seed_std)}"
                                 for r in rows.itertuples()])
        wide = text.pivot(index="fold", columns="experiment", values="cell")
        order = sorted((f for f in wide.index if f != "mean"), key=fold_number) + [f for f in wide.index if f == "mean"]
        print(f"\n{metric}, {split} tiles: mean over seeds [95 % interval over blocks] ± standard deviation between "
              f"seeds\n{wide.loc[order].to_string()}")
    part = paired[paired.metric == metric] if len(paired) else paired
    for (split, a, b), rows in part.groupby(["split", "experiment_a", "experiment_b"], sort=False) if len(part) else []:
        lines = [f"  {r.fold:>5}: {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], A higher in "
                 f"{100 * r.share_a_better:.0f} % of the samples{spread(r.seed_std_a, r.seed_std_b)}"
                 for r in rows.itertuples()]
        print(f"\n{metric}, {split} tiles: {a}  minus  {b}   (± standard deviation between seeds of A / B)\n"
              + "\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=Path, required=True, help="the folder written by export_matches.py")
    ap.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    ap.add_argument("--block-tiles", type=int, nargs="+", default=[5],
                    help="block side in tiles (1 = single tiles); several values give one set of files each")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap samples")
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap draws")
    ap.add_argument("--confidence", type=float, default=0.95, help="confidence level of the intervals")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                    help="two experiment names (as in the tables), compared as A − B; may be given several times")
    ap.add_argument("--out", type=Path, help="default: <matches>/../summary_tiles")
    args = ap.parse_args()
    runs = load_runs(args.matches)
    if runs.empty:
        raise SystemExit(f"no exported run in {args.matches}: run export_matches.py first")
    experiments = sorted(runs.experiment.unique())
    unknown = sorted({name for pair in args.pair for name in pair} - set(experiments))
    if unknown:
        raise SystemExit(f"--pair names no exported experiment: {unknown}. Exported: {experiments}")
    pairs = list(dict.fromkeys(default_pairs(experiments) + [tuple(pair) for pair in args.pair]))
    out = args.out or args.matches.parent / "summary_tiles"
    out.mkdir(parents=True, exist_ok=True)
    for block in args.block_tiles:
        tables, paired, meta = [], [], {}
        for split in args.splits:
            table, pairs_table, meta[split] = bootstrap(runs, split, block, args.n_boot, args.seed, args.confidence, pairs)
            tables.append(table)
            paired.append(pairs_table)
        table, paired = pd.concat(tables, ignore_index=True), pd.concat(paired, ignore_index=True)
        table.to_csv(out / f"bootstrap_block{block}.csv", index=False)
        paired.to_csv(out / f"paired_block{block}.csv", index=False)
        (out / f"bootstrap_block{block}.json").write_text(json.dumps(
            {"block_tiles": block, "n_boot": args.n_boot, "seed": args.seed, "confidence": args.confidence,
             "pairs": pairs, "runs": len(runs), "units": meta}, indent=1))
        print(f"\n===== blocks of {block} × {block} tiles, {args.n_boot} samples =====")
        for metric in ("ap", "f1"):
            show(table, paired, metric)
    print(f"\nThe interval covers the choice of evaluation blocks within the scored area(s), not other areas and not "
          f"training randomness (the ± next to it, seed_std in the files).\n→ {out}")


if __name__ == "__main__":
    main()
