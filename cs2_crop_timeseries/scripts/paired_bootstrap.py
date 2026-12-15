"""Paired block bootstrap: is run A better than run B on the same split, and by how much?

A and B can be different models or the same model with a different config (e.g. augmentation).
Both are scored on exactly the same bootstrap samples of spatial blocks, and the interval is that
of the difference A - B per sample. Errors that both runs share (blocks that are hard for any
model) cancel in the difference, so this interval is narrower than comparing the two separate
intervals, and it answers the question that a comparison asks.

Method (src/bootstrap.py):
  1. one confusion matrix per tile and model seed, from the saved predictions_<split>_seed<s>.npy
     of each run and the reference labels predictions_<split>_labels.npy (scripts/predict.py),
  2. group the tiles with at least one labelled pixel into blocks of `--block-tiles` x
     `--block-tiles` adjacent tiles and sum their matrices (the blocks follow from the labels,
     so they are the same for both runs),
  3. draw the blocks with replacement, `--n-boot` times, seeded by `--seed`: one set of draws for
     both runs and all their model seeds,
  4. per sample, the score of each run is the mean over its model seeds, scored with the code of
     metrics.csv, with the class set fixed to the classes that occur in the whole split,
  5. per sample, the difference A - B; percentile interval of these differences.

The interval covers the choice of evaluation area within the one year of the split. It does not
cover variation between years, training randomness (seed_std_a / seed_std_b: std over the model
seeds of each run, for reference), or errors in the LNF labels.
Compare configurations on val. Use test only for runs whose configuration was fixed beforehand.

From the other case study, adapted to ours: class ids are translated by src.metrics.confusion
(background not scored, a pixel predicted as background left out, as in metrics.csv), scores are
fractions (metrics.csv: %), and `iou`, `precision`, `recall` here are metrics.csv's iou_macro,
precision_macro, recall_macro. The predictions agree with metrics.csv to within METRICS_CSV_TOLERANCE
(TSViT predicts in bfloat16, so a few pixels can differ: scripts/predict.py); more stops the script.

Usage (from the case-study folder, after scripts/predict.py for both runs and the split):
    python scripts/paired_bootstrap.py --run-a results/<run_a> --run-b results/<run_b> --split val
Output (in --out-dir, default results/comparisons/<run_a>__vs__<run_b>/; <b> = --block-tiles):
        paired_<split>_block<b>.csv   split, metric, class_id, class_name, estimate_a, estimate_b, difference,
                                      ci_low, ci_high, share_a_better, seed_std_a, seed_std_b
                                      (class_id empty = overall metric; difference = A - B)
        paired_<split>_block<b>_replicates.csv   replicate, metric, value_a, value_b, difference (overall metrics)
        paired_<split>_block<b>.json  settings, model seeds, the config keys in which the runs differ
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # the case-study folder
sys.path.insert(0, str(ROOT))
from src.bootstrap import (OVERALL_METRICS, PER_CLASS_METRICS, block_confusion_matrices, block_ids,  # noqa: E402
                           percentile_interval, resample_weights, scores_fixed_classes, seed_mean_scores,
                           tile_confusion_matrices)
from src.common import class_tables  # noqa: E402
from src.metrics.confusion import to_bootstrap_ids  # noqa: E402

PIXEL_SIZE_M = 10
# config keys that must be equal, or the two runs are not scored on the same labels and tiles
MUST_MATCH = ("split", "split_id", "fold", "years", "tile_size", "labels")
N_CLASSES = 21                # lv2 ids 1..21 of upstream (0 = background, not scored), as 0..20 here
N_UNSEEN = 0                  # every lv2 class of the val and test year occurs in the train years
METRICS_CSV_NAMES = {"overall_accuracy": "overall_accuracy", "f1_macro": "f1_macro", "iou": "iou_macro",
                     "precision": "precision_macro", "recall": "recall_macro"}  # here -> metrics.csv
METRICS_CSV_TOLERANCE = 0.05  # percentage points


def config_differences(a: dict, b: dict) -> dict[str, list]:
    """{key: [value in a, value in b]} for every config key whose value differs (seeds left out)."""
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if k != "seed" and a.get(k) != b.get(k)}


def run_tile_cms(run_dir: Path, split: str, seeds: list[int], y_true: np.ndarray, n_classes: int) -> list[np.ndarray]:
    """One (N, K+1, K+1) array of per-tile confusion matrices per model seed of a run."""
    cms = []
    for s in seeds:
        path = run_dir / f"predictions_{split}_seed{s}.npy"
        if not path.exists():
            sys.exit(f"no {path}: run scripts/predict.py --run-dir {run_dir} --split {split} first")
        cms.append(tile_confusion_matrices(*to_bootstrap_ids(y_true, np.load(path)), n_classes))
    return cms


def check_against_metrics_csv(run_dir: Path, split: str, seeds: list[int], tile_cms: list[np.ndarray],
                              classes: np.ndarray, n_unseen: int) -> pd.Series:
    """Assert that the scores of all tiles equal the run's metrics.csv (the metrics it holds for the split,
    to within METRICS_CSV_TOLERANCE); return the std over its seeds, in metrics.csv's names and %."""
    m = pd.read_csv(run_dir / "metrics.csv")
    m = m[(m.split == split) & m.seed.isin(seeds)]
    for s, cms in zip(seeds, tile_cms):
        here = scores_fixed_classes(cms.sum(axis=0), classes, n_unseen)[0]
        reported = m[m.seed == s].set_index("metric").value
        assert len(reported), f"{run_dir.name} seed {s}: no {split} rows in metrics.csv (run scripts/evaluate.py)"
        for metric in OVERALL_METRICS:
            name = METRICS_CSV_NAMES[metric]
            if name in reported:  # val rows hold overall_accuracy, iou_macro, f1_macro only
                assert np.isclose(100 * here[metric], reported[name], rtol=0, atol=METRICS_CSV_TOLERANCE), \
                    f"{run_dir.name} seed {s} {name}: {100 * here[metric]} here, {reported[name]} in metrics.csv"
    std = m.groupby("metric").value.std(ddof=0) / 100       # ddof=0; as fractions, like the scores here
    return std.rename(index={v: k for k, v in METRICS_CSV_NAMES.items()})  # under the names used here


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--seeds-a", type=int, nargs="+", default=None, help="model seeds of run A (default: all)")
    parser.add_argument("--seeds-b", type=int, nargs="+", default=None, help="model seeds of run B (default: all)")
    parser.add_argument("--block-tiles", type=int, default=4, help="block side in tiles (1 = tile bootstrap)")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap samples")
    parser.add_argument("--seed", type=int, default=0, help="seed of the bootstrap draws")
    parser.add_argument("--confidence", type=float, default=0.95, help="confidence level of the intervals")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    assert args.run_a.resolve() != args.run_b.resolve(), "run A and run B are the same folder"
    config_a = json.loads((args.run_a / "config.json").read_text())
    config_b = json.loads((args.run_b / "config.json").read_text())
    for k in MUST_MATCH:
        assert config_a.get(k) == config_b.get(k), f"runs differ in {k}: {config_a.get(k)} vs {config_b.get(k)}"
    seeds_a, seeds_b = args.seeds_a or config_a["seed"], args.seeds_b or config_b["seed"]

    (year,) = config_a["years"][args.split]
    names_by_id = {i: n for n, i in class_tables()[0]["lv2"].items()}  # upstream's ids
    table = pd.DataFrame({"class_id": np.arange(N_CLASSES), "name": [names_by_id[i + 1] for i in range(N_CLASSES)]})
    y_true = np.load(args.run_a / f"predictions_{args.split}_labels.npy")  # the reference as scored (predict.py)
    corners = pd.read_csv(args.run_a / f"predictions_{args.split}_tiles.csv")  # the same tile order
    assert np.array_equal(y_true, np.load(args.run_b / f"predictions_{args.split}_labels.npy")) and \
        corners.equals(pd.read_csv(args.run_b / f"predictions_{args.split}_tiles.csv")), "the runs have other tiles"
    n_unseen = N_UNSEEN

    tiles_a = run_tile_cms(args.run_a, args.split, seeds_a, y_true, len(table))
    tiles_b = run_tile_cms(args.run_b, args.split, seeds_b, y_true, len(table))
    labelled = (y_true != 0).any(axis=(1, 2))                # from the labels: the same for every run and seed
    classes = np.isin(np.arange(1, N_CLASSES + 1), np.unique(y_true))  # classes with true pixels in the split
    std_a = check_against_metrics_csv(args.run_a, args.split, seeds_a, tiles_a, classes, n_unseen)
    std_b = check_against_metrics_csv(args.run_b, args.split, seeds_b, tiles_b, classes, n_unseen)

    tile_size_m = config_a["tile_size"] * PIXEL_SIZE_M
    blocks = block_ids(corners["left"].to_numpy()[labelled], corners["top"].to_numpy()[labelled], args.block_tiles,
                       tile_size_m)
    units_a = [block_confusion_matrices(cms[labelled], blocks) for cms in tiles_a]
    units_b = [block_confusion_matrices(cms[labelled], blocks) for cms in tiles_b]
    n_units = len(units_a[0])
    weights = resample_weights(n_units, args.n_boot, np.random.default_rng(args.seed))   # shared by A and B
    point_a, point_class_a, boot_a, boot_class_a = seed_mean_scores(units_a, weights, classes, n_unseen)
    point_b, point_class_b, boot_b, boot_class_b = seed_mean_scores(units_b, weights, classes, n_unseen)

    rows, replicates = [], []
    for m in OVERALL_METRICS:
        diff = boot_a[m] - boot_b[m]
        lo, hi = percentile_interval(diff, args.confidence)
        rows.append({"split": args.split, "metric": m, "class_id": "", "class_name": "",
                     "estimate_a": point_a[m], "estimate_b": point_b[m], "difference": point_a[m] - point_b[m],
                     "ci_low": lo, "ci_high": hi, "share_a_better": float((diff > 0).mean()),
                     "seed_std_a": std_a.get(m, np.nan), "seed_std_b": std_b.get(m, np.nan)})
        replicates.append(pd.DataFrame({"replicate": np.arange(args.n_boot), "metric": m,
                                        "value_a": boot_a[m], "value_b": boot_b[m], "difference": diff}))
    names = table.set_index("class_id").name
    for m in PER_CLASS_METRICS:
        diff = boot_class_a[m] - boot_class_b[m]
        lo, hi = percentile_interval(diff, args.confidence)
        for c in np.flatnonzero(classes):
            rows.append({"split": args.split, "metric": m, "class_id": int(c), "class_name": names[c],
                         "estimate_a": point_class_a[m][c], "estimate_b": point_class_b[m][c],
                         "difference": point_class_a[m][c] - point_class_b[m][c], "ci_low": lo[c], "ci_high": hi[c],
                         "share_a_better": float((diff[:, c] > 0).mean()), "seed_std_a": np.nan, "seed_std_b": np.nan})
    result = pd.DataFrame(rows)

    out_dir = args.out_dir or ROOT / "results" / "comparisons" / f"{args.run_a.name}__vs__{args.run_b.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"paired_{args.split}_block{args.block_tiles}"
    result.to_csv(f"{stem}.csv", index=False)
    pd.concat(replicates, ignore_index=True).to_csv(f"{stem}_replicates.csv", index=False)
    block_m = args.block_tiles * tile_size_m
    tiles_per_block = np.bincount(blocks)
    Path(f"{stem}.json").write_text(json.dumps({
        "run_a": args.run_a.name, "run_b": args.run_b.name, "difference": "A - B",
        "model_seeds_a": seeds_a, "model_seeds_b": seeds_b, "score_per_run": "mean over its model seeds",
        "config_differences": config_differences(config_a, config_b),
        "split": args.split, "year": year,
        "unit": f"block of {args.block_tiles} x {args.block_tiles} tiles ({block_m:.0f} m)",
        "block_tiles": args.block_tiles, "block_size_m": block_m, "n_blocks": n_units,
        "tiles_per_block_min_max": [int(tiles_per_block.min()), int(tiles_per_block.max())],
        "n_tiles": int(labelled.sum()), "n_boot": args.n_boot, "bootstrap_seed": args.seed,
        "confidence": args.confidence, "interval": "percentile, of the paired differences",
        "n_classes_in_macro": int(classes.sum()), "n_unseen_classes_in_macro": n_unseen,
        "not_in_the_intervals": ["variation between years", "training randomness (see seed_std_a, seed_std_b)",
                                 "errors in the LNF reference labels"]}, indent=2, default=str))

    print(f"A = {args.run_a.name} (seeds {seeds_a})\nB = {args.run_b.name} (seeds {seeds_b})")
    print(f"{args.split} ({year}): {int(labelled.sum())} tiles in {n_units} blocks of {args.block_tiles} x "
          f"{args.block_tiles} tiles ({block_m:.0f} m), {args.n_boot} paired samples (seed {args.seed})")
    print(f"  {'metric':<17} {'A':>7} {'B':>7} {'A - B':>8}  {100 * args.confidence:.0f}% interval of A - B   share A better")
    for r in result[result.class_id == ""].itertuples():
        print(f"  {r.metric:<17} {r.estimate_a:7.4f} {r.estimate_b:7.4f} {r.difference:+8.4f}  "
              f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]   {r.share_a_better:.3f}")
    print(f"saved {stem}.csv, _replicates.csv, .json")


if __name__ == "__main__":
    main()