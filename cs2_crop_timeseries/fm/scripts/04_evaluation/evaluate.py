"""Evaluate the best model of a run on a split, per fold: load it, predict, score, write the metrics.

train.py only trains and validates. This script is the one place where a saved model is scored,
for any split, with the same code for every model (src/evaluation.py). For every fold folder:
  1. load <fold>/model_seed<seed>.pt, the model of the epoch with the best val metric, and rebuild
     it from the config saved with it,
  2. predict the split's year of that fold (the whole year, all tiles),
  3. save the predictions and write the metrics, per seed and averaged over the seeds.

--run-dir is a run folder (all its folds) or one fold folder. `--seeds` lists the seeds to score
(default: all seeds of the fold, from its config.json).

Usage:
    python scripts/04_evaluation/evaluate.py --run-dir results/<run_id> --split test          # every fold
    python scripts/04_evaluation/evaluate.py --run-dir results/<run_id>/test_2025 --split test --seeds 7777
Output, in every fold folder:
        predictions_<split>_seed<seed>.npy   uint8 (N, 128, 128) class ids
        metrics.csv    seed, split, metric, value   (rows of this seed and split are replaced)
        metrics_summary.csv  split, metric, mean, std, n_seeds, seeds   (over the seeds given)
        per_class.csv  seed, split, class_id, tp, fp, fn, support, precision, recall, f1, iou, name, group, excluded

Scoring the test year is an explicit, separate step (--split test): train.py never reads it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from classes import load_class_table  # noqa: E402
from config import DATA_DIR  # noqa: E402
from data import TileDataset  # noqa: E402
from evaluation import evaluate_run, fold_dirs, split_year, write_seed_summary  # noqa: E402
from models import load_model  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from training import predict_with_loss  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREDICT_BATCH = 16          # tiles per step, as in train.py


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="seeds to score and average (default: all seeds in the run's config.json)")
    parser.add_argument("--n-tiles", type=int, default=None, help="only the first n tiles (smoke test)")
    args = parser.parse_args()

    for fold_dir in fold_dirs(args.run_dir):
        evaluate_fold(fold_dir, args.split, args.seeds, args.n_tiles)


def evaluate_fold(fold_dir: Path, split: str, seeds: list[int] | None, n_tiles: int | None) -> None:
    """Predict and score `split` of one fold folder for `seeds` (default: all seeds of the fold)."""
    seeds = seeds or json.loads((fold_dir / "config.json").read_text())["seed"]
    year = split_year(fold_dir, split)
    tiles = TileDataset([year], DATA_DIR, n_tiles)
    name = f"{fold_dir.parent.name}/{fold_dir.name}"

    for seed in seeds:
        model_path = fold_dir / f"model_seed{seed}.pt"
        if not model_path.exists():
            sys.exit(f"No saved model at {model_path.resolve()}: train this fold and seed first (train.py).")
        model, ckpt = load_model(model_path, DEVICE)
        cfg = ckpt["config"]
        assert cfg["n_classes"] == len(load_class_table()), "the model was trained with other classes"
        assert cfg["fold"] == fold_dir.name, f"{model_path} was trained on fold {cfg['fold']}"
        print(f"{name}, seed {seed}: best model {cfg['model']} from epoch {ckpt['epoch']} "
              f"(chosen on val {cfg['selection_metric']}); scoring {split} ({year}, {len(tiles)} tiles)")

        np.save(fold_dir / f"predictions_{split}_seed{seed}.npy",
                predict_with_loss(model, DataLoader(tiles, batch_size=PREDICT_BATCH), f"predict {split}")[0])
        scores, c = evaluate_run(fold_dir, split, seed, DATA_DIR, n_tiles)
        print(f"{c['labelled_pixels']:,} labelled pixels, {c['no_class_predicted_pixels']:,} predicted as no class "
              f"(background or no prediction; errors)")
        for m, v in scores.items():
            print(f"  {m:<17} {v:.4f}")

    summary = write_seed_summary(fold_dir, split, seeds)
    print(f"\n{name} {split} ({year}), mean \u00b1 std over seeds {seeds}:")
    for r in summary.itertuples():
        print(f"  {r.metric:<17} {r.mean:.4f} \u00b1 {r.std:.4f}")

if __name__ == "__main__":
    main()
