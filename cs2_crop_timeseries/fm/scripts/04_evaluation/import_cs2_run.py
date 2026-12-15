"""Bring the leave-one-year-out predictions of a case study 2 experiment (e.g. TSViT, E10.2) into this
case study as a run folder with one folder per fold, laid out like a run of train.py.

The source folder (copied from case study 2) holds one folder per fold, <experiment>_test_<year>/,
with per seed predictions_<split>_seed<s>.npy and the tile positions in predictions_<split>_tiles.csv
(split val and test). Test years can have a second part, predictions_test_incomplete_seed<s>.npy with
predictions_test_incomplete_tiles.csv: the 8 cubes of 2025 whose Sentinel-2 series ends in July. Every
part is used, so every tile of the year has a prediction. The source is never changed.

Per fold:
  1. check that case study 2 used the fold's years of configs/splits/<split_id>.json,
  2. tiles -> the tile order of data/labels/<year>.npz, by position (src/cs2_import.py); every tile
     must be filled exactly once,
  3. score val and test of every seed with the shared evaluation code (src/evaluation.py), as for the
     runs here, so the best val seed (make_map.py) and the val precision per class (sample_map.py)
     come from the same code for both case studies.

Both case studies use upstream's class ids and label rule (classes.py, label_rule.py), so the
predictions are used as saved. A predicted background (0) is "no class", an error, as here.

Usage:
    python scripts/04_evaluation/import_cs2_run.py --src results/predictions_tsvit_cs2_cv --experiment E10.2
Output: results/<run_id>/ (run id <YYYYmmdd_HHMMSS>_<version>_tsvit_<tag>, default tag cs2), with
        config.json  the shared settings and the source
        test_<year>/ per fold: config.json (fold, fold_years, as train.py; best_epoch per seed from
                     <seed>/test_metrics.json of case study 2), predictions_<split>_seed<s>.npy
                     (uint8 (N, 128, 128) class ids 0..K, tile order of the year), metrics.csv,
                     per_class.csv, metrics_summary.csv (val and test rows)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from classes import NO_DATA, load_class_table  # noqa: E402
from config import DATA_DIR, BASE, run_id  # noqa: E402
from cs2_import import place_tiles  # noqa: E402
from evaluation import evaluate_run, write_seed_summary  # noqa: E402
from label_rule import LABEL_RULE  # noqa: E402
from splits import FOLDS, fold_years  # noqa: E402

SPLITS = ("val", "test")
PARTS = ("", "_incomplete")            # file name parts of the complete and the incomplete cubes
SOURCE_KEYS = ("model", "script", "epochs", "learning_rate", "batch_size", "upstream_args", "hyperparameter_choice",
               "experiment_file", "created", "git_commit")


def import_split(src: Path, split: str, year: int, seed: int, n_classes: int) -> np.ndarray:
    """(N, 128, 128) predictions of `seed` on `split` in the tile order of `year`, from every part."""
    labels = np.load(DATA_DIR / "labels" / f"{year}.npz")
    assert str(labels.get("label_rule", "")) == LABEL_RULE, f"labels of {year} were not made with {LABEL_RULE}"
    out = np.full((len(labels["left"]), 128, 128), NO_DATA, dtype=np.uint8)
    filled = np.zeros(len(out), dtype=bool)
    for part in PARTS:
        pred_path = src / f"predictions_{split}{part}_seed{seed}.npy"
        if not pred_path.exists():
            continue
        tiles = pd.read_csv(src / f"predictions_{split}{part}_tiles.csv")
        pred = np.load(pred_path)
        assert pred.min() >= 0 and pred.max() <= n_classes, f"{pred_path}: ids outside 0..{n_classes}"
        place_tiles(pred, tiles.left.to_numpy(), tiles.top.to_numpy(), labels["left"], labels["top"], out, filled)
    assert filled.all(), f"{src.name} {split} seed {seed}: {(~filled).sum()} tiles of {year} have no prediction"
    return out


def tested_epoch(seed_dir: Path) -> int:
    """The epoch a case study 2 seed kept: test_metrics.json of its training, or published_config.json of a
    published checkpoint (scripts/fetch_checkpoints.py of case study 2)."""
    if (seed_dir / "test_metrics.json").exists():
        return json.loads((seed_dir / "test_metrics.json").read_text())["best_epoch"]
    return json.loads((seed_dir / "published_config.json").read_text())["best_epoch"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="folder with <experiment>_test_<year>/ of case study 2")
    parser.add_argument("--experiment", required=True, help="case study 2 experiment id, e.g. E10.2 (TSViT)")
    parser.add_argument("--tag", default="cs2", help="run id: <YYYYmmdd_HHMMSS>_<version>_tsvit_<tag>")
    args = parser.parse_args()

    sources = {fold: args.src / f"{args.experiment}_{fold}" for fold in FOLDS}
    missing = [str(p) for p in sources.values() if not p.is_dir()]
    if missing:
        sys.exit(f"missing fold folders: {missing}")
    table = load_class_table()
    k = len(table)
    first = json.loads((sources["test_2021"] / "config.json").read_text())
    seeds = sorted(first["seed"])

    shared = {"version": BASE["version"], "model": first["model"], "seed": seeds, "split": BASE["split"],
              "tile_size": BASE["tile_size"], "tile_overlap": BASE["tile_overlap"],
              "class_level": BASE["class_level"], "n_classes": k, "label_rule": LABEL_RULE,
              "source": f"case study 2, experiment {args.experiment}, predictions copied to {args.src.as_posix()}",
              "source_config": {key: first.get(key) for key in SOURCE_KEYS},
              "imported_with": "scripts/04_evaluation/import_cs2_run.py"}
    run_dir = ROOT / "results" / run_id({"version": BASE["version"], "model": first["model"]}, args.tag)
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(shared | {"run_id": run_dir.name}, indent=2))

    for fold, src in sources.items():
        src_cfg = json.loads((src / "config.json").read_text())
        years = fold_years(fold)
        assert src_cfg["fold"] == fold and src_cfg["years"] == years, f"{src}: years {src_cfg['years']} != {years}"
        assert sorted(src_cfg["seed"]) == seeds, f"{src}: seeds {src_cfg['seed']} != {seeds}"
        fold_dir = run_dir / fold
        fold_dir.mkdir()
        best_epoch = {str(s): tested_epoch(src / f"seed{s}") for s in seeds}
        (fold_dir / "config.json").write_text(json.dumps(shared | {
            "run_id": run_dir.name, "fold": fold, "fold_years": years, "train_years": years["train"],
            "best_epoch": best_epoch, "source_fold": src.name,
            "source_config": {key: src_cfg.get(key) for key in SOURCE_KEYS}}, indent=2))
        for split in SPLITS:
            (year,) = years[split]
            for seed in seeds:
                np.save(fold_dir / f"predictions_{split}_seed{seed}.npy", import_split(src, split, year, seed, k))
                scores, _ = evaluate_run(fold_dir, split, seed, DATA_DIR)
                print(f"{fold} {split} ({year}) seed {seed}: " + ", ".join(f"{m} {v:.4f}" for m, v in scores.items()))
            write_seed_summary(fold_dir, split, seeds)
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
