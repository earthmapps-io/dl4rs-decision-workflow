"""Tile-level scores of trained runs, saved so that they can be bootstrapped (scripts/bootstrap_tiles.py).

    python scripts/export_matches.py --results <results>            # every trained run (Tree-Task and Tree-FM)
    python scripts/export_matches.py --run <results>/<run_id>

For each run, best.pt is matched on
- the non-overlapping validation tiles of its fold, exactly as during training. The score threshold of the run at
  tile level is the one with the highest F1 on these tiles;
- the non-overlapping tiles of its held-out area. Don't care as in validation: there the records outside the
  validation split, here those outside the test split.
The tables go to `<results>/matches/<run_id>/` (src/detection/match_files.py: the scored tiles, the reference boxes,
the matched predictions, and info.json with the scores, the threshold and the cost of the training).

The tile level is a complement: the paper compares the models on the merged maps (scripts/evaluate.py,
scripts/bootstrap_maps.py). Only the tile build is read (no orthomosaic), and nothing is written into the run folders.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import rasterio  # noqa: F401  (import before torch: Windows DLL order)
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection.experiments import experiment_name  # noqa: E402
from src.detection.folds import load_tables, make_fold  # noqa: E402
from src.detection.map_eval import match_tiles  # noqa: E402
from src.detection.match_files import INFO_FILE, tile_table, write_info, write_split  # noqa: E402
from src.detection.metrics import average_precision, best_threshold, prf_at  # noqa: E402
from src.detection.samples import (NativeTiles, class_index, collate_for, inference_batches, ms_reading,  # noqa: E402
                                   rgb_training_ignore)
from src.runs import trained_detector  # noqa: E402
from src.utils import git_info, load_config, recorded_run  # noqa: E402


def trained_runs(results: Path, version: str | None = None, fold: str | None = None, seed: int | None = None) -> list[Path]:
    """Run folders in `results` whose training finished (config.json, summary.json and best.pt), smoke runs left
    out. `version`, `fold` and `seed` keep the runs with that value."""
    runs = []
    for run in sorted(p for p in Path(results).iterdir() if p.is_dir()):
        if not all((run / name).exists() for name in ("config.json", "summary.json", "best.pt")):
            continue
        cfg = json.loads((run / "config.json").read_text())["config"]
        wanted = ((version, cfg.get("version")), (fold, cfg["split"]["fold"]), (seed, cfg["seed"]))
        if not cfg.get("smoke") and all(want is None or want == found for want, found in wanted):
            runs.append(run)
    return runs


def load_run(run: Path, device: torch.device, tiles_root: Path | None = None) -> tuple:
    """A trained run as it was recorded: (config, class names, the detector with best.pt in eval mode, the tables of
    its tile build, its fold, code → class)."""
    record = recorded_run(run, tiles_root)
    cfg = record["config"]
    code_to_class, names = class_index(load_config(ROOT / "configs" / "class_maps.yaml")["maps"][cfg["class_map"]])
    det = trained_detector(run, record, len(names), device)
    tables = load_tables(Path(cfg["tiles_root"]))
    fold = make_fold(tables, cfg["split"]["fold"], code_to_class, cfg.get("smoke", False), cfg["seed"])
    return cfg, names, det, tables, fold, code_to_class


def open_run(run: Path, device: torch.device, tiles_root: Path | None = None, batch_size: int | None = None) -> tuple:
    """best.pt of `run`, ready to be matched on tiles of its fold: (config, fold, the records that are ignore in its
    training, `matches`). `matches(tiles, ignore_records)` is `match_tiles` on those tiles of the run's tile build,
    read as the run reads them, in batches of the run's batch size (or `batch_size`: each tile is predicted on its
    own, so only rounding can change)."""
    cfg, _, det, tables, fold, code_to_class = load_run(run, device, tiles_root)
    root = Path(cfg["tiles_root"])
    train_ignore = rgb_training_ignore(tables["trees"], cfg)

    def matches(tiles, ignore_records) -> tuple:
        ds = NativeTiles(root, tiles, tables["tile_trees"], code_to_class, fold=fold.name,
                         ignore_records=ignore_records, **ms_reading(cfg))
        loader = DataLoader(ds, batch_sampler=inference_batches(ds.tiles, batch_size or cfg["batch_size"]),
                            num_workers=cfg["num_workers"], collate_fn=collate_for(cfg))
        return match_tiles(det, loader, device, cfg)
    return cfg, fold, train_ignore, matches


def split_scores(matched: pd.DataFrame, n_gt: int, threshold: float) -> dict:
    """The scores of a split from its matches: n_gt, AP, and precision / recall / F1 at `threshold`."""
    at = prf_at(matched, n_gt, threshold)
    return {"n_gt": n_gt, "ap": average_precision(matched, n_gt), "precision": at["precision"],
            "recall": at["recall"], "f1": at["f1"]}


def export_run(run: Path, out: Path, device: torch.device, tiles_root: Path | None = None,
               batch_size: int | None = None) -> dict:
    """Match best.pt of `run` on its validation tiles and on the tiles of its held-out area, and write the tables and
    info.json to `out/<run name>/`. Returns the info."""
    cfg, fold, train_ignore, matches = open_run(run, device, tiles_root, batch_size)
    val, val_gt, _ = matches(fold.val_eval, fold.non_val_records | train_ignore)           # as in training
    threshold = best_threshold(val, len(val_gt))
    test_tiles = fold.test[fold.test.view_overlap0]       # non-overlapping, as the validation tiles in training
    non_test = {r for r, s in fold.record_split.items() if s != "test"}
    test, test_gt, _ = matches(test_tiles, non_test | train_ignore)
    tables = {"val": (tile_table(fold.val_eval), val_gt, val), "test": (tile_table(test_tiles), test_gt, test)}
    splits = {"val": split_scores(val, len(val_gt), threshold) | {"n_tiles": len(fold.val_eval)},
              "test": split_scores(test, len(test_gt), threshold) | {"n_tiles": len(test_tiles)}}
    folder = out / run.name
    for split, (tiles, reference, matched) in tables.items():
        write_split(folder, split, tiles, reference, matched)
    record = json.loads((run / "config.json").read_text())
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    info = {"run_id": cfg["run_id"], "experiment": experiment_name(cfg), "version": cfg["version"],
            "tag": cfg.get("tag") or "", "fold": fold.name, "seed": cfg["seed"], "test_aoi": fold.test_aoi,
            "model_size": cfg.get("model_size"), "overrides": cfg.get("overrides") or {},
            "manifests_sha256": record.get("manifests_sha256"), "threshold": threshold,
            "threshold_from": "the validation tiles, at this export", "splits": splits,
            # the cost of the training, for the cost table (cost_table.py)
            "training": {key: summary.get(key) for key in ("hours", "epochs", "best_epoch", "peak_memory_gb")},
            "git": git_info(), "exported": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_info(folder, info)             # last: a folder with info.json is complete
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="one run folder")
    ap.add_argument("--results", type=Path, help="a results folder: every trained run in it")
    ap.add_argument("--config", type=Path, help="with --results: only runs of this config (its `version`)")
    ap.add_argument("--fold", help="with --results: only this fold")
    ap.add_argument("--seed", type=int, help="with --results: only this seed")
    ap.add_argument("--out", type=Path, help="default: <results>/matches")
    ap.add_argument("--tiles-root", type=Path, help="the tile build, if it is not where the run recorded it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int,
                    help="tiles per inference step (default: the batch size of the run), for a GPU with less memory")
    args = ap.parse_args()
    if bool(args.run) == bool(args.results):
        raise SystemExit("give --run or --results")
    if args.run:
        runs, results = [args.run], args.run.parent
    else:
        version = yaml.safe_load(args.config.read_text(encoding="utf-8"))["version"] if args.config else None
        runs, results = trained_runs(args.results, version, args.fold, args.seed), args.results
        if not runs:
            raise SystemExit(f"no trained run in {args.results} for config {version}, fold {args.fold}, seed {args.seed}")
    out = args.out or results / "matches"
    for run in runs:
        if (out / run.name / INFO_FILE).exists():
            print(f"{run.name}: exported already")
            continue
        info = export_run(run, out, torch.device(args.device), args.tiles_root, args.batch_size)
        print(f"{run.name}: " + " | ".join(f"{split} {s['n_tiles']} tiles, {s['n_gt']} boxes, AP {s['ap']:.4f}, "
                                           f"F1 {s['f1']:.4f}" for split, s in info["splits"].items())
              + f" | threshold {info['threshold']:.3f}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                     # the next run may be a larger model
    print(f"→ {out}")


if __name__ == "__main__":      # the data-loader workers import this file again on Windows
    main()
