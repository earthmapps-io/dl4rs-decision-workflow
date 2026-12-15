"""The maps of a trained run (Tree-Task or Tree-FM): its validation map, then, once, the map of its held-out area.

    python scripts/evaluate.py --run results/<run_id> --split val --map-config configs/map_v1.yaml
    python scripts/evaluate.py --run results/<run_id> --map-config configs/map_v1.yaml [--device cpu]
    python scripts/evaluate.py --run results/<run_id> --tiles-root <tile build> --data <dataset folder>

`--split val`: best.pt on the validation map of the run's fold; the F1-optimal threshold and the merge rule are
frozen in threshold.json. The training scripts do this themselves at their end, so it is needed only for a run
trained with --train-only or built from a published checkpoint (scripts/fetch_checkpoints.py).

`--split test` (the default): the held-out area, with the threshold and merge rule frozen on validation. Writes the
tree map (predictions_test.gpkg, local metres), test rows in metrics.csv, counts per 25 m cell, recall by stratum
and the per-tree match rows (matches_test.parquet). Everything is computed first and published into the run folder
only when complete; a scoring cut off before that leaves nothing there and may run again, one cut off while
publishing is finished by the next call without scoring again.
Requires threshold.json and refuses to run twice: the held-out area influences no choice. The map settings are those
recorded with the validation map; `--map-config` must name the same settings (else refused).

The tiles and the orthomosaics are read from the paths recorded in the run, unless given anew (--tiles-root, --data,
or CS1_TILES_ROOT, CS1_DATA_DIR); the fold manifests found there must be the ones the run was trained on.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import rasterio  # noqa: F401  (import before torch: Windows DLL order)
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection.folds import load_tables, make_fold  # noqa: E402
from src.detection.map_eval import (default_map_settings, evaluate_region, load_map_settings,  # noqa: E402
                                    validation_map)
from src.detection.map_product import finish_or_discard  # noqa: E402
from src.detection.merge import rule_name  # noqa: E402
from src.detection.samples import class_index  # noqa: E402
from src.runs import trained_detector  # noqa: E402
from src.utils import git_info, load_config, recorded_run, setup_logging  # noqa: E402


def frozen_settings(frozen: dict, cfg: dict, map_config: Path | None) -> tuple[dict, dict]:
    """The map settings and merge rule of the validation map (threshold.json). A map config given here must resolve
    to the same settings."""
    settings = frozen.get("map_settings") or default_map_settings(cfg)
    if map_config is not None:
        given = load_map_settings(map_config)
        if given["sha256"] != settings["sha256"]:
            raise SystemExit(f"--map-config {map_config} ({given['version']}, {given['sha256'][:12]}) is not the map "
                             f"config of the validation map ({settings['version']}, {settings['sha256'][:12]}): the "
                             "threshold and merge were chosen with that one, so the held-out map uses it too")
    return settings, frozen.get("merge") or settings["merge"]


def check_not_scored(run: Path) -> bool:
    """Before the held-out area is scored: True when an earlier scoring was complete and is published now (nothing is
    scored again); SystemExit when the area was scored already. The scores are written before the map, so either
    one shows that the area was scored (an evaluation interrupted between the two must not get a second look)."""
    state = finish_or_discard(run, "test")
    if state == "published":
        print(f"{run}: an earlier scoring of the held-out area was complete but not published; published now, "
              "nothing scored again")
        return True
    if state == "discarded":
        print(f"{run}: an earlier scoring of the held-out area was cut off before it wrote anything; removed")
    metrics = run / "metrics.csv"
    if (run / "predictions_test.gpkg").exists() or \
            (metrics.exists() and (pd.read_csv(metrics).split == "test").any()):
        raise SystemExit("the held-out area of this run was scored already (test map or test rows in metrics.csv); "
                         "the held-out area is scored once")
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tiles-root", type=Path, help="the tile build, if it is not where the run recorded it")
    ap.add_argument("--data", type=Path, help="the dataset folder with the orthomosaics, likewise")
    ap.add_argument("--map-config", type=Path,
                    help="val: the map settings (configs/map_v1.yaml; default: the run's config). test: must be the "
                         "map config of the validation map (checked)")
    ap.add_argument("--batch-size", type=int,
                    help="tiles per inference step (default: the batch size of the run), for a GPU with less memory. "
                         "Every tile is predicted on its own, with its own padding, so only rounding can change")
    args = ap.parse_args()
    frozen = args.run / "threshold.json"
    if args.split == "test":
        if not frozen.exists():
            raise SystemExit("no threshold.json: the validation map chooses it first (--split val)")
        if check_not_scored(args.run):
            return
    elif not (args.run / "summary.json").exists():
        raise SystemExit(f"{args.run} has no summary.json: its training is not finished")
    record = recorded_run(args.run, args.tiles_root, args.data)
    cfg = record["config"]
    if args.batch_size:
        print(f"inference in batches of {args.batch_size} tiles (the run's batch size: {cfg['batch_size']})")
        cfg = {**cfg, "batch_size": args.batch_size}
    code_to_class, names = class_index(load_config(ROOT / "configs" / "class_maps.yaml")["maps"][cfg["class_map"]])
    device = torch.device(args.device)
    det = trained_detector(args.run, record, len(names), device)
    tables = load_tables(Path(cfg["tiles_root"]))
    fold = make_fold(tables, cfg["split"]["fold"], code_to_class, cfg.get("smoke", False), cfg["seed"])
    if args.split == "val":
        settings = load_map_settings(args.map_config) if args.map_config else default_map_settings(cfg)
        validation_map(det, cfg, tables, fold, code_to_class, names, device, args.run,
                       setup_logging(args.run / "run_log.txt"), settings)
        return
    frozen = json.loads(frozen.read_text())
    threshold = frozen["threshold"]
    settings, rule = frozen_settings(frozen, cfg, args.map_config)
    log = setup_logging(args.run / "test_log.txt")
    scoring = git_info()
    log.info(f"TEST {fold.test_aoi} of {cfg['run_id']} with the frozen validation threshold {threshold:.4f} and merge "
             f"{rule_name(rule)} | map settings {settings['version']} ({settings['sha256'][:12]}) | tiles "
             f"{cfg['tiles_root']} | code at scoring {scoring} (at training: {record['git']})")
    evaluate_region(det, cfg, tables, fold, "test", code_to_class, names, device, args.run, log, threshold=threshold,
                    settings=settings, merge_rule=rule,
                    provenance={"checkpoint_sha256": record["checkpoint"]["safetensors_sha256"],
                                "git_sha": record["git"]["sha"], "git_sha_scoring": scoring["sha"]})


if __name__ == "__main__":
    main()
