"""Train the D-FINE detector on one leave-one-area-out fold, then validate it on the map and freeze the threshold.

    python scripts/train.py --fold F7 --seed 0 --map-config configs/map_v1.yaml          # RGB (GPU)
    python scripts/train.py --fold F7 --seed 0 --config configs/dfine_ms_v1.yaml --map-config configs/map_v1.yaml
    python scripts/train.py --fold F7 --seed 0 --config configs/dfine_fusion_v1.yaml --map-config configs/map_v1.yaml
    python scripts/train.py --fold F9 --smoke --device cpu         # minutes: a few tiles, a few steps
    python scripts/train.py --resume results/<run_id>              # continue a run that was cut off
    python scripts/train.py --fold F9 --set epochs=20 --set learning_rate=1e-4 --tag lr1e-4   # any config key
    python scripts/train.py --fold F7 --train-only                 # step 1 only; step 2: evaluate.py --split val

The paper trains folds F7, F8, F9, F10 with seeds 0, 1, 2 for each of the three configs. The configs hold the same
settings and differ only in `bands` (and the sections that follow from it).

1. training with early stopping on the fold's non-overlapping validation tiles → best.pt, last.pt, and the learning
   curves: train_log.csv (training losses) and eval_log.csv (validation and training-probe AP and loss per epoch);
2. map-level validation: best.pt on every window of the validation map → merge → match → F1-optimal threshold (and,
   with a map config that lists candidates, the merge rule) → threshold.json. The map settings come from
   `--map-config` (configs/map_v1.yaml, the paper), else from the run's config. Windows the tile build did not
   write are read from the orthomosaics of the dataset (--data or CS1_DATA_DIR). `--train-only` stops after step 1;
   scripts/evaluate.py --split val then does step 2 on the same best.pt.
The held-out area is never read here; scripts/evaluate.py scores it once.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import rasterio  # noqa: F401  (import before torch: Windows DLL order)
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection.dfine import feature_strides, load_detector  # noqa: E402
from src.detection.engine import make_train_loader, resolve_schedule, train  # noqa: E402
from src.detection.folds import keys_from_build, load_tables, make_fold, train_probe  # noqa: E402
from src.detection.map_eval import (check_map_sources, default_map_settings, eval_tiles, load_map_settings,  # noqa: E402
                                    validation_map)
from src.detection.samples import (BucketBatchSampler, NativeTiles, class_index, collate_for, inference_batches,  # noqa: E402
                                   load_ms_scale, model_inputs, ms_band_scale, ms_reading, rgb_training_ignore)
from src.utils import (apply_overrides, load_config, log_scores, provenance, recorded_run,  # noqa: E402
                       set_seed, setup_logging)

SMOKE = {"max_steps": 40, "epochs": None, "eval": {"dense_epochs": 0, "dense_every": 0.25, "every": 0.5}, "min_epochs": 0,
         "warmup_steps": 5, "batch_size": 2, "num_workers": 0, "log_every": 5, "ema": None, "train_probe_tiles": 16}
PROBE_KEYS = ("n_gt", "ap_loc", "precision_loc", "recall_loc", "f1_loc", "loss_final", "loss_vfl", "loss_bbox",
              "loss_giou")
SUPPORTED = {"model": ["dfine"], "pretrained": ["coco"]}


def check_supported(cfg: dict) -> None:
    """Refuse settings the code would silently ignore: another detector, training from scratch, bands in another
    order or selection than the tile files hold, and MS inputs without the settings that say how MS is read."""
    wrong = [f"{key}: {cfg[key]!r} (supported: {values})" for key, values in SUPPORTED.items() if cfg[key] not in values]
    inputs = None
    try:
        inputs = model_inputs(cfg["bands"])
    except ValueError as error:
        wrong.append(str(error))
    else:
        missing = [k for k, needed in (("ms", inputs != "rgb"), ("fusion", inputs == "rgb+ms"))
                   if needed and not isinstance(cfg.get(k), dict)]
        if missing:
            raise SystemExit(f"bands {cfg['bands']} need the config section(s) {missing}: start from "
                             "configs/dfine_ms_v1.yaml (MS only) or configs/dfine_fusion_v1.yaml (RGB + MS)")
    # values that the code would read as something else without a word
    for name, value, known in (("precision", cfg["precision"], ("bf16", "fp32")),
                               ("merge.method", cfg["merge"]["method"], ("m5cl", "none"))):
        if value not in known:
            wrong.append(f"{name}: {value!r} (supported: {list(known)})")
    if not re.fullmatch(r"(ap|f1|precision|recall)_\w+", str(cfg["early_stop_metric"])):
        wrong.append(f"early_stop_metric: {cfg['early_stop_metric']!r} (a validation score: ap_loc, f1_loc, …)")
    if wrong:
        raise SystemExit("not implemented, so refused instead of ignored: " + "; ".join(wrong))
    if (cfg["epochs"] is None) == (cfg["max_steps"] is None):
        raise SystemExit(f"set the budget as epochs or as max_steps and the other to null (epochs={cfg['epochs']}, "
                         f"max_steps={cfg['max_steps']}); --max-steps N does both")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "dfine_rgb_v1.yaml")
    ap.add_argument("--fold")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--tiles-root", type=Path)
    ap.add_argument("--data", type=Path, help="the dataset folder with the orthomosaics (default: CS1_DATA_DIR)")
    ap.add_argument("--results-root", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", type=Path, help="continue results/<run_id> from its last.pt")
    ap.add_argument("--smoke", action="store_true", help="tiny run (minutes) to check the pipeline")
    ap.add_argument("--train-only", action="store_true",
                    help="stop after training: no validation map and no threshold, so the orthomosaics are "
                         "not needed. Both come later from --resume <run> without this flag")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any existing config key, e.g. learning_rate=1e-4, ema.horizon_epochs=0.5 (last wins)")
    ap.add_argument("--tag", help="a label for a run that changes settings, appended to the run id, e.g. lr1e-4")
    ap.add_argument("--map-config", type=Path,
                    help="map settings of the validation map (configs/map_v1.yaml); default: the run's config")
    args = ap.parse_args()
    return args


def run_config(args) -> tuple[dict, Path]:
    """Config of a new run (YAML, smoke defaults, named flags, then --set) with its new folder, or of the run to
    resume."""
    if args.resume:                          # the recorded config; the data may be given anew if they were moved
        changed = [flag for flag, given in (("--set", args.set), ("--seed", args.seed is not None),
                                            ("--fold", args.fold), ("--tag", args.tag), ("--smoke", args.smoke),
                                            ("--max-steps", args.max_steps is not None)) if given]
        if changed:
            raise SystemExit(f"--resume continues the run as it was recorded: {changed} would be ignored. Start a "
                             "new run to change them")
        return recorded_run(args.resume, args.tiles_root, args.data)["config"], args.resume
    if args.tiles_root:                      # command-line paths fill the config's ${...} variables
        os.environ["CS1_TILES_ROOT"] = str(args.tiles_root)
    if args.data:
        os.environ["CS1_DATA_DIR"] = str(args.data)
    if args.results_root:
        os.environ["CS1_RESULTS_ROOT"] = str(args.results_root)
    cfg = load_config(args.config)
    cfg["smoke"] = args.smoke
    if args.smoke:
        cfg.update(SMOKE)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.fold:
        cfg["split"]["fold"] = args.fold
    # The command line wins over the config and the smoke defaults. Anything that changes a setting is recorded in
    # `overrides`, so a run with the settings of the config file is recognisable: its overrides are empty.
    named = {}
    if args.max_steps is not None:
        named = {"max_steps": args.max_steps, "epochs": None}        # a budget in steps replaces the one in epochs
    cfg.update(named)
    cfg["overrides"] = named | apply_overrides(cfg, args.set)
    check_supported(cfg)
    cfg = keys_from_build(cfg, load_config(Path(cfg["tiles_root"]) / "config_used.yaml"))
    if args.tag and not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        raise SystemExit(f"--tag {args.tag!r}: use letters, digits, '.', '_' or '-'")
    cfg["tag"] = args.tag
    cfg["run_id"] = (f"{time.strftime('%Y%m%d_%H%M%S')}_{cfg['version']}_{cfg['model_size']}_{cfg['split']['fold']}"
                     f"_s{cfg['seed']}{'_smoke' if args.smoke else ''}{'_' + args.tag if args.tag else ''}")
    out = Path(cfg["results_root"]) / cfg["run_id"]
    out.mkdir(parents=True, exist_ok=False)
    return cfg, out


def main() -> None:
    args = parse_args()
    cfg, out = run_config(args)
    log = setup_logging(out / "run_log.txt")
    device = torch.device(args.device)
    set_seed(cfg["seed"])
    class_map = load_config(ROOT / "configs" / "class_maps.yaml")["maps"][cfg["class_map"]]
    code_to_class, names = class_index(class_map)
    root = Path(cfg["tiles_root"])
    tables = load_tables(root)
    fold = make_fold(tables, cfg["split"]["fold"], code_to_class, cfg["smoke"], cfg["seed"])
    if fold.test_aoi in set(fold.train.aoi) | set(fold.val_eval.aoi) | set(fold.val_map.aoi):
        raise AssertionError(f"held-out {fold.test_aoi} in training or validation tiles")
    train_ignore = rgb_training_ignore(tables["trees"], cfg)
    inputs = model_inputs(cfg["bands"])
    # The map settings come from a map config, else from the run's own config.
    settings = load_map_settings(args.map_config) if args.map_config else default_map_settings(cfg)
    if not cfg["smoke"] and not args.train_only:   # the validation map at the end needs every one of its windows: a
        check_map_sources(cfg, tables, fold, code_to_class, settings)       # missing source stops the run now
    log.info(f"run {cfg['run_id']} | inputs {inputs} | fold {fold.name} (test {fold.test_aoi}, never read) | "
             f"classes {names} | device {device} | train tiles {len(fold.train)} "
             f"({int(fold.train.has_tree.sum())} with trees), val tiles {len(fold.val_eval)} | "
             f"RGB-invisible trees in training: {cfg['labels']['rgb_invisible']}")

    # 1. training
    if inputs != "rgb" and "factors" not in cfg["ms"]:    # a new run: the factors per band and area of its `ms.scale`
        cfg["ms"]["factors"] = load_ms_scale(ROOT / "configs" / f"{cfg['ms']['scale']}.yaml")
    train_set = NativeTiles(root, fold.train, tables["tile_trees"], code_to_class, fold=fold.name, augment_=True,
                            seed=cfg["seed"], ignore_records=train_ignore, **ms_reading(cfg))
    if inputs != "rgb" and "norm" not in cfg["ms"]:       # a new run: input scales from this fold's training tiles
        cfg["ms"]["norm"] = ms_band_scale(train_set, cfg["ms"]["norm_tiles"], cfg["ms"]["norm_percentile"], cfg["seed"])
        log.info(f"MS input: factors per band {cfg['ms']['factors']} | each band divided by {cfg['ms']['norm']} "
                 f"(percentile {cfg['ms']['norm_percentile']} of {cfg['ms']['norm_tiles']} training tiles)")
    sampler = BucketBatchSampler(fold.train.rgb_width_px.to_numpy(), fold.train.has_tree.to_numpy(),
                                 cfg["batch_size"], cfg["empty_ratio"], cfg["seed"])
    loader = make_train_loader(train_set, sampler, cfg["num_workers"], cfg["seed"], device.type == "cuda",
                               collate_for(cfg))
    cfg = resolve_schedule(cfg, len(sampler))         # epochs → steps, recorded in config.json
    log.info(f"schedule: {cfg['steps_per_epoch']:.0f} steps per epoch, {cfg['max_steps']} steps "
             f"({cfg['max_steps'] / cfg['steps_per_epoch']:.1f} epochs), {len(cfg['eval_steps'])} validations, "
             f"EMA {cfg['ema']} | overrides {cfg.get('overrides')}")
    det = load_detector(cfg["model_size"], len(names), cfg["dontcare_frac"], cfg["checkpoint_revision"],
                        feature_levels=cfg.get("feature_levels", 3),
                        inputs=inputs, fusion=cfg.get("fusion"))
    det.model.to(device)
    if not args.resume:
        sizes = fold.train.ms_canvas_px if inputs == "ms" else fold.train.rgb_width_px     # the grid it predicts on
        strides = {str(hw): feature_strides(det, hw) for hw in {(int(s), int(s)) for s in sizes}}
        (out / "config.json").write_text(json.dumps({"config": cfg, "classes": names, "class_map": class_map,
                                                     "feature_strides": strides, **provenance(det, root)},
                                                    indent=1, default=str))
        log.info(f"checkpoint {det.checkpoint['repo']}@{det.checkpoint['revision'][:12]} | newly initialised: "
                 f"{len(det.loading['mismatched_keys'])} tensors (class head) | strides {strides}")
        if "stride4" in det.loading:
            s4 = det.loading["stride4"]
            log.info(f"stride-4 level: {len(s4['moved'])} pretrained tensors moved to their level, "
                     f"{len(s4['widened'])} attention tensors widened | parameters without a pretrained source: "
                     f"{s4['new_share'] + s4['widened_new_share']:.2%} new, {s4['neighbour_copy_share']:.2%} copied "
                     f"from the neighbouring level")

    def tile_loader(tiles, ignore_records) -> DataLoader:
        ds = NativeTiles(root, tiles, tables["tile_trees"], code_to_class, fold=fold.name, ignore_records=ignore_records,
                         **ms_reading(cfg))
        return DataLoader(ds, batch_sampler=inference_batches(ds.tiles, cfg["batch_size"]),
                          num_workers=cfg["num_workers"], collate_fn=collate_for(cfg))
    val_loader = tile_loader(fold.val_eval, fold.non_val_records | train_ignore)
    probe = train_probe(fold.train, cfg["train_probe_tiles"] or 0, cfg["seed"])
    probe_loader = tile_loader(probe, train_ignore) if len(probe) else None    # don't care as in training

    def validate(d) -> dict:
        scores = eval_tiles(d, val_loader, device, names, cfg)
        log.info(f"val tiles: P / R / F1 at score >= {cfg['tile_score']}, AP ({cfg['matching']['rule']} matching)")
        log_scores(log, scores, names)
        if probe_loader is not None:
            fit = eval_tiles(d, probe_loader, device, names, cfg)
            scores |= {f"train_{k}": fit[k] for k in PROBE_KEYS if k in fit}
            log.info(f"training probe ({len(probe)} tiles): AP {fit['ap_loc']:.4f} vs val {scores['ap_loc']:.4f} | "
                     f"loss_final {fit['loss_final']:.4f} vs val {scores['loss_final']:.4f}")
        return scores

    if args.resume and (out / "summary.json").exists():
        # Only the map validation is left. It needs best.pt, not the resume point (last.pt).
        log.info("training finished earlier (summary.json exists): nothing is trained, best.pt is used as it is")
    else:
        metric = cfg["early_stop_metric"]
        state = train(det, loader, sampler, validate, cfg, out, log, device, bool(args.resume))
        pd.DataFrame(state.train_log).to_csv(out / "train_log.csv", index=False)
        pd.DataFrame(state.eval_log).to_csv(out / "eval_log.csv", index=False)
        summary = {"steps": state.step, "epochs": state.step / cfg["steps_per_epoch"], "best_step": state.best_step,
                   "best_epoch": state.best_step / cfg["steps_per_epoch"], f"best_{metric}": state.best,
                   "hours": state.seconds / 3600, "peak_memory_gb": state.peak_memory_gb, "bad_steps": state.bad_steps}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        log.info(f"training done: {summary}")
    if args.train_only:       # the run is not complete: without threshold.json, scripts/evaluate.py refuses it
        log.info(f"--train-only: no validation map and no threshold yet. With the orthomosaics in place: "
                 f"python scripts/evaluate.py --run {out} --split val --map-config configs/map_v1.yaml")
        return

    # 2. map-level validation and the frozen threshold
    validation_map(det, cfg, tables, fold, code_to_class, names, device, out, log, settings)


if __name__ == "__main__":
    main()
