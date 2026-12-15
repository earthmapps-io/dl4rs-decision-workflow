"""Train Tree-FM on one leave-one-area-out fold, then validate it on the map and freeze the threshold.

    python scripts/train_fm.py --fold F7 --seed 0 --map-config configs/map_v1.yaml        # the paper's settings (GPU)
    python scripts/train_fm.py --fold F9 --set finetune=partial --map-config configs/map_v1.yaml
    python scripts/train_fm.py --fold F9 --smoke --device cpu        # minutes: ViT-S, a few tiles, 2 epochs
    python scripts/train_fm.py --fold F7 --train-only                # step 1 only; step 2: evaluate.py --split val

Tree-FM is the D-FINE-S detection head of Tree-Task on a DINOv3 ViT (frozen in the paper) with a small adapter
(src/fm/dfine_fm.py), on the RGB tiles. The paper trains folds F7, F8, F9, F10 with seeds 0, 1, 2. The config is
configs/fm_v1.yaml (or --config), then --seed, --fold and --set KEY=VALUE (recorded in `overrides`). Tiles, folds,
augmentation, loss, training loop (engine.train: EMA, dense validation in the first epochs) and validation are those
of scripts/train.py for the RGB input; the backbone, its adapter and the schedule differ.

The DINOv3 weights are gated on Hugging Face (DINOv3 License): request access to the repository named in
src/fm/backbones.py and log in (`hf auth login`) before the first run.

1. training with early stopping on the fold's non-overlapping validation tiles → best.pt (all weights, EMA),
   last.pt, train_log.csv, eval_log.csv and summary.json;
2. map-level validation as in scripts/train.py → threshold.json (`--train-only` stops before it).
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
from src.detection.engine import make_train_loader, resolve_schedule, train  # noqa: E402
from src.detection.folds import keys_from_build, load_tables, make_fold  # noqa: E402
from src.detection.map_eval import (check_map_sources, default_map_settings, eval_tiles, load_map_settings,  # noqa: E402
                                    validation_map)
from src.detection.samples import (BucketBatchSampler, NativeTiles, class_index, collate_samples,  # noqa: E402
                                   inference_batches, rgb_training_ignore)
from src.fm.backbones import CHECKPOINTS, FINETUNE, load_dinov3, set_finetune  # noqa: E402
from src.fm.dfine_fm import build_dfine  # noqa: E402
from src.utils import apply_overrides, load_config, log_scores, provenance, set_seed, setup_logging  # noqa: E402

SMOKE = {"backbone": "dinov3_web_vits16", "epochs": 2, "min_epochs": 0, "batch_size": 2, "num_workers": 0,
         "warmup_steps": 5}
SUPPORTED = {"model": ["dfine"], "pretrained": [True], "backbone": list(CHECKPOINTS), "finetune": list(FINETUNE),
             "bands": [["Red", "Green", "Blue"]]}
# trainable parameters per part, by parameter name (first match wins)
PARTS = [("vit", "model.backbone."), ("adapter", "model.encoder_input_proj."), ("dfine", "")]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "fm_v1.yaml")
    ap.add_argument("--fold")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tiles-root", type=Path)
    ap.add_argument("--data", type=Path, help="the dataset folder with the orthomosaics (default: CS1_DATA_DIR)")
    ap.add_argument("--results-root", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="a few tiles of the fold, ViT-S, 2 epochs")
    ap.add_argument("--train-only", action="store_true",
                    help="stop after training: no validation map and no threshold, so the orthomosaics are not "
                         "needed. Both come later from scripts/evaluate.py --split val")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key")
    ap.add_argument("--tag", help="a label for a run that changes settings, appended to the run id, e.g. partial")
    ap.add_argument("--map-config", type=Path,
                    help="map settings of the validation map (configs/map_v1.yaml); default: the run's config")
    return ap.parse_args()


def run_config(args) -> tuple[dict, Path]:
    """The config file, then smoke defaults, --seed, --fold and --set; from_build keys filled; with the new run
    folder."""
    for name, value in (("CS1_TILES_ROOT", args.tiles_root), ("CS1_DATA_DIR", args.data),
                        ("CS1_RESULTS_ROOT", args.results_root)):
        if value:                            # command-line paths fill the config's ${...} variables
            os.environ[name] = str(value)
    cfg = load_config(args.config)
    cfg["smoke"] = args.smoke
    named = dict(SMOKE) if args.smoke else {}
    if args.seed is not None:
        named["seed"] = args.seed
    cfg.update(named)
    if args.fold:
        cfg["split"]["fold"] = named["split.fold"] = args.fold
    cfg["overrides"] = named | apply_overrides(cfg, args.set)
    wrong = [f"{k}: {cfg[k]!r} (supported: {v})" for k, v in SUPPORTED.items() if cfg[k] not in v]
    if wrong:
        raise SystemExit("not implemented: " + "; ".join(wrong))
    if args.tag and not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        raise SystemExit(f"--tag {args.tag!r}: use letters, digits, '.', '_' or '-'")
    cfg = keys_from_build(cfg, load_config(Path(cfg["tiles_root"]) / "config_used.yaml"))
    cfg["tag"] = args.tag
    cfg["run_id"] = (f"{time.strftime('%Y%m%d_%H%M%S')}_{cfg['version']}_{cfg['model']}_{cfg['backbone']}"
                     f"_{cfg['finetune']}_{cfg['split']['fold']}_s{cfg['seed']}{'_smoke' if args.smoke else ''}"
                     f"{'_' + args.tag if args.tag else ''}")
    out = Path(cfg["results_root"]) / cfg["run_id"]
    out.mkdir(parents=True, exist_ok=False)
    return cfg, out


def trainable_parts(model: torch.nn.Module) -> dict[str, int]:
    """Trainable parameter counts per part: a parameter belongs to the first part whose pattern is in its name."""
    counts = dict.fromkeys([name for name, _ in PARTS], 0)
    for name, p in model.named_parameters():
        if p.requires_grad:
            counts[next(part for part, pattern in PARTS if pattern in name)] += p.numel()
    return counts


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
    folds = sorted(set(tables["manifests"].fold))
    if cfg["split"]["fold"] not in folds:               # make_fold would return empty splits without an error
        raise SystemExit(f"fold {cfg['split']['fold']!r} is not in this tile build: {folds}")
    fold = make_fold(tables, cfg["split"]["fold"], code_to_class, cfg["smoke"], cfg["seed"])
    if fold.test_aoi in set(fold.train.aoi) | set(fold.val_eval.aoi) | set(fold.val_map.aoi):
        raise AssertionError(f"held-out {fold.test_aoi} in training or validation tiles")
    train_ignore = rgb_training_ignore(tables["trees"], cfg)
    settings = load_map_settings(args.map_config) if args.map_config else default_map_settings(cfg)
    if not cfg["smoke"] and not args.train_only:   # the validation map at the end needs every one of its windows: a
        check_map_sources(cfg, tables, fold, code_to_class, settings)       # missing source stops the run now

    # 1. training
    train_set = NativeTiles(root, fold.train, tables["tile_trees"], code_to_class, fold=fold.name, augment_=True,
                            seed=cfg["seed"], ignore_records=train_ignore)
    sampler = BucketBatchSampler(fold.train.rgb_width_px.to_numpy(), fold.train.has_tree.to_numpy(),
                                 cfg["batch_size"], cfg["empty_ratio"], cfg["seed"])
    loader = make_train_loader(train_set, sampler, cfg["num_workers"], cfg["seed"], device.type == "cuda")
    # the non-overlapping validation tiles; only trees inside the validation blocks are targets
    val_set = NativeTiles(root, fold.val_eval, tables["tile_trees"], code_to_class, fold=fold.name,
                          ignore_records=fold.non_val_records | train_ignore)
    val_loader = DataLoader(val_set, batch_sampler=inference_batches(val_set.tiles, cfg["batch_size"]),
                            num_workers=cfg["num_workers"], collate_fn=collate_samples)
    vit, ckpt = load_dinov3(cfg["backbone"])
    set_finetune(vit, cfg["finetune"], cfg["finetune_last_k"])
    log.info(f"run {cfg['run_id']} | model {cfg['model']} | fold {fold.name} (test {fold.test_aoi}, never read) | "
             f"device {device}")
    log.info(f"train tiles {len(fold.train)} ({int(fold.train.has_tree.sum())} with trees) | val tiles "
             f"{len(fold.val_eval)} | {ckpt['repo']}@{ckpt['revision'][:12]} | finetune {cfg['finetune']} | "
             f"overrides {cfg['overrides']}")

    t0 = time.time()
    det = build_dfine(vit, ckpt["image_mean"], ckpt["image_std"], len(names), cfg)
    det.model.to(device)
    cfg = resolve_schedule(cfg, len(sampler))          # epochs → steps, recorded in config.json
    # `checkpoint` is the ViT (its mean and std are the normalisation of the input); D-FINE's is under `detector`
    record = {"config": cfg, "classes": names, "class_map": class_map, **provenance(det, root), "checkpoint": ckpt,
              "detector": {"checkpoint": det.checkpoint, "loading": det.loading},
              "trainable_parameters": trainable_parts(det.model),
              "normalisation": {"image_mean": ckpt["image_mean"], "image_std": ckpt["image_std"],
                                "source": "checkpoint image processor (no training-area statistics)"}}
    (out / "config.json").write_text(json.dumps(record, indent=1, default=str))
    log.info(f"{cfg['steps_per_epoch']:.0f} steps per epoch, {cfg['max_steps']} steps at most, "
             f"{len(cfg['eval_steps'])} validations | D-FINE-{cfg['model_size'].upper()} "
             f"{det.checkpoint['repo']}@{det.checkpoint['revision'][:12]} | trainable {record['trainable_parameters']}")

    def validate(d) -> dict:
        scores = eval_tiles(d, val_loader, device, names, cfg)
        log_scores(log, scores, names)
        return scores

    state = train(det, loader, sampler, validate, cfg, out, log, device)
    pd.DataFrame(state.train_log).to_csv(out / "train_log.csv", index=False)
    pd.DataFrame(state.eval_log).to_csv(out / "eval_log.csv", index=False)
    summary = {"epochs": state.step / cfg["steps_per_epoch"], "steps": state.step,
               "best_epoch": state.best_step / cfg["steps_per_epoch"], f"best_{cfg['early_stop_metric']}": state.best,
               "skipped_steps": state.bad_steps, "hours": (time.time() - t0) / 3600,
               "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None}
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
