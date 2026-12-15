"""Turn the published checkpoints of the paper into run folders, so that their maps can be made without training.

    python scripts/fetch_checkpoints.py --tiles-root <tile build> --out results                    # all 48 runs
    python scripts/fetch_checkpoints.py --tiles-root <tile build> --out results --model tree-task --input rgb_ms \
        --fold F9 --seed 0
    python scripts/fetch_checkpoints.py --tiles-root <tile build> --out results --model tree-fm --local <copy of the repository>

The checkpoints are in two model repositories on the Hugging Face Hub, at the revisions this code was checked
against (REPOS):
- Tree-Task, `earthmapps/dl-workflow-cs1-tree-task`: D-FINE-S for the inputs rgb, ms and rgb_ms, 4 folds × 3 seeds
  (`<input>/test_<area>/seed<n>/`), every weight of the model;
- Tree-FM, `earthmapps/dl-workflow-cs1-tree-fm`: 4 folds × 3 seeds (`test_<area>/seed<n>/`), the trained layers
  only (adapter and detection head). The frozen DINOv3 backbone is loaded from its own repository, which is gated
  (DINOv3 License): request access to the repository named in src/fm/backbones.py and log in (`hf auth login`).
  The published runs kept the backbone as a moving average of the frozen weights, which differs from the original
  weights by rounding; scores can therefore differ from the published ones in the last decimals.

Each run becomes `<out>/<run id>/` with best.pt, config.json (the record published with the checkpoint),
summary.json and published_metrics.json (the map-level scores of the paper for this run, to compare with). Then:

    python scripts/evaluate.py --run <out>/<run id> --split val --map-config configs/map_v1.yaml   # threshold
    python scripts/evaluate.py --run <out>/<run id> --map-config configs/map_v1.yaml               # held-out map

The tile build must be the full one (scripts/prepare_data.py without --subset): its fold manifests are checked
against those the models were trained on.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import rasterio  # noqa: F401  (import before torch: Windows DLL order)
import torch
import yaml
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fm.dfine_fm import fm_detector  # noqa: E402
from src.utils import manifests_sha256  # noqa: E402

REPOS = {"tree-task": ("earthmapps/dl-workflow-cs1-tree-task", "803cc5a5073c8464aecbc1c5f0bba410686d5cf7"),
         "tree-fm": ("earthmapps/dl-workflow-cs1-tree-fm", "4f6aff6f4ed891109166f3741de42c912fa511a1")}
INPUTS = ("rgb", "ms", "rgb_ms")
FOLDS = {"F7": "aoi7", "F8": "aoi8", "F9": "aoi9", "F10": "aoi10"}
SEEDS = (0, 1, 2)
FILES = ("model.safetensors", "config.json", "metrics.json")
# utils.manifests_sha256 of the tile build the published models were trained on (the folds of the paper)
PAPER_MANIFESTS = "9a60fb1c32f736944fb5d6beb683876d69d8c67b3df450f56001969a36e5fda3"
VIT = "model.backbone.body.vit."                 # the frozen backbone in the weights of a Tree-FM model


def published_runs(model: str, inputs: list[str], folds: list[str], seeds: list[int]) -> list[str]:
    """The folders of the chosen runs in the repository of `model`."""
    areas = [f"test_{FOLDS[fold]}/seed{seed}" for fold in folds for seed in seeds]
    return [f"{name}/{area}" for name in inputs for area in areas] if model == "tree-task" else areas


def fm_weights(trained: dict, cfg: dict, num_classes: int) -> dict:
    """Every weight of a Tree-FM model: the published trained layers and the DINOv3 backbone from its repository."""
    det, _ = fm_detector(cfg, num_classes)
    loaded = det.model.load_state_dict(trained, strict=False)
    absent = [key for key in loaded.missing_keys if not key.startswith(VIT)]
    if loaded.unexpected_keys or absent:
        raise SystemExit(f"the published weights do not fit the model: {len(loaded.unexpected_keys)} unknown, "
                         f"{len(absent)} missing outside the backbone (first: {(loaded.unexpected_keys + absent)[:3]})")
    return det.model.state_dict()


def make_run(source: Path, out: Path, manifests: str) -> Path:
    """One published run (`source`: model.safetensors, config.json, metrics.json) as a run folder in `out`."""
    record = json.loads((source / "config.json").read_text(encoding="utf-8"))
    cfg = record["config"]
    run = out / cfg["run_id"]
    if (run / "summary.json").exists():
        print(f"{run.name}: there already")
        return run
    weights = load_file(source / "model.safetensors")
    if cfg["version"] == "fm_v1":
        # the map evaluation reads these two from the run config; the published record is from before they were there
        defaults = yaml.safe_load((ROOT / "configs" / "fm_v1.yaml").read_text(encoding="utf-8"))
        cfg |= {key: defaults[key] for key in ("merge", "count_unit_m") if key not in cfg}
        weights = fm_weights(weights, cfg, len(record["classes"]))
    run.mkdir(parents=True, exist_ok=True)
    torch.save(weights, run / "best.pt")
    record["published_manifests_file_sha256"] = record["manifests_sha256"]      # the hash of the file, at training
    record["manifests_sha256"] = manifests
    (run / "config.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    shutil.copyfile(source / "metrics.json", run / "published_metrics.json")
    (run / "summary.json").write_text(json.dumps(          # last: a folder with summary.json is complete
        {"best_epoch": record.get("best_epoch"), "from": "published checkpoint (the cost of its training is not "
                                                         "recorded with it)"}, indent=1), encoding="utf-8")
    print(f"{run.name} → {run}")
    return run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the results folder for the run folders")
    ap.add_argument("--tiles-root", type=Path, help="the tile build (default: CS1_TILES_ROOT)")
    ap.add_argument("--model", choices=["tree-task", "tree-fm", "all"], default="all")
    ap.add_argument("--input", nargs="+", choices=INPUTS, default=list(INPUTS), help="Tree-Task only")
    ap.add_argument("--fold", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    ap.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    ap.add_argument("--local", type=Path,
                    help="a local copy of the model repository (with one --model) instead of a download")
    ap.add_argument("--revision", help="another revision of the model repository (with one --model), e.g. main")
    args = ap.parse_args()
    models = list(REPOS) if args.model == "all" else [args.model]
    if (args.local or args.revision) and len(models) != 1:
        raise SystemExit("--local and --revision belong to one repository: name it with --model")
    tiles_root = args.tiles_root or os.environ.get("CS1_TILES_ROOT")
    if not tiles_root:
        raise SystemExit("no tile build named (--tiles-root or CS1_TILES_ROOT)")
    manifests = manifests_sha256(tiles_root)
    if manifests != PAPER_MANIFESTS:
        raise SystemExit(f"the fold manifests in {tiles_root} ({manifests[:12]}…) are not those the published models "
                         f"were trained on ({PAPER_MANIFESTS[:12]}…): a full build of scripts/prepare_data.py from the "
                         "published dataset is needed")
    for model in models:
        repo, revision = REPOS[model]
        for folder in published_runs(model, args.input, args.fold, args.seed):
            if args.local:
                make_run(args.local / folder, args.out, manifests)
                continue
            from huggingface_hub import snapshot_download
            with tempfile.TemporaryDirectory() as tmp:           # the three files of the run, removed afterwards
                source = snapshot_download(repo, revision=args.revision or revision, local_dir=tmp,
                                           allow_patterns=[f"{folder}/{name}" for name in FILES])
                make_run(Path(source) / folder, args.out, manifests)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
