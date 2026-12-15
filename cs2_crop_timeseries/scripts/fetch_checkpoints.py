"""Turn the published checkpoints of the crop case study into run folders, so that they can predict without training.

    python scripts/fetch_checkpoints.py --model crop-task                         # TSViT and U-Net, all folds and seeds
    python scripts/fetch_checkpoints.py --model crop-task --input tsvit --fold test_2025 --seed 7778
    python scripts/fetch_checkpoints.py --model crop-fm                           # the ASPP heads of Crop-FM

The checkpoints are in two model repositories on the Hugging Face Hub, at the revisions this code was checked
against (REPOS): Crop-Task (`tsvit/` and `unet2d/`, test_<year>/seed<n>/) and Crop-FM (test_<year>/seed<n>/).
Each holds model.safetensors (the state dict, unchanged), config.json (the record of the run) and metrics.json
(the scores of the paper).

Crop-Task: results/<run_id>/ (run_id E10.2_test_<year> for TSViT, E10.1_test_<year> for U-Net) with config.json
(the run record), norm_stats.json, and seed<n>/model.pth; then
    python scripts/predict.py --run-dir results/E10.2_test_2025 --split test
needs the region copy (scripts/prepare_data.py roi-copy). In seed<n>/, published_metrics.json holds the paper's
scores and published_config.json the published record (with the tested epoch, best_epoch).

Crop-FM: fm/results/<run_id>/config.json and, per fold, test_<year>/ with config.json and model_seed<n>.pt; then
    cd fm && python scripts/04_evaluation/evaluate.py --run-dir results/<run_id> --split test
needs the labels and embeddings of fm/scripts/01_data_collection/.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
REPOS = {"crop-task": ("earthmapps/dl-workflow-cs2-crop-task", "90f7efcf6f2f6619b88d2633f3770e1dc8f05856"),
         "crop-fm": ("earthmapps/dl-workflow-cs2-crop-fm", "3cc5445de8061a8e6cec8a39720801c21a78d40d")}
INPUTS = {"tsvit": "E10.2", "unet2d": "E10.1"}
FOLDS = [f"test_{year}" for year in range(2021, 2026)]
SEEDS = [7777, 7778, 7779]
FILES = ("model.safetensors", "config.json", "metrics.json")


def download(model: str, folder: str, tmp: Path, revision: str | None) -> Path:
    """The three files of one published checkpoint, in a temporary folder."""
    from huggingface_hub import snapshot_download
    repo, pinned = REPOS[model]
    return Path(snapshot_download(repo, revision=revision or pinned, local_dir=tmp,
                                  allow_patterns=[f"{folder}/{name}" for name in FILES])) / folder


def crop_task_run(source: Path, results: Path) -> Path:
    """results/<run_id>/ of a Crop-Task run: the run record, its normalisation statistics and seed<n>/model.pth."""
    published = json.loads((source / "config.json").read_text(encoding="utf-8"))
    record, seed = published["run"], published["seed"]
    run = results / record["run_id"]
    target = run / f"seed{seed}" / "model.pth"
    if target.exists():
        print(f"{record['run_id']} seed {seed}: there already")
        return run
    target.parent.mkdir(parents=True, exist_ok=True)
    if not (run / "config.json").exists():
        (run / "config.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        stats = ROOT / record["normalisation"]["file"]       # the statistics of the fold, shipped in configs/data/
        (run / "norm_stats.json").write_bytes(stats.read_bytes())
    torch.save(load_file(source / "model.safetensors"), target)
    (target.parent / "published_metrics.json").write_bytes((source / "metrics.json").read_bytes())
    (target.parent / "published_config.json").write_bytes((source / "config.json").read_bytes())  # incl. best_epoch
    print(f"{record['run_id']} seed {seed} -> {target}")
    return run


def crop_fm_run(source: Path, results: Path) -> Path:
    """fm/results/<run_id>/test_<year>/ of a Crop-FM run: the fold record and model_seed<n>.pt, and, as
    fm/scripts/03_training/train.py writes it, the shared config of the run in fm/results/<run_id>/config.json."""
    published = json.loads((source / "config.json").read_text(encoding="utf-8"))
    seed = published["seed"]
    fold_cfg = {k: v for k, v in published.items() if k not in ("seed", "best_epoch", "used_for_map", "source")}
    fold_cfg["seed"] = SEEDS
    shared = {k: v for k, v in fold_cfg.items() if k not in ("fold", "fold_years", "train_years")}
    run_cfg = results / published["run_id"] / "config.json"
    if not run_cfg.exists():
        run_cfg.parent.mkdir(parents=True, exist_ok=True)
        run_cfg.write_text(json.dumps(shared | {"train_years": None}, indent=1), encoding="utf-8")
    fold = results / published["run_id"] / published["fold"]
    target = fold / f"model_seed{seed}.pt"
    if target.exists():
        print(f"{published['run_id']} {published['fold']} seed {seed}: there already")
        return fold
    fold.mkdir(parents=True, exist_ok=True)
    cfg_path = fold / "config.json"
    record = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else fold_cfg
    # the epoch each seed kept, where model_evaluation.py looks for it when there is no training history
    record.setdefault("best_epoch", {})[str(seed)] = published["best_epoch"]
    cfg_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    torch.save({"state_dict": load_file(source / "model.safetensors"), "epoch": published["best_epoch"],
                "config": {**fold_cfg, "seed": seed}}, target)
    (fold / f"published_metrics_seed{seed}.json").write_bytes((source / "metrics.json").read_bytes())
    print(f"{published['run_id']} {published['fold']} seed {seed} -> {target}")
    return fold


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(REPOS), required=True)
    ap.add_argument("--input", nargs="+", choices=list(INPUTS), default=list(INPUTS), help="crop-task only")
    ap.add_argument("--fold", nargs="+", choices=FOLDS, default=FOLDS)
    ap.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    ap.add_argument("--results", type=Path, help="crop-fm only (default fm/results/); Crop-Task runs go to results/, "
                                                 "where scripts/predict.py looks for them")
    ap.add_argument("--revision", help="another revision of the model repository, e.g. main")
    args = ap.parse_args()
    if args.results and args.model == "crop-task":
        ap.error("--results is for crop-fm: scripts/predict.py reads Crop-Task runs from results/<run_id>")
    results = args.results or (ROOT / "results" if args.model == "crop-task" else ROOT / "fm" / "results")
    prefixes = [f"{name}/" for name in args.input] if args.model == "crop-task" else [""]
    for prefix in prefixes:
        for fold in args.fold:
            for seed in args.seed:
                with tempfile.TemporaryDirectory() as tmp:
                    source = download(args.model, f"{prefix}{fold}/seed{seed}", Path(tmp), args.revision)
                    (crop_task_run if args.model == "crop-task" else crop_fm_run)(source, results)
    print(f"-> {results}")


if __name__ == "__main__":
    sys.exit(main())
