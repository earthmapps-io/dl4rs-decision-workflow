"""Train the ASPP head on the frozen AlphaEarth embeddings, per leave-one-year-out fold: train years ->
choose the epoch on the fold's val year.

The config is configs/base.yaml (data and protocol, shared with case study 2) + configs/aspp.yaml (the
recipe, the same in every fold), then --seeds, --set KEY=VALUE and --smoke (src/config.py). The folds
are those of the committed split file (configs/splits/<split_id>.json, src/splits.py). One run folder
= one configuration; it holds one folder per fold, each with all seeds. For every fold and seed:
  1. train with AdamW on whole tiles of the fold's train years (every labelled pixel, no class cap),
     scoring the whole val year after every epoch. The learning rate is multiplied by `lr_factor` when
     the val loss has not improved for `lr_patience` epochs (ReduceLROnPlateau), and training stops
     early when it has not improved for `patience` epochs (`epochs` is only the upper limit),
  2. keep the epoch with the best val `selection_metric`, save that model, and score it on val with
     the shared evaluation code (src/evaluation.py).
This script never reads a test year. Scoring the test year of a fold is a separate step:
scripts/04_evaluation/evaluate.py loads the saved best model.

Usage:
    python scripts/03_training/train.py                                          # all folds, all seeds
    python scripts/03_training/train.py --fold test_2025                         # one fold
    python scripts/03_training/train.py --smoke --fold test_2025 --seeds 0       # 20 tiles per year, 3 epochs
    python scripts/03_training/train.py --run-dir results/<run_id> --fold test_2021 test_2022   # more folds
    python scripts/03_training/train.py --run-dir results/<run_id> --seeds 7780  # add a seed to every fold
Several jobs (e.g. one per fold on a cluster) can share one run folder: start one, then give the
others --run-dir with their --fold.
Output: results/<run_id>/ (run id: <YYYYmmdd_HHMMSS>_<version>_<model>[_smoke][_<tag>])
          config.json   the shared config (overrides, label rule, git commit)
          <fold>/       e.g. test_2025/, laid out as a run folder of one fold:
            config.json (shared config + fold, fold_years, resolved train_years), metrics.csv and
            per_class.csv (val rows), history_seed<s>.csv, model_seed<s>.pt (best model + config),
            predictions_val_seed<s>.npy
"""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from classes import load_class_table  # noqa: E402
from config import DATA_DIR, CONFIG_DIR, apply_overrides, merged_config, run_id  # noqa: E402
from data import TileDataset  # noqa: E402
from embeddings import BANDS  # noqa: E402
from evaluation import evaluate_run  # noqa: E402
from label_rule import LABEL_RULE  # noqa: E402
from metrics import confusion_matrix, summarize  # noqa: E402
from models import ASPPHead, save_model  # noqa: E402
from seed import set_seed  # noqa: E402
from splits import FOLDS, fold_years  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from training import WEIGHTINGS, class_weights, predict_with_loss, should_stop, train_epoch  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREDICT_BATCH = 16          # tiles per step when predicting (val, test)
SMOKE = {"epochs": 3, "patience": 2, "lr_patience": 1}
SMOKE_TILES = 20            # tiles per year with --smoke


def git_commit() -> dict:
    """Commit of the repo and whether this case study's folder has uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"sha": git("rev-parse", "HEAD") or None, "dirty_or_untracked": bool(git("status", "--porcelain", "."))}


def resolve(cfg: dict) -> dict:
    """Checks of the merged config that hold for every fold, and the values that follow from it and the
    data: number of classes, label rule. Asserts that the data match the config."""
    if cfg["train_years"] is not None and len(set(cfg["train_years"])) < len(cfg["train_years"]):
        raise SystemExit(f"train_years {cfg['train_years']} repeats a year")
    if cfg["lr_patience"] >= cfg["patience"]:
        raise SystemExit("lr_patience must be smaller than patience, or training stops before the learning rate "
                         "is ever reduced")
    if cfg["class_weighting"] not in WEIGHTINGS:
        raise SystemExit(f"class_weighting {cfg['class_weighting']!r}: use one of {WEIGHTINGS}")
    if list(cfg["bands"]) != BANDS:
        raise SystemExit("bands of the config differ from the band order of the extracted embeddings (src/embeddings.py)")
    for year in cfg["split"]["years"]:
        found = str(np.load(DATA_DIR / "labels" / f"{year}.npz").get("label_rule", "none recorded"))
        if found != LABEL_RULE:
            raise SystemExit(f"labels of {year} were made with another rule ({found}): run extract_labels.py again")
    # K: the largest class id (classes.py); the model has K + 1 outputs
    return cfg | {"n_classes": len(load_class_table()), "label_rule": LABEL_RULE}


def fold_config(cfg: dict, fold: str, split_file: Path | None = None) -> dict:
    """The config of one fold: the shared config + the fold, the years of its partitions (from the
    committed split file) and its train years (`train_years`: null = all of them, or a subset)."""
    years = fold_years(fold) if split_file is None else fold_years(fold, split_file)
    train_years = sorted(cfg["train_years"] or years["train"])
    if not set(train_years) <= set(years["train"]):
        raise SystemExit(f"{fold}: train_years {cfg['train_years']} must be train years of the fold {years['train']}")
    return cfg | {"fold": fold, "fold_years": years, "train_years": train_years}


def write_config(run_dir: Path, cfg: dict) -> None:
    """config.json holds the exact config; a run folder never mixes configs. Seeds added later are merged."""
    path = run_dir / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        fixed = ("seed", "git", "n_tiles")
        differs = {k for k in cfg.keys() | old.keys() if k not in fixed and old.get(k) != cfg.get(k)}
        if differs:
            raise SystemExit(f"{path} was written with a different config (keys: {sorted(differs)})")
        cfg = {**old, "seed": sorted(set(old["seed"]) | set(cfg["seed"]))}
    path.write_text(json.dumps(cfg, indent=2))


def train_fold(run_dir: Path, cfg: dict, n: int | None) -> None:
    """Train every seed of `cfg` on one fold and save the results in `run_dir`, the fold's folder."""
    k, (val_year,), metric = cfg["n_classes"], cfg["fold_years"]["val"], cfg["selection_metric"]
    # tiles are read from disk batch by batch and moved to the device in train_epoch / predict_with_loss
    train_set = TileDataset(cfg["train_years"], DATA_DIR, n, augment=cfg["augment"], augment_prob=cfg["augment_prob"])
    val_set = TileDataset([val_year], DATA_DIR, n)
    val_loader = DataLoader(val_set, batch_size=PREDICT_BATCH)
    # loss weights from the number of pixels per class that the head trains on (the fold's train years);
    # 0 for the outputs that never occur as a target (background, excluded or absent classes)
    counts = train_set.class_counts(k)
    weighting = cfg["class_weighting"]
    weights = torch.tensor(class_weights(counts, weighting, cfg["class_balance_beta"], cfg["class_weight_power"]),
                           dtype=torch.float32, device=DEVICE)
    parameter = f"beta {cfg['class_balance_beta']}" if weighting == "class_balanced" else f"power {cfg['class_weight_power']}"
    names = dict(zip(load_class_table().class_id, load_class_table().name))
    trained = np.flatnonzero(counts)
    lo, hi = trained[weights[trained].argmin().item()], trained[weights[trained].argmax().item()]
    print(f"{run_dir.parent.name}/{run_dir.name}: {len(trained)} of {k} classes in the train years "
          f"{cfg['train_years']} ({len(train_set)} tiles), val {val_year}, device {DEVICE}; {weighting} weights "
          f"({parameter}) from {weights[lo]:.3f} ({names[lo]}) to {weights[hi]:.2f} ({names[hi]})")

    for seed in cfg["seed"]:
        set_seed(seed)
        # one output per class id 0..K, as upstream: the argmax is the class id
        model = ASPPHead(len(cfg["bands"]), k + 1, cfg["hidden_dim"], tuple(cfg["dilations"])).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg["lr_factor"], patience=cfg["lr_patience"])
        # random tile order per epoch from a seeded generator; augmentation draws from the global one (set_seed)
        train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))

        history, best_score, best_state = [], -1.0, None
        for epoch in range(1, cfg["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            desc = f"{cfg['fold']} seed {seed} epoch {epoch}"
            loss = train_epoch(model, optimizer, train_loader, desc + " train", weights)
            pred, val_loss = predict_with_loss(model, val_loader, desc + " val", weights)
            scheduler.step(val_loss)                      # lowers the learning rate on a val-loss plateau
            scores = summarize(confusion_matrix(val_set.y, pred, k))
            history.append({"epoch": epoch, "learning_rate": lr, "train_loss": loss, "val_loss": val_loss,
                            **{f"val_{m}": v for m, v in scores.items()}})
            print(f"  {desc}  lr {lr:.1e}  loss {loss:.4f}  val loss {val_loss:.4f}  "
                  f"val {metric} {scores[metric]:.4f}  overall_accuracy {scores['overall_accuracy']:.4f}")
            if scores[metric] > best_score:
                best_score, best_state, best_epoch = scores[metric], copy.deepcopy(model.state_dict()), epoch
            if should_stop([h["val_loss"] for h in history], cfg["patience"]):
                best_loss_epoch = 1 + int(np.argmin([h["val_loss"] for h in history]))
                print(f"  {cfg['fold']} seed {seed}: early stopping after epoch {epoch}, val loss has not improved "
                      f"for {cfg['patience']} epochs (best val loss at epoch {best_loss_epoch})")
                break
        else:
            print(f"  {cfg['fold']} seed {seed}: reached the epoch limit ({cfg['epochs']}) without early stopping")

        model.load_state_dict(best_state)
        pd.DataFrame(history).to_csv(run_dir / f"history_seed{seed}.csv", index=False)
        save_model(run_dir / f"model_seed{seed}.pt", best_state, best_epoch, cfg)
        np.save(run_dir / f"predictions_val_seed{seed}.npy", predict_with_loss(model, val_loader, "final val predictions")[0])
        scores, _ = evaluate_run(run_dir, "val", seed, DATA_DIR, n)
        print(f"  {cfg['fold']} seed {seed}: best epoch {best_epoch}, val "
              + ", ".join(f"{m} {v:.4f}" for m, v in scores.items()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=CONFIG_DIR / "aspp.yaml", help="model config added to configs/base.yaml")
    p.add_argument("--fold", nargs="+", choices=list(FOLDS), default=list(FOLDS), help="folds to train (default: all)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds to train (default: `seed` of base.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (a.b=value)")
    p.add_argument("--tag", help="appended to the run id, e.g. augment")
    p.add_argument("--run-dir", type=Path, help="add --fold / --seeds to this existing run, with its own config")
    p.add_argument("--smoke", action="store_true", help=f"{SMOKE_TILES} tiles per year, {SMOKE}")
    a = p.parse_args()

    if a.run_dir:                 # continue a run: its recorded config, other folds or seeds
        if a.set or a.tag or a.smoke or a.config != CONFIG_DIR / "aspp.yaml":
            p.error("--run-dir takes only --fold and --seeds: the run keeps its own config")
        cfg = json.loads((a.run_dir / "config.json").read_text())
        run_dir, n = a.run_dir, cfg["n_tiles"]
        cfg["seed"] = a.seeds or cfg["seed"]
    else:
        cfg = merged_config(a.config)
        overrides = apply_overrides(cfg, a.set) | (SMOKE if a.smoke else {})
        cfg.update(SMOKE if a.smoke else {})
        if a.seeds:
            cfg["seed"] = overrides["seed"] = a.seeds
        n = SMOKE_TILES if a.smoke else None
        cfg = resolve(cfg) | {"run_id": run_id(cfg, a.tag, a.smoke), "config_file": a.config.name,
                              "overrides": overrides, "n_tiles": n}
        run_dir = ROOT / "results" / cfg["run_id"]
    cfg["git"] = git_commit()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_config(run_dir, cfg)

    for fold in a.fold:
        fold_cfg = fold_config(cfg, fold)
        (run_dir / fold).mkdir(exist_ok=True)
        write_config(run_dir / fold, fold_cfg)
        train_fold(run_dir / fold, fold_cfg, n)
    print(f"saved {run_dir} ({', '.join(a.fold)})")


if __name__ == "__main__":
    main()
