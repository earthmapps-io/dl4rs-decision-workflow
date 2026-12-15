"""Train one run with upstream's training script, and list the runs of experiments.

Started from scripts/train.py:
    python scripts/train.py configs/experiments/E10.2.yaml --seed 7777 --fold test_2021
    python scripts/train.py configs/experiments/E10.2.yaml --seed 7777 --fold test_2021 --resume
    python scripts/train.py configs/experiments/E1.0b.yaml --seed 7777 --month 6
    python scripts/train.py configs/experiments/E10.1.yaml --seed 7777 --fold test_2021
    python scripts/train.py configs/experiments/E10.2.yaml --seed 7777 --fold test_2021 --smoke
    python scripts/train.py --list configs/experiments/*.yaml [--todo]

A run is one experiment x one seed (x one month, for E1.0b, which trains one model per calendar month;
each month is its own run id, E1.0b_m01 ... E1.0b_m12). Every run uses the one held-out year of
configs/base.yaml: test 2025, validate 2024, train 2021-2023, except the leave-one-year-out experiments
(E10.x, `folds: [test_2021, ..., test_2025]`): they train one run per fold of the split file, each fold
its own run id (E10.1_test_2021 ... E10.1_test_2025), given on the command line with --fold.

The month chosen by E1.0b and the tuned learning rate and weight decay (configs/models/) were chosen on
validation 2024 and are used as they are in every fold.

Settings come from three files, each overriding the one before: configs/base.yaml (everything shared),
configs/models/<model>.yaml (the model and its training recipe) and configs/experiments/<run_id>.yaml
(what this experiment changes). Upstream's training code then runs unchanged: train_utae.py (UNet2D) or
train_tsvit.py (TSViT). This launcher only decides what it trains on:

1. Upstream's argument parser turns the model arguments into upstream's config object, so every
   upstream default and check still applies. The shared keys epochs, batch_size and learning_rate
   become upstream's --epochs, --batch_size and --lr.
2. What upstream sets in its own `__main__` block (its year table, cluster paths, label columns, number
   of classes) is set from our configs instead.
3. Upstream's main() runs, with two substitutions: each dataset it creates (train, val, test) is a
   RoiDataset holding that partition of the fold (src/data/roi_dataset.py), and its model factory can
   also build our UNet2D (src/models/), which then trains in upstream's U-TAE training loop. With
   `stack_dates: true` (E1.10) train_tsvit.py builds StackedTSViT instead of TSViT
   (src/models/tsvit_stacked.py); with `aligned_output: true` (configs/models/tsvit.yaml) one whose
   predictions land on each token's own pixels (src/models/tsvit_aligned.py).

Single-date runs (E1.1, E1.8, E1.9: `month: {selected_by: E1.0b}`) take the month whose E1.0b runs have
the best validation mIoU; test scores are never looked at. Every E1.0b run must be done. An experiment
may also fix its month (`month: 7`).

Tuning. The learning rate and weight decay of each model were tuned on validation 2024 before any
comparison and are written as fixed values in configs/models/; the tuning experiments are not part of the
repo. The code to run one is kept: a tuning experiment has a `grid`; each grid point is its own run id
(<run_id>_lr0.0003_wd0.01), given on the command line with --learning-rate and --weight-decay. A model
config may write both values as `{selected_by: <tuning experiment>}`: every other run of that model then
takes the best grid point. The best point is judged on the scores that early
stopping monitors (validation loss, mIoU and macro F1, at the tested epoch): each point is ranked per
score and the lowest mean rank wins. Test scores are never looked at. All grid points must be done.

Outputs, per run id:
    results/<run_id>/config.json      everything that defines the run id (resolved settings, the chosen
                                      month and the validation scores it was chosen on, input hashes)
    results/<run_id>/norm_stats.json  a copy of the normalisation statistics the run used
    results/<run_id>/seed<seed>/      upstream's outputs: conf.json, trainlog.json, model.pth,
                                      test_metrics.json, test_metrics.pkl (the test confusion matrix)
metrics.csv is written afterwards by scripts/evaluate.py. Seeds of one run id share config.json; a seed
started with different settings or inputs is refused.

Early stopping (`early_stopping` in configs/base.yaml). Every model trains for at most `epochs`, the
same for every model, and stops when none of the monitored validation scores (loss, mIoU, macro F1) has
improved for `patience` epochs. Upstream's epoch loop is run one epoch at a time to allow this, and its
validation pass also returns a macro F1 computed from the validation confusion matrix (val_f1_macro).
The tested model stays upstream's choice: the epoch with the best validation mIoU.

Interrupted runs and checkpoints. Upstream saves, after every epoch, a checkpoint with the model, the
optimiser and the learning-rate schedule (model_epoch_<N>.pth), and keeps the best epoch's weights
(model.pth, the model that is tested; the best epoch is the one with the best validation mIoU).
- A run starts fresh only in an empty run folder. Upstream adds each epoch to an existing trainlog.json,
  so starting over in the folder of an earlier run would mix the two runs' logs; delete the folder first.
- --resume continues an interrupted run after its last completed epoch, with upstream's own restart
  code. The run's inputs must be unchanged: the input hashes in its conf.json are compared with the
  current files. It is not bit-identical to an uninterrupted run (augmentation draws differ).
- When the test has been written (test_metrics.json), the per-epoch checkpoints are deleted; only
  model.pth is kept.

Runs as a single process on one GPU; for several GPUs, start it with torchrun instead of python.
"""
import importlib.util
import itertools
import json
import os
import shutil
import socket
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Callable, Iterator

import numpy as np

from src.common import code_version, load_config, repo_path, set_seed, sha256_file
from src.data.roi_dataset import RoiDataset, UPSTREAM_DATASET, normalisation_pixels
from src.data.stats import stats_path
from src.metrics.scores import summary_scores
from src.models import build as build_our_model, tsvit_class

BASE = load_config("configs/base.yaml")
SHARED_KEYS = ("split", "split_id", "fold", "seed", "bands", "tile_size", "tile_overlap", "pretrained",
               "date_groups", "series_augmentation", "cloud_masking")
# keys of config.json that may differ between the seeds of one run id
NOT_COMPARED = ("created", "git_commit")


# ~~~ settings ~~~ #
def experiment_settings(experiment_path: str) -> dict:
    """Base settings, then the model config, then the experiment's overrides: everything that defines its runs."""
    experiment = load_config(experiment_path)
    model_file = f"configs/models/{experiment['model']}.yaml"
    model = load_config(model_file)
    settings = {key: BASE[key] for key in SHARED_KEYS}
    settings.update(
        run_id=experiment["run_id"], experiment_file=experiment_path, model=model["model"], model_file=model_file,
        script=model["script"], architecture=model.get("architecture", {}), epochs=model["epochs"],
        batch_size=model["batch_size"], learning_rate=model["learning_rate"],
        upstream_args={**model["args"], **experiment.get("args", {})},
        months=experiment.get("months"), month=experiment.get("month"), grid=experiment.get("grid"),
        folds=experiment.get("folds"),
        stack_dates=experiment.get("stack_dates", False), aligned_output=model.get("aligned_output", False))
    for key in SHARED_KEYS + ("epochs", "batch_size", "learning_rate"):  # an experiment may change a shared key
        if key in experiment:
            settings[key] = experiment[key]
    return settings


def run_id_of(settings: dict, month: int | None) -> str:
    """E1.2; E1.0b_m06 for one month of an experiment that trains one model per month; E10.1_test_2021
    for one fold of an experiment that trains one model per fold (settings of that fold, resolve_fold)."""
    run_id = f"{settings['run_id']}_m{month:02d}" if settings["months"] else settings["run_id"]
    return f"{run_id}_{settings['fold']}" if settings["folds"] else run_id


def resolve_fold(settings: dict, fold: str | None) -> dict:
    """Settings of one fold. An experiment over several folds (`folds: [test_2021, ...]`) trains one run
    per fold, chosen on the command line; any other experiment uses the fold of configs/base.yaml."""
    if not settings["folds"]:
        if fold is not None:
            raise ValueError(f"--fold is only for experiments over several folds; {settings['run_id']} uses "
                             f"{settings['fold']}")
        return settings
    if fold not in settings["folds"]:
        raise ValueError(f"{settings['run_id']} trains one run per fold: --fold must be one of {settings['folds']}")
    split_years(settings["split_id"], fold)  # the fold must exist in the split file
    return {**settings, "fold": fold}


def run_dir(run_id: str, seed: int, smoke: bool = False) -> Path:
    """results/<run_id>/seed<seed>, or results/smoke/<run_id>/seed<seed> for a smoke test."""
    root = Path(BASE["paths"]["runs"]) / ("smoke" if smoke else "")
    return repo_path(root / run_id / f"seed{seed}")


def tested_epoch_scores(seed_dir: Path) -> dict[str, float]:
    """Validation scores of the epoch whose weights were tested (the best epoch on validation mIoU)."""
    with open(seed_dir / "test_metrics.json") as f:
        best_epoch = json.load(f)["best_epoch"]
    with open(seed_dir / "trainlog.json") as f:
        return json.load(f)[str(best_epoch)]


def best_validation_iou(seed_dir: Path) -> float:
    """Validation mIoU of the epoch whose weights were tested (the best epoch on validation mIoU)."""
    return tested_epoch_scores(seed_dir)["val_IoU"]


def month_from_sweep(sweep_experiment: str) -> tuple[int, dict[int, float]]:
    """The month whose single-date run has the best validation mIoU (mean over its seeds), and all scores.

    Only validation scores are read. Every run of the sweep must be done, so the choice cannot depend on
    which runs happened to finish first.
    """
    sweep = experiment_settings(f"configs/experiments/{sweep_experiment}.yaml")
    scores = {}
    for month in sweep["months"]:
        seed_dirs = [run_dir(run_id_of(sweep, month), seed) for seed in sweep["seed"]]
        missing = [str(d) for d in seed_dirs if not (d / "test_metrics.json").exists()]
        if missing:
            raise RuntimeError(f"{sweep_experiment} is not complete, e.g. {missing[0]}: run it first")
        scores[month] = sum(best_validation_iou(d) for d in seed_dirs) / len(seed_dirs)
    return max(scores, key=scores.get), scores


def resolve_month(settings: dict, month: int | None, smoke: bool) -> tuple[int | None, dict | None]:
    """The calendar month of a single-date run (None for a time series), and how it was chosen.

    An experiment gives a sweep (`months: [1, ..., 12]`, one run per month, chosen on the command line), a
    fixed month (`month: 7`), or a month chosen by a sweep (`month: {selected_by: E1.0b}`).
    """
    if settings["months"]:  # a sweep: one run per month, chosen on the command line
        if month not in settings["months"]:
            raise ValueError(f"--month must be one of {settings['months']}")
        return month, None
    if settings["month"] is None:
        if month is not None:
            raise ValueError("--month is only for single-date experiments")
        return None, None
    if isinstance(settings["month"], int):
        if month is not None:
            raise ValueError(f"the month of {settings['run_id']} is fixed in its config ({settings['month']})")
        return settings["month"], {"chosen_by": "fixed in the experiment config"}
    if month is not None:  # a smoke test may pick the month itself, before the sweep has run
        if not smoke:
            raise ValueError(f"the month of {settings['run_id']} is chosen by {settings['month']}, not on the command line")
        return month, {"chosen_by": "command line (smoke test)"}
    sweep = settings["month"]["selected_by"]
    chosen, scores = month_from_sweep(sweep)
    return chosen, {"chosen_by": f"{sweep}: best validation mIoU", "validation_mIoU_by_month": scores}


# ~~~ tuning: learning rate and weight decay, chosen on validation ~~~ #
SHORT_NAMES = {"learning_rate": "lr", "weight_decay": "wd"}  # in the run ids of grid points


def is_selected(value) -> bool:
    """True for a setting written as {selected_by: <tuning experiment>}: chosen on validation, not fixed."""
    return isinstance(value, dict) and "selected_by" in value


def grid_points(settings: dict) -> list[dict]:
    """Every combination of a tuning experiment's grid, e.g. {"learning_rate": 0.001, "weight_decay": 0.01}."""
    keys = list(settings["grid"])
    return [dict(zip(keys, values)) for values in itertools.product(*(settings["grid"][k] for k in keys))]


def point_id(point: dict) -> str:
    """{"learning_rate": 0.0003, "weight_decay": 0.01} -> "lr0.0003_wd0.01" (the end of the run id)."""
    return "_".join(f"{SHORT_NAMES.get(k, k)}{v:g}" for k, v in point.items())


def with_point(settings: dict, point: dict) -> dict:
    """Settings with the values of one grid point: learning_rate is a shared key, the rest upstream arguments."""
    settings = {**settings, "upstream_args": dict(settings["upstream_args"])}
    for key, value in point.items():
        if key == "learning_rate":
            settings[key] = value
        else:
            settings["upstream_args"][key] = value
    return settings


def grid_run(settings: dict, point: dict) -> dict:
    """Settings of one run of a tuning experiment; its run id names the grid point (E0.1_lr0.0003_wd0.01)."""
    if point not in grid_points(settings):
        raise ValueError(f"{settings['run_id']} trains one run per grid point, one of {grid_points(settings)}; "
                         f"got {point}")
    return {**with_point(settings, point), "run_id": f"{settings['run_id']}_{point_id(point)}", "grid": None}


def rank_points(scores: dict[str, dict[str, float]], monitor: list[dict]) -> list[str]:
    """Point ids from best to worst, ranked on several validation scores at once.

    scores: {point id: {score: value}}. monitor: [{"score": "val_loss", "better": "lower"}, ...], the scores
    of early stopping. Each point gets a rank per score (1 = best; equal values share a rank); the best
    point has the lowest mean rank. Ties are broken by the ranks in the order of `monitor`.
    """
    ranks = {}
    for p, values in scores.items():
        per_score = []
        for m in monitor:
            sign = -1 if m["better"] == "lower" else 1
            per_score.append(1 + sum(sign * (other[m["score"]] - values[m["score"]]) > 0 for other in scores.values()))
        ranks[p] = (sum(per_score) / len(per_score), *per_score)
    return sorted(scores, key=lambda p: ranks[p])


def tuning_scores(tuning_experiment: str) -> tuple[list[dict], dict[str, dict[str, float]]]:
    """Grid points of a tuning experiment and, per point id, the monitored validation scores at the tested
    epoch (mean over the seeds). Only validation scores are read; every point must be done, so the choice
    cannot depend on which runs happened to finish first."""
    tuning = experiment_settings(f"configs/experiments/{tuning_experiment}.yaml")
    names = [m["score"] for m in BASE["early_stopping"]["monitor"]]
    points, scores = grid_points(tuning), {}
    for point in points:
        run_id = grid_run(tuning, point)["run_id"]
        seed_dirs = [run_dir(run_id, seed) for seed in tuning["seed"]]
        missing = [str(d) for d in seed_dirs if not (d / "test_metrics.json").exists()]
        if missing:
            raise RuntimeError(f"{tuning_experiment} is not complete, e.g. {missing[0]}: run it first")
        logs = [tested_epoch_scores(d) for d in seed_dirs]
        scores[point_id(point)] = {n: sum(log[n] for log in logs) / len(logs) for n in names}
    return points, scores


def point_from_tuning(tuning_experiment: str) -> tuple[dict, dict[str, dict[str, float]]]:
    """The best grid point of a tuning experiment (rank_points on the scores of early stopping), and the
    scores of every point, best first."""
    points, scores = tuning_scores(tuning_experiment)
    order = rank_points(scores, BASE["early_stopping"]["monitor"])
    best = next(p for p in points if point_id(p) == order[0])
    return best, {p: scores[p] for p in order}


def resolve_hyperparameters(settings: dict, point: dict | None, smoke: bool) -> tuple[dict, dict | None]:
    """Settings with every tuned value filled in, and how it was chosen (None when nothing is tuned).

    A tuning experiment (one with a `grid`) trains the grid point given on the command line. Any other
    experiment takes the values written as {selected_by: <tuning experiment>} from that experiment's best
    point (point_from_tuning). A smoke test, which may run before the tuning, uses the point given on the
    command line, or else the first point of the grid; its scores mean nothing.
    """
    if settings["grid"]:
        if point is None:
            raise ValueError(f"{settings['run_id']} is a tuning experiment: give the grid point "
                             "(--learning-rate, --weight-decay)")
        return grid_run(settings, point), None
    candidates = [("learning_rate", settings["learning_rate"]), *settings["upstream_args"].items()]
    selected = {key: value["selected_by"] for key, value in candidates if is_selected(value)}
    if not selected:
        if point:
            raise ValueError("--learning-rate and --weight-decay are only for tuning experiments")
        return settings, None
    sources = set(selected.values())
    if len(sources) != 1:
        raise ValueError(f"tuned settings must all come from one tuning experiment: {selected}")
    source = sources.pop()
    if smoke:
        chosen = point or grid_points(experiment_settings(f"configs/experiments/{source}.yaml"))[0]
        choice = {"chosen_by": "command line or first grid point (smoke test)", "values": chosen}
    elif point:
        raise ValueError(f"{sorted(selected)} of {settings['run_id']} are chosen by {source}, not on the command line")
    else:
        chosen, scores = point_from_tuning(source)
        monitored = ", ".join(m["score"] for m in BASE["early_stopping"]["monitor"])
        choice = {"chosen_by": f"{source}: best mean rank on validation ({monitored}) at the tested epoch",
                  "values": chosen, "validation_by_point": scores}
    if set(chosen) != set(selected):
        raise ValueError(f"{source} tunes {sorted(chosen)}, but {settings['run_id']} expects {sorted(selected)}")
    return with_point(settings, chosen), choice


def settings_for_loading(settings: dict) -> dict:
    """Settings to rebuild a trained model (prediction, inference). The tuned values (learning rate, weight
    decay) only steer the optimiser, not the model that is built, so they are left out here."""
    if settings["grid"]:
        raise ValueError(f"{settings['run_id']} is a tuning experiment; its runs are not used for prediction")
    return {**settings,
            "learning_rate": None if is_selected(settings["learning_rate"]) else settings["learning_rate"],
            "upstream_args": {k: v for k, v in settings["upstream_args"].items() if not is_selected(v)}}


def split_years(split_id: str, fold: str) -> dict[str, list[int]]:
    """{"train": [...], "val": [...], "test": [...]}: the years of each partition of the fold."""
    with open(repo_path(f"{BASE['paths']['splits']}/{split_id}.json")) as f:
        folds = json.load(f)["folds"]
    if fold not in folds:
        raise ValueError(f"fold {fold!r} is not in split {split_id}")
    return {part: v["years"] for part, v in folds[fold]["partitions"].items()}


# ~~~ upstream ~~~ #
def load_upstream_script(name: str) -> ModuleType:
    """Import an upstream training script (e.g. train_utae.py) as a module; its __main__ block does not run."""
    path = repo_path(f"{BASE['paths']['upstream']}/{name}")
    spec = importlib.util.spec_from_file_location(f"upstream_{name.removesuffix('.py')}", path)
    module = importlib.util.module_from_spec(spec) # for importing a .py file directly from an arbitrary file path
    sys.modules[spec.name] = module  # lets DataLoader workers find it
    spec.loader.exec_module(module)
    return module


def upstream_argv(args: dict) -> list[str]:
    """{"epochs": 15, "bias_initialization": True} -> ["--epochs", "15", "--bias_initialization"]."""
    argv = []
    for key, value in args.items():
        if value is True:
            argv.append(f"--{key}")
        elif value is not False and value is not None:
            argv += [f"--{key}", str(value)]
    return argv


def roi_datasets(config: Namespace) -> Callable[..., RoiDataset]:
    """A stand-in for upstream's SatelliteDataset class, called the way upstream's main() calls it.

    Upstream calls SatelliteDataset(satellite_paths, gt_paths, temp_paths, **options). The launcher sets
    the "satellite paths" to the partition names, so the first argument says which partition to load.
    Upstream also passes the training statistics to val and test; they must equal the fold's file.
    """
    def make(partition, _gt_paths, _temp_paths, band_stats=None, temp_stats=None, **options):
        ds = RoiDataset(config.split_id, config.split_fold, partition, months=config.months,
                        max_cubes=config.max_cubes.get(partition),
                        series_augmentation=config.series_augmentation, cloud_masking=config.cloud_masking,
                        cubes=getattr(config, "cubes", {}).get(partition),  # prediction only (src/prediction.py)
                        **options)
        if band_stats is not None and band_stats != ds.channel_stats:
            raise RuntimeError(f"{partition}: band statistics differ from the training partition's")
        if temp_stats is not None and temp_stats != ds.gdd_stats:
            raise RuntimeError(f"{partition}: GDD statistics differ from the training partition's")
        config.files[ds.norm_stats_file] = ds.norm_stats_sha256
        return ds
    return make


def with_our_models(upstream_get_model: Callable) -> Callable:
    """Upstream's model factory, extended with our UNet2D (src/models/)."""
    def get_model(config, mode="semantic"):
        model = build_our_model(config)
        return model if model is not None else upstream_get_model(config, mode)
    return get_model


def with_validation_f1(upstream_iterate: Callable) -> Callable:
    """Upstream's iterate(), with a macro F1 from the confusion matrix added to every validation pass.

    Upstream's own val_F1 averages a per-batch F1 over batches (too low, and dependent on the batch size;
    see src/metrics/scores.py). Upstream computes the confusion matrix in both its validation and its test
    pass but returns it only when called with mode="test". That flag changes only the return value and the
    prefix of the metric names; the data comes from the data_loader argument, which is still the validation
    loader here. No test data is read. We therefore call upstream with mode="test" on the validation
    loader to get the confusion matrix, rename the scores back to val_*, and add val_f1_macro from the
    confusion matrix with the same rule as every other score here.
    (Upstream also prints "Test Class statistics" for this call; those are validation numbers.)
    """
    def iterate(*args, **kwargs):
        if kwargs.get("mode") != "val":
            return upstream_iterate(*args, **kwargs)
        # mode="test" is only a flag to get the confusion matrix back; the loader in kwargs stays the validation one.
        metrics, cm = upstream_iterate(*args, **{**kwargs, "mode": "test"})
        metrics = {"val_" + k.removeprefix("test_"): v for k, v in metrics.items()}
        cm = cm.cpu().numpy() if hasattr(cm, "cpu") else np.asarray(cm)
        metrics["val_f1_macro"] = summary_scores(cm)["f1_macro"] # replace upstream's val_F1 with the macro F1 from the confusion matrix
        return metrics
    return iterate


def should_stop(trainlog: dict, rule: dict) -> bool:
    """True when none of the monitored validation scores has improved for rule["patience"] epochs.

    trainlog: {epoch: {score: value}}, as upstream logs it (keys int, or str after a restart).
    rule["monitor"]: [{"score": "val_loss", "better": "lower", "min_change": 0.001}, ...]. A score improves
    when it beats its best so far by at least min_change; the first validated epoch counts as an
    improvement. Training continues as long as any one score keeps improving.
    """
    log = {int(e): m for e, m in trainlog.items() if "val_loss" in m} # epoch, metrics for validation epochs only
    best, last_improvement = {}, None
    for epoch in sorted(log):
        for m in rule["monitor"]: # see base.yaml, checks val_loss, val_IoU and val_f1_macro
            value = log[epoch][m["score"]]
            sign = -1 if m["better"] == "lower" else 1 # lower loss is better, higher IoU and F1 are better
            if m["score"] not in best or sign * (value - best[m["score"]]) >= m["min_change"]:
                best[m["score"]] = value #update best value of this score
                last_improvement = epoch #note the epoch of last improvement all scores
    return last_improvement is not None and max(log) - last_improvement >= rule["patience"]


def epoch_by_epoch(upstream_run_phase: Callable, rule: dict) -> Callable:
    """Upstream's run_training_phase(), run one epoch at a time so that early stopping can end it.

    Each call trains and validates one epoch exactly as upstream does (model, optimiser and learning-rate
    schedule carry over between calls); after each, should_stop() decides whether to go on. The tested
    model is still the epoch with the best validation mIoU (upstream's model.pth).
    """
    def run_training_phase(model, train_loader, val_loader, criterion, optimizer, scheduler, config, device,
                           global_rank, start_epoch, end_epoch, trainlog, best_mIoU, best_epoch,
                           phase_name="", resume_step=0):
        for epoch in range(start_epoch, end_epoch + 1):
            trainlog, best_mIoU, best_epoch = upstream_run_phase(
                model, train_loader, val_loader, criterion, optimizer, scheduler, config, device, global_rank,
                epoch, epoch, trainlog, best_mIoU, best_epoch, phase_name,
                resume_step if epoch == start_epoch else 0)
            # Early stopping, stop if none of the monitored validation scores has improved for rule["patience"] epochs.
            if should_stop(trainlog, rule):
                if global_rank == 0: # 0 is defailt in single-GPU training
                    print(f"Early stopping after epoch {epoch}: no monitored validation score improved for "
                          f"{rule['patience']} epochs", flush=True)
                break
        return trainlog, best_mIoU, best_epoch
    return run_training_phase


def build_config(upstream: ModuleType, settings: dict, seed: int, month: int | None, smoke: bool = False) -> Namespace:
    """Upstream's config object for one run: model arguments, then everything upstream's __main__ would set."""
    args = {**settings["upstream_args"], "epochs": BASE["smoke"]["epochs"] if smoke else settings["epochs"],
            "batch_size": settings["batch_size"], "lr": settings["learning_rate"]}
    config = upstream.parser.parse_args(upstream_argv(args))
    config.model = settings["model"]  # train_tsvit.py has no --model argument
    config.architecture = settings["architecture"]  # settings of our own model (src/models/)
    # TSViT with all dates stacked inside each token, no attention between dates (E1.10; src/models/tsvit_stacked.py)
    config.stack_dates = settings["stack_dates"]
    # TSViT with each token's predictions on its own pixels (src/models/tsvit_aligned.py)
    config.aligned_output = settings["aligned_output"]
    if (config.stack_dates or config.aligned_output) and settings["script"] != "train_tsvit.py":
        raise ValueError("stack_dates and aligned_output are TSViT settings")

    # data and labels (upstream hardcodes these in its __main__ block)
    labels = BASE["labels"]
    config.satellite = "sentinel"
    config.bands, config.num_bands, config.cloud_band = settings["bands"], len(settings["bands"]), "s2_mask"
    config.label_sheet_file = str(repo_path(BASE["paths"]["class_sheet"]))
    config.label_columns, config.num_classes = labels["columns"], labels["num_classes"]
    config.ignore_index = labels["ignore_index"]
    config.excluded_classes = labels["excluded_classes"]  # applied by RoiDataset; recorded in conf.json
    if config.min_class_pixels is None:
        config.min_class_pixels = 100  # upstream's Sentinel-2 default

    # the split: upstream's year table is replaced by one fold of our split file
    config.split_id, config.split_fold = settings["split_id"], settings["fold"]
    config.test_years = split_years(settings["split_id"], settings["fold"])["test"]
    config.satellite_train, config.satellite_val, config.satellite_test = "train", "val", "test"
    config.gt_train = config.gt_val = config.gt_test = None
    config.temp_train = config.temp_val = config.temp_test = None
    config.cgdd_bounds = None
    config.months = [month] if month is not None else None  # single-date runs: the calendar month
    # time-series augmentation of training samples (E8.x); window warping moves the GDD timestamps, so
    # it only means something when the model's time encoding is GDD
    config.series_augmentation = settings["series_augmentation"]
    if config.series_augmentation and "window_warp" in config.series_augmentation and not config.use_gdd_pe:
        raise ValueError("window_warp warps the GDD timestamps; it needs use_gdd_pe (GDD time encoding)")

    # seed and output folder
    if seed not in settings["seed"]:
        raise ValueError(f"seed {seed} is not one of the experiment's seeds {settings['seed']}")
    config.seed = config.rdm_seed = seed
    config.res_dir = config.checkpoint_dir = str(run_dir(run_id_of(settings, month), seed, smoke))
    config.restart, config.restart_epoch, config.use_latest_checkpoint, config.resume_step = False, None, False, 0

    # normalisation statistics, smoke-test size and provenance (written to conf.json by upstream's main())
    config.run_id = run_id_of(settings, month)
    # cloud masking, and with it the statistics: over clear pixels when masking, else over every pixel
    config.cloud_masking = settings["cloud_masking"]
    config.norm_pixels = normalisation_pixels(config.cloud_masking)
    config.max_cubes = BASE["smoke"]["cubes"] if smoke else {}
    split_file = f"{BASE['paths']['splits']}/{settings['split_id']}.json"
    config.files = {p: sha256_file(p) for p in
                    (settings["experiment_file"], settings["model_file"], "configs/base.yaml", split_file,
                     BASE["paths"]["pixel_counts"], f"{BASE['paths']['upstream']}/{settings['script']}",
                     UPSTREAM_DATASET)}
    return config


# ~~~ run folders ~~~ #
def run_record(settings: dict, config: Namespace, month: int | None, month_choice: dict | None,
               hyperparameter_choice: dict | None = None) -> dict:
    """config.json of a run id: every setting that defines it, resolved, with the hashes of its inputs."""
    norm_file = stats_path(settings["split_id"], settings["fold"], config.norm_pixels)
    keys = ("experiment_file", "model", "model_file", "script", "architecture", "epochs", "batch_size",
            "learning_rate", "upstream_args", "split", "split_id", "fold", "seed", "bands", "tile_size",
            "tile_overlap", "pretrained", "date_groups", "series_augmentation", "cloud_masking", "stack_dates", "aligned_output")
    record ={"run_id": config.run_id, **{k: settings[k] for k in keys}}
    record.update(
        epochs=config.epochs, early_stopping=BASE["early_stopping"],
        years=split_years(settings["split_id"], settings["fold"]), month=month,
        month_choice=month_choice, hyperparameter_choice=hyperparameter_choice, labels=BASE["labels"],
        normalisation={"pixels": config.norm_pixels, "file": norm_file, "sha256": sha256_file(norm_file)},
        inputs=config.files, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_commit=code_version([])["git_commit"])
    return record


def write_run_record(record: dict, run_root: Path) -> None:
    """Write config.json and norm_stats.json of a run id, or check that an existing config.json matches.

    A setting added to the code after a run id was started is missing from its config.json; it matches when
    the new seed has it switched off (None or False), which is what the code did before the setting existed.
    """
    path = run_root / "config.json"
    if path.exists():
        with open(path) as f:
            existing = json.load(f)
        record = json.loads(json.dumps(record))  # as it would be stored: JSON keys are strings (month 1 -> "1")

        def differs(k: str) -> bool:
            if k not in existing and record.get(k) in (None, False):
                return False
            return json.dumps(existing.get(k), sort_keys=True) != json.dumps(record.get(k), sort_keys=True)

        changed = sorted(k for k in set(existing) | set(record) if k not in NOT_COMPARED and differs(k))
        if changed:
            raise RuntimeError(f"{path}: this seed would run with different settings or inputs: {changed}")
        return
    run_root.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
    shutil.copyfile(repo_path(record["normalisation"]["file"]), run_root / "norm_stats.json")


def first_process() -> bool:
    """True in a single-process run, and in the first process of a torchrun run."""
    return os.environ.get("RANK", "0") == "0"


def epoch_checkpoints(res_dir: str | Path) -> dict[int, Path]:
    """{epoch: path} of upstream's per-epoch checkpoints (model_epoch_<N>.pth) in a run folder."""
    return {int(p.stem.removeprefix("model_epoch_")): p for p in Path(res_dir).glob("model_epoch_*.pth")}


def prepare_run_folder(config: Namespace, resume: bool) -> None:
    """Start fresh in an empty run folder, or set upstream's restart fields to continue an interrupted run."""
    res_dir = Path(config.res_dir)
    if (res_dir / "test_metrics.json").exists():
        raise RuntimeError(f"{res_dir} is a finished run (test_metrics.json exists)")
    if not resume:
        # with torchrun, only the first process checks: the others may already see its new files
        if first_process() and res_dir.exists() and any(res_dir.iterdir()):
            raise RuntimeError(f"{res_dir} holds an earlier run: continue it with --resume, or delete the folder")
        return
    checkpoints = epoch_checkpoints(res_dir)
    if not checkpoints:
        raise RuntimeError(f"{res_dir}: no completed epoch to resume from; delete the folder and start fresh")
    with open(res_dir / "conf.json") as f:
        started_with = json.load(f)["files"]
    changed = [p for p, sha in config.files.items() if started_with.get(p) != sha]
    if changed:
        raise RuntimeError(f"{res_dir}: inputs changed since the run started, cannot resume: {changed}")
    # upstream's restart: load model_epoch_<N>.pth (model, optimiser, schedule) and its trainlog.json
    config.restart, config.restart_epoch = True, max(checkpoints)
    print(f"Resuming {res_dir} after epoch {config.restart_epoch}", flush=True)


def remove_checkpoints(res_dir: str | Path) -> None:
    """Delete the checkpoints that only serve resuming, once the run is tested; keep model.pth."""
    if not (Path(res_dir) / "test_metrics.json").exists():
        raise RuntimeError(f"{res_dir}: no test_metrics.json, checkpoints kept")
    paths = list(epoch_checkpoints(res_dir).values()) + list(Path(res_dir).glob("model_latest.pth"))
    size = sum(p.stat().st_size for p in paths)
    for p in paths:
        p.unlink()
    print(f"Removed {len(paths)} checkpoints ({size / 1e6:.0f} MB); kept model.pth", flush=True)


def free_port() -> str:
    """A TCP port that is free on this machine right now.

    Upstream sets up distributed training even for one GPU, which opens a server on MASTER_PORT.
    A fixed port fails as soon as two runs share a machine (two Slurm jobs on one multi-GPU node),
    so each run asks the operating system for an unused one. The port is released before upstream
    binds it; another process could take it in between, but that window is milliseconds.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("localhost", 0))  # port 0: the operating system picks a free port
        return str(s.getsockname()[1])


# ~~~ the two entry points of scripts/train.py ~~~ #
def train(experiment_path: str, seed: int, month: int | None = None, resume: bool = False,
          smoke: bool = False, point: dict | None = None, fold: str | None = None) -> None:
    """Run upstream's main() for one run, with RoiDatasets as its data.

    point: the grid point of a run of a tuning experiment, e.g. {"learning_rate": 0.001, "weight_decay": 0.01}.
    fold: the fold of a run of a leave-one-year-out experiment (E10.x), e.g. "test_2021".
    """
    settings = resolve_fold(experiment_settings(experiment_path), fold)
    month, month_choice = resolve_month(settings, month, smoke)
    settings, hyperparameter_choice = resolve_hyperparameters(settings, point, smoke)
    set_seed(seed)
    upstream = load_upstream_script(settings["script"])
    config = build_config(upstream, settings, seed, month, smoke)
    if smoke and Path(config.res_dir).parent.exists():
        shutil.rmtree(Path(config.res_dir).parent)  # smoke runs are disposable and always start fresh
    prepare_run_folder(config, resume)
    write_run_record(run_record(settings, config, month, month_choice, hyperparameter_choice),
                     Path(config.res_dir).parent)

    upstream.SatelliteDataset = roi_datasets(config)
    if settings["script"] == "train_tsvit.py":  # train_tsvit.py builds its model by this name
        upstream.TSViT = tsvit_class(config.stack_dates, config.aligned_output)
    upstream.iterate = with_validation_f1(upstream.iterate)
    upstream.run_training_phase = epoch_by_epoch(upstream.run_training_phase, BASE["early_stopping"])
    if hasattr(upstream, "model_utils"):  # train_utae.py builds its model through model_utils.get_model
        upstream.model_utils.get_model = with_our_models(upstream.model_utils.get_model)
    # one process without torchrun: the distributed setup upstream expects, for a single GPU.
    # Values already set (by torchrun, or MASTER_PORT exported in a job script) are kept.
    # Needed to solve a porting issue
    for key, value in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "localhost"}.items():
        os.environ.setdefault(key, value)
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = free_port()
    upstream.main(config)
    if first_process():
        remove_checkpoints(config.res_dir)


def list_runs(experiment_path: str) -> Iterator[tuple[str, bool]]:
    """(command, done) for every run of an experiment; done = upstream wrote test_metrics.json."""
    experiment = experiment_settings(experiment_path)
    for fold in experiment["folds"] or [None]:
        settings = resolve_fold(experiment, fold)
        for month in settings["months"] or [None]:
            for point in grid_points(settings) if settings["grid"] else [None]:
                run = grid_run(settings, point) if point else settings
                for seed in settings["seed"]:
                    command = f"python scripts/train.py {experiment_path} --seed {seed}"
                    command += f" --fold {fold}" if fold is not None else ""
                    command += f" --month {month}" if month is not None else ""
                    command += "".join(f" --{k.replace('_', '-')} {v}" for k, v in (point or {}).items())
                    done = (run_dir(run_id_of(run, month), seed) / "test_metrics.json").exists()
                    yield command, done
