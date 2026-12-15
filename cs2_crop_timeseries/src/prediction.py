"""Predict every tile of a split's year with the tested weights of one run, for the class map.

What it does: loads the weights a run was tested with (`seed<seed>/model.pth`, the epoch with the best
validation mIoU), rebuilds the model exactly as `src/training.py` built it, and predicts every tile of the
validation year (2024) or the test year (2025). The predicted class ids are saved per seed, in the tile
order of the split, with a table of the tiles' positions; scripts/make_map.py turns them into a map of the
region (src/mosaic.py). Nothing is trained and nothing else in the run folder is touched.

The forward pass is upstream's evaluation pass (`train_utae.py`, `train_tsvit.py`): bfloat16 autocast on
the GPU, the arg-max over all classes. TSViT sees a tile as 16 x 16 px windows without overlap, as in
training and in upstream's test; the windows are put back together into the tile. The predictions are
therefore the ones the run was scored on (its test confusion matrix comes from the same pass).

Run via scripts/predict.py:
    python scripts/predict.py --run-dir results/E10.2_test_2025 --split val
Writes, in the run folder:
    predictions_<split>_seed<seed>.npy   uint8 (N, 128, 128) class ids (lv2, 0 = background)
    predictions_<split>_tiles.csv        cube_id, left, top of each of the N tiles, in that order
    predictions_<split>_labels.npy       uint8 (N, 128, 128) reference labels as scored (0 = none)
With --incomplete, the cubes the split leaves out instead (their series ends early; never scored), as
predictions_<split>_incomplete_*: an option for the map only.
"""
import json
from argparse import Namespace
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import torch

from src.common import load_config, repo_path, set_seed
from src.data.roi_dataset import RoiDataset
from src.metrics.scores import load_confusion, summary_scores
from src.models import tsvit_class
from src.training import (build_config, experiment_settings, load_upstream_script, resolve_fold, resolve_month, roi_datasets,
                          settings_for_loading, split_years, with_our_models)

BASE = load_config("configs/base.yaml")
PARTITIONS = {"val": "val", "test": "test"}  # split name -> partition of the split file
AMP_DTYPE = torch.bfloat16  # upstream's main() evaluates under bfloat16 autocast on the GPU


def partition_dataset(config: Namespace, partition: str) -> RoiDataset:
    """One partition of the run's fold, with the options upstream's main() gives its val and test datasets."""
    return roi_datasets(config)(
        partition, None, None,
        label_columns=config.label_columns, ignore_index=config.ignore_index,
        use_temperature_calendar=config.use_temperature_calendar, temporal_length=config.temporal_length,
        use_temperature_subsampling=config.use_temperature_subsampling,
        bands=config.bands[:config.num_bands], cloud_band=config.cloud_band,
        sample_percentage=config.test_dataset_portion, no_sliding_subsample=config.no_sliding_subsample,
        use_temperature_calendar_no_sliding_subsample=config.use_temperature_calendar_no_sliding_subsample,
        use_fixed_temperature_subsampling=config.use_fixed_temperature_subsampling,
        augmentation=False, simulate_landsat=config.simulate_landsat, revisit_time=config.revisit_time,
        temp_mean_var=config.temp_mean_var, temp_spatial_var=config.temp_spatial_var, seed=config.rdm_seed,
        cgdd_bounds_gpkg=config.cgdd_bounds, oli_degrade_prob=0.0, truncate_portion=1.0,
        use_sensor_flag=config.use_sensor_flag, normalize_timestamps=not config.no_normalize_timestamps)


def build_model(upstream: ModuleType, script: str, config: Namespace, device: torch.device) -> torch.nn.Module:
    """The model of the run, with the weights that were tested."""
    if script == "train_tsvit.py":
        model = tsvit_class(config.stack_dates, config.aligned_output)({
            "img_res": config.img_res, "patch_size": config.patch_size, "max_seq_len": config.max_seq_len,
            "num_channels": config.num_bands + 1,  # + the timestamp channel
            "num_classes": config.num_classes, "dim": config.dim, "temporal_depth": config.temporal_depth,
            "spatial_depth": config.spatial_depth, "heads": config.heads, "dim_head": config.dim_head,
            "dropout": config.dropout, "emb_dropout": config.emb_dropout, "pool": config.pool,
            "scale_dim": config.scale_dim})
    else:
        model = with_our_models(upstream.model_utils.get_model)(config, mode="semantic")
    weights = Path(config.res_dir) / "model.pth"
    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found (train this seed, or sync the run with its weights)")
    model.load_state_dict(torch.load(weights, map_location=device))
    return model.to(device).eval()


def time_inputs(dates: tuple | torch.Tensor, config: Namespace) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The two time arguments of upstream's U-TAE loop: (positions, time_values)."""
    gdd, doy, spatial = (tuple(dates) + (None, None))[:3] if isinstance(dates, (tuple, list)) else (dates, None, None)
    if config.use_gdd_pe:
        positions = gdd
    elif config.PE == "v2":
        positions = torch.zeros_like(gdd)
    elif config.PE == "v3":
        positions = torch.arange(gdd.shape[1], device=gdd.device, dtype=gdd.dtype).unsqueeze(0).expand(gdd.shape[0], -1)
    else:
        positions = doy if doy is not None else gdd
    if not config.add_time_channel:
        return positions, None
    if spatial is not None:
        return positions, spatial
    if getattr(config, "add_doy_channel", False) and doy is not None:
        return positions, (gdd, doy)
    return positions, gdd


def windows_to_tile(windows: torch.Tensor, n: int, r: int) -> torch.Tensor:
    """Put TSViT's n x n windows of r x r px back together into one tile.

    windows: (n * n, ..., r, r), in the order upstream's TSViTPatchDataset cuts them: row by row, left
    to right. Returns (..., n * r, n * r). Leading dimensions between the window axis and the last two
    (e.g. classes) are kept.
    """
    middle = windows.shape[1:-2]
    grid = windows.reshape(n, n, *middle, r, r)                         # (row, col, ..., y, x)
    k = len(middle)
    order = (*range(2, 2 + k), 0, 2 + k, 1, 3 + k)                      # (..., row, y, col, x)
    return grid.permute(*order).reshape(*middle, n * r, n * r)


def tile_loader(upstream: ModuleType, script: str, dataset: RoiDataset, config: Namespace):
    """The tiles of the dataset in order, batched exactly as upstream's test loader batches them.

    The same batches matter: under bfloat16 the scores depend slightly on what is computed together, and
    pixels close to a tie between two classes could otherwise flip.
    TSViT: batch_size tiles, cut into 16 x 16 px windows by upstream's TSViTPatchDataset, all windows of
    the batch in one forward pass (tsvit_collate_fn). UNet2D: batch_size tiles (upstream's collate_fn).
    """
    if script == "train_tsvit.py":
        tiles = upstream.TSViTPatchDataset(dataset, img_res=config.img_res, training=False,
                                           use_gdd_pe=config.use_gdd_pe)
        collate = upstream.tsvit_collate_fn
    else:
        tiles = dataset
        collate = lambda b: upstream.list_to_tuple(upstream.collate_fn(b))  # noqa: E731
    return torch.utils.data.DataLoader(tiles, batch_size=config.batch_size, shuffle=False, drop_last=False,
                                       num_workers=config.num_workers, collate_fn=collate)


def predict_tiles(upstream: ModuleType, script: str, model: torch.nn.Module, dataset: RoiDataset,
                  config: Namespace, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Predicted class ids and reference labels of every tile of the dataset: two uint8 (N, H, W) arrays."""
    preds, labels = [], []
    autocast = torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=device.type == "cuda")
    with torch.no_grad(), autocast:
        for batch in tile_loader(upstream, script, dataset, config):
            if script == "train_tsvit.py":
                x, y = batch                                             # windows of all tiles of the batch
                out = model(x.to(device))                                # [tiles * windows, classes, r, r]
                # upstream's test: the most probable class, softmax in the model's output precision
                # (bfloat16 on the GPU; ties between classes go to the lowest class id)
                window_pred = torch.max(torch.softmax(out, dim=1), dim=1).indices.cpu()
                side = BASE["tile_size"] // config.img_res               # side x side windows per tile
                per_tile = side * side
                pred = torch.stack([windows_to_tile(window_pred[k:k + per_tile], side, config.img_res)
                                    for k in range(0, len(window_pred), per_tile)])
                label = torch.stack([windows_to_tile(y[k:k + per_tile], side, config.img_res)
                                     for k in range(0, len(y), per_tile)])
            else:
                (x, dates), y, *_ = upstream.recursive_todevice(batch, device)
                y = y[0] if isinstance(y, list) else y
                positions, time_values = time_inputs(dates, config)
                pred = model(x, batch_positions=positions, time_values=time_values).argmax(dim=1).cpu()  # upstream's
                label = y.cpu()
            preds.append(pred.numpy().astype(np.uint8))                  # [tiles, H, W]
            labels.append(label.numpy().astype(np.uint8))
            done = sum(len(p) for p in preds)
            if done % 200 < len(preds[-1]):
                print(f"{done}/{len(dataset)} tiles", flush=True)
    return np.concatenate(preds), np.concatenate(labels)


def tile_positions(cube_ids: list[str]) -> pd.DataFrame:
    """cube_id, left, top (upper-left corner, metres, EPSG:32632) of each cube, in the order given."""
    tiles = pd.read_csv(repo_path("configs/data/roi_tiles.csv")).set_index("cube_id")
    return tiles.loc[cube_ids, ["left", "top"]].reset_index()


def left_out_cubes(split_id: str, years: list[int]) -> list[str]:
    """The cubes of these years the split file leaves out (`left_out`: the Sentinel-2 series ends early)."""
    with open(repo_path(f"{BASE['paths']['splits']}/{split_id}.json")) as f:
        return [c for c in json.load(f)["left_out"]["cubes"] if int(c[:4]) in years]


def predict(run_dir: str | Path, split: str, seeds: list[int] | None = None,
            n_tiles: int | None = None, incomplete: bool = False) -> list[Path]:
    """Predict every tile of the split's year for each seed of a run; returns the files written.

    run_dir: results/<run_id> (its config.json names the experiment, and the month of a sweep run).
    seeds: default every seed of the run. n_tiles: only the first n tiles (smoke test).
    incomplete: instead, the cubes of the split's year that the split leaves out because their Sentinel-2
    series ends early (2025: 8 cubes, series ending 27 July), for the map only. The model never saw a series
    that ends in July, so these predictions are of lower quality, and they are never scored. Written as
    predictions_<split>_incomplete_seed<seed>.npy and predictions_<split>_incomplete_tiles.csv.
    """
    if split not in PARTITIONS:
        raise ValueError(f"split must be one of {list(PARTITIONS)}, got {split!r}")
    run_dir = Path(run_dir)
    if not run_dir.exists():  # a path relative to the case-study folder, run from elsewhere
        run_dir = repo_path(run_dir)
    smoke =run_dir.resolve().parent.name == "smoke"  # results/smoke/<run_id>: a smoke-test run
    record = load_config(run_dir / "config.json")
    settings = settings_for_loading(experiment_settings(record["experiment_file"]))
    settings = resolve_fold(settings, record["fold"] if settings["folds"] else None)  # E10.x: the run's fold
    if settings["months"] or record.get("month") is None:
        month, _ = resolve_month(settings, record["month"] if settings["months"] else None, smoke=False)
    else:  # the month the run was trained on (a published U-Net run comes without the E1.0b runs that chose it)
        month = record["month"]
    upstream = load_upstream_script(settings["script"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = seeds or record["seed"]
    missing = [s for s in seeds if not (run_dir / f"seed{s}" / "model.pth").exists()]
    if missing:  # checked before any prediction, so nothing is half done
        raise FileNotFoundError(f"no model.pth in {run_dir} for seeds {missing}: train them, sync them with their "
                                "weights, or choose the seeds with --seeds")
    written = []
    for seed in seeds:
        set_seed(seed)
        config = build_config(upstream, settings, seed, month, smoke)
        if Path(config.res_dir).parent.resolve() != run_dir.resolve():
            raise ValueError(f"{run_dir} is not the folder of {config.run_id} ({Path(config.res_dir).parent})")
        # the model as this run was trained, from its own record (a setting missing there was off then)
        config.stack_dates = record.get("stack_dates", False)
        config.aligned_output = record.get("aligned_output", False)
        if n_tiles:  # otherwise every tile (a smoke-test run: the tiles it was tested on)
            config.max_cubes = {PARTITIONS[split]: n_tiles}
        (year,) = split_years(config.split_id, config.split_fold)[PARTITIONS[split]]
        if incomplete:
            cubes = left_out_cubes(config.split_id, [year])
            if not cubes:
                raise ValueError(f"the split leaves out no cubes of {year}: nothing to predict with --incomplete")
            config.cubes = {PARTITIONS[split]: cubes}
        dataset = partition_dataset(config, PARTITIONS[split])
        model = build_model(upstream, settings["script"], config, device)
        name = f"{split}_incomplete" if incomplete else split
        print(f"{config.run_id}, seed {seed}: predicting {name} ({year}, {len(dataset)} tiles)", flush=True)

        pred, label = predict_tiles(upstream, settings["script"], model, dataset, config, device)
        out = run_dir / f"predictions_{name}_seed{seed}.npy"
        np.save(out, pred)
        tile_positions(dataset.cube_ids).to_csv(run_dir / f"predictions_{name}_tiles.csv", index=False)
        np.save(run_dir / f"predictions_{name}_labels.npy", label)  # the reference, as scored (for sample_map.py)
        written.append(out)
        if incomplete:
            print("  not scored: these cubes are left out of the split (Sentinel-2 series ends early)", flush=True)
            continue

        n = config.num_classes
        cm = np.bincount(label.ravel().astype(np.int64) * n + pred.ravel(), minlength=n * n).reshape(n, n)
        s = summary_scores(cm.astype(float))  # scores leave the background row and column out
        print(f"  {split}: overall_accuracy {s['overall_accuracy']:.2f}, iou_macro {s['iou_macro']:.2f}, "
              f"f1_macro {s['f1_macro']:.2f}", flush=True)
        if split == "test" and not n_tiles and (Path(config.res_dir) / "test_metrics.pkl").exists():
            # the run's test confusion matrix (upstream's test pass, every pixel) must come from these predictions
            # (a run folder made from a published checkpoint has no test pass of its own)
            differing = int(np.abs(cm - load_confusion(config.res_dir)).sum() // 2)
            print(f"  pixels predicted differently than in the run's own test pass: {differing:,} of {cm.sum():,}"
                  + ("" if differing else " (identical)"), flush=True)
    return written
