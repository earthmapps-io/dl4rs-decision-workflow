"""NDVI over the year, per crop class: the phenology the time-series models can use.

    python scripts/prepare_data.py ndvi                      # the test year (~5 min)
    python scripts/prepare_data.py ndvi --partition val      # the validation year
    python scripts/prepare_data.py ndvi --force              # rewrite an existing table

What it does: for every cube of one partition of the fold of configs/base.yaml (default: the 2025 test
cubes), it reads
every acquisition of the year (same-day duplicates removed, as upstream does), keeps the clear pixels
(s2_mask == 0), computes NDVI = (B08 - B04) / (B08 + B04) and pools the pixels per class (lv2, as the
models see them) and per 14-day period of the year. Written per class and period: the number of clear
pixels, the mean NDVI and its 10/25/50/75/90th percentiles (from a histogram in 0.01 steps).

Why: a single image separates two classes only if they look different on that date; a time series also
uses how they develop over the season. These curves show, per class, when that happens, next to the
month a single-date model is given.

Choices:
- All acquisitions, not only the 24 dates a time-series run selects: the curves describe the classes,
  not one model's input.
- Clear pixels only. The cloud mask misses some thin cloud, shadow and snow, which pulls winter NDVI
  down, especially at altitude.
- Pixels, not parcels: a class's curve is weighted towards its large parcels.
- Classes as the models see them: Rice (excluded) and background are not counted.
- Reflectance is the stored Sentinel-2 surface reflectance (no offset); NDVI needs no scaling.

Output: results/audit/roi_ndvi_profiles_<fold>_<partition>.csv
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.common import code_version, load_config, repo_path, sha256_file
from src.data.roi_dataset import UPSTREAM_DATASET, RoiDataset, acquisition_dates

BASE = load_config("configs/base.yaml")
SPLIT_ID = "roi_loyo"
SPLIT_FILE = f"{BASE['paths']['splits']}/{SPLIT_ID}.json"
PERIOD_DAYS = 14
N_PERIODS = 26                                  # 26 x 14 days; the last period also takes days 365-366
EDGES = np.linspace(-1, 1, 201)                 # NDVI histogram, 0.01 wide
N_WORKERS = 8


def cube_histogram(ds: RoiDataset, idx: int, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Clear-pixel NDVI histogram of one cube: counts (class, period, NDVI bin) and NDVI sums (class, period)."""
    s2_files = ds.data_files[idx][0]
    s2 = ds._load_and_merge_sensor_data(s2_files)
    keep, _ = ds._remove_duplicate_timestamps(s2["time"][:], s2)
    days = np.array([d.timetuple().tm_yday for d in acquisition_dates(s2["time"])])[keep]
    red = s2["s2_B04"][:][keep].astype(np.float32)
    nir = s2["s2_B08"][:][keep].astype(np.float32)
    clear = s2["s2_mask"][:][keep] == 0

    _, labels, _ = ds[idx]  # lv2 classes as the models see them (Rice and background are 0)
    labels = np.broadcast_to(labels.numpy(), clear.shape)
    period = np.minimum((days - 1) // PERIOD_DAYS, N_PERIODS - 1)
    period = np.broadcast_to(period[:, None, None], clear.shape)

    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    use = clear & (labels > 0) & np.isfinite(ndvi)
    ndvi, cls, per = np.clip(ndvi[use], -1, 1), labels[use], period[use]
    bins = np.minimum(np.digitize(ndvi, EDGES) - 1, len(EDGES) - 2)
    key = (cls * N_PERIODS + per) * (len(EDGES) - 1) + bins
    counts = np.bincount(key, minlength=n_classes * N_PERIODS * (len(EDGES) - 1))
    sums = np.bincount(cls * N_PERIODS + per, weights=ndvi, minlength=n_classes * N_PERIODS)
    return counts.reshape(n_classes, N_PERIODS, -1), sums.reshape(n_classes, N_PERIODS)


def percentile(hist: np.ndarray, q: float) -> float:
    """The q-th percentile of a histogram over EDGES (bin centre), NaN for an empty histogram."""
    total = hist.sum()
    if total == 0:
        return np.nan
    i = np.searchsorted(np.cumsum(hist), q / 100 * total)
    return (EDGES[i] + EDGES[i + 1]) / 2


def collect(fold: str, partition: str) -> tuple[pd.DataFrame, int]:
    """The NDVI table of one partition, and its number of cubes."""
    ds = RoiDataset(SPLIT_ID, fold, partition, bands=BASE["bands"], label_columns=BASE["labels"]["columns"],
                    ignore_index=BASE["labels"]["ignore_index"], temporal_length=1, cloud_band="s2_mask",
                    augmentation=False)
    n_classes = BASE["labels"]["num_classes"]
    counts = np.zeros((n_classes, N_PERIODS, len(EDGES) - 1), dtype=np.int64)
    sums = np.zeros((n_classes, N_PERIODS))
    t0 = time.time()
    with ThreadPoolExecutor(N_WORKERS) as ex:
        for k, (c, s) in enumerate(ex.map(lambda i: cube_histogram(ds, i, n_classes), range(len(ds)))):
            counts += c
            sums += s
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(ds)} cubes, {time.time() - t0:.0f} s", flush=True)

    names = {i: name for name, i in ds.mapping_dict[0].items()}
    rows = []
    for c in range(1, n_classes):
        for p in range(N_PERIODS):
            n = int(counts[c, p].sum())
            if n == 0:
                continue
            row = {"class_id": c, "class": names.get(c, "?"), "period": p,
                   "doy_start": p * PERIOD_DAYS + 1, "doy_end": 366 if p == N_PERIODS - 1 else (p + 1) * PERIOD_DAYS,
                   "clear_pixels": n, "mean": sums[c, p] / n}
            for q in (10, 25, 50, 75, 90):
                row[f"p{q}"] = percentile(counts[c, p], q)
            rows.append(row)
    return pd.DataFrame(rows), len(ds)


def main(args: list[str]) -> None:
    """Write the NDVI table of one partition (see the module docstring for the options)."""
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--partition", default="test", choices=["train", "val", "test"])
    cli.add_argument("--force", action="store_true", help="rewrite an existing table")
    a = cli.parse_args(args)

    fold = BASE["fold"]
    out = f"{BASE['paths']['audit']}/roi_ndvi_profiles_{fold}_{a.partition}.csv"
    if repo_path(out).exists() and not a.force:
        sys.exit(f"{out} exists; rerun with --force to rewrite it")
    table, n_cubes = collect(fold, a.partition)
    table.round(4).to_csv(repo_path(out), index=False)
    info = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fold": fold,
            "partition": a.partition, "cubes": n_cubes, "period_days": PERIOD_DAYS,
            "inputs": {p: sha256_file(p) for p in ("configs/base.yaml", SPLIT_FILE, UPSTREAM_DATASET)},
            "code_version": code_version(["src/audit/ndvi_profiles.py", "src/data/roi_dataset.py", "src/common.py"])}
    with open(repo_path(out.replace(".csv", ".json")), "w") as f:
        json.dump(info, f, indent=1)
    print(f"wrote {out} ({n_cubes} cubes, {len(table)} rows)")
