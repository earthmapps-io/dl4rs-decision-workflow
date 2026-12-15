"""Split files: which cubes train, validate and test in every fold.

    python scripts/prepare_data.py split            # writes configs/splits/generated/<split_id>.json for every
                                    # config in configs/splits/ that has no file yet
    python scripts/prepare_data.py split --force    # rewrites them (only before any run has used them)

The only split of this case study is leave-one-year-out on the ROI, configured in
configs/splits/roi_loyo.yaml: for each test year Y, validate on Y-1 (the first year, which has no
previous year, validates on the next one) and train on the remaining years. Every partition holds all
ROI locations: SwissCrop25's scope is repeated mapping of the same landscape.

One exception: a cube whose Sentinel-2 series stops early in its year (`min_series_end` in the config)
is left out. In the published dataset this concerns 8 cubes of 2025 that end on 27 July; the same
locations in other years are kept. The end date is read from the cube's file name,
S2_<left>_<top>_<first date>_<last date>.zarr, which names its first and last acquisition.

A split file is written once and committed, so every run of every experiment uses exactly the same
cubes. It holds, per fold and partition:
- the explicit list of cube ids, "<year>/S2_<left>_<top>"
- the class distribution (pixels per class) at every taxonomy level
- a leakage report for val and test: how close each evaluation cube is to training data
plus the strategy, its parameters, the hashes of the input files and of this code.
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.common import REPO, code_version, load_config, repo_path, sha256_file

BASE = load_config("configs/base.yaml")
TILES = "configs/data/roi_tiles.csv"
LABEL_COUNTS = f"{BASE['paths']['audit']}/roi_label_pixel_counts.parquet"
TILE_M = BASE["grid"]["tile_size_m"]


# ~~~ the strategy ~~~ #
def short_series(tiles: pd.DataFrame, min_end: str) -> list[str]:
    """Cube ids whose Sentinel-2 series ends before <year>-<min_end> (min_end as "MM-DD")."""
    last = pd.to_datetime(tiles.sentinel2_tile.str.extract(r"_(\d{8})\.zarr$")[0], format="%Y%m%d")
    if last.isna().any():
        raise ValueError(f"no end date in file names, e.g. {list(tiles.sentinel2_tile[last.isna()][:3])}")
    cutoff = pd.to_datetime(tiles.year.astype(str) + "-" + min_end)
    return sorted(tiles.cube_id[last < cutoff])


def loyo_folds(years: list[int], cubes_of_year: dict[int, list[str]]) -> dict[str, dict[str, list[str]]]:
    """{fold: {partition: cube ids}}. Validation: previous year, or the next one for the first year."""
    years, folds = sorted(years), {}
    for i, test in enumerate(years):
        val = years[i - 1] if i > 0 else years[i + 1]
        train = [y for y in years if y not in (test, val)]
        folds[f"test_{test}"] = {"train": sorted(c for y in train for c in cubes_of_year[y]),
                                 "val": sorted(cubes_of_year[val]),
                                 "test": sorted(cubes_of_year[test])}
    return folds


# ~~~ what is recorded per partition ~~~ #
def class_distribution(cubes: list[str], counts: pd.DataFrame) -> dict:
    """{level: {class_id: pixels}} over whole cubes, from the audit's per-tile label counts."""
    c = counts[counts.cube_id.isin(set(cubes))]
    assert c.cube_id.nunique() == len(cubes), "label counts missing for some cubes"
    s = c.groupby(["level", "class_id"]).pixels.sum()
    return {lvl: {str(k): int(v) for k, v in g.droplevel(0).items()} for lvl, g in s.groupby(level=0)}


def leakage_report(train: list[str], evaluate: list[str], centres: pd.DataFrame) -> dict:
    """How close evaluation cubes sit to training cubes.

    For LOYO every evaluation location is also a training location (in other years) and no training
    cube shares the evaluation year; the report states this rather than leaving it implicit.
    Parcel sharing is not measured: the label tiles carry no parcel ids. That field stays null.
    """
    def split(cubes):
        years, locs = zip(*(c.split("/") for c in cubes))
        return np.array(years, dtype=int), np.array(locs)

    def quantiles_km(d):
        d = d[np.isfinite(d)]
        q = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
        return {f"q{int(p * 100):02d}": round(float(v) / 1000, 3) for p, v in zip(q, np.quantile(d, q))} if len(d) else None

    ty, tl = split(train)
    ey, el = split(evaluate)
    xy = lambda locs: np.array([centres[loc] for loc in locs])
    any_year = cKDTree(xy(np.unique(tl))).query(xy(el))[0]
    same_year = np.full(len(evaluate), np.inf)
    for y in np.unique(ey):
        if (ty == y).any():
            same_year[ey == y] = cKDTree(xy(tl[ty == y])).query(xy(el[ey == y]))[0]
    adjacent_m = TILE_M * np.sqrt(2) + 1  # diagonal neighbour
    return {
        "n_units": len(evaluate),
        "share_location_in_train": round(float(np.isin(el, tl).mean()), 4),
        "share_with_same_year_training": round(float(np.isfinite(same_year).mean()), 4),
        "share_adjacent_same_year": round(float((same_year <= adjacent_m).mean()), 4),
        "nearest_train_same_year_km": quantiles_km(same_year),
        "nearest_train_any_year_km": quantiles_km(any_year),
        "parcel_sharing_units": None,
    }


# ~~~ writing the file ~~~ #
def build(cfg: dict) -> dict:
    """The split file of one split config (configs/splits/<split_id>.yaml)."""
    if cfg["strategy"] != "loyo":
        raise ValueError(f"unknown split strategy {cfg['strategy']!r}; only 'loyo' is implemented")
    tiles = pd.read_csv(repo_path(TILES))
    counts = pd.read_parquet(repo_path(LABEL_COUNTS))
    counts = counts[counts.level.isin(BASE["taxonomy_levels"])]
    counts["cube_id"] = counts.year.astype(str) + "/S2_" + counts.left.astype(str) + "_" + counts.top.astype(str)
    locations = tiles.drop_duplicates("loc_id")
    centres = dict(zip(locations.loc_id, zip(locations.left + TILE_M / 2, locations.top - TILE_M / 2)))
    left_out = short_series(tiles, cfg["min_series_end"])
    print(f"{len(left_out)} cubes left out, Sentinel-2 series ending before {cfg['min_series_end']}: {left_out}")
    tiles = tiles[~tiles.cube_id.isin(left_out)]

    folds = loyo_folds(cfg["years"], {y: list(g.cube_id) for y, g in tiles.groupby("year")})
    for name, parts in folds.items():
        for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
            assert not set(parts[a]) & set(parts[b]), f"{name}: {a} and {b} share cubes"

    def partition(cubes):
        return {"n_cubes": len(cubes), "n_locations": len({c.split("/")[1] for c in cubes}),
                "years": sorted({int(c.split("/")[0]) for c in cubes}),
                "class_distribution": class_distribution(cubes, counts),
                "cubes": cubes}  # last, so the summary fields stay readable at the top

    return {
        "split_id": cfg["split_id"], "strategy": cfg["strategy"], "data_slice": cfg["data_slice"],
        "params": {k: v for k, v in cfg.items() if k not in ("split_id", "strategy", "data_slice")},
        "seed": cfg.get("seed"),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": code_version(["src/common.py", "src/splits.py"]),
        "inputs": {p: sha256_file(p) for p in (TILES, LABEL_COUNTS)},
        "left_out": {"reason": f"Sentinel-2 series ends before {cfg['min_series_end']} of its year",
                     "cubes": left_out},
        "folds": {name: {"leakage": {p: leakage_report(parts["train"], parts[p], centres) for p in ("val", "test")},
                         "partitions": {p: partition(c) for p, c in parts.items()}}
                  for name, parts in folds.items()},
    }


def main(args: list[str]) -> None:
    """Write the split file of every split config that has none yet (--force: rewrite)."""
    force = "--force" in args
    repo_path(BASE["paths"]["splits"]).mkdir(parents=True, exist_ok=True)
    for path in sorted((REPO / "configs" / "splits").glob("*.yaml")):
        cfg = load_config(path.relative_to(REPO))
        out = f"{BASE['paths']['splits']}/{cfg['split_id']}.json"
        if repo_path(out).exists() and not force:
            print(f"{out}: exists, kept")
            continue
        with open(repo_path(out), "w") as f:
            json.dump(build(cfg), f, indent=1)
        print("wrote", out)
