"""Statistics that training needs, computed from the data (pipeline step 5).

    python scripts/prepare_data.py stats            # computes whatever is missing
    python scripts/prepare_data.py stats --force    # also rewrites the normalisation files

Everything here is first computed per cube, once, and then combined per fold over the *training*
partition only: the validation and test years never shape the model's inputs, which would leak
information about them into training.

1. Normalisation statistics. Per cube and band: pixel count, mean and variance under
   two pixel policies, and the same for the cube's daily cumulative growing degree days (CGDD_mean):
      all    every date and pixel except the fill value, clouds included. Upstream's definition
             (scripts/preprocessing/generateGT.py); checked against upstream's own per-tile files
             (labels/<year>_stats.parquet, 2021-2024) every time the table is computed.
      clear  the same, only pixels whose cloud band s2_mask is 0 (free sky)
   -> results/audit/roi_cube_stats.parquet (~20 min). For every fold of the split of configs/base.yaml
   (the leave-one-year-out experiments E10.x use all five), the training cubes of that fold are pooled
   exactly, per policy, into
   configs/data/norm_stats/<split_id>__<fold>__<policy>.json, read by RoiDataset.

2. Class pixel counts, for upstream's class weights and output-bias initialisation. Per cube and LNF
   crop code: the label coverage fractions summed over all pixels, so a pixel half covered by a parcel
   adds 0.5 (upstream's definition, generateGT.py). The fractions of a pixel sum to 1 including the
   background (code 0); where parcels overlap they exceed 1 and the background becomes negative, as
   in upstream. The background is ignored by the class weights.
   -> results/audit/roi_lnf_pixel_counts.parquet (~3 min). RoiDataset maps them to classes for its
   own cubes, so the class weights come from the training cubes only.

To recompute a per-cube table, delete it and run again.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.common import LabelYear, code_version, load_config, open_kerchunk, repo_path, sha256_file

BASE = load_config("configs/base.yaml")
DATA = BASE["paths"]["dataset"]
BANDS = BASE["bands"]
TILES = "configs/data/roi_tiles.csv"
CUBE_STATS = BASE["paths"]["cube_stats"]
PIXEL_COUNTS = BASE["paths"]["pixel_counts"]
POLICIES = ("all", "clear")
GDD_VAR = "CGDD_mean"
N_WORKERS = 8


def stats_path(split_id: str, fold: str, pixels: str) -> str:
    """Path of the normalisation statistics of one split, fold and pixel policy ("all" or "clear")."""
    return f"{BASE['paths']['norm_stats']}/{split_id}__{fold}__{pixels}.json"


def per_year(work) -> list:
    """Runs work(year, tiles_of_that_year) for every year of the ROI tile index; returns all rows."""
    tiles = pd.read_csv(repo_path(TILES))
    rows = []
    for year, g in tiles.groupby("year"):
        t0 = time.time()
        rows += work(year, g)
        print(year, f"{len(g)} cubes, {time.time() - t0:.0f} s", flush=True)
    return rows


# ~~~ 1. normalisation statistics ~~~ #
def moments(values: np.ndarray) -> tuple[int, float, float]:
    """(count, mean, variance) of an array."""
    v = values.astype(np.float64)
    return (v.size, float(v.mean()), float(v.var())) if v.size else (0, np.nan, np.nan)


def cube_moments(s2, temp) -> list[tuple]:
    """(variable, policy, count, mean, var) for one cube."""
    fill = s2.attrs.get("missing data fill value")
    clear = s2["s2_mask"][:] == 0
    rows = []
    for band in BANDS:
        x = s2[band][:]
        valid = x != fill if fill is not None else np.ones(x.shape, dtype=bool)
        rows.append((band, "all", *moments(x[valid])))
        rows.append((band, "clear", *moments(x[valid & clear])))
    gdd = temp[GDD_VAR][:]
    rows.append((GDD_VAR, "all", *moments(gdd[np.isfinite(gdd)])))
    return rows


def compute_cube_stats() -> pd.DataFrame:
    """Per cube, variable and pixel policy: (count, mean, var), over every ROI cube."""
    def work(year, g):
        s2 = open_kerchunk(f"{DATA}/sentinel2/{year}.json")
        temp = open_kerchunk(f"{DATA}/temperature/{year}.tar.json")
        with ThreadPoolExecutor(N_WORKERS) as ex:
            results = ex.map(lambda r: cube_moments(s2[r.sentinel2_tile], temp[r.temperature_tile]), g.itertuples())
            return [(cube, *row) for cube, rows in zip(g.cube_id, results) for row in rows]
    return pd.DataFrame(per_year(work), columns=["cube_id", "variable", "pixels", "count", "mean", "var"])


def check_against_upstream(table: pd.DataFrame) -> None:
    """Our "all" statistics must reproduce upstream's per-tile stats files wherever they exist."""
    ours = table[(table.pixels == "all") & table.variable.isin(BANDS)].copy()
    ours["year"], ours["tile"] = ours.cube_id.str[:4].astype(int), ours.cube_id.str[5:]
    checked = 0
    for year in sorted(ours.year.unique()):
        path = repo_path(f"{DATA}/labels/{year}_stats.parquet")
        if not path.exists():
            print(f"{year}: upstream has no stats file, not checked")
            continue
        up = pd.read_parquet(path, columns=["tile", "band", "count", "mean", "std"])
        m = ours[ours.year == year].merge(up, left_on=["tile", "variable"], right_on=["tile", "band"],
                                          suffixes=("", "_up"))
        assert len(m) == (ours.year == year).sum(), f"{year}: upstream stats missing for some ROI cubes"
        assert (m["count"] == m["count_up"]).all(), f"{year}: pixel counts differ from upstream"
        assert np.allclose(m["mean"], m["mean_up"], rtol=1e-9), f"{year}: means differ from upstream"
        assert np.allclose(np.sqrt(m["var"]), m["std"], rtol=1e-9), f"{year}: stds differ from upstream"
        checked += len(m)
    print(f"'all' statistics match upstream's stats files on {checked} (cube, band) pairs")


def pool(rows: pd.DataFrame) -> dict[str, float]:
    """Exact mean and population std over all pixels of several (count, mean, var) groups."""
    n, m, v = (rows[c].to_numpy(float) for c in ("count", "mean", "var"))
    keep = n > 0
    n, m, v = n[keep], m[keep], v[keep]
    mean = (n * m).sum() / n.sum()
    var = (n * (v + (m - mean) ** 2)).sum() / n.sum()
    return {"mean": float(mean), "std": float(np.sqrt(var)), "count": int(n.sum())}


def fold_norm_stats(table: pd.DataFrame, split_file: str, split: dict, fold: str, policy: str) -> dict:
    """The normalisation statistics of one fold, pooled over the cubes of its training partition only."""
    train = split["folds"][fold]["partitions"]["train"]
    t = table[table.cube_id.isin(set(train["cubes"]))]
    assert t.cube_id.nunique() == len(train["cubes"]), "statistics missing for some training cubes"
    return {
        "split_id": split["split_id"], "fold": fold, "partition": "train", "pixels": policy,
        "definition": {"all": "every date and pixel except the fill value, clouds included (upstream)",
                       "clear": "every date, pixels with s2_mask == 0 only"}[policy],
        "pooling": "exact pooled mean and population std over all selected pixels of all training cubes",
        "n_cubes": len(train["cubes"]), "years": train["years"],
        "bands": {b: pool(t[(t.variable == b) & (t.pixels == policy)]) for b in BANDS},
        "gdd": {"variable": GDD_VAR, **pool(t[t.variable == GDD_VAR])},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": code_version(["src/common.py", "src/data/stats.py"]),
        "inputs": {split_file: sha256_file(split_file), CUBE_STATS: sha256_file(CUBE_STATS)},
    }


# ~~~ 2. class pixel counts ~~~ #
def compute_pixel_counts() -> pd.DataFrame:
    """Per cube and LNF code: labelled pixels (coverage fractions summed), over every ROI cube."""
    def work(year, g):
        reader = LabelYear(year, g.labels_tile.iloc[0])
        sums = lambda tile: reader.coverage(tile).sum(axis=(1, 2), dtype=np.float64)
        with ThreadPoolExecutor(N_WORKERS) as ex:
            return [(cube, int(code), float(s)) for cube, per_code in zip(g.cube_id, ex.map(sums, g.labels_tile))
                    for code, s in zip(reader.bands, per_code) if s != 0]
    counts = pd.DataFrame(per_year(work), columns=["cube_id", "lnf_code", "count"])
    tile_pixels = BASE["tile_size"] ** 2
    assert np.allclose(counts.groupby("cube_id")["count"].sum(), tile_pixels, rtol=1e-6), "coverage total is off"
    negative = counts[counts["count"] < 0]
    assert (negative.lnf_code == 0).all(), "negative counts for crop codes"
    print(f"{negative.cube_id.nunique()} cubes have overlapping parcels (negative background count)")
    return counts


def main(args: list[str]) -> None:
    """Compute whatever is missing (--force: also rewrite the normalisation files)."""
    force = "--force" in args
    if not repo_path(CUBE_STATS).exists():
        table = compute_cube_stats()
        check_against_upstream(table)
        table.to_parquet(repo_path(CUBE_STATS), index=False)
        print("wrote", CUBE_STATS)
    if not repo_path(PIXEL_COUNTS).exists():
        compute_pixel_counts().to_parquet(repo_path(PIXEL_COUNTS), index=False)
        print("wrote", PIXEL_COUNTS)

    table = pd.read_parquet(repo_path(CUBE_STATS))
    repo_path(BASE["paths"]["norm_stats"]).mkdir(parents=True, exist_ok=True)
    split_file = f"{BASE['paths']['splits']}/{BASE['split_id']}.json"
    with open(repo_path(split_file)) as f:
        split = json.load(f)
    for fold in split["folds"]:
        for policy in POLICIES:
            out = stats_path(split["split_id"], fold, policy)
            if repo_path(out).exists() and not force:
                print(f"{out}: exists, kept")
                continue
            with open(repo_path(out), "w") as f:
                json.dump(fold_norm_stats(table, split_file, split, fold, policy), f, indent=1)
            print("wrote", out)
