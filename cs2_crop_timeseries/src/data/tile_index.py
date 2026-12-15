"""Tile index of a data slice: which cubes (tile x year) it holds and where their files live.

Writes one CSV per slice config (configs/data/<slice>.yaml). Each row is one cube:

    cube_id      "<year>/<loc_id>", the unit every split file lists
    loc_id       "S2_<left>_<top>", the tile-name prefix shared by sentinel2/, labels/ and temperature/;
                 the same location in different years shares a loc_id
    left, top    footprint min-x / max-y in EPSG:32632
    membership   inside | touching | outside the ROI polygon
    roi_row/col  grid position inside the ROI (row 0 = north edge), empty outside it
    *_tile/_tar  file names, as in SwissCrop25/metadata/tiles.parquet

Every listed cube is checked to be readable from what is on disk: its sentinel2 shard exists and its
tile appears in the sentinel2, labels and temperature kerchunk indexes. A failed check is an error,
not a dropped row.

Usage: python scripts/prepare_data.py tile-index configs/data/roi.yaml
"""
import sys
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd

from src.common import REPO, kerchunk_refs, kerchunk_tile_names, load_config, repo_path

BASE = load_config("configs/base.yaml")
DATA = BASE["paths"]["dataset"]
TILE_M = BASE["grid"]["tile_size_m"]

INDEXES = {"sentinel2": "sentinel2/{year}.json", "labels": "labels/{year}.tar.json",
           "temperature": "temperature/{year}.tar.json"}


@lru_cache(maxsize=None)
def indexed_tiles(source: str, year: int) -> frozenset[str]:
    """Names of the cubes listed in the kerchunk index of one source and year."""
    return frozenset(kerchunk_tile_names(kerchunk_refs(f"{DATA}/{INDEXES[source].format(year=year)}")))


def roi_membership(tiles, roi_geom) -> np.ndarray:
    """Per tile: "inside" the ROI, only "touching" its boundary, or "outside"."""
    inside = tiles.within(roi_geom)
    touching = tiles.intersects(roi_geom) & ~inside
    return np.select([inside, touching], ["inside", "touching"], "outside")


def build(slice_cfg: dict) -> pd.DataFrame:
    """The tile index (one row per cube) of one data slice config (configs/data/<slice>.yaml)."""
    tiles = gpd.read_parquet(repo_path(BASE["paths"]["tiles_metadata"]))
    roi = gpd.read_parquet(repo_path(slice_cfg["geometry"]))
    assert roi.crs == tiles.crs, (roi.crs, tiles.crs)
    roi_geom = roi.union_all()

    t = tiles[tiles.year.isin(slice_cfg["years"])].copy()
    assert np.allclose(t.geometry.area, TILE_M ** 2), "unexpected tile size"
    t["membership"] = roi_membership(t, roi_geom)
    if slice_cfg.get("membership") == "within":
        t = t[t.membership == "inside"]
    if slice_cfg["require_label_tile"]:
        t = t[t.labels_tile.notna()]

    t["loc_id"] = "S2_" + t.left.astype(str) + "_" + t.top.astype(str)
    assert (t.sentinel2_tile.str.split("_").str[:3].str.join("_") == t.loc_id).all()
    t["cube_id"] = t.year.astype(str) + "/" + t.loc_id

    x0, _, _, y1 = roi_geom.bounds
    inside = t.membership == "inside"
    t["roi_row"] = pd.Series(((y1 - t.top) / TILE_M), index=t.index).where(inside).astype("Int64")
    t["roi_col"] = pd.Series(((t.left - x0) / TILE_M), index=t.index).where(inside).astype("Int64")

    cols = ["cube_id", "year", "loc_id", "left", "top", "membership", "roi_row", "roi_col",
            "sentinel2_tile", "sentinel2_tar", "labels_tile", "temperature_tile"]
    return t[cols].sort_values(["year", "left", "top"]).reset_index(drop=True)


def check_on_disk(t: pd.DataFrame) -> None:
    """Every cube must be readable; returns nothing, raises on the first kind of failure."""
    shards = t.sentinel2_tar.drop_duplicates()
    missing = [s for s in shards if not (REPO / DATA / "sentinel2" / s).exists()]
    assert not missing, f"{len(missing)} sentinel2 shards not on disk, e.g. {missing[:3]}"
    for year, g in t.groupby("year"):
        for source in INDEXES:
            absent = set(g[f"{source}_tile"]) - indexed_tiles(source, year)
            assert not absent, f"{year} {source}: {len(absent)} tiles not in index, e.g. {sorted(absent)[:3]}"
        for tar in ("labels", "temperature"):
            assert (REPO / DATA / tar / f"{year}.tar").exists(), f"{tar}/{year}.tar missing"


def summarise(t: pd.DataFrame) -> pd.DataFrame:
    """Cubes per year and ROI membership, locations and shards."""
    s = t.groupby(["year", "membership"]).size().unstack(fill_value=0)
    s["locations"] = t.groupby("year").loc_id.nunique()
    s["sentinel2_shards"] = t.groupby("year").sentinel2_tar.nunique()
    return s


def main(paths: list[str]) -> None:
    """Write the tile index of every slice config given."""
    for p in paths:
        cfg = load_config(p)
        t = build(cfg)
        check_on_disk(t)
        if cfg.get("membership") == "within":
            # the grid inside the ROI must be complete and identical in every year
            per_year = t.groupby("year").loc_id.apply(frozenset)
            assert per_year.nunique() == 1, "ROI locations differ between years"
            side = int(t.roi_row.max()) + 1
            assert t.groupby("year").size().eq(side * side).all(), "ROI grid is not complete"
        out = repo_path(cfg["output"])
        t.to_csv(out, index=False)
        print(f"{cfg['slice']}: {len(t)} cubes, {t.loc_id.nunique()} locations -> {cfg['output']}")
        print(summarise(t).to_string(), "\n")
