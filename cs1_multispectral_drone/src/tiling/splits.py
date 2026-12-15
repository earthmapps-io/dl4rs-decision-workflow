"""Leave-one-area-out folds (`held_out_region`) with fixed spatial validation blocks (`spatial_block`).

In each area that is not held out, the validation *core* is a set of fixed 75 m blocks; the *support* is the core plus a gap.
A tile is val if it lies inside the support, excluded if it touches it (or is mostly outside the survey), and train
otherwise. Splits use the whole tile footprint, never its centre, so no pixel is shared between train and val.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely


def val_regions(val_blocks: gpd.GeoDataFrame, surveys: dict, gap_m: float) -> tuple[dict, dict]:
    """Per AOI: validation core (blocks ∩ survey) and support (core ⊕ gap)."""
    cores = {aoi: shapely.union_all(val_blocks[val_blocks.aoi == aoi].geometry.values).intersection(survey)
             for aoi, survey in surveys.items()}
    return cores, {aoi: core.buffer(gap_m, join_style="mitre") for aoi, core in cores.items()}


def tile_boxes(tiles: pd.DataFrame) -> np.ndarray:
    return shapely.box(tiles.left, tiles.bottom, tiles.right, tiles.top)


def fold_split(index: pd.DataFrame, test_aoi: str, supports: dict, min_survey: float) -> tuple[np.ndarray, np.ndarray]:
    """Split and exclusion reason of every tile when `test_aoi` is held out."""
    split = np.where(index.aoi == test_aoi, "test", "").astype(object)
    reason = np.full(len(index), "", dtype=object)
    boxes = tile_boxes(index)
    for aoi in set(index.aoi) - {test_aoi}:
        m = (index.aoi == aoi).to_numpy()
        inside = shapely.within(boxes[m], supports[aoi])
        touches = shapely.intersects(boxes[m], supports[aoi]) & ~inside
        low_survey = (index.survey_fraction.to_numpy()[m] < min_survey) & ~inside & ~touches
        split[m] = np.where(inside, "val", np.where(touches | low_survey, "", "train"))
        reason[m] = np.where(touches, "crosses_val_support", np.where(low_survey, "survey_fraction_low", ""))
    return split, reason


def build_manifests(index: pd.DataFrame, supports: dict, min_survey: float) -> pd.DataFrame:
    """One row per (fold, tile); fold F<k> holds aoi<k> out. split ∈ {train, val, test, ''} ('' = excluded)."""
    folds = []
    for test_aoi in sorted(index.aoi.unique()):
        split, reason = fold_split(index, test_aoi, supports, min_survey)
        folds.append(pd.DataFrame({"fold": "F" + test_aoi[3:], "strategy": "held_out_region",
                                   "inner_strategy": "spatial_block", "tile_id": index.tile_id.to_numpy(),
                                   "split": split, "excluded_reason": reason}))
    return pd.concat(folds, ignore_index=True)


def val_blocks(path, aois: list[str]) -> gpd.GeoDataFrame:
    """The fixed validation blocks (manifests/val_blocks.csv: one square per row, local metres) as boxes per area."""
    table = pd.read_csv(path)
    if set(table.aoi) != set(aois):
        raise ValueError(f"{path}: blocks for {sorted(set(table.aoi))}, areas {sorted(aois)}")
    return gpd.GeoDataFrame({"aoi": table.aoi}, geometry=shapely.box(table.xmin, table.ymin, table.xmax, table.ymax))


def record_splits(path, record_ids) -> pd.DataFrame:
    """Per fold, the split of every record (manifests/record_splits.csv): train / val (centroid of the crown in a
    validation core) / gap (in the support but not in the core: not scored) / test. Long format: fold, record_id,
    split. The manifest must hold exactly the records of the dataset."""
    wide = pd.read_csv(path)
    if set(wide.record_id) != set(record_ids):
        raise ValueError(f"{path} does not hold the records of the dataset")
    return wide.melt("record_id", var_name="fold", value_name="split")[["fold", "record_id", "split"]]

def check_manifest_invariants(index: pd.DataFrame, manifests: pd.DataFrame, tile_trees: pd.DataFrame,
                              tree_split: pd.DataFrame, cores: dict, gap_m: float) -> dict:
    """Raise on any leakage. Checks per fold: every tile listed once; test split = held-out AOI; every train tile
    at least `gap_m` from the val cores; no val/test record intersects a train tile. Returns summary numbers."""
    boxes = dict(zip(index.tile_id, tile_boxes(index)))
    aoi_of = dict(zip(index.tile_id, index.aoi))
    summary = {}
    for fold, m in manifests.groupby("fold"):
        if m.tile_id.duplicated().any() or len(m) != len(index):
            raise AssertionError(f"{fold}: tiles missing or duplicated")
        if ((m.tile_id.map(aoi_of) == "aoi" + fold[1:]) != (m.split == "test")).any():
            raise AssertionError(f"{fold}: test split does not equal the held-out AOI")
        train = m.tile_id[m.split == "train"]
        gap = min((shapely.distance(np.array([boxes[t] for t in ids]), cores[aoi]).min()
                   for aoi, ids in train.groupby(train.map(aoi_of))), default=np.inf)
        if gap < gap_m - 1e-6:
            raise AssertionError(f"{fold}: a train tile is {gap:.3f} m from a val core (< {gap_m} m)")
        held = tree_split[(tree_split.fold == fold) & tree_split.split.isin(["val", "test"])].record_id
        leaked = set(tile_trees[tile_trees.tile_id.isin(set(train))].record_id) & set(held)
        if leaked:
            raise AssertionError(f"{fold}: {len(leaked)} val/test records intersect train tiles")
        summary[fold] = {"min_gap_train_to_core_m": float(gap), "train_tiles": int(len(train))}
    return summary
