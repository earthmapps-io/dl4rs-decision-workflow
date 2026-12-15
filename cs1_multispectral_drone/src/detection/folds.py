"""Tiles and records of one leave-one-area-out fold, read from a tiles_v1 build (scripts/prepare_data.py)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import yaml


@dataclass
class Fold:
    name: str                    # F7 … F10
    test_aoi: str                # aoi7 … aoi10
    train: pd.DataFrame          # 50 %-view train tiles, with column `has_tree`
    val_eval: pd.DataFrame       # non-overlapping val tiles (cheap early-stopping signal)
    val_map: pd.DataFrame        # all val tiles (map-level validation)
    test: pd.DataFrame           # all tiles of the held-out AOI
    record_split: dict           # record_id → train / val / gap / test
    train_support: dict          # fine code → positive trees present in the train tiles (claim gate)

    @property
    def non_val_records(self) -> set:
        """Records that are "don't care" during validation: gap trees and trees in training geography."""
        return {r for r, s in self.record_split.items() if s != "val"}


def load_tables(root: Path) -> dict:
    tables = Path(root) / "tables"
    trees = pd.read_parquet(tables / "trees_v1.parquet")
    trees = gpd.GeoDataFrame(trees, geometry=shapely.from_wkt(trees.geometry_wkt), crs=None)      # local metres
    trees["label_geom"] = shapely.from_wkt(trees.label_geom_wkt)
    partitions = {layer: dict(zip(g.aoi, g.geometry)) for layer in ("survey", "val_core")
                  for g in [gpd.read_file(tables / "partitions_v1.gpkg", layer=layer)]}
    return {"tiles": pd.read_parquet(tables / "tiles_v1.parquet"),
            "tile_trees": pd.read_parquet(tables / "tile_trees_v1.parquet"),
            "manifests": pd.read_parquet(tables / "manifests_v1.parquet"),
            "tree_split": pd.read_parquet(tables / "tree_split_v1.parquet"), "trees": trees, **partitions,
            # aoi → (x, y) of one corner of the 25 m count cells (map_eval.grid_units)
            "cell_origin": yaml.safe_load((Path(root) / "config_used.yaml").read_text(encoding="utf-8"))["cell_origin"]}


def make_fold(tables: dict, name: str, code_to_class: dict, smoke: bool = False, seed: int = 0) -> Fold:
    """Split the written tiles for fold `name`; `smoke` keeps a few tiles per split for a minutes-long check."""
    manifest = tables["manifests"][tables["manifests"].fold == name]
    tiles = tables["tiles"].assign(split=tables["tiles"].tile_id.map(dict(zip(manifest.tile_id, manifest.split))))
    rows = tables["tile_trees"]
    positive_rows = rows[(rows.tile_status == "positive") & rows.code.isin(code_to_class)]
    with_trees = set(positive_rows.tile_id)
    train = tiles[tiles.split == "train"].assign(has_tree=lambda d: d.tile_id.isin(with_trees))
    val_map = tiles[tiles.split == "val"]
    val_eval, test = val_map[val_map.view_overlap0], tiles[tiles.split == "test"]
    if smoke:
        train, val_eval, val_map, test = smoke_subset(train, val_eval, val_map, test, with_trees, seed)
    seen = positive_rows[positive_rows.tile_id.isin(set(train.tile_id))].drop_duplicates("record_id")
    split = tables["tree_split"][tables["tree_split"].fold == name]
    return Fold(name, "aoi" + name[1:], train, val_eval, val_map, test, dict(zip(split.record_id, split.split)),
                seen.code.value_counts().to_dict())


def keys_from_build(cfg: dict, build: dict) -> dict:
    """The run config with the keys that the tile build decides (tile size, overlap, validation blocks, gap, label
    policy) filled from the build's own record (`config_used.yaml`).

    These keys describe the data; they are not knobs of a training run. `from_build` (or the build's value) is
    accepted; any other value is refused, so the recorded config can never disagree with the tiles that were read."""
    overlap = {"view_overlap0": 0.0, "view_overlap25": 0.25, "view_overlap50": 0.5}[build["write_view"]]
    decided = {("tile_size",): build["tile_size"], ("tile_overlap",): {"train": overlap, "inference": overlap},
               ("split", "strategy"): build["split"]["strategy"],
               ("split", "inner_strategy"): build["split"]["inner_strategy"],
               ("split", "block_m"): build["split"]["val_block_m"], ("split", "gap_m"): build["split"]["gap_m"],
               ("labels", "policy"): build["labels"]["policy"]}
    out = {**cfg, "split": dict(cfg["split"]), "labels": dict(cfg["labels"])}
    problems = []
    for path, value in decided.items():
        node = out if len(path) == 1 else out[path[0]]
        if node.get(path[-1], "from_build") not in ("from_build", value):
            problems.append(f"{'.'.join(path)}: config {node[path[-1]]!r}, tile build {value!r}")
        node[path[-1]] = value
    if problems:
        raise ValueError("these settings are decided by the tile build, not by the run config (rebuild the tiles to "
                         "change them, or write from_build): " + "; ".join(problems))
    return out


def train_probe(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A fixed random set of `n` non-overlapping training tiles, scored like the validation tiles at every validation:
    training against validation AP and loss separates under- from overfitting. Same seed → same tiles."""
    pool = train[train.view_overlap0]
    pick = np.random.default_rng(seed).choice(len(pool), min(n, len(pool)), replace=False)
    return pool.iloc[np.sort(pick)]


def smoke_subset(train, val_eval, val_map, test, with_trees: set, seed: int):
    """48 train tiles of one AOI (half with trees), 16 val tiles with trees, 16 contiguous val and test tiles."""
    rng = np.random.default_rng(seed)

    def sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
        return df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]
    aoi = train.aoi.value_counts().index[0]
    train = pd.concat([sample(train[(train.aoi == aoi) & train.has_tree], 24),
                       sample(train[(train.aoi == aoi) & ~train.has_tree], 24)])
    val_eval = sample(val_eval[val_eval.tile_id.isin(with_trees)], 16)
    val_map = val_map[val_map.aoi == val_map.aoi.value_counts().index[0]]
    val_map = val_map.sort_values(["rgb_row_off", "rgb_col_off"]).head(16)
    test = test[test.tile_id.isin(with_trees)].sort_values(["rgb_row_off", "rgb_col_off"]).head(16)
    return train, val_eval, val_map, test
