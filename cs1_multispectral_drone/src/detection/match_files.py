"""The saved matches of a run: what a bootstrap needs from a model, as three small tables per split.

A run is scored on the non-overlapping tiles of a split (validation tiles of its fold, or the tiles of its held-out
area). Scores are totals; a bootstrap needs the rows behind them. One folder per run, `<matches>/<run_id>/`:

    info.json                 which run this is (experiment, fold, seed, …), the score threshold chosen on its
                              validation tiles, and per split the scores recomputed from the tables below
    tiles_<split>.parquet     every tile that was scored, also those without trees or predictions:
                              tile_id, aoi, left, top (corner in local metres), side_m (tile side in m)
    reference_<split>.parquet one row per reference box (a crown or crown part on a tile):
                              tile_id, box (its position among the tile's boxes), tree_idx, size_m
    matches_<split>.parquet   one row per scored prediction: tile_id, score, outcome (tp or fp), gt_index (the row
                              of its box in the reference table, −1 for a false positive)

Predictions that the scoring excuses (on don't-care pixels) are not written: no score counts them.

This file imports nothing from the package on purpose, so that the scoring of another model can write the same
tables.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

TILE_COLUMNS = ["tile_id", "aoi", "left", "top", "side_m"]
REFERENCE_COLUMNS = ["tile_id", "box", "tree_idx", "size_m"]
MATCH_COLUMNS = ["tile_id", "score", "outcome", "gt_index"]
SPLITS = ("val", "test")
INFO_FILE = "info.json"


def tile_table(tiles: pd.DataFrame) -> pd.DataFrame:
    """The scored tiles as written: rows of the tile table of a build (`tile_id`, `aoi`, `left`, `top`, `right`)."""
    out = tiles[["tile_id", "aoi", "left", "top"]].assign(side_m=(tiles.right - tiles.left).to_numpy())
    return out.reset_index(drop=True)


def check_tables(tiles: pd.DataFrame, reference: pd.DataFrame, matched: pd.DataFrame) -> None:
    """Refuse tables that do not belong together: every reference box and every prediction must lie on a scored
    tile, a tile is listed once, and a hit must point at a row of the reference table."""
    if tiles.tile_id.duplicated().any():
        raise ValueError("a tile is listed twice")
    known = set(tiles.tile_id)
    for name, table in (("reference boxes", reference), ("predictions", matched)):
        stray = set(table.tile_id) - known
        if stray:
            raise ValueError(f"{len(stray)} tile(s) of the {name} are not among the scored tiles: {sorted(stray)[:3]}")
    hits = matched[matched.outcome == "tp"]
    if len(hits) and (hits.gt_index.min() < 0 or hits.gt_index.max() >= len(reference)
                      or hits.gt_index.duplicated().any()):
        raise ValueError("a hit names no reference box, or two hits name the same one")
    if len(hits) and (hits.tile_id.to_numpy() != reference.tile_id.to_numpy()[hits.gt_index.to_numpy()]).any():
        raise ValueError("a hit and its reference box lie on different tiles")


def write_split(folder: Path, split: str, tiles: pd.DataFrame, reference: pd.DataFrame, matched: pd.DataFrame) -> None:
    """Write the three tables of one split. `tiles`: `tile_table`; `reference` and `matched`: the reference boxes
    and the matched predictions of the scoring (excused predictions, outcome `ignored`, are left out here)."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r}: one of {SPLITS}")
    matched = matched[matched.outcome != "ignored"]
    check_tables(tiles, reference, matched)
    folder.mkdir(parents=True, exist_ok=True)
    tiles[TILE_COLUMNS].to_parquet(folder / f"tiles_{split}.parquet", index=False)
    reference[REFERENCE_COLUMNS].to_parquet(folder / f"reference_{split}.parquet", index=False)
    matched[MATCH_COLUMNS].astype({"tile_id": "category", "outcome": "category", "score": "float32"}) \
        .to_parquet(folder / f"matches_{split}.parquet", index=False)


def write_info(folder: Path, info: dict) -> None:
    """Write info.json. Needed keys: run_id, experiment, fold, seed, threshold, and `splits` (split → its scores)."""
    missing = {"run_id", "experiment", "fold", "seed", "threshold", "splits"} - set(info)
    if missing:
        raise ValueError(f"info lacks {sorted(missing)}")
    (folder / INFO_FILE).write_text(json.dumps(info, indent=1, default=float))


def read_info(folder: Path) -> dict:
    return json.loads((Path(folder) / INFO_FILE).read_text())


def read_split(folder: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(tiles, reference, matched) of one split of a run folder, as written by `write_split`."""
    folder = Path(folder)
    tiles, reference, matched = (pd.read_parquet(folder / f"{name}_{split}.parquet")
                                 for name in ("tiles", "reference", "matches"))
    matched = matched.astype({"tile_id": str, "outcome": str, "score": "float64"})
    check_tables(tiles, reference, matched)
    return tiles, reference, matched


def exported_runs(matches: Path) -> list[Path]:
    """The run folders in `matches` that hold an info.json, sorted by name."""
    return sorted(p for p in Path(matches).iterdir() if p.is_dir() and (p / INFO_FILE).exists())
