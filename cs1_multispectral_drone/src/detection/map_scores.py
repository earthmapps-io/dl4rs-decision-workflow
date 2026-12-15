"""Map-level scores recomputed from a run's saved map files, and their bootstrap over 25 m cells.

A map (map_eval.py) saves per region and target one row per reference tree and one per scored detection
(`matches_<split>.parquet`, written by `map_eval.match_rows`) and the counts per unit (`counts_<split>_<target>.csv`).
No model is needed to score the map again, with the definitions of map_eval.py:

- AP, and at the run's frozen threshold the precision, recall and F1 of the trees, as metrics.average_precision and
  metrics.prf_at (excused detections are left out);
- the count bias: the predictions counted in the area (counts file: above the threshold, not excused, centre in the
  area) minus the reference trees of the area, as map_eval.score_map; the count ratio: counted / reference;
- the mean absolute count error per 25 m cell, from the counts file (box centres), as map_eval.count_summary.

`region_scores` recomputes a region and each of its areas; `check_stored` refuses a run whose files do not give the
scores stored in its metrics.csv (to 1e-9).

Bootstrap. The units are the 25 m cells of an area, or squares of `factor` × `factor` cells on the same grid
(2: 50 m). A tree belongs to the cell of its box centre, a false positive to the cell of its own centre, and a true
positive to the cell of the tree it found, so that a hit is always drawn with its tree. Units are drawn with
replacement within each area (`bootstrap.area_weights`), seeded by the area, the split and the unit size, never by the
fold or the run: every model and seed gets the same draws, and an area's validation cores get the same draws in every
fold that holds them. A drawn cell counts as often as it was drawn; AP and F1 are those of bootstrap.py, unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.detection.bootstrap import Units, area_weights, prf, replicate_scores, weighted_ap

METRICS = ("ap", "precision", "recall", "f1", "count_bias", "count_ratio", "count_mae")
TARGETS = ("common", "rgb_observable")         # map_eval.TARGETS (not imported: that module loads the model code)
SPLIT_INDEX = {"val": 0, "test": 1}            # the split's place in the seed of the draws, as bootstrap_tiles.py
CELL_NAME = re.compile(r"^(?P<aoi>.+)_cell_(?P<x>-?\d+)_(?P<y>-?\d+)$")      # column and row: map_eval.grid_units
ATOL = 1e-9


@dataclass
class AreaMap:
    """The saved rows of one area of a map (one region, one target), by 25 m cell. Detections are sorted by score,
    highest first (the stable order of metrics.average_precision)."""
    area: str
    cells: np.ndarray        # (C,) names of the area's cells, sorted
    det_cell: np.ndarray     # (P,) int64, the cell of each scored detection (a hit: the cell of its tree)
    hit: np.ndarray          # (P,) bool, true positive (else false positive)
    score: np.ndarray        # (P,) float64
    n_gt: np.ndarray         # (C,) int64, reference trees per cell
    n_pred: np.ndarray       # (C,) int64, predictions counted per cell at the run's threshold (counts file)
    abs_error: np.ndarray    # (C,) int64, absolute count error per cell (counts file)


def region_rows(matches: pd.DataFrame, region: str, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(trees, scored detections) of one region and target of a match file; detections in score order, highest
    first, stable: the order in which metrics.average_precision ranks them."""
    part = matches[(matches.region == region) & (matches.target == target)]
    if part.empty:
        raise ValueError(f"no rows for region {region!r} and target {target!r}")
    trees = part[part.kind == "tree"].reset_index(drop=True)
    dets = part[(part.kind == "detection") & (part.outcome != "ignored")]
    return trees, dets.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)


def area_map(trees: pd.DataFrame, dets: pd.DataFrame, counts: pd.DataFrame, area: str) -> AreaMap:
    """`AreaMap` of one area from the rows of `region_rows` and the counts file of the same target. Refuses rows in a
    cell the counts file does not have, and cells whose counts do not add up to the area's count."""
    t, d = trees[trees.aoi == area], dets[dets.aoi == area]
    cells = counts[(counts.kind == "cell") & counts.unit.str.startswith(f"{area}_cell_")].sort_values("unit")
    index = pd.Series(np.arange(len(cells)), index=cells.unit.to_numpy())
    hit = (d.outcome == "tp").to_numpy()
    tree_cell = pd.Series(t.cell.to_numpy(), index=t.record_id.to_numpy())
    found = tree_cell.reindex(d.record_id.to_numpy()).to_numpy(object)
    if pd.isna(found[hit]).any():
        raise ValueError(f"{area}: a true positive matched no reference tree of the area")
    det_cells = np.where(hit, found, d.cell.to_numpy(object))
    unknown = (set(t.cell) | set(det_cells)) - set(index.index)
    if unknown:
        raise ValueError(f"{area}: rows in {len(unknown)} cells the counts file does not have, e.g. {sorted(unknown)[0]}")
    whole = counts[(counts.kind == "area") & (counts.unit == area)]
    n_pred = cells.n_pred.to_numpy(np.int64)
    if len(whole) != 1 or int(whole.n_pred.iloc[0]) != int(n_pred.sum()):
        raise ValueError(f"{area}: the counts of the cells ({int(n_pred.sum())}) are not the count of the area")
    return AreaMap(area, cells.unit.to_numpy(object), index.loc[det_cells].to_numpy(np.int64), hit,
                   d.score.to_numpy(float), np.bincount(index.loc[t.cell].to_numpy(np.int64), minlength=len(cells)),
                   n_pred, cells.abs_error.to_numpy(np.int64))


def area_scores(am: AreaMap, threshold: float) -> dict:
    """Counts and scores of one area at `threshold`: n_gt, tp, fp, fn, count_pred, n_cells and the `METRICS`."""
    keep = am.score >= threshold
    tp, fp, n = int((am.hit & keep).sum()), int((~am.hit & keep).sum()), int(am.n_gt.sum())
    count = int(am.n_pred.sum())
    return {"n_gt": n, "tp": tp, "fp": fp, "fn": n - tp, "count_pred": count, "n_cells": len(am.cells),
            "ap": weighted_ap(am.hit.astype(float), (~am.hit).astype(float), float(n)),
            **{k: float(v) for k, v in prf(tp, fp, n).items()},
            "count_bias": count - n, "count_ratio": count / n if n else float("nan"),
            "count_mae": float(am.abs_error.mean()) if len(am.cells) else float("nan")}


def region_scores(matches: pd.DataFrame, counts: pd.DataFrame, region: str, target: str,
                  threshold: float) -> tuple[dict, dict[str, AreaMap]]:
    """The scores of a whole region with the keys of metrics.csv (without the target prefix), and the `AreaMap` of
    each of its areas (the areas of its reference trees)."""
    trees, dets = region_rows(matches, region, target)
    hit, keep = (dets.outcome == "tp").to_numpy(), dets.score.to_numpy() >= threshold
    tp, fp, n = int((hit & keep).sum()), int((~hit & keep).sum()), len(trees)
    areas = {a: area_map(trees, dets, counts, a) for a in sorted(trees.aoi.unique())}
    count = sum(int(am.n_pred.sum()) for am in areas.values())
    scores = {"threshold": float(threshold), "n_gt": n, "tp_loc": tp, "fp_loc": fp, "fn_loc": n - tp,
              "ap_loc": weighted_ap(hit.astype(float), (~hit).astype(float), float(n)),
              **{f"{k}_loc": float(v) for k, v in prf(tp, fp, n).items()},
              "count_pred": count, "count_gt": n, "count_bias": count - n,
              "count_mae_units": float(counts[counts.kind == "cell"].abs_error.mean())}
    for area, am in areas.items():
        s = area_scores(am, threshold)
        scores |= {f"{area}_f1_loc": s["f1"], f"{area}_count_bias": s["count_bias"], f"{area}_n_gt": s["n_gt"]}
    return scores, areas


def check_stored(mine: dict, stored: dict, what: str) -> None:
    """Refuse (ValueError) scores of `region_scores` that differ from those stored in metrics.csv (`stored`: metric
    → value, without the target prefix) by more than 1e-9, or that are not stored at all."""
    wrong = [f"{k}: {v} from the files, {stored.get(k, 'nothing')} stored" for k, v in mine.items()
             if k not in stored or not np.isclose(v, stored[k], rtol=0, atol=ATOL, equal_nan=True)]
    if wrong:
        raise ValueError(f"{what}: the saved map files do not give the stored scores ({'; '.join(wrong[:4])})")


def unit_of_cells(cells: np.ndarray, factor: int) -> np.ndarray:
    """(C,) int64: the bootstrap unit of each 25 m cell of one area (names `<area>_cell_<column>_<row>` on the
    area's cell grid). Units are squares of `factor` × `factor` cells on that grid, numbered by column, then row;
    1: every cell is a unit."""
    if factor < 1:
        raise ValueError(f"factor {factor}: at least 1")
    index = []
    for name in cells:
        m = CELL_NAME.match(str(name))
        if m is None:
            raise ValueError(f"not a cell name: {name}")
        index.append((int(m["x"]) // factor, int(m["y"]) // factor))        # floor, also below zero
    index = np.array(index, np.int64).reshape(-1, 2)
    return np.unique(index, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)


def unit_key(cell_m: float, factor: int) -> int:
    """The unit size in the seed of the draws, in decimetres (250 for 25 m cells): never one of the tile-level block
    sizes (1 to 10 tiles), so map and tile draws never share a generator."""
    return int(round(cell_m * factor * 10))


def cell_draws(am: AreaMap, cell_m: float, factor: int, n_boot: int, seed: int, split: str) -> np.ndarray:
    """(n_boot, C) int64: how often each cell of the area is drawn, i.e. how often its unit is drawn. The draws depend
    only on the area, its cells, `factor`, `seed` and `split`."""
    units = unit_of_cells(am.cells, factor)
    strata = np.full(int(units.max()) + 1 if len(units) else 0, am.area, object)
    return area_weights(strata, n_boot, seed, SPLIT_INDEX[split], unit_key(cell_m, factor))[:, units]


def replicate(am: AreaMap, cell_weights: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
    """{metric: (n_boot,)} the `METRICS` of every bootstrap sample, each cell counted as often as `cell_weights`
    (n_boot, C) says. With every weight 1 these are the scores of `area_scores`."""
    out = replicate_scores(Units(am.det_cell, am.hit, am.score, am.n_gt), cell_weights, threshold)
    w = cell_weights.astype(float)
    n_pred, n_gt, cells = w @ am.n_pred, w @ am.n_gt, w.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return out | {"count_bias": n_pred - n_gt, "count_ratio": np.where(n_gt > 0, n_pred / n_gt, np.nan),
                      "count_mae": np.where(cells > 0, (w @ am.abs_error) / cells, np.nan)}
