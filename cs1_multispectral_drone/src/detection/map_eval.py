"""Tile-level and map-level evaluation of the detector, in the local metres of the dataset.

Map level (sliced inference over the orthomosaic, after SAHI): every window of a region (`slicing.py`) → detections
(NMS-free) → map boxes through each window's full affine, each flagged as a thin edge sliver, touching the window
edge, or centred in the window's core → one merge across overlapping windows (once, in map coordinates;
`merge.merge_detections`) → one-to-one matching to unique tree records → score threshold chosen on validation maps
only → counts per 25 m cell, block and area, and recall by stratum → the map product (`map_product.py`), written
atomically.

Map settings (which windows, the sliver rule, the core, the merge, the count cells) come from a map config
(configs/map_v1.yaml, `load_map_settings`), or, without one, from the run's own config (`default_map_settings`). A
map config may list merge `candidates` instead of one rule: the validation map then scores every candidate from the
same raw detections, each at its own F1-optimal threshold, and keeps the best (ties: the first listed), as the
threshold is chosen; the held-out map applies that rule and that threshold. The paper uses one rule.

Matching (`cfg["matching"]`, implemented in `metrics.py`): `rule: centre` matches a prediction to an unmatched tree
whose centre lies within max(min_m, frac × d) of the prediction's centre, nearest first, by decreasing score. With
`size: smaller` (the paper), d is the smaller of the prediction's and the tree's box size, so a small box beside a
large crown cannot be credited to the large tree; with `size: tree`, d is the tree's size. Sizes are the geometric
mean of the box sides in metres, the same at tile and map level. `rule: iou` matches by box IoU ≥ `iou` instead;
`evaluate_region` scores the rule that is not the primary one as a sensitivity check. An unmatched prediction whose
box lies ≥ `ignore_box_frac` inside an ignore region is neither TP nor FP.

`evaluate_region` (bottom) runs all of it for a fold's validation region or held-out area and scores two targets:
`common` (every reference tree: the target shared by RGB, MS and RGB + MS, the one the paper reports) and
`rgb_observable` (trees not visible in the RGB image as ignore regions). The threshold is chosen on the validation map
of the common target, then reused everywhere.

Coverage: the tiles on disk are the 50 % view of a quarter-step lattice anchored on the raster grid. With the extent
buffer of map_v1 (10 m), the 50 % lattice within the buffered region covers every region of the build; windows of
that lattice that the build did not write are read from the orthomosaics. The coverage of the scoring region is
asserted.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio  # noqa: F401  (before torch: Windows DLL order)
import shapely
import torch
from torch.utils.data import DataLoader

from .dfine import Detector, predict, predict_with_loss
from .folds import Fold, make_fold
from ..geometry import boxes_px_to_world
from .map_product import map_layers, publish, stage_dir, write_stage
from .merge import check_rule, core_mask, drop_edge_slivers, merge_detections, rule_name, touches_edge
from .metrics import (best_threshold, box_diameter, detection_scores, drop_unmatched_outside, inside_geometries,
                      match, matched_frame)
from .samples import (RGB, NativeTiles, SourceTiles, collate_for, dontcare_fraction,
                      dontcare_integral, inference_batches, model_inputs, ms_reading, rgb_invisible_records)
from .slicing import header_affine, map_extent, map_lattice, raster_header, split_by_source, window_neighbours
from ..tile_io import source_raster
from ..utils import bar, git_info, load_config

BOX = ["x0", "y0", "x1", "y1"]
PX_BOX = ["px_x0", "px_y0", "px_x1", "px_y1"]                 # pixel corners on the RGB grid of the window
WIN_BOX = ["win_left", "win_bottom", "win_right", "win_top"]  # the window's footprint (m)
RAW_COLUMNS = [*BOX, "score", "label", "tile_id", "aoi", "grid", *PX_BOX, "win_w", "win_h", *WIN_BOX, "in_core",
               "touches_edge", "sliver"]                         # tile_detections_<split>.parquet, plus merged_row
SENSITIVITY_KEYS = ("n_gt", "tp_loc", "fp_loc", "fn_loc", "precision_loc", "recall_loc", "f1_loc", "ap_loc", "count_bias")
TARGETS = ("common", "rgb_observable")
CORE_DELTA_M = 0.25            # the core is widened by the matching rule's minimum tolerance
MAP_CONFIG_KEYS = {"version", "extent", "edge", "core_delta_m", "count_cell_m", "merge", "candidates"}
SETTINGS_CONTENT = ("extent_buffer_m", "edge", "core_delta_m", "count_cell_m", "merge", "candidates")


# ------------------------------------------------------------------------------------------------ tile level
@torch.no_grad()
def match_tiles(det: Detector, loader: DataLoader, device, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The predictions on non-overlapping tiles, matched to the tiles' boxes: (matched predictions with score and
    outcome, the reference trees, the final-layer loss terms as a mean over batches; `loss_final` = vfl + bbox +
    giou). GT = the tile's boxes; don't-care pixels (ignore records, invalid pixels, trees of another split) excuse
    unmatched predictions. Matching in metres.

    The reference trees are one row per box of a tile: `label`, and which box it is (`tile_id`, `box` = its position
    among the tile's boxes, `tree_idx`, `size_m` = the box size used for matching), so that the same box can be
    followed across models. `gt_index` of a matched prediction is the row of its box. Every prediction carries the
    `tile_id` it was made on, so that predictions can be resampled by tile or block of tiles (bootstrap.py)."""
    matched, gt, losses, weights, n_gt = [], [], [], [], 0
    for batch in bar(loader, desc="val tiles"):
        preds, terms = predict_with_loss(det, batch, device, cfg["score_floor"])
        losses.append(terms)
        # D-FINE divides the terms of a batch by its number of boxes (at least 1): weighted back by that number, the
        # mean over batches is a loss per box of the whole set, whatever share of its batches holds no box.
        weights.append(max(1, sum(len(boxes) for boxes in batch.boxes)))
        for pred, s in zip(preds, batch.samples):
            gsd = abs(s.rgb_affine.determinant) ** 0.5
            integral = dontcare_integral(s.dontcare)

            def is_ignored(boxes_m, integral=integral, gsd=gsd):
                return (dontcare_fraction(torch.as_tensor(boxes_m / gsd), integral) >= cfg["ignore_box_frac"]).numpy()
            gt_m = s.boxes.numpy().astype(float) * gsd
            size_m = box_diameter(gt_m)
            order, outcome, gt_index = match(pred["boxes"].numpy() * gsd, pred["scores"].numpy(), gt_m, size_m,
                                             is_ignored, cfg)
            matched.append(pd.DataFrame({"score": pred["scores"].numpy()[order],
                                         "label": pred["labels"].numpy()[order], "outcome": outcome,
                                         "gt_index": np.where(gt_index >= 0, gt_index + n_gt, -1)}
                                        ).assign(tile_id=s.tile_id))
            if len(gt_m):
                gt.append(pd.DataFrame({"label": np.asarray(s.labels) + 1, "tile_id": s.tile_id,
                                        "box": np.arange(len(gt_m)), "tree_idx": np.asarray(s.tree_idx),
                                        "size_m": size_m}))
                n_gt += len(gt_m)
    matched = pd.concat(matched, ignore_index=True) if matched else \
        pd.DataFrame(columns=["score", "label", "outcome", "gt_index", "tile_id"])
    gt = pd.concat(gt, ignore_index=True) if gt else pd.DataFrame(columns=["label", "tile_id", "box", "tree_idx", "size_m"])
    loss = {key: float(np.average(values, weights=weights))
            for key, values in pd.DataFrame(losses).items()} if losses else {}
    if loss:
        loss["loss_final"] = loss["loss_vfl"] + loss["loss_bbox"] + loss["loss_giou"]
    return matched, gt, loss


def eval_tiles(det: Detector, loader: DataLoader, device, names: list[str], cfg: dict) -> dict:
    """AP and P / R / F1 at `tile_score` on non-overlapping tiles (`match_tiles`), with the loss terms."""
    matched, gt, loss = match_tiles(det, loader, device, cfg)
    return detection_scores(matched, gt, names, cfg["tile_score"]) | loss


# ------------------------------------------------------------------------------------------------ map settings
def rule_from_config(merge: dict) -> dict:
    """The merge rule of a run config's `merge` section (its `edge_*` keys are the sliver rule, not the merge)."""
    rule = {k: v for k, v in merge.items() if not k.startswith("edge_")}
    if rule["method"] in ("m5cl", "core_m5cl"):
        rule.setdefault("box_score_frac", 0.5)
    check_rule(rule)
    return rule


def finish_settings(settings: dict) -> dict:
    """Check every rule of the settings and add `sha256`, a hash of what they do (not of where they came from)."""
    if (settings["merge"] is None) == (settings["candidates"] is None) or settings["candidates"] == []:
        raise ValueError("a map config holds either one merge rule (`merge`) or a non-empty list `candidates`")
    for rule in settings["candidates"] or [settings["merge"]]:
        check_rule(rule)
    content = json.dumps({k: settings[k] for k in SETTINGS_CONTENT}, sort_keys=True)
    return settings | {"sha256": hashlib.sha256(content.encode()).hexdigest()}


def default_map_settings(cfg: dict) -> dict:
    """The map settings when no map config is given: those recorded in the run (the build's tiles of the region
    plus coverage fillers, the run's merge and sliver rule, its count cells)."""
    return finish_settings({"version": "run_config", "source": "config.json", "extent_buffer_m": None,
                            "edge": {"sliver_px": cfg["merge"]["edge_sliver_px"],
                                     "touch_px": cfg["merge"]["edge_touch_px"]},
                            "core_delta_m": CORE_DELTA_M, "count_cell_m": float(cfg["count_unit_m"]),
                            "merge": rule_from_config(cfg["merge"]), "candidates": None})


def load_map_settings(path: Path) -> dict:
    """The settings of a map config file (configs/map_v1.yaml). Every key must be there and no other: nothing falls
    back silently to a default."""
    raw = load_config(path)
    unknown, missing = set(raw) - MAP_CONFIG_KEYS, MAP_CONFIG_KEYS - set(raw) - {"merge", "candidates"}
    if unknown or missing:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    buffer = raw["extent"]["buffer_m"]
    return finish_settings({"version": raw["version"], "source": Path(path).name,
                            "extent_buffer_m": None if buffer is None else float(buffer),
                            "edge": {"sliver_px": raw["edge"]["sliver_px"], "touch_px": raw["edge"]["touch_px"]},
                            "core_delta_m": float(raw["core_delta_m"]), "count_cell_m": float(raw["count_cell_m"]),
                            "merge": raw.get("merge"), "candidates": raw.get("candidates")})


# ------------------------------------------------------------------------------------------------ per window
def window_detections(pred: dict, s, grid: str, settings: dict, open_sides=None) -> pd.DataFrame | None:
    """The detections of one window, every one kept: world box (float64 m), pixel box on the RGB grid of the window,
    the grid the model predicted on (`rgb` / `ms`), the window's size and footprint, and the flags `in_core`
    (centre in the core widened by `core_delta_m`), `touches_edge` and `sliver` (narrow and at the edge: dropped by
    every merge rule). None for a window without a valid RGB pixel (no inference on pure no-data)."""
    if not bool(s.valid_rgb.any()):
        return None
    h, w = s.rgb.shape[-2:]
    px = pred["boxes"].numpy().astype(float).reshape(-1, 4)
    edge, gsd = settings["edge"], abs(s.rgb_affine.determinant) ** 0.5
    world = boxes_px_to_world(px, s.rgb_affine)
    footprint = boxes_px_to_world(np.array([[0.0, 0.0, w, h]]), s.rgb_affine)[0]
    return pd.DataFrame({**dict(zip(BOX, world.T)), "score": pred["scores"].numpy().astype(float),
                         "label": pred["labels"].numpy().astype(int), "tile_id": s.tile_id, "aoi": s.aoi, "grid": grid,
                         **dict(zip(PX_BOX, px.T)), "win_w": w, "win_h": h, **dict(zip(WIN_BOX, footprint)),
                         "in_core": core_mask(px, w, h, w / 2, settings["core_delta_m"] / gsd, open_sides),
                         "touches_edge": touches_edge(px, w, h, edge["touch_px"]),
                         "sliver": ~drop_edge_slivers(px, w, h, edge["sliver_px"], edge["touch_px"])})


@torch.no_grad()
def infer_tiles(det: Detector, dataset, device, cfg: dict, workers: int = 0, settings: dict | None = None,
                open_sides: dict | None = None) -> pd.DataFrame:
    """Per-window detections of every window in `dataset` (`window_detections`), with their window of origin.
    `open_sides`: tile_id → (4,) bool, the sides without a neighbouring window (`slicing.window_neighbours`), where
    the core reaches the window edge."""
    settings, open_sides = settings or default_map_settings(cfg), open_sides or {}
    loader = DataLoader(dataset, batch_sampler=inference_batches(dataset.tiles, cfg["batch_size"]),
                        num_workers=workers, collate_fn=collate_for(cfg))
    parts = []
    for batch in bar(loader, desc="map tiles"):
        for pred, s in zip(predict(det, batch, device, cfg["score_floor"]), batch.samples):
            part = window_detections(pred, s, batch.grid, settings, open_sides.get(s.tile_id))
            if part is not None:
                parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RAW_COLUMNS)


def tile_bounds(windows: pd.DataFrame) -> dict:
    """tile_id → (left, bottom, right, top) of every window."""
    return dict(zip(windows.tile_id, zip(windows.left, windows.bottom, windows.right, windows.top)))


def compare_rules(raw: pd.DataFrame, bounds: dict, rules: list[dict], ref: dict, names: list[str],
                  cfg: dict) -> pd.DataFrame:
    """Every merge rule on the same raw detections, each scored on the region of `ref` (a validation region) at its
    own F1-optimal threshold: one row per rule. `chosen` marks the highest F1 (ties: the first listed)."""
    rows = []
    for k, rule in enumerate(rules):
        merged, _ = merge_detections(raw, bounds, rule)
        s, _ = score_map(merged, ref["gt"], ref["ignore"], ref["region"], names, cfg, None)
        rows.append({"candidate": k, "rule": rule_name(rule), "merge": json.dumps(rule, sort_keys=True),
                     "n_merged": len(merged), **{key: s[key] for key in ("threshold", "f1_loc", "precision_loc",
                                                                          "recall_loc", "ap_loc", "count_bias")}})
    table = pd.DataFrame(rows)
    return table.assign(chosen=table.candidate == int(np.argmax(table.f1_loc.to_numpy())))


def coverage_gap_m2(tiles: pd.DataFrame, region) -> float:
    """Area of `region` not covered by any tile footprint (0 for a complete sliding-window cover)."""
    if region is None or region.is_empty:
        return 0.0
    cover = shapely.union_all(shapely.box(tiles.left, tiles.bottom, tiles.right, tiles.top))
    return float(region.difference(cover).area)


def gt_table(trees: gpd.GeoDataFrame, code_to_class: dict) -> pd.DataFrame:
    """Reference trees: box of the crown (m), class 1..C, code, ids and visibility."""
    b = shapely.bounds(trees.geometry.values)
    d = pd.DataFrame({"x0": b[:, 0], "y0": b[:, 1], "x1": b[:, 2], "y1": b[:, 3],
                      "label": trees.code.map(code_to_class).astype(int).to_numpy(),
                      "code": trees.code.to_numpy(), "record_id": trees.record_id.to_numpy(),
                      "tree_idx": trees.tree_idx.to_numpy(), "aoi": trees.aoi.to_numpy(),
                      "vis_rgb": trees.vis_rgb.to_numpy(), "vis_ms": trees.vis_ms.to_numpy()})
    if d.record_id.duplicated().any():
        raise ValueError("duplicate reference tree ids")
    return d.assign(diam_m=box_diameter(d[BOX].to_numpy()))


def score_map(preds: pd.DataFrame, gt: pd.DataFrame, ignore_geoms: list, region, names: list[str], cfg: dict,
              threshold: float | None) -> tuple[dict, pd.DataFrame]:
    """Match merged predictions to the reference trees of `region`. `threshold=None` (validation only) chooses the
    F1-optimal score threshold. Returns scores and the matched predictions."""
    is_ignored = inside_geometries(ignore_geoms, cfg["ignore_box_frac"])
    if preds.empty:
        matched = preds.assign(outcome=pd.Series(dtype=object), gt_index=pd.Series(dtype=int))
    else:
        order, outcome, gt_index = match(preds[BOX].to_numpy(float), preds.score.to_numpy(),
                                         gt[BOX].to_numpy(float), gt.diam_m.to_numpy(), is_ignored, cfg)
        matched = matched_frame(preds, order, outcome, gt_index)
    matched = drop_unmatched_outside(matched, region)
    if matched.gt_index.duplicated(keep=False)[matched.gt_index >= 0].any():
        raise AssertionError("a reference tree was matched twice")
    threshold = best_threshold(matched, len(gt)) if threshold is None else threshold
    scores = {"threshold": threshold} | detection_scores(matched, gt, names, threshold)
    # One definition of a count, here and per unit (`count_by_unit`): above the threshold, not excused, centred in
    # the region (a hit centred just outside, on a tree inside, is a hit but not counted). `count_pred_deployment`:
    # what the map shows in the region, excused detections included.
    shown = matched[(matched.score >= threshold) & centred_in(matched, region)]
    kept = shown[shown.outcome != "ignored"]
    scores |= {"count_pred": int(len(kept)), "count_gt": int(len(gt)), "count_bias": int(len(kept) - len(gt)),
               "count_pred_deployment": int(len(shown))}
    return scores, matched


def centred_in(boxes: pd.DataFrame, region) -> np.ndarray:
    """(N,) bool: the box centre lies in `region`."""
    if boxes.empty:
        return np.zeros(0, bool)
    return shapely.contains_xy(region, ((boxes.x0 + boxes.x1) / 2).to_numpy(), ((boxes.y0 + boxes.y1) / 2).to_numpy())


def count_by_unit(matched: pd.DataFrame, gt: pd.DataFrame, units: dict, threshold: float) -> pd.DataFrame:
    """Per geographic unit (name → polygon): reference trees (centre inside), predictions above the threshold that
    are not excused (centre inside), signed bias and absolute error."""
    kept = matched[(matched.score >= threshold) & (matched.outcome != "ignored")]
    pcx, pcy = ((kept.x0 + kept.x1) / 2).to_numpy(), ((kept.y0 + kept.y1) / 2).to_numpy()
    gcx, gcy = ((gt.x0 + gt.x1) / 2).to_numpy(), ((gt.y0 + gt.y1) / 2).to_numpy()
    rows = []
    for name, poly in units.items():
        n_gt, n_pred = int(shapely.contains_xy(poly, gcx, gcy).sum()), int(shapely.contains_xy(poly, pcx, pcy).sum())
        rows.append({"unit": name, "area_m2": float(poly.area), "n_gt": n_gt, "n_pred": n_pred,
                     "bias": n_pred - n_gt, "abs_error": abs(n_pred - n_gt)})
    return pd.DataFrame(rows)


def grid_units(region, size_m: float, prefix: str, origin=(0.0, 0.0)) -> dict:
    """Square cells of `size_m`, clipped to `region` (cells with no area are dropped). The cell grid passes through
    `origin` (x, y of one cell corner: `cell_origin` of the area in the tile build's config), and a cell is named
    by its column and row on that grid."""
    x0, y0, x1, y1 = region.bounds
    units = {}
    for i in range(int(np.floor((x0 - origin[0]) / size_m)), int(np.ceil((x1 - origin[0]) / size_m))):
        for j in range(int(np.floor((y0 - origin[1]) / size_m)), int(np.ceil((y1 - origin[1]) / size_m))):
            x, y = origin[0] + i * size_m, origin[1] + j * size_m
            cell = shapely.box(x, y, x + size_m, y + size_m).intersection(region)
            if cell.area > 0:
                units[f"{prefix}_{i}_{j}"] = cell
    return units


def recall_by(matched: pd.DataFrame, gt: pd.DataFrame, column: str, threshold: float,
              bins: list[float] | None = None) -> pd.DataFrame:
    """Recall of the reference trees per category of `gt[column]`, or per bin of it when `bins` is given."""
    found_rows = set(matched[(matched.outcome == "tp") & (matched.score >= threshold)].gt_index)
    found = np.array([k in found_rows for k in range(len(gt))])
    if bins is None:
        keys = gt[column].astype(str).to_numpy()
    else:
        edges = [0, *bins, np.inf]
        keys = pd.cut(gt[column], edges, right=False).astype(str).to_numpy()
    return pd.DataFrame([{"stratum": column, "value": k, "n": int((keys == k).sum()),
                          "recall": float(found[keys == k].mean())} for k in sorted(set(keys))])


def unit_kind(name: str) -> str:
    return "cell" if "_cell_" in name else "block" if "_block" in name else "area"


def count_table(matched: pd.DataFrame, gt: pd.DataFrame, units: dict, threshold: float, cell_m: float) -> pd.DataFrame:
    """`count_by_unit` with the kind of each unit (25 m `cell`, validation `block`, `area`) and, for cells, the
    share of the cell's 625 m² inside the region (cells cut by the region edge are kept and can be read apart)."""
    counts = count_by_unit(matched, gt, units, threshold)
    kind = counts.unit.map(unit_kind)
    return counts.assign(kind=kind, cell_fraction=np.where(kind == "cell", counts.area_m2 / cell_m ** 2, np.nan))


def count_units(units: dict, region, aois: list[str], survey: dict, cell_m: float, origins: dict) -> dict:
    """The count units of a region: those of `region_reference` (validation blocks, or the held-out area), each
    area's part of the region, and the 25 m cells of the area's grid clipped to it (the same cells for validation
    and test). `origins`: aoi → (x, y) of one cell corner."""
    out = dict(units)
    for aoi in aois:
        part = region.intersection(survey[aoi])
        out.setdefault(aoi, part)
        out |= grid_units(part, cell_m, f"{aoi}_cell", origins[aoi])
    return out


def cell_of(x: np.ndarray, y: np.ndarray, aoi, cell_m: float, origins: dict) -> np.ndarray:
    """The name of the 25 m cell (`grid_units`) that holds each point (`aoi`: the area of each point)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    areas = np.broadcast_to(aoi, x.shape)
    ox = np.array([origins[a][0] for a in areas], float).reshape(x.shape)
    oy = np.array([origins[a][1] for a in areas], float).reshape(x.shape)
    cols, rows = np.floor((x - ox) / cell_m).astype(int), np.floor((y - oy) / cell_m).astype(int)
    return np.array([f"{a}_cell_{i}_{j}" for a, i, j in zip(areas, cols, rows)], object)


def stitching_strata(gt: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """The two strata that isolate the stitching: crowns whose box is longer than a window of their area
    (`longer_than_window`), and crowns that no window of the map holds whole (`seen_whole` False)."""
    side = (windows.right - windows.left).groupby(windows.aoi).min()
    long_side = np.maximum(gt.x1 - gt.x0, gt.y1 - gt.y0).to_numpy()
    crowns = shapely.box(*gt[BOX].to_numpy(float).T)
    tree = shapely.STRtree(shapely.box(windows.left, windows.bottom, windows.right, windows.top))
    held, _ = tree.query(crowns, predicate="within") if len(gt) else (np.zeros(0, int), None)
    return gt.assign(longer_than_window=long_side > gt.aoi.map(side).to_numpy(float),
                     seen_whole=np.isin(np.arange(len(gt)), held))


def match_rows(matched: pd.DataFrame, gt: pd.DataFrame, units: dict, cell_m: float, target: str,
               region_name: str, origins: dict) -> pd.DataFrame:
    """The rows behind the scores of one target and region, for the bootstrap at map level: one row per
    reference tree (`kind` tree: record, area, 25 m cell and block of its centre, the merged detection that matched
    it or -1, and that detection's score) and one per scored detection (`kind` detection: det_id, outcome, score,
    the cell of its own centre, the matched record)."""
    gx, gy = ((gt.x0 + gt.x1) / 2).to_numpy(), ((gt.y0 + gt.y1) / 2).to_numpy()
    blocks = {k: u for k, u in units.items() if unit_kind(k) == "block"}
    block = np.full(len(gt), "", object)
    for name, poly in blocks.items():
        block[shapely.contains_xy(poly, gx, gy)] = name
    hits = matched[matched.outcome == "tp"].set_index("gt_index")
    rows = np.arange(len(gt))
    trees = pd.DataFrame({"kind": "tree", "record_id": gt.record_id.to_numpy(), "aoi": gt.aoi.to_numpy(),
                          "cell": cell_of(gx, gy, gt.aoi.to_numpy(), cell_m, origins), "block": block,
                          "det_id": hits.det_id.reindex(rows).fillna(-1).astype(int).to_numpy(),
                          "score": hits.score.reindex(rows).to_numpy(float)})
    px, py = ((matched.x0 + matched.x1) / 2).to_numpy(), ((matched.y0 + matched.y1) / 2).to_numpy()
    record = np.where(matched.gt_index >= 0, gt.record_id.to_numpy()[np.clip(matched.gt_index, 0, None)]
                      if len(gt) else None, None)
    dets = pd.DataFrame({"kind": "detection", "record_id": record, "aoi": matched.aoi.to_numpy(),
                         "cell": cell_of(px, py, matched.aoi.to_numpy(), cell_m, origins), "block": "",
                         "det_id": matched.det_id.to_numpy(int), "score": matched.score.to_numpy(float),
                         "outcome": matched.outcome.to_numpy()})
    return pd.concat([trees, dets], ignore_index=True).assign(target=target, region=region_name)


# ------------------------------------------------------------------------------------------------ regions of a fold
def positives(trees: gpd.GeoDataFrame, code_to_class: dict) -> gpd.GeoDataFrame:
    return trees[(trees.role == "positive") & trees.code.isin(code_to_class)]


def region_reference(tables: dict, fold: Fold, split: str, code_to_class: dict, extra_ignore: set = frozenset(),
                     aois: list[str] | None = None):
    """Reference trees, ignore geometries, scoring region and count units of a fold's `val` or `test` region.

    val: trees whose centroid is in the validation cores of the training areas (or of `aois` among them); gap trees
    and trees outside the cores are ignore; region = the cores; units = each block (connected part of a core). test:
    every tree of the held-out area; region = its surveyed polygon. `extra_ignore` (e.g. trees not visible in RGB)
    turns those reference trees into ignore. All in the local metres of the areas, which overlap between areas: one
    area at a time where the areas must stay apart (`evaluate_region`)."""
    trees = tables["trees"]
    pos = positives(trees, code_to_class)
    if split == "val":
        aois = aois or sorted(fold.val_map.aoi.unique())
        scored = pos.aoi.isin(aois) & pos.record_id.map(fold.record_split).eq("val")
        region = shapely.union_all([tables["val_core"][a] for a in aois])
        units = {f"{a}_block{k}": g for a in aois for k, g in enumerate(getattr(tables["val_core"][a], "geoms",
                                                                                [tables["val_core"][a]]))}
    elif split == "test":
        aois = [fold.test_aoi]
        scored = pos.aoi.eq(fold.test_aoi)
        region = tables["survey"][fold.test_aoi]
        units = {fold.test_aoi: region}
    else:
        raise ValueError(split)
    scored &= ~pos.record_id.isin(extra_ignore)
    gt_trees = pos[scored]
    not_scored = pos[pos.aoi.isin(aois) & ~scored]
    others = trees[trees.aoi.isin(aois) & ~trees.index.isin(pos.index)]
    # The ignore region of a record is the box around it, as in training and tile-level validation (don't-care is
    # the record's box there).
    ignore = list(shapely.envelope(shapely.union(others.geometry.values, others.label_geom.values))) \
        + list(shapely.envelope(not_scored.geometry.values))
    return gt_trees, ignore, region, units


def smoke_val_tiles(fold: Fold, tables: dict, n: int = 16) -> pd.DataFrame:
    """For smoke runs: the `n` validation tiles nearest to the densest group of validation trees of the largest
    validation AOI, so the few inferred tiles cover scored trees (the first tiles by row lie in the gap ring)."""
    aoi = fold.val_map.aoi.value_counts().index[0]
    trees = tables["trees"]
    val = trees[(trees.aoi == aoi) & (trees.role == "positive") & trees.record_id.map(fold.record_split).eq("val")]
    c = shapely.centroid(val.geometry.values)
    xy = shapely.get_coordinates(c)
    neighbours = (np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) < 5.0).sum(1)
    point = c[int(np.argmax(neighbours))]
    tiles = fold.val_map[fold.val_map.aoi == aoi]
    centres = shapely.points((tiles.left + tiles.right) / 2, (tiles.bottom + tiles.top) / 2)
    return tiles.iloc[np.argsort(shapely.distance(centres, point), kind="stable")[:n]]


def filler_windows(tiles_root: Path, windows: pd.DataFrame, region) -> pd.DataFrame:
    """Lattice nodes of tile_index_v1 (the quarter lattice) not among `windows` that close the parts of `region` no
    window covers (none when the windows cover it)."""
    gap = region.difference(shapely.union_all(shapely.box(windows.left, windows.bottom, windows.right, windows.top)))
    index = pd.read_parquet(Path(tiles_root) / "tables" / "tile_index_v1.parquet")
    if gap.area <= 1e-9:
        return index.iloc[:0]
    index = index[index.aoi.isin(set(windows.aoi)) & ~index.tile_id.isin(set(windows.tile_id))]
    boxes = shapely.box(index.left, index.bottom, index.right, index.top)
    return index[shapely.area(shapely.intersection(boxes, gap)) > 0]


# ------------------------------------------------------------------------------------------------ windows of a map
def raster_affine(cfg: dict, aoi: str, modality: str):
    """(affine, (height, width)) of an area's orthomosaic, from its header."""
    return header_affine(raster_header(mosaic_sources(cfg, [aoi], modality == "ms")[modality][aoi]))


def region_windows(cfg: dict, tiles: pd.DataFrame, region, settings: dict, surveys: dict) -> pd.DataFrame:
    """The windows of a map before fillers: the build's tiles of the region (no extent buffer, and smoke runs), or
    the 50 % lattice within the map's extent (`slicing.map_extent`: region ⊕ buffer, clipped to the areas' surveys
    ⊕ buffer), which holds those tiles."""
    if settings["extent_buffer_m"] is None or cfg.get("smoke"):
        return tiles
    aois = sorted(tiles.aoi.unique())
    extent, parts = map_extent(region, [surveys[a] for a in aois], settings["extent_buffer_m"]), [tiles]
    for aoi in aois:
        parts.append(map_lattice(raster_affine(cfg, aoi, "rgb"), raster_affine(cfg, aoi, "ms"),
                                 int(tiles.rgb_width_px[tiles.aoi == aoi].iloc[0]), extent, aoi))
    return pd.concat(parts, ignore_index=True).drop_duplicates("tile_id").reset_index(drop=True)


def map_windows(cfg: dict, tables: dict, tiles: pd.DataFrame, region, settings: dict) -> pd.DataFrame:
    """Every window of a map with where it is read from (`source`: disk or mosaic) and the sides it has no
    neighbour on (`open_left` … `open_bottom`). The coverage of `region` is asserted."""
    windows = region_windows(cfg, tiles, region, settings, tables["survey"])
    fillers = filler_windows(cfg["tiles_root"], windows, region)
    windows = pd.concat([windows, fillers], ignore_index=True)
    gap = coverage_gap_m2(windows, region)
    if gap > 1e-6:
        raise AssertionError(f"{gap:.4f} m² of the scoring region is not covered by any inference window")
    by_source = split_by_source(windows, tables["tiles"])
    out = pd.concat([part.assign(source=name) for name, part in by_source.items()], ignore_index=True)
    out[[f"open_{side}" for side in ("left", "right", "top", "bottom")]] = ~window_neighbours(out)
    return out.assign(filler=out.tile_id.isin(set(fillers.tile_id)))


def open_sides(windows: pd.DataFrame) -> dict:
    """tile_id → (4,) bool, the sides without a neighbouring window (`map_windows`)."""
    sides = windows[["open_left", "open_right", "open_top", "open_bottom"]].to_numpy(bool)
    return dict(zip(windows.tile_id, sides))


def window_datasets(cfg: dict, tables: dict, fold: Fold, windows: pd.DataFrame, code_to_class: dict) -> list[tuple]:
    """(dataset, data-loader workers) for each source of the windows: the build (`NativeTiles`) and the
    orthomosaics (`SourceTiles`, refused with the missing files named)."""
    reading, workers, out = ms_reading(cfg), cfg.get("num_workers", 0), []
    disk, mosaic = (windows[windows.source == s] for s in ("disk", "mosaic"))
    if len(disk):
        out.append((NativeTiles(cfg["tiles_root"], disk, tables["tile_trees"], code_to_class, fold=fold.name,
                                **reading), workers))
    if len(mosaic):                       # every window carries its MS covering window (index or map_lattice)
        rasters = mosaic_sources(cfg, sorted(set(mosaic.aoi)), bool(reading))
        ms = {"ms_paths": rasters["ms"], "ms_scale": reading["ms_scale"]} if reading else {}
        out.append((SourceTiles(mosaic, rasters["rgb"], fold.name, **ms), 0))
    return out


def mosaic_sources(cfg: dict, aois: list[str], with_ms: bool) -> dict:
    """The orthomosaics of the dataset that the windows outside the tile build are read from; refused if missing."""
    if not cfg.get("data_dir") or not Path(cfg["data_dir"]).exists():
        raise FileNotFoundError("windows of the map are not in the tile build: set CS1_DATA_DIR (or --data) to the "
                                "dataset folder with the orthomosaics")
    rasters = {m: {aoi: source_raster(cfg["data_dir"], aoi, m) for aoi in aois} for m in ("rgb", "ms")[:1 + with_ms]}
    missing = [str(p) for paths in rasters.values() for p in paths.values() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"orthomosaics needed for the map are missing: {missing}")
    return rasters | ({} if with_ms else {"ms": {}})


def clear_partial_validation(out: Path) -> None:
    """Remove what a map validation that was cut off left in a run folder: its rows in metrics.csv and its
    prediction files. `threshold.json` is written last, so a run without it redoes the validation from the start;
    left in place, the rows would be there twice and the prediction file would refuse to be overwritten. Only
    validation: the held-out area is never scored a second time (scripts/evaluate.py)."""
    metrics = out / "metrics.csv"
    if metrics.exists():
        rows = pd.read_csv(metrics)
        if (rows.split == "val").any():
            rows[rows.split != "val"].to_csv(metrics, index=False)
    for pattern in ("predictions_val.gpkg", "tile_detections_val.parquet", "matches_val.parquet", "counts_val_*.csv",
                    "recall_strata_val_*.csv", "merge_comparison_val.csv", "map_config_val.json"):
        for path in out.glob(pattern):
            path.unlink()
    if stage_dir(out, "val").exists():
        shutil.rmtree(stage_dir(out, "val"))


def check_map_sources(cfg: dict, tables: dict, fold: Fold, code_to_class: dict, settings: dict | None = None) -> None:
    """Raise now if the validation map of this fold could not be made after training: every window must be in the
    tile build or readable from the orthomosaics in `data_dir` (RGB and, for MS inputs, MS)."""
    settings, parts = settings or default_map_settings(cfg), []
    for aoi in sorted(fold.val_map.aoi.unique()):            # area by area: their local metres overlap
        _, _, region, _ = region_reference(tables, fold, "val", code_to_class, aois=[aoi])
        parts.append(map_windows(cfg, tables, fold.val_map[fold.val_map.aoi == aoi], region, settings))
    windows = pd.concat(parts, ignore_index=True)
    mosaic = windows[windows.source == "mosaic"]
    if len(mosaic):
        mosaic_sources(cfg, sorted(set(mosaic.aoi)), model_inputs(cfg.get("bands", RGB)) != "rgb")


# ------------------------------------------------------------------------------------------------ one region, end to end
def target_reference(tables: dict, fold: Fold, split: str, code_to_class: dict, target: str, cell_m: float,
                     clip=None, aois: list[str] | None = None) -> dict:
    """Reference of one target (`common`, `rgb_observable`) on one region (`region_reference`, of `aois` only if
    given): the trees (`gt_table`), the ignore geometries, the region, each area's part of it, and the count units
    with the 25 m cells. `clip` (smoke runs) restricts the region to the ground the few inferred tiles cover."""
    extra = set() if target == "common" else rgb_invisible_records(tables["trees"])
    trees, ignore, region, units = region_reference(tables, fold, split, code_to_class, extra, aois)
    if clip is not None:
        region = clip
        trees = trees[shapely.contains(region, shapely.centroid(trees.geometry.values))]
        units = {k: u.intersection(region) for k, u in units.items() if u.intersects(region)}
    aois = aois or (sorted(fold.val_map.aoi.unique()) if split == "val" else [fold.test_aoi])
    return {"gt": gt_table(trees, code_to_class), "crowns": list(trees.geometry.values), "ignore": ignore,
            "region": region,
            "areas": {a: region.intersection(tables["survey"][a]) for a in aois},
            "units": count_units(units, region, aois, tables["survey"], cell_m, tables["cell_origin"])}


def count_summary(counts: pd.DataFrame) -> dict:
    """Mean absolute count error per 25 m cell (all cells; and cells at least half inside the region) and per
    validation block."""
    cells, blocks = counts[counts.kind == "cell"], counts[counts.kind == "block"]
    half = cells[cells.cell_fraction >= 0.5]
    return {"count_mae_units": float(cells.abs_error.mean()) if len(cells) else float("nan"),
            "count_mae_cells_half": float(half.abs_error.mean()) if len(half) else float("nan"),
            "count_mae_blocks": float(blocks.abs_error.mean()) if len(blocks) else float("nan")}


def score_target(merged: pd.DataFrame, ref: dict, names: list[str], cfg: dict, threshold: float | None,
                 cell_m: float, check: bool = True) -> dict:
    """Everything scored for one target and region, in memory: scores (with counts and per area), the other matching
    rule at the same threshold (a sensitivity check; it must happen here, because a held-out area is scored only
    once; `check=False` skips it, for comparisons on validation), the matched predictions, the counts per unit and
    the recall by stratum. `threshold` None: chosen here (validation only)."""
    gt, region = ref["gt"], ref["region"]
    scores, matched = score_map(merged, gt, ref["ignore"], region, names, cfg, threshold)
    threshold = scores["threshold"]
    counts = count_table(matched, gt, ref["units"], threshold, cell_m)
    scores |= count_summary(counts)
    for aoi in sorted(gt.aoi.unique()):
        s, _ = score_map(merged[merged.aoi == aoi], gt[gt.aoi == aoi], ref["ignore"], ref["areas"][aoi], names, cfg,
                         threshold)
        scores |= {f"{aoi}_f1_loc": s["f1_loc"], f"{aoi}_count_bias": s["count_bias"], f"{aoi}_n_gt": s["n_gt"]}
    strata = pd.concat([recall_by(matched, gt, c, threshold) for c in ("vis_rgb", "vis_ms", "aoi",
                                                                       "longer_than_window", "seen_whole")])
    other = "iou" if cfg["matching"]["rule"] == "centre" else "centre"
    checked = score_map(merged, gt, ref["ignore"], region, names, {**cfg, "matching": {**cfg["matching"],
                                                                                       "rule": other}},
                        threshold)[0] if check else {}
    return {"scores": scores, "check": {k: checked[k] for k in SENSITIVITY_KEYS if k in checked}, "other": other,
            "matched": matched, "counts": counts, "strata": strata}


def merge_choice(raw: pd.DataFrame, bounds: dict, settings: dict, merge_rule: dict | None, split: str, ref: dict,
                 names: list[str], cfg: dict) -> tuple[dict, pd.DataFrame | None]:
    """The merge rule of a map: `merge_rule` if given (the rule chosen on validation, for the held-out map), the
    single rule of the settings, or, on a validation map, the best of the settings' `candidates` (`compare_rules`;
    the comparison table is returned with it)."""
    if merge_rule is not None:
        check_rule(merge_rule)
        return merge_rule, None
    rules = settings["candidates"] or [settings["merge"]]
    if len(rules) == 1:
        return rules[0], None
    if split != "val":
        raise ValueError("a held-out map applies the merge rule chosen on validation (threshold.json), not candidates")
    table = compare_rules(raw, bounds, rules, ref, names, cfg)
    return rules[int(np.argmax(table.chosen.to_numpy()))], table


def scoring_region(tables: dict, fold: Fold, split: str, code_to_class: dict, tiles: pd.DataFrame, cfg: dict, log,
                   aois: list[str] | None = None):
    """The region scored (of `aois` only if given), and, for smoke runs, the clip to the ground their few inferred
    tiles cover (else None)."""
    _, _, region, _ = region_reference(tables, fold, split, code_to_class, aois=aois)
    if not cfg.get("smoke"):
        return region, None
    region = region.intersection(shapely.union_all(shapely.box(tiles.left, tiles.bottom, tiles.right, tiles.top)))
    log.info(f"smoke: {split} region clipped to the {len(tiles)} inferred tiles ({region.area:.0f} m²)")
    return region, region


def log_target(log, split: str, name: str, r: dict) -> None:
    s, c = r["scores"], r["check"]
    per_aoi = ", ".join(f"{k[:-7]} {v:.3f}" for k, v in s.items() if k.endswith("_f1_loc") and k != "f1_loc")
    log.info(f"{split} [{name}] threshold {s['threshold']:.3f}: F1 {s['f1_loc']:.3f} (P {s['precision_loc']:.3f}, "
             f"R {s['recall_loc']:.3f}), AP {s['ap_loc']:.3f}, trees {s['n_gt']}, count bias {s['count_bias']:+d}, "
             f"count MAE / 25 m cell {s['count_mae_units']:.2f}; per AOI F1 {per_aoi}")
    log.info(f"{split} [{name}] other matching rule ({r['other']}): F1 {c['f1_loc']:.3f} (P {c['precision_loc']:.3f}, "
             f"R {c['recall_loc']:.3f}), count bias {c['count_bias']:+d}")


def score_regions(merged: pd.DataFrame, regions: list[tuple], windows: pd.DataFrame, names: list[str], cfg: dict,
                  threshold: float | None, cell_m: float, extra: dict, log, origins: dict) -> tuple[dict, list, list, dict]:
    """Every target of every region of a map (`score_target`; the threshold is chosen on the first, the common target
    of a validation map, then fixed), in memory: the files (recall strata, counts), the metrics rows (with `extra`),
    the match rows, and the results of the first region per target."""
    files, metrics, matches, results = {}, [], [], {}
    for name, refs, prefix in regions:
        for target in TARGETS:
            ref = refs[target] | {"gt": stitching_strata(refs[target]["gt"], windows)}
            r = score_target(merged, ref, names, cfg, threshold, cell_m)
            threshold = r["scores"]["threshold"]
            r["scores"] |= extra
            files |= {f"recall_strata_{name}_{target}.csv": r["strata"], f"counts_{name}_{target}.csv": r["counts"]}
            metrics += [(f"{prefix}{target}_", r["scores"]), (f"{prefix}{target}_{r['other']}_", r["check"])]
            matches.append(match_rows(r["matched"], ref["gt"], ref["units"], cell_m, target, name, origins))
            log_target(log, name, target, r)
            results.setdefault(target, r)
    return files, metrics, matches, results


def infer_map(det, cfg: dict, tables: dict, fold: Fold, windows: pd.DataFrame, code_to_class: dict, device,
              settings: dict) -> pd.DataFrame:
    """Raw detections of every window of a map, whatever source each window is read from."""
    sides = open_sides(windows)
    parts = [infer_tiles(det, dataset, device, cfg, workers, settings, sides)
             for dataset, workers in window_datasets(cfg, tables, fold, windows, code_to_class)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RAW_COLUMNS)


# ------------------------------------------------------------------------------------------------ several areas
# The offset between two areas on a map over several areas (`area_offsets`): far more than an area spans (under 500 m)
# or any distance of the map (10 m of extent buffer), and small enough that a coordinate keeps the precision of the
# local metres. The merge orders pairs of detections by their clipped IoU, and exact ties must break as in the runs
# of the paper (checked: 1 to 65 km give the paper's merge exactly, 1,000 km does not).
AREA_FRAME_M = 10_000.0
X_COLUMNS = ("x0", "x1", "win_left", "win_right", "left", "right", "centre_x")   # x coordinates of map tables


def area_offsets(aois) -> dict[str, float]:
    """aoi → x offset on a map over several areas (a validation map). Each area of the published dataset has its own
    local origin, so the coordinates of different areas overlap, whereas the code of the paper ran on true positions,
    kilometres apart. A map over several areas therefore makes its windows, references and regions area by area and
    moves each area by its own offset before they meet (merge, matching, ignore zones, counts): every area keeps its
    own ground, as it did on true positions. One area: no offset."""
    return {a: k * AREA_FRAME_M for k, a in enumerate(sorted(aois))}


def moved(geometry, dx: float):
    """A geometry (or an array of them) moved by `dx` metres along x."""
    return geometry if dx == 0 else shapely.transform(geometry, lambda xy: xy + np.array([dx, 0.0]))


def shift_x(table: pd.DataFrame, offsets: dict, sign: float = 1.0) -> pd.DataFrame:
    """A map table (rows with `aoi`) with its x coordinates (`X_COLUMNS`) moved by `sign` × the offset of each row's
    area."""
    columns = [c for c in X_COLUMNS if c in table]
    if not columns or not any(offsets.values()):
        return table
    dx = sign * table.aoi.map(offsets).to_numpy(float)
    return table.assign(**{c: table[c].to_numpy(float) + dx for c in columns})


def combined_reference(refs: dict, offsets: dict) -> dict:
    """The references of several areas (aoi → `target_reference` of that area alone, local metres) as one reference
    in the frame of `area_offsets`."""
    return {"gt": pd.concat([shift_x(refs[a]["gt"], offsets) for a in refs], ignore_index=True),
            "crowns": [moved(g, offsets[a]) for a in refs for g in refs[a]["crowns"]],
            "ignore": [moved(g, offsets[a]) for a in refs for g in refs[a]["ignore"]],
            "region": shapely.union_all([moved(refs[a]["region"], offsets[a]) for a in refs]),
            "areas": {a: moved(refs[a]["areas"][a], offsets[a]) for a in refs},
            "units": {name: moved(u, offsets[a]) for a in refs for name, u in refs[a]["units"].items()}}


def local_layers(layers: dict, offsets: dict, regions: dict, extents: dict, references: dict) -> dict:
    """The layers of a map (`map_layers`) made in the frame of `area_offsets`, back in the local metres of each area:
    trees, centres, reference crowns and windows moved back by the offset of their area (geometry and coordinate
    columns), the region and the extent as one feature per area, the ignore zones with their area."""
    if not any(offsets.values()):
        return layers
    out = {}
    for name, layer in layers.items():
        if name in ("region", "extent"):
            parts = regions if name == "region" else extents
            rows = pd.DataFrame({"name": layer["name"].iloc[0], "aoi": list(parts)})
            other = {k: layer[k].iloc[0] for k in layer.columns if k not in ("name", "geometry")}
            out[name] = gpd.GeoDataFrame(rows.assign(**other), geometry=list(parts.values()), crs=layer.crs)
        elif name == "ignore":
            zones = [(a, z) for a in references for z in references[a]["ignore"]]
            out[name] = gpd.GeoDataFrame(layer.drop(columns="geometry").assign(aoi=[a for a, _ in zones]),
                                         geometry=[z for _, z in zones], crs=layer.crs)
        elif name == "provenance":
            out[name] = layer.set_geometry([shapely.envelope(shapely.union_all(list(extents.values())))])
        else:
            geometry = layer.geometry.to_numpy().copy()
            for aoi, dx in offsets.items():
                rows = (layer.aoi == aoi).to_numpy()
                geometry[rows] = moved(geometry[rows], -dx)
            out[name] = gpd.GeoDataFrame(shift_x(layer.drop(columns="geometry"), offsets, -1.0), geometry=geometry,
                                         crs=layer.crs)
    return out


def product_provenance(cfg: dict, split: str, fold: Fold, threshold: float, rule: dict, settings: dict,
                       provenance: dict | None) -> dict:
    """Scalar provenance of a map product: run, split, fold, seed, model input, checkpoint and code (from the
    caller), threshold and where it was chosen, merge rule and map settings."""
    return {"run_id": cfg["run_id"], "split": split, "fold": fold.name, "seed": cfg["seed"],
            "inputs": model_inputs(cfg.get("bands", RGB)), "threshold": float(threshold), "threshold_chosen_on": "val",
            "merge": json.dumps(rule, sort_keys=True), "map_config": settings["version"],
            "map_settings_sha256": settings["sha256"], **(provenance or {})}


def evaluate_region(det, cfg: dict, tables: dict, fold: Fold, split: str, code_to_class: dict, names: list[str],
                    device, out: Path, log, threshold: float | None = None, provenance: dict | None = None,
                    settings: dict | None = None, merge_rule: dict | None = None) -> dict:
    """Infer, merge and score one region (`val`: choose the threshold, and the merge rule when the settings list
    candidates; `test`: the frozen threshold and `merge_rule`), and write its files into `out`. Returns the
    common-target scores with the threshold and the merge rule used.

    Everything is computed in memory and written into a stage in the run folder, which is published (atomic renames)
    only when complete (`map_product.publish`): a scoring cut off half-way leaves no file in the run folder.

    A validation map covers several areas, whose local metres overlap: its regions, references and windows are made
    area by area and are merged and scored with the areas kept apart (`area_offsets`); its files are in the local
    metres of each area."""
    settings, stage = settings or default_map_settings(cfg), stage_dir(out, split)
    if stage.exists():
        raise FileExistsError(f"{stage}: an earlier {split} scoring left a stage (`validation_map` clears a "
                              "validation one; scripts/evaluate.py finishes or discards a held-out one)")
    crs, cell_m = None, settings["count_cell_m"]          # no coordinate reference system: local metres
    tiles = fold.val_map if split == "val" else fold.test
    offsets = area_offsets(tiles.aoi.unique())
    local = {}                                            # per area, in its local metres
    for aoi in offsets:
        part = tiles[tiles.aoi == aoi]
        region, clip = scoring_region(tables, fold, split, code_to_class, part, cfg, log, [aoi])
        local[aoi] = {"region": region, "windows": map_windows(cfg, tables, part, region, settings),
                      "refs": {t: target_reference(tables, fold, split, code_to_class, t, cell_m, clip, [aoi])
                               for t in TARGETS}}
    refs = {t: combined_reference({a: local[a]["refs"][t] for a in offsets}, offsets) for t in TARGETS}
    if split == "val" and len(refs["common"]["gt"]) == 0:
        raise SystemExit("no validation trees in the scored region: refusing to choose a threshold")
    region = shapely.union_all([moved(local[a]["region"], offsets[a]) for a in offsets])
    local_windows = pd.concat([local[a]["windows"] for a in offsets], ignore_index=True)
    local_raw = infer_map(det, cfg, tables, fold, local_windows, code_to_class, device, settings)
    windows, raw = shift_x(local_windows, offsets), shift_x(local_raw, offsets)
    origins = {a: (o[0] + offsets.get(a, 0.0), o[1]) for a, o in tables["cell_origin"].items()}
    bounds = tile_bounds(windows)
    rule, comparison = merge_choice(raw, bounds, settings, merge_rule, split, refs["common"], names, cfg)
    merged, member_of = merge_detections(raw, bounds, rule)
    merged = merged.assign(det_id=np.arange(len(merged)))
    fillers, gap = int(windows.filler.sum()), coverage_gap_m2(windows, region)
    log.info(f"{split} map: {len(windows)} windows ({windows.source.value_counts().to_dict()}; {fillers} quarter-"
             f"lattice fillers), {len(raw)} window detections → {len(merged)} after the merge {rule_name(rule)}; "
             f"uncovered area {gap:.2g} m²")
    files, metrics, matches, results = score_regions(merged, [(split, refs, "")], windows, names, cfg, threshold,
                                                     cell_m, {"coverage_gap_m2": gap,
                                                              "coverage_filler_tiles": fillers,
                                                              "n_windows": len(windows)}, log, origins)
    threshold = results["common"]["scores"]["threshold"]
    common = results["common"]["matched"]
    common = common.assign(record_id=np.where(common.gt_index >= 0, refs["common"]["gt"].record_id.to_numpy()[
        np.clip(common.gt_index, 0, None)] if len(refs["common"]["gt"]) else None, None))
    extents = {a: map_extent(local[a]["region"], [tables["survey"][a]], settings["extent_buffer_m"])
               if settings["extent_buffer_m"] is not None else
               shapely.union_all(shapely.box(w.left, w.bottom, w.right, w.top))
               for a, w in ((a, local[a]["windows"]) for a in offsets)}
    extent = shapely.union_all([moved(e, offsets[a]) for a, e in extents.items()])
    layers = map_layers(merged, common, region, extent, windows, raw, threshold,
                        product_provenance(cfg, split, fold, threshold, rule, settings, provenance), crs, refs["common"])
    files |= {f"matches_{split}.parquet": pd.concat(matches, ignore_index=True),
              f"tile_detections_{split}.parquet": local_raw.assign(merged_row=member_of),
              f"map_config_{split}.json": settings | {"merge_applied": rule},
              f"predictions_{split}.gpkg": local_layers(layers, offsets, {a: local[a]["region"] for a in offsets},
                                                        extents, {a: local[a]["refs"]["common"] for a in offsets})}
    if comparison is not None:
        files["merge_comparison_val.csv"] = comparison
    write_stage(stage, out, files, metrics, cfg["seed"], split)
    publish(stage, out)
    return results["common"]["scores"] | {"merge": rule}


def validation_map(det: Detector, cfg: dict, tables: dict, fold: Fold, code_to_class: dict, names: list[str], device,
                   out: Path, log, settings: dict) -> None:
    """The second step of a run: best.pt of the run folder `out` on every window of the fold's validation map →
    merge → match → the F1-optimal threshold (and, with map settings that list candidates, the merge rule), frozen
    in threshold.json with the map settings. scripts/evaluate.py applies exactly these to the held-out area.
    Nothing is done when threshold.json exists."""
    if (out / "threshold.json").exists():
        log.info("threshold.json exists: map validation already done")
        return
    det.model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    if cfg["smoke"]:          # chosen from the fold's full validation tiles, not from the smoke subset
        fold.val_map = smoke_val_tiles(make_fold(tables, cfg["split"]["fold"], code_to_class), tables)
    record = json.loads((out / "config.json").read_text())
    clear_partial_validation(out)          # a run cut off inside this step: start it again from a clean state
    # The map may be made long after the training, by other code: both states of the code are recorded.
    scoring = git_info()
    log.info(f"map settings {settings['version']} ({settings['source']}, {settings['sha256'][:12]}): extent buffer "
             f"{settings['extent_buffer_m']} m, merge {settings['merge'] or settings['candidates']}")
    scores = evaluate_region(det, cfg, tables, fold, "val", code_to_class, names, device, out, log,
                             threshold=None, settings=settings,
                             provenance={"checkpoint_sha256": record["checkpoint"]["safetensors_sha256"],
                                         "git_sha": record["git"]["sha"], "git_sha_scoring": scoring["sha"]})
    # The merge rule is recorded with the threshold: both were chosen on this validation map, and evaluate.py applies
    # exactly these two, with these map settings, to the held-out area.
    (out / "threshold.json").write_text(json.dumps({
        "threshold": scores["threshold"], "chosen_on": "val", "target": "common", "f1_loc_val": scores["f1_loc"],
        "merge": scores["merge"], "merge_candidates": settings["candidates"], "map_settings": settings,
        "map_settings_sha256": settings["sha256"], "code_at_scoring": scoring,
        "scored": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    log.info(f"threshold {scores['threshold']:.4f} and merge {rule_name(scores['merge'])} frozen → {out}")
