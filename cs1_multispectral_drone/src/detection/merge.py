"""From per-tile detections to one box per tree on the map (map coordinates: the local metres of the dataset).

Boxes are axis-aligned [x0, y0, x1, y1]. Pixel boxes have y pointing down, world boxes y pointing up; the conversion
is `geometry.boxes_px_to_world`.

Merge rules (`merge_detections`, one switch, per area):
- `none`: every raw box is a tree (the size of the duplicate problem; a floor, never chosen);
- `m5cl`: boxes of different windows whose IoU, clipped to the area the two windows share, is >= tau are one tree;
  at most one box per window per tree; the box is the union of the confident members (`merge_m5cl`);
- `core_m5cl`: only boxes centred in their window's core (`core_mask`, flag `in_core` of the raw detections), then
  M5CL;
- `nmm_ios`: greedy non-maximum merging on intersection over the smaller box (our reading of SAHI's default
  GREEDYNMM / IOS): union box, highest score, not transitive;
- `nms_iou`: greedy non-maximum suppression on IoU.
Thin edge slivers (flag `sliver`) are dropped by every rule. A raw row that a rule drops has merged row -1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

BOX = ["x0", "y0", "x1", "y1"]
RULE_PARAMETERS = {"none": (), "m5cl": ("tau", "box_score_frac"), "core_m5cl": ("tau", "box_score_frac"),
                   "nmm_ios": ("thr",), "nms_iou": ("thr",)}


def drop_edge_slivers(boxes_px: np.ndarray, width: int, height: int, min_side: float = 16,
                      touch: float = 2.0) -> np.ndarray:
    """Keep-mask that removes thin boxes (narrow side < `min_side` px) touching a tile edge.

    A sliver of a cut crown overlaps the whole crown's box too little to be merged with it, and with 50 %-overlap
    tiles every such crown is seen with more context by a neighbouring tile."""
    b = np.asarray(boxes_px, float).reshape(-1, 4)
    at_edge = (b[:, 0] <= touch) | (b[:, 1] <= touch) | (b[:, 2] >= width - touch) | (b[:, 3] >= height - touch)
    narrow = np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) < min_side
    return ~(at_edge & narrow)


def touches_edge(boxes_px: np.ndarray, width: int, height: int, touch: float = 2.0) -> np.ndarray:
    """(N,) bool: the pixel box reaches within `touch` px of an edge of its width × height window."""
    b = np.asarray(boxes_px, float).reshape(-1, 4)
    return (b[:, 0] <= touch) | (b[:, 1] <= touch) | (b[:, 2] >= width - touch) | (b[:, 3] >= height - touch)


def core_mask(boxes_px: np.ndarray, width: int, height: int, stride_px: float, delta_px: float,
              open_sides: np.ndarray | None = None) -> np.ndarray:
    """(N,) bool: the box centre lies in the window's core, the central stride × stride square (pixels
    [(T - stride) / 2, (T + stride) / 2) on each axis) widened by `delta_px` on every side.

    With delta 0 the cores of a lattice of stride `stride_px` partition the plane (half-open intervals). `open_sides`
    (4,) bool, in the order left, right, top, bottom (top = row 0): the window has no neighbour on that side, so its
    core reaches the window edge there (and beyond: a centre outside the window cannot occur)."""
    b = np.asarray(boxes_px, float).reshape(-1, 4)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    left, right, top, bottom = np.zeros(4, bool) if open_sides is None else np.asarray(open_sides, bool)
    x0 = -np.inf if left else (width - stride_px) / 2 - delta_px
    x1 = np.inf if right else (width + stride_px) / 2 + delta_px
    y0 = -np.inf if top else (height - stride_px) / 2 - delta_px
    y1 = np.inf if bottom else (height + stride_px) / 2 + delta_px
    return (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)


def clipped_pair_iou(boxes: np.ndarray, tiles: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """IoU of boxes i and j after clipping both to the area their two tiles share (vectorised over pairs)."""
    shared = np.c_[np.maximum(tiles[i, :2], tiles[j, :2]), np.minimum(tiles[i, 2:], tiles[j, 2:])]
    a = np.c_[np.maximum(boxes[i, :2], shared[:, :2]), np.minimum(boxes[i, 2:], shared[:, 2:])]
    b = np.c_[np.maximum(boxes[j, :2], shared[:, :2]), np.minimum(boxes[j, 2:], shared[:, 2:])]
    wa, ha, wb, hb = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    valid = (wa > 0) & (ha > 0) & (wb > 0) & (hb > 0)
    return np.where(valid, iw * ih / np.maximum(wa * ha + wb * hb - iw * ih, 1e-12), 0.0)


def merge_m5cl(preds: pd.DataFrame, tile_bounds: dict, tau: float = 0.3, box_score_frac: float = 0.5,
               return_clusters: bool = False):
    """Merge the detections of one tree seen by several overlapping tiles (M5CL).

    Two predictions from different tiles are the same tree if their boxes, clipped to the area the two tiles share,
    overlap with IoU >= tau. Clusters hold at most one prediction per tile, so two neighbouring trees seen by the
    same tiles are never fused, and the two halves of a crown cut by a tile edge, which share no tile area, are
    joined through a tile that sees more of it.
    Pairs are joined from the most confident on (the lower score of the pair, then the IoU). A detector that returns
    every query gives each tile many low-score boxes beside its real detections; joined by IoU alone, such a box
    can take its tile's place in a cluster, and the real detection of that tile then stays behind as a second tree.
    A cluster becomes the highest score, the score-weighted majority class, and the union box of its confident
    members (score >= `box_score_frac` × the highest): the union restores a crown that no tile sees whole, and the
    low-score members, which are absorbed, do not stretch it.
    `preds`: x0, y0, x1, y1, score, label, tile_id. `tile_bounds`: tile_id → (left, bottom, right, top).
    With `return_clusters`, also returns for every input row the index of its merged row (provenance).
    Deterministic: the rows are first put in a canonical order (window position, then box, score and label), and
    pairs of equal confidence and IoU are joined in that order; shuffled rows or renamed windows give the same
    merged set, in the same order."""
    if preds.empty:
        empty = preds.assign(n_members=[])
        return (empty, np.zeros(0, int)) if return_clusters else empty
    canonical = canonical_order(preds, tile_bounds)
    p = preds.iloc[canonical].reset_index(drop=True)
    boxes = p[["x0", "y0", "x1", "y1"]].to_numpy(float)
    tile_ids, scores = p.tile_id.to_numpy(), p.score.to_numpy(float)
    tiles = np.array([tile_bounds[t] for t in tile_ids], float)
    geoms = shapely.box(*boxes.T)
    i, j = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    pairs = (i < j) & (tile_ids[i] != tile_ids[j])
    i, j = i[pairs], j[pairs]
    iou = clipped_pair_iou(boxes, tiles, i, j)
    i, j, iou = i[iou >= tau], j[iou >= tau], iou[iou >= tau]
    order = np.lexsort((j, i, -iou, -np.minimum(scores[i], scores[j])))      # the last key sorts first
    parent = np.arange(len(p))
    members = [{t} for t in tile_ids]

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for a, b in zip(i[order], j[order]):
        ra, rb = root(a), root(b)
        if ra != rb and not (members[ra] & members[rb]):     # at most one prediction per tile per tree
            parent[rb] = ra
            members[ra] |= members[rb]
    p["cluster"] = [root(k) for k in range(len(p))]
    confident = p[p.score >= box_score_frac * p.groupby("cluster").score.transform("max")]
    merged = confident.groupby("cluster").agg(x0=("x0", "min"), y0=("y0", "min"), x1=("x1", "max"), y1=("y1", "max"))
    merged = merged.join(p.groupby("cluster").agg(score=("score", "max"), n_members=("score", "size")))
    votes = p.groupby(["cluster", "label"]).score.sum().reset_index()
    merged["label"] = votes.loc[votes.groupby("cluster").score.idxmax()].set_index("cluster").label.astype(int)
    if return_clusters:
        clusters = np.empty(len(p), int)
        clusters[canonical] = np.searchsorted(merged.index.to_numpy(), p.cluster.to_numpy())    # input row order
        return merged.reset_index(drop=True), clusters
    return merged.reset_index(drop=True)


def canonical_order(preds: pd.DataFrame, tile_bounds: dict) -> np.ndarray:
    """Row order by window position (left, bottom), then box, score, label and window name: the same for any order
    of the input rows and any naming of the windows (the name only separates windows at the same position)."""
    win = np.array([tile_bounds[t][:2] for t in preds.tile_id], float).reshape(-1, 2)
    names = pd.factorize(preds.tile_id.astype(str).to_numpy(), sort=True)[0]
    keys = [names, preds.label.to_numpy(), preds.score.to_numpy(float), *(preds[c].to_numpy(float) for c in BOX[::-1]),
            win[:, 1], win[:, 0]]
    return np.lexsort(keys)                                                    # the last key sorts first


def box_pairs(boxes: np.ndarray, metric: str, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Pairs i < j of intersecting boxes whose IoU (`iou`) or intersection over the smaller area (`ios`) is >= thr."""
    geoms = shapely.box(*boxes.T)
    i, j = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    i, j = i[i < j], j[i < j]
    iw = np.clip(np.minimum(boxes[i, 2], boxes[j, 2]) - np.maximum(boxes[i, 0], boxes[j, 0]), 0, None)
    ih = np.clip(np.minimum(boxes[i, 3], boxes[j, 3]) - np.maximum(boxes[i, 1], boxes[j, 1]), 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    denominator = area[i] + area[j] - iw * ih if metric == "iou" else np.minimum(area[i], area[j])
    value = iw * ih / np.maximum(denominator, 1e-12)
    return i[value >= thr], j[value >= thr]


def greedy_owner(scores: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Greedy by decreasing score (ties: row order): a box not yet taken becomes a keeper and takes every box not
    yet taken that it pairs with (not transitive). Returns, per box, the row of its keeper."""
    n = len(scores)
    a, b = np.r_[i, j], np.r_[j, i]
    by = np.argsort(a, kind="stable")
    a, b = a[by], b[by]
    starts = np.searchsorted(a, np.arange(n + 1))
    owner = np.full(n, -1)
    for k in np.argsort(-scores, kind="stable"):
        if owner[k] >= 0:
            continue
        owner[k] = k
        partners = b[starts[k]:starts[k + 1]]
        owner[partners[owner[partners] < 0]] = k
    return owner


def merge_greedy(preds: pd.DataFrame, tile_bounds: dict, metric: str, thr: float, union: bool):
    """Greedy NMS (`union=False`: the keeper's box) or greedy NMM (`union=True`: the union of the keeper and the
    boxes it takes), class-agnostic, on IoU or IOS. Score and class are the keeper's. Returns the merged rows and,
    for every input row, its merged row."""
    canonical = canonical_order(preds, tile_bounds)
    p = preds.iloc[canonical].reset_index(drop=True)
    boxes = p[BOX].to_numpy(float)
    owner = greedy_owner(p.score.to_numpy(float), *box_pairs(boxes, metric, thr))
    p["cluster"] = owner
    keepers = p[p.index == p.cluster].set_index("cluster")[["score", "label"]]
    shape = p.groupby("cluster").agg(x0=("x0", "min"), y0=("y0", "min"), x1=("x1", "max"), y1=("y1", "max"),
                                     n_members=("score", "size"))
    if not union:
        shape[BOX] = p.loc[shape.index, BOX].to_numpy()
    merged = shape.join(keepers)[[*BOX, "score", "label", "n_members"]]
    clusters = np.empty(len(p), int)
    clusters[canonical] = np.searchsorted(merged.index.to_numpy(), owner)
    return merged.reset_index(drop=True), clusters


def check_rule(rule: dict) -> None:
    """Refuse an unknown merge method, a missing parameter or an unknown one: no silent defaults."""
    method = rule.get("method")
    if method not in RULE_PARAMETERS:
        raise ValueError(f"merge method {method!r}: one of {sorted(RULE_PARAMETERS)}")
    missing = [k for k in RULE_PARAMETERS[method] if k not in rule]
    unknown = sorted(set(rule) - {"method", *RULE_PARAMETERS[method]})
    if missing or unknown:
        raise ValueError(f"merge {method}: missing parameter(s) {missing}, unknown parameter(s) {unknown}")


def rule_name(rule: dict) -> str:
    """A short, stable name of a rule, e.g. `core_m5cl_tau0.5_bsf0.5` (tables, file names, logs)."""
    short = {"tau": "tau", "box_score_frac": "bsf", "thr": "thr"}
    return "_".join([rule["method"], *(f"{short[k]}{rule[k]:g}" for k in RULE_PARAMETERS[rule["method"]])])


def rule_input(raw: pd.DataFrame, rule: dict) -> np.ndarray:
    """(N,) bool: the raw rows a rule merges. Thin edge slivers never; core rules only boxes centred in the core."""
    keep = ~raw.sliver.to_numpy(bool) if "sliver" in raw else np.ones(len(raw), bool)
    if rule["method"].startswith("core_"):
        if "in_core" not in raw:
            raise ValueError(f"merge {rule['method']} needs the raw detections' in_core flag (map_eval.infer_tiles)")
        keep &= raw.in_core.to_numpy(bool)
    return keep


def merge_area(part: pd.DataFrame, tile_bounds: dict, rule: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """The rule on the detections of one area (all kept by `rule_input`)."""
    method = rule["method"]
    if method == "none":                       # every box a tree, in the canonical order like the other rules
        canonical = canonical_order(part, tile_bounds)
        clusters = np.empty(len(part), int)
        clusters[canonical] = np.arange(len(part))
        return part.iloc[canonical][[*BOX, "score", "label"]].assign(n_members=1).reset_index(drop=True), clusters
    if method in ("m5cl", "core_m5cl"):
        return merge_m5cl(part, tile_bounds, rule["tau"], rule["box_score_frac"], return_clusters=True)
    metric, union = {"nmm_ios": ("ios", True), "nms_iou": ("iou", False)}[method]
    return merge_greedy(part, tile_bounds, metric, rule["thr"], union)


def merge_detections(raw: pd.DataFrame, tile_bounds: dict, rule: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """One prediction per tree with the merge `rule` ({method, its parameters}; see the module text), per area
    (windows of different areas never overlap). Returns the merged rows (x0, y0, x1, y1, score, label, n_members,
    n_windows, aoi; row = `det_id`) and, for every raw row, its merged row (-1: dropped by the rule)."""
    check_rule(rule)
    raw = raw.reset_index(drop=True)
    keep = rule_input(raw, rule)
    member_of, merged, offset = np.full(len(raw), -1), [], 0
    for aoi, part in raw[keep].groupby("aoi", sort=True):
        m, clusters = merge_area(part, tile_bounds, rule)
        windows = pd.Series(part.tile_id.to_numpy()).groupby(clusters).nunique()
        merged.append(m.assign(n_windows=windows.reindex(range(len(m))).to_numpy(), aoi=aoi))
        member_of[part.index.to_numpy()] = clusters + offset
        offset += len(m)
    if not merged:
        dtypes = {**dict.fromkeys([*BOX, "score"], float), **dict.fromkeys(["label", "n_members", "n_windows"], int)}
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in dtypes.items()}).assign(aoi=pd.Series(dtype=object)), \
            member_of
    return pd.concat(merged, ignore_index=True)[[*BOX, "score", "label", "n_members", "n_windows", "aoi"]], member_of
