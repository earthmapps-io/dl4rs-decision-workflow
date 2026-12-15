"""Matching predictions to trees, and the scores computed from one match. The one place for both, at tile and map
level.

Matching is class-agnostic, one-to-one and greedy by decreasing score (COCO style), by one of two rules chosen in the
config (`match`): centre distance within a tolerance that grows with the crown, or with the smaller of prediction and
crown (`tolerance`, `match_centres`), or box IoU (`match_iou`). An unmatched prediction lying mostly in an ignore region is neither TP nor FP; ignore records are
never misses. Class scores are derived from that single match, so a wrong-class prediction on a tree is a
class error — never a second match to a neighbour.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import shapely

BOX = ["x0", "y0", "x1", "y1"]
IOU_CHUNK = 4096        # predictions per block of the pairwise IoU (memory: block × trees × 8 bytes)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of (N, 4) and (M, 4) boxes."""
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return ix * iy / np.maximum(area_a[:, None] + area_b[None, :] - ix * iy, 1e-12)


def match_iou(pred_boxes: np.ndarray, scores: np.ndarray, gt_boxes: np.ndarray, iou_thr: float,
              is_ignored: Callable[[np.ndarray], np.ndarray]):
    """Greedy one-to-one IoU matching. Returns (order, outcome, gt_index): `order` sorts predictions by decreasing
    score; `outcome` ∈ {tp, fp, ignored}; `gt_index` is the matched GT row or −1."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    boxes = np.asarray(pred_boxes, float).reshape(-1, 4)[order]
    outcome, gt_index = np.full(len(boxes), "fp", dtype=object), np.full(len(boxes), -1)
    if len(boxes) and len(gt_boxes):
        gt = np.asarray(gt_boxes, float).reshape(-1, 4)
        used = np.zeros(len(gt), bool)
        for start in range(0, len(boxes), IOU_CHUNK):       # a map has over a million predictions at a low score floor
            iou = box_iou(boxes[start:start + IOU_CHUNK], gt)
            for row, k in enumerate(range(start, start + len(iou))):
                candidates = np.where(~used & (iou[row] >= iou_thr))[0]
                if len(candidates):
                    g = candidates[np.argmax(iou[row, candidates])]
                    used[g], outcome[k], gt_index[k] = True, "tp", g
    free = np.where(outcome == "fp")[0]
    if len(free):
        outcome[free[np.asarray(is_ignored(boxes[free]), bool)]] = "ignored"
    return order, outcome, gt_index


def inside_geometries(geoms: list, min_fraction: float = 0.5) -> Callable[[np.ndarray], np.ndarray]:
    """is_ignored function for world boxes: at least `min_fraction` of the box lies in the union of `geoms`."""
    region = shapely.union_all(geoms) if len(geoms) else shapely.Polygon()

    def is_ignored(boxes: np.ndarray) -> np.ndarray:
        if region.is_empty:
            return np.zeros(len(boxes), bool)
        b = shapely.box(*boxes.T)
        return shapely.area(shapely.intersection(b, region)) / np.maximum(shapely.area(b), 1e-12) >= min_fraction
    return is_ignored


def box_diameter(boxes: np.ndarray) -> np.ndarray:
    """Geometric mean of the box sides (same unit as the boxes)."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.sqrt(np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None))


def tolerance(pred_diameter: np.ndarray, gt_diameter: np.ndarray, rule: dict) -> np.ndarray:
    """(n predictions, n trees) centre-distance tolerance: `frac` × a size, never below `min_m`.

    `size: tree` takes the size of the tree. `size: smaller` takes the smaller of prediction and tree: a small box
    sitting on a small neighbour can then no longer be credited to a large tree whose crown reaches over it, and a
    large box still has to be centred on a small tree to match it."""
    if rule["size"] not in ("smaller", "tree"):      # no default: a config must say which, never fall back silently
        raise ValueError(f"matching.size must be 'smaller' or 'tree', got {rule['size']!r}")
    p, g = np.asarray(pred_diameter, float)[:, None], np.asarray(gt_diameter, float)[None, :]
    size = np.minimum(p, g) if rule["size"] == "smaller" else np.broadcast_to(g, (p.shape[0], g.shape[1]))
    return np.maximum(rule["min_m"], rule["frac"] * size)


def match_centres(pred_boxes: np.ndarray, scores: np.ndarray, gt_boxes: np.ndarray, tol: np.ndarray,
                  is_ignored: Callable[[np.ndarray], np.ndarray]):
    """Greedy one-to-one centre-distance matching by decreasing score; `tol` is (n predictions, n trees), in the
    order of `pred_boxes`. Same return as `match_iou`: (order, outcome ∈ {tp, fp, ignored}, gt_index)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    boxes = np.asarray(pred_boxes, float).reshape(-1, 4)[order]
    outcome, gt_index = np.full(len(boxes), "fp", dtype=object), np.full(len(boxes), -1)
    gt = np.asarray(gt_boxes, float).reshape(-1, 4)
    if len(boxes) and len(gt):
        tol = np.asarray(tol, float).reshape(len(boxes), len(gt))[order]
        pc = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
        gc = np.c_[(gt[:, 0] + gt[:, 2]) / 2, (gt[:, 1] + gt[:, 3]) / 2]
        used = np.zeros(len(gt), bool)
        for k in range(len(boxes)):
            d = np.hypot(gc[:, 0] - pc[k, 0], gc[:, 1] - pc[k, 1])
            candidates = np.where(~used & (d <= tol[k]))[0]
            if len(candidates):
                g = candidates[np.argmin(d[candidates])]
                used[g], outcome[k], gt_index[k] = True, "tp", g
    free = np.where(outcome == "fp")[0]
    if len(free):
        outcome[free[np.asarray(is_ignored(boxes[free]), bool)]] = "ignored"
    return order, outcome, gt_index


def match(pred_boxes, scores, gt_boxes, gt_diameter, is_ignored, cfg: dict):
    """Dispatch on the configured matching rule; boxes and diameters in the same unit (metres at map level)."""
    m = cfg["matching"]
    if m["rule"] == "centre":
        return match_centres(pred_boxes, scores, gt_boxes, tolerance(box_diameter(pred_boxes), gt_diameter, m),
                             is_ignored)
    if m["rule"] == "iou":
        return match_iou(pred_boxes, scores, gt_boxes, m["iou"], is_ignored)
    raise ValueError(f"unknown matching rule {m['rule']}")


def matched_frame(preds: pd.DataFrame, order, outcome, gt_index) -> pd.DataFrame:
    return preds.iloc[order].reset_index(drop=True).assign(outcome=outcome, gt_index=gt_index)


def drop_unmatched_outside(matched: pd.DataFrame, region) -> pd.DataFrame:
    """Drop false positives centred outside the scoring region, after matching: a tree whose centroid is inside the
    region may be found by a box centred just outside it, and that hit must count."""
    if matched.empty:
        return matched
    cx, cy = ((matched.x0 + matched.x1) / 2).to_numpy(), ((matched.y0 + matched.y1) / 2).to_numpy()
    return matched[(matched.outcome != "fp") | shapely.contains_xy(region, cx, cy)].reset_index(drop=True)


def per_class_from_agnostic(matched: pd.DataFrame, gt: pd.DataFrame, cls: int) -> pd.DataFrame:
    """Predictions labelled `cls`, re-scored: TP only if the tree they matched has class `cls`."""
    m = matched[matched.label == cls].copy()
    gt_labels = gt.label.to_numpy()
    if len(gt_labels):
        correct = (m.outcome == "tp") & (gt_labels[np.clip(m.gt_index.to_numpy(), 0, None)] == cls)
    else:
        correct = np.zeros(len(m), bool)
    m["outcome"] = np.where(m.outcome == "ignored", "ignored", np.where(correct, "tp", "fp"))
    return m


def average_precision(matched: pd.DataFrame, n_gt: int) -> float:
    """All-point interpolated AP. Sorts by score itself: callers may concatenate per-tile matches."""
    if n_gt == 0:
        return float("nan")
    m = matched[matched.outcome != "ignored"].sort_values("score", ascending=False, kind="stable")
    if len(m) == 0:
        return 0.0
    tp = np.cumsum(m.outcome.to_numpy() == "tp")
    fp = np.cumsum(m.outcome.to_numpy() == "fp")
    recall, precision = np.r_[0, tp / n_gt, tp[-1] / n_gt], np.r_[1, tp / (tp + fp), 0]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def prf_at(matched: pd.DataFrame, n_gt: int, threshold: float) -> dict:
    """Precision, recall and F1 at a score threshold. Undefined values are NaN, not 0, so that a class without
    trees never looks like a measured zero. With trees and no prediction above the threshold, precision is undefined
    but F1 = 2 TP / (2 TP + FP + FN) is a measured 0: every tree was missed, and an average over folds must count it."""
    m = matched[(matched.score >= threshold) & (matched.outcome != "ignored")]
    tp, fp = int((m.outcome == "tp").sum()), int((m.outcome == "fp").sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / n_gt if n_gt else float("nan")
    f1 = 2 * tp / (tp + fp + n_gt) if n_gt else float("nan")      # FN = n_gt − TP
    return {"tp": tp, "fp": fp, "fn": n_gt - tp, "precision": precision, "recall": recall, "f1": f1}


def detection_scores(matched: pd.DataFrame, gt: pd.DataFrame, names: list[str], threshold: float) -> dict:
    """AP, and precision / recall / F1 at `threshold`: class-agnostic (keys `*_loc`) and per class (`*_<class>`),
    every class scored from the one class-agnostic match."""
    scores = {"n_gt": len(gt), "ap_loc": average_precision(matched, len(gt))}
    scores |= {f"{k}_loc": v for k, v in prf_at(matched, len(gt), threshold).items()}
    for c, name in enumerate(names, 1):
        k, n = name.lower(), int((gt.label == c).sum())
        per_class = per_class_from_agnostic(matched, gt, c)
        prf = prf_at(per_class, n, threshold)
        scores |= {f"support_{k}": n, f"ap_{k}": average_precision(per_class, n), f"precision_{k}": prf["precision"],
                   f"recall_{k}": prf["recall"], f"f1_{k}": prf["f1"]}
    return scores


def best_threshold(matched: pd.DataFrame, n_gt: int) -> float:
    """Score threshold with the highest F1 (validation only): among the scores of the predictions, the lowest one
    that reaches the highest F1 of `prf_at`. Counted from sorted scores, because tile-level validation holds several
    hundred thousand predictions and one pass of `prf_at` per candidate would take hours."""
    scores, outcome = matched.score.to_numpy(), matched.outcome.to_numpy()
    candidates = np.unique(scores)
    if len(candidates) == 0 or n_gt == 0:
        return 0.5
    tp_scores, fp_scores = np.sort(scores[outcome == "tp"]), np.sort(scores[outcome == "fp"])
    tp = len(tp_scores) - np.searchsorted(tp_scores, candidates, side="left")      # TP with score >= candidate
    fp = len(fp_scores) - np.searchsorted(fp_scores, candidates, side="left")
    return float(candidates[int(np.argmax(2 * tp / (tp + fp + n_gt)))])
