"""Block bootstrap of tile-level detection scores: how much would a score change on another sample of the area?

What is resampled. The evaluation units are blocks of `block_tiles` × `block_tiles` non-overlapping tiles
(`tile_blocks`; 1 = single tiles). A crown cut by a tile edge has boxes on neighbouring tiles, and neighbouring trees
share soil, light and species, so the errors of neighbouring tiles are correlated: resampling single tiles gives an
interval that is too narrow. A block keeps most of that correlation inside one unit. Blocks are drawn with
replacement within each area (`strata_weights`), so every sample holds as many blocks of each area as the split.

What is recomputed. The matching of predictions to reference boxes is done once, on all tiles (match_files.py). A
bootstrap sample repeats the predictions and the reference boxes of each drawn block as often as it was drawn, and
the scores are those of metrics.py on that sample: AP from the pooled predictions, and precision, recall and F1 at a
score threshold that was fixed beforehand on validation tiles. With every block drawn once, they are the scores of
the whole split (tested against `average_precision` and `prf_at`).

What the interval covers: the choice of evaluation blocks within the scored area(s), for the trained weights and
the fixed threshold. It does not cover other areas, training randomness (reported next to it as the spread between
seeds), or errors of the reference. The same draws are used for every model and seed of a fold, so that a
difference between two models is computed sample by sample (`paired_row`): what both models get wrong in a block
cancels.

The conventions (draws as multinomial counts from one seeded generator, the mean over seeds per sample, percentile
intervals) are those of the bootstrap of case studies 2 and 3.2, so the case studies report uncertainty alike.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

METRICS = ("ap", "precision", "recall", "f1")


def tile_blocks(tiles: pd.DataFrame, block_tiles: int) -> np.ndarray:
    """(N,) int64: the block of each tile, numbered 0..n_blocks−1. Tiles (`aoi`, `left`, `top`, `side_m`; corners in
    m) are grouped in squares of `block_tiles` × `block_tiles` tile sides, on a grid that starts at the smallest
    `left` and the largest `top` of each area: a block never spans two areas, and blocks at the far edges can hold
    fewer tiles. With `block_tiles` = 1 every tile is its own block."""
    if block_tiles < 1:
        raise ValueError(f"block_tiles {block_tiles}: at least 1")
    if block_tiles == 1:
        return np.arange(len(tiles), dtype=np.int64)
    keys = np.empty((len(tiles), 3), np.int64)
    for k, (_, part) in enumerate(tiles.reset_index(drop=True).groupby("aoi", sort=True)):
        size = block_tiles * float(part.side_m.median())
        # 1e-6 of a block keeps a tile that lies exactly on a block line from falling back by float rounding
        keys[part.index, 0] = k
        keys[part.index, 1] = np.floor((part.left - part.left.min()) / size + 1e-6)
        keys[part.index, 2] = np.floor((part.top.max() - part.top) / size + 1e-6)
    return np.unique(keys, axis=0, return_inverse=True)[1].ravel().astype(np.int64)


def block_strata(tiles: pd.DataFrame, blocks: np.ndarray) -> np.ndarray:
    """(n_blocks,) the area of each block of `tile_blocks`."""
    return pd.Series(tiles.aoi.to_numpy()).groupby(blocks).first().to_numpy()


def strata_weights(strata: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_units) int64: how often each unit is drawn in each bootstrap sample. Within each stratum (the
    values of `strata`, in sorted order) as many units are drawn with replacement as it holds, which is a multinomial
    draw with equal probabilities. The same generator seed and strata give the same draws, so models scored on the
    same units are compared sample by sample."""
    strata = np.asarray(strata)
    weights = np.zeros((n_boot, len(strata)), np.int64)
    for value in np.unique(strata):
        members = np.flatnonzero(strata == value)
        weights[:, members] = rng.multinomial(len(members), np.full(len(members), 1.0 / len(members)), size=n_boot)
    return weights


def area_number(area) -> int:
    """A whole number for an area name, for seeding: its digits ("aoi7" → 7), or a checksum of a name without any."""
    digits = "".join(ch for ch in str(area) if ch.isdigit())
    return int(digits) if digits else zlib.crc32(str(area).encode())


def area_weights(strata: np.ndarray, n_boot: int, seed: int, split_index: int, block_tiles: int) -> np.ndarray:
    """`strata_weights` with one generator per area, seeded by (seed, area, split, block size) and not by the fold.
    The validation tiles of an area are the same in every fold that trains on it. With these seeds they also get
    the same draws in each of those folds, so the mean of the folds keeps the noise the folds share; drawn fold by
    fold, that noise averaged away and the interval of the mean came out too narrow (up to √3). A held-out area is
    the only area of its fold: its draws are those of a generator seeded with the area number."""
    strata = np.asarray(strata)
    weights = np.zeros((n_boot, len(strata)), np.int64)
    for area in np.unique(strata):
        members = np.flatnonzero(strata == area)
        rng = np.random.default_rng([seed, area_number(area), split_index, block_tiles])
        weights[:, members] = strata_weights(strata[members], n_boot, rng)
    return weights


@dataclass
class Units:
    """The matches of one run on one split, by evaluation unit. Predictions are sorted by score, highest first (the
    stable order of `metrics.average_precision`)."""
    unit: np.ndarray        # (P,) int64, the unit of each prediction
    hit: np.ndarray         # (P,) bool, true positive (else false positive)
    score: np.ndarray       # (P,) float64
    n_gt: np.ndarray        # (U,) int64, reference boxes per unit


def units_of(tiles: pd.DataFrame, reference: pd.DataFrame, matched: pd.DataFrame, blocks: np.ndarray) -> Units:
    """`Units` from the tables of match_files.py and the block of each tile (`tile_blocks(tiles, …)`)."""
    block_of = pd.Series(blocks, index=tiles.tile_id.to_numpy())
    matched = matched[matched.outcome != "ignored"].sort_values("score", ascending=False, kind="stable")
    n_gt = np.bincount(block_of.loc[reference.tile_id.to_numpy()].to_numpy(), minlength=int(blocks.max()) + 1)
    return Units(block_of.loc[matched.tile_id.to_numpy()].to_numpy(np.int64), (matched.outcome == "tp").to_numpy(),
                 matched.score.to_numpy(float), n_gt.astype(np.int64))


def weighted_ap(hits: np.ndarray, misses: np.ndarray, n_gt: float) -> float:
    """All-point interpolated AP of predictions in score order, each counted `hits[i]` times as a true and
    `misses[i]` times as a false positive, against `n_gt` reference boxes. With ones and zeros this is
    `metrics.average_precision`; a prediction counted w times scores as w copies of it."""
    if n_gt == 0:
        return float("nan")
    if len(hits) == 0:
        return 0.0
    tp, fp = np.cumsum(hits), np.cumsum(misses)
    total = tp + fp
    precision = np.divide(tp, total, out=np.zeros(len(tp)), where=total > 0)     # no prediction drawn yet: no step
    recall, precision = np.r_[0, tp / n_gt, tp[-1] / n_gt], np.r_[1, precision, 0]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def counts_at(units: Units, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(true positives, false positives) per unit among the predictions with a score of at least `threshold`."""
    keep, n = units.score >= threshold, len(units.n_gt)
    return (np.bincount(units.unit[keep & units.hit], minlength=n),
            np.bincount(units.unit[keep & ~units.hit], minlength=n))


def prf(tp, fp, n_gt) -> dict:
    """Precision, recall and F1 from counts (numbers or arrays), with the conventions of `metrics.prf_at`: NaN where
    undefined (no prediction for precision, no reference box for recall and F1)."""
    tp, fp, n_gt = (np.asarray(v, float) for v in (tp, fp, n_gt))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"precision": np.where(tp + fp > 0, tp / (tp + fp), np.nan),
                "recall": np.where(n_gt > 0, tp / n_gt, np.nan),
                "f1": np.where(n_gt > 0, 2 * tp / (tp + fp + n_gt), np.nan)}


def scores(units: Units, threshold: float) -> dict[str, float]:
    """AP, precision, recall and F1 of all units: the scores of the split."""
    tp, fp = counts_at(units, threshold)
    out = {"ap": weighted_ap(units.hit.astype(float), (~units.hit).astype(float), float(units.n_gt.sum()))}
    return out | {k: float(v) for k, v in prf(tp.sum(), fp.sum(), units.n_gt.sum()).items()}


def replicate_ap(units: Units, weights: np.ndarray) -> np.ndarray:
    """(n_boot,) the AP of every bootstrap sample: `weighted_ap` with each prediction counted as often as its unit
    was drawn (tested against it), for all samples at once.

    Recall rises only at a true positive, and the precision there needs two counts: the true positives up to it and
    the false positives ranked before it. Both are sums over the units of (times drawn) × (count of the unit), so
    one matrix product gives them for every sample. The cost no longer grows with the number of false positives,
    and those ranked after the last true positive drop out: they add no recall and only lower the precision."""
    draws = weights.astype(float)
    n_gt = draws @ units.n_gt
    n_units, n_tp = len(units.n_gt), int(units.hit.sum())
    # before[u, k]: false positives of unit u ranked before true positive k. A false positive with r true positives
    # above it lies before the true positives r, r + 1, …
    above, fp_unit = np.cumsum(units.hit)[~units.hit], units.unit[~units.hit]
    counted = above < n_tp
    before = np.bincount(fp_unit[counted] * n_tp + above[counted], minlength=n_units * n_tp)
    before = before.reshape(n_units, n_tp).cumsum(axis=1).astype(float)
    times = draws[:, units.unit[units.hit]]                   # (n_boot, n_tp): how often each true positive counts
    tp = np.cumsum(times, axis=1)
    total = tp + draws @ before
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)     # nothing drawn yet: no step
    precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]       # the envelope of weighted_ap
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n_gt > 0, (times * precision).sum(axis=1) / n_gt, np.nan)


def replicate_scores(units: Units, weights: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
    """The scores of every bootstrap sample: {metric: (n_boot,)}. `weights`: (n_boot, n_units) draws."""
    if weights.shape[1] != len(units.n_gt):
        raise ValueError(f"draws for {weights.shape[1]} units, but the run has {len(units.n_gt)}")
    tp, fp = counts_at(units, threshold)
    return {"ap": replicate_ap(units, weights)} | prf(weights @ tp, weights @ fp, weights @ units.n_gt)


def percentile_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval, e.g. the 2.5th and 97.5th percentiles for 95 %. Samples without a defined
    score (NaN: no reference box drawn) are left out."""
    if not 0 < confidence < 1:
        raise ValueError(f"confidence {confidence}: between 0 and 1")
    values = np.asarray(values, float)
    if np.isnan(values).all():
        return float("nan"), float("nan")
    low, high = np.nanpercentile(values, [50 * (1 - confidence), 50 * (1 + confidence)])
    return float(low), float(high)


def interval_row(estimate: float, values: np.ndarray, confidence: float = 0.95) -> dict:
    """{estimate, ci_low, ci_high, boot_std} of one score: its value on all units and its bootstrap samples."""
    low, high = percentile_interval(values, confidence)
    return {"estimate": float(estimate), "ci_low": low, "ci_high": high, "boot_std": float(np.nanstd(values, ddof=1))}


def paired_row(estimate_a: float, values_a: np.ndarray, estimate_b: float, values_b: np.ndarray,
               confidence: float = 0.95) -> dict:
    """Model A against model B on the same bootstrap samples: {estimate_a, estimate_b, difference (A − B), ci_low,
    ci_high (of the difference per sample), share_a_better (share of the samples in which A scores higher)}."""
    diff = np.asarray(values_a, float) - np.asarray(values_b, float)
    low, high = percentile_interval(diff, confidence)
    defined = ~np.isnan(diff)
    return {"estimate_a": float(estimate_a), "estimate_b": float(estimate_b),
            "difference": float(estimate_a - estimate_b), "ci_low": low, "ci_high": high,
            "share_a_better": float((diff[defined] > 0).mean()) if defined.any() else float("nan")}
