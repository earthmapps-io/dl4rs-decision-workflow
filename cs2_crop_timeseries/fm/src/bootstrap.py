"""Bootstrap intervals for the scores of a split, with spatial blocks of tiles as the resampling unit.

Each bootstrap sample draws the evaluation units (blocks of b x b tiles, or single tiles for b = 1)
with replacement and scores the pooled confusion matrix of the drawn units with the same code as
metrics.csv (metrics.per_class_scores). Pooling confusion matrices, rather than averaging per-unit
scores, keeps macro F1 etc. defined exactly as for the whole split.

Neighbouring pixels, and neighbouring tiles, have correlated errors. Resampling pixels would give
a far too narrow interval; resampling blocks of adjacent tiles keeps most of that correlation
inside a unit, so the interval reflects it.

The class set of the macro averages is fixed to the classes with true pixels in the whole split (as
metrics.summarize). A class missing from a bootstrap sample then scores 0 (per_class_scores
convention); how often this happens is reported.

Confusion matrices are (K+1, K+1), indexed by class id as metrics.confusion_matrix: row 0 is empty,
column 0 counts labelled pixels predicted as no class.
"""
import numpy as np

from metrics import confusion_matrix, per_class_scores

OVERALL_METRICS = ("overall_accuracy", "precision", "recall", "f1_macro", "iou")
PER_CLASS_METRICS = ("precision", "recall", "f1", "iou")


def tile_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """(N, K+1, K+1) int64: the confusion matrix (metrics.confusion_matrix) of each tile.

    y_true, y_pred: (N, H, W) uint8 class ids of N tiles. Summed over tiles, this is the
    confusion matrix of the whole split.
    """
    assert y_true.shape == y_pred.shape, f"shape mismatch {y_true.shape} vs {y_pred.shape}"
    return np.stack([confusion_matrix(t, p, n_classes) for t, p in zip(y_true, y_pred)])


def block_ids(left: np.ndarray, top: np.ndarray, block_tiles: int, tile_size_m: float) -> np.ndarray:
    """(N,) int64 block id of each tile: tiles are grouped in squares of block_tiles x block_tiles.

    left, top: (N,) tile corner coordinates in m (EPSG:32632). The block grid starts at the smallest
    left and top, so blocks at the far edges can hold fewer tiles. Ids are 0..n_blocks-1.
    """
    size = block_tiles * tile_size_m
    col = np.floor((left - left.min()) / size).astype(np.int64)
    row = np.floor((top - top.min()) / size).astype(np.int64)
    return np.unique(np.stack([col, row], axis=1), axis=0, return_inverse=True)[1].ravel()


def block_confusion_matrices(tile_cms: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """(n_blocks, K+1, K+1): the sum of the per-tile confusion matrices of each block.

    tile_cms: (N, K+1, K+1); blocks: (N,) ids 0..n_blocks-1 (block_ids).
    """
    out = np.zeros((blocks.max() + 1, *tile_cms.shape[1:]), dtype=tile_cms.dtype)
    np.add.at(out, blocks, tile_cms)
    return out


def resample_weights(n_units: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_units) int64: how often each unit is drawn in each bootstrap sample.

    Drawing n_units units with replacement is a multinomial draw with equal probabilities, so every
    row sums to n_units. The same rng seed and n_units give the same draws, so models scored on the
    same tiles in the same order can be compared pairwise.
    """
    return rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=n_boot)


def classes_in(cm: np.ndarray) -> np.ndarray:
    """(K,) bool: which class ids 1..K have true pixels in the (K+1, K+1) confusion matrix."""
    return cm[1:].sum(axis=1) > 0


def scores_fixed_classes(cm: np.ndarray, classes: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Overall and per-class scores of a (K+1, K+1) confusion matrix, with the macro averages over
    the fixed (K,) bool mask `classes` of class ids 1..K.

    With `classes` = classes_in(cm), this equals metrics.summarize(cm).
    Returns ({overall metric: value}, {per-class metric: (K,) values, index i = class id i + 1}).
    """
    per = per_class_scores(cm)
    overall = {"overall_accuracy": float(np.trace(cm[1:, 1:]) / cm.sum())}
    for name, col in (("precision", "precision"), ("recall", "recall"), ("f1_macro", "f1"), ("iou", "iou")):
        overall[name] = float(per[col].to_numpy()[classes].mean())
    return overall, {m: per[m].to_numpy() for m in PER_CLASS_METRICS}


def bootstrap_scores(unit_cms: np.ndarray, weights: np.ndarray, classes: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Scores of every bootstrap sample.

    unit_cms: (N, K+1, K+1) confusion matrices of the N units (tiles or blocks); weights: (B, N)
    draws (resample_weights). Returns ({overall metric: (B,)}, {per-class metric: (B, K)}, (B,)
    number of `classes` with no true pixel in that sample).
    """
    n, k1, _ = unit_cms.shape
    assert weights.shape[1] == n, f"weights for {weights.shape[1]} units, but {n} confusion matrices"
    cms = (weights @ unit_cms.reshape(n, -1)).reshape(-1, k1, k1)
    overall = {m: np.empty(len(cms)) for m in OVERALL_METRICS}
    per_class = {m: np.empty((len(cms), k1 - 1)) for m in PER_CLASS_METRICS}
    for b, cm in enumerate(cms):
        o, p = scores_fixed_classes(cm, classes)
        for m in OVERALL_METRICS:
            overall[m][b] = o[m]
        for m in PER_CLASS_METRICS:
            per_class[m][b] = p[m]
    missing = (cms[:, 1:].sum(axis=2)[:, classes] == 0).sum(axis=1)
    return overall, per_class, missing


def seed_mean_scores(unit_cms: list[np.ndarray], weights: np.ndarray, classes: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray],
                                                     dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Scores of a run, averaged over its model seeds: on all units and on every bootstrap sample.

    unit_cms: one (N, K+1, K+1) array per model seed, the same N units in the same order.
    Every seed is scored on the same draws `weights` (B, N), so the mean is taken per sample.
    Returns (overall point {metric: value}, per-class point {metric: (K,)},
             overall bootstrap {metric: (B,)}, per-class bootstrap {metric: (B, K)}).
    """
    points = [scores_fixed_classes(cms.sum(axis=0), classes) for cms in unit_cms]
    boots = [bootstrap_scores(cms, weights, classes) for cms in unit_cms]
    return ({m: float(np.mean([p[0][m] for p in points])) for m in OVERALL_METRICS},
            {m: np.mean([p[1][m] for p in points], axis=0) for m in PER_CLASS_METRICS},
            {m: np.mean([b[0][m] for b in boots], axis=0) for m in OVERALL_METRICS},
            {m: np.mean([b[1][m] for b in boots], axis=0) for m in PER_CLASS_METRICS})


def percentile_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Percentile bootstrap interval along axis 0, e.g. the 2.5th and 97.5th percentiles for 95%."""
    assert 0 < confidence < 1, confidence
    lo, hi = np.percentile(values, [50 * (1 - confidence), 50 * (1 + confidence)], axis=0)
    return lo, hi
