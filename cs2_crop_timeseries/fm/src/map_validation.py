"""Map validation by stratified random sampling, with the map classes as strata (Olofsson et al. 2014).

Sampling design: how many pixels to sample (sample_size), how to divide them over the map
classes (allocate) and which pixels to take (stratified_sample). The unit is one 10 m pixel.

Estimation: the sample counts n_ij (map class i, reference class j) become estimated area
proportions p_ij = W_i n_ij / n_i+ (W_i: share of the frame mapped as i), from which overall
accuracy, precision (user's accuracy), recall (producer's accuracy) and F1 follow
(accuracy_estimates). Standard errors: the formulas of Olofsson et al. (2014) for overall accuracy,
precision and recall (olofsson_standard_errors); F1 has no such formula and gets a bootstrap within
the strata (bootstrap_estimates).

Everything is indexed by class id 0..K (classes.py), as metrics.confusion_matrix but with the map
as rows: stratum (row) 0 holds the frame pixels to which the map gives no class (background or
no-data), and reference column 0 stays empty, as the frame holds labelled pixels only. A class with
no map pixels in the frame is an empty stratum: weight 0, nothing sampled.
"""
import math

import numpy as np


def sample_size(weights: np.ndarray, user_accuracies: np.ndarray, target_se: float) -> int:
    """n = (sum_i W_i S_i / S(O))^2, S_i = sqrt(U_i (1 - U_i)), rounded up: the stratified sample size
    for which overall accuracy gets the standard error `target_se` (Olofsson et al. 2014, Eq. 13;
    Cochran 1977, Eq. 5.25, without the finite-population term, as the frame has millions of pixels).

    weights: (K+1,) area share W_i of each stratum; user_accuracies: (K+1,) anticipated U_i in [0, 1].
    """
    w, u = np.asarray(weights, dtype=np.float64), np.asarray(user_accuracies, dtype=np.float64)
    assert w.shape == u.shape and abs(w.sum() - 1) < 1e-9 and ((u >= 0) & (u <= 1)).all(), (w, u)
    assert 0 < target_se < 1, target_se
    return math.ceil((np.sum(w * np.sqrt(u * (1 - u))) / target_se) ** 2)


def allocate(n_total: int, n_pixels: np.ndarray, minimum: int) -> np.ndarray:
    """(K+1,) sample size per stratum, as Olofsson et al. (2014, Section 5.1.2): every stratum whose
    area share of n_total is below `minimum` (a rare class) gets `minimum`, and the rest of n_total
    is divided over the other strata in proportion to their area. Never more than a stratum has (an
    empty stratum gets 0). The total exceeds n_total only if the minimums alone do.

    n_pixels: (K+1,) number of pixels per stratum (map class id 0..K) in the sampling frame.
    """
    n_pixels = np.asarray(n_pixels, dtype=np.int64)
    rare = np.zeros(len(n_pixels), dtype=bool)
    while True:                       # a stratum moved to the minimum leaves less for the others
        common = (n_pixels > 0) & ~rare
        rest = max(n_total - np.minimum(minimum, n_pixels)[rare].sum(), 0)
        share = np.zeros(len(n_pixels))
        share[common] = rest * n_pixels[common] / n_pixels[common].sum() if common.any() else 0
        newly = common & (share < minimum)
        if not newly.any():
            break
        rare |= newly
    n = np.where(rare, minimum, np.round(share)).astype(np.int64)
    return np.minimum(n, n_pixels)


def anticipated_se(weights: np.ndarray, user_accuracies: np.ndarray, n_per_stratum: np.ndarray,
                   n_pixels: np.ndarray) -> float:
    """Standard error of overall accuracy that an allocation is expected to give: Olofsson et al.
    (2014) Eq. 5, sqrt(sum_i W_i^2 U_i (1 - U_i) / (n_i - 1)), with the anticipated U_i. A stratum
    sampled whole (n_i = N_i) has no sampling error."""
    w, u = np.asarray(weights, dtype=np.float64), np.asarray(user_accuracies, dtype=np.float64)
    n, big_n = np.asarray(n_per_stratum), np.asarray(n_pixels)
    sampled = (w > 0) & (n < big_n)
    assert (n[sampled] > 1).all(), "every stratum with weight needs more than one sampled pixel"
    return float(np.sqrt(np.sum(w[sampled] ** 2 * u[sampled] * (1 - u[sampled]) / (n[sampled] - 1))))


def plan_sample(n_pixels: np.ndarray, user_accuracies: np.ndarray, target_se: float,
                minimum: int) -> tuple[int, np.ndarray]:
    """(n, n per stratum): start from sample_size (Eq. 13, which assumes the best allocation) and raise n
    by 1 % until the allocation (allocate, with `minimum` per rare class) reaches `target_se` in
    anticipated_se, as Olofsson et al. (2014, Section 5.1.2) iterate the allocation."""
    n_pixels = np.asarray(n_pixels, dtype=np.int64)
    weights = n_pixels / n_pixels.sum()
    n = sample_size(weights, user_accuracies, target_se)
    while True:
        n_h = allocate(n, n_pixels, minimum)
        if anticipated_se(weights, user_accuracies, n_h, n_pixels) <= target_se or (n_h == n_pixels).all():
            return n, n_h
        n = math.ceil(n * 1.01)


def stratified_sample(strata: np.ndarray, n_per_stratum: np.ndarray,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple random sample without replacement within each stratum.

    strata: (H, W) stratum id per pixel (0..K); any other value is outside the sampling frame.
    n_per_stratum: (K+1,) pixels to draw per stratum (allocate).
    Returns (rows, cols, stratum) of the sampled pixels, stratum by stratum.
    """
    flat = strata.ravel()
    picked = []
    for h, n_h in enumerate(n_per_stratum):
        members = np.flatnonzero(flat == h)
        assert n_h <= len(members), f"stratum {h}: {n_h} to sample, {len(members)} pixels"
        picked.append(rng.choice(members, size=int(n_h), replace=False))
    idx = np.concatenate(picked)
    rows, cols = np.unravel_index(idx, strata.shape)
    return rows, cols, flat[idx].astype(np.int64)


def error_matrix_counts(map_class: np.ndarray, reference_class: np.ndarray, n_classes: int) -> np.ndarray:
    """(K+1, K+1) sample counts n_ij by class id: rows = map class (0 = no class), columns = reference.

    map_class: (n,) ids 0..K; reference_class: (n,) ids 1..K (the frame holds labelled pixels only).
    """
    k = n_classes
    m, r = np.asarray(map_class, dtype=np.int64), np.asarray(reference_class, dtype=np.int64)
    assert ((m >= 0) & (m <= k)).all(), "map classes outside 0..K"
    assert ((r >= 1) & (r <= k)).all(), "reference classes outside 1..K"
    return np.bincount(m * (k + 1) + r, minlength=(k + 1) ** 2).reshape(k + 1, k + 1)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)


def _stratum_shares(counts: np.ndarray, n_pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(W_i, q_ij = n_ij / n_i+): the area weight of every stratum and the shares of its sample."""
    n_i, big_n = counts.sum(axis=1), np.asarray(n_pixels, dtype=np.float64)
    assert ((n_i > 0) | (big_n == 0)).all(), "every stratum with pixels needs sampled pixels"
    return big_n / big_n.sum(), _ratio(counts, n_i[:, None])


def accuracy_estimates(counts: np.ndarray, n_pixels: np.ndarray) -> dict:
    """Estimated area proportions and accuracy of the map, from a stratified sample (strata = map classes).

    counts: (K+1, K+1) error_matrix_counts; n_pixels: (K+1,) pixels per map class in the frame (N_i).
    Returns the error matrix of area proportions p_ij = W_i n_ij / n_i+ (K+1, K+1), overall_accuracy,
    per class id 1..K (K,) precision, recall, f1 and iou = p_kk / (p_k+ + p_+k - p_kk), and their macro
    averages (precision_macro, recall_macro, f1_macro, iou_macro) over the classes with an estimated
    reference area > 0 (as metrics.summarize; a score with denominator 0 is 0). With a census (every
    pixel sampled) these equal metrics.summarize of the map's confusion matrix (its transpose).
    """
    w, q = _stratum_shares(counts, n_pixels)
    p = w[:, None] * q
    diag = np.diag(p)[1:]
    mapped, reference = p.sum(axis=1)[1:], p.sum(axis=0)[1:]
    precision, recall = _ratio(diag, mapped), _ratio(diag, reference)
    f1 = _ratio(2 * precision * recall, precision + recall)
    iou = _ratio(diag, mapped + reference - diag)
    present = reference > 0
    return {"proportions": p, "overall_accuracy": float(diag.sum()), "precision": precision, "recall": recall,
            "f1": f1, "iou": iou, "precision_macro": float(precision[present].mean()),
            "recall_macro": float(recall[present].mean()), "f1_macro": float(f1[present].mean()),
            "iou_macro": float(iou[present].mean())}


def unweighted_estimates(counts: np.ndarray) -> dict:
    """The same scores from the raw sample counts n_ij, ignoring the stratum weights (p_ij = n_ij / n).
    Wrong for a stratified sample whose allocation is not proportional to area; only to show that."""
    return accuracy_estimates(counts, counts.sum(axis=1))


def repeated_sample_counts(census_counts: np.ndarray, n_per_stratum: np.ndarray,
                           rng: np.random.Generator) -> np.ndarray:
    """(K+1, K+1) sample counts of one more stratified random sample of a map whose full error matrix
    is known (census_counts, rows = map class, as error_matrix_counts).

    Drawing n_i pixels without replacement from stratum i and counting their reference classes is a
    multivariate hypergeometric draw from row i of the census, so no pixel positions are needed.
    """
    rows = []
    for row, n in zip(np.asarray(census_counts, dtype=np.int64), n_per_stratum):
        assert n <= row.sum(), f"{n} to sample from a stratum of {row.sum()} pixels"
        rows.append(rng.multivariate_hypergeometric(row, int(n)) if n > 0 else np.zeros_like(row))
    return np.stack(rows)


def olofsson_standard_errors(counts: np.ndarray, n_pixels: np.ndarray) -> dict:
    """Standard errors of overall_accuracy, precision (K,) and recall (K,) for stratified random
    sampling with the map classes as strata, from the variance estimators of Olofsson et al. (2014)
    (no finite population correction). Same arguments as accuracy_estimates.
    """
    k = counts.shape[0] - 1
    n_i, big_n = counts.sum(axis=1).astype(np.float64), np.asarray(n_pixels, dtype=np.float64)
    # one sampled pixel gives no variance estimate; fine only if it is the whole stratum (a census)
    assert ((n_i > 1) | (n_i == big_n)).all(), "the variance needs at least 2 sampled pixels per stratum"
    w, q = _stratum_shares(counts, n_pixels)
    inv = _ratio(1.0, n_i - 1)                        # 1 / (n_i - 1); 0 for empty and one-pixel strata
    u = np.diag(q)                                    # share of stratum i mapped right (0 for no class)
    rec = accuracy_estimates(counts, n_pixels)["recall"]

    var_oa = np.sum(w ** 2 * u * (1 - u) * inv)
    var_precision = (u * (1 - u) * inv)[1:]
    # recall of class j: error from stratum j itself plus from the pixels of class j mapped as other classes
    n_ref = (big_n[:, None] * q).sum(axis=0)         # estimated pixels of reference class j
    spread = big_n[:, None] ** 2 * q * (1 - q) * inv[:, None]
    var_recall = np.zeros(k)
    for j in range(1, k + 1):
        r, others = rec[j - 1], np.arange(k + 1) != j
        within = big_n[j] ** 2 * (1 - r) ** 2 * u[j] * (1 - u[j]) * inv[j]
        between = r ** 2 * spread[others, j].sum()
        var_recall[j - 1] = (within + between) / n_ref[j] ** 2 if n_ref[j] > 0 else 0.0
    return {"overall_accuracy": float(np.sqrt(var_oa)), "precision": np.sqrt(var_precision),
            "recall": np.sqrt(var_recall)}


def bootstrap_estimates(counts: np.ndarray, n_pixels: np.ndarray, n_boot: int,
                        rng: np.random.Generator) -> dict[str, np.ndarray]:
    """accuracy_estimates of `n_boot` bootstrap samples, each drawn with replacement within every
    stratum (n_i+ pixels per stratum, as in the design). Resampling the pixels of stratum i is a
    multinomial draw from its sample counts. Returns {metric: (n_boot,) or (n_boot, K) values}.
    """
    n_i = counts.sum(axis=1)
    shares = _ratio(counts, n_i[:, None])
    out = {"overall_accuracy": [], "precision": [], "recall": [], "f1": [], "iou": [],
           "precision_macro": [], "recall_macro": [], "f1_macro": [], "iou_macro": []}
    for _ in range(n_boot):
        boot = np.stack([rng.multinomial(n, s) for n, s in zip(n_i, shares)])
        est = accuracy_estimates(boot, n_pixels)
        for key in out:
            out[key].append(est[key])
    return {key: np.asarray(v) for key, v in out.items()}
