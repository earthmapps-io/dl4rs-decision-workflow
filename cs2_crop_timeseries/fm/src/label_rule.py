"""The label of a 10 m pixel from the coverage fractions of its LNF codes, exactly as case study 2.

SwissCrop25 stores per pixel the fraction covered by each LNF code. Upstream (SwissCrop25-main
src/dataset.py, used by case study 2) adds up, in float32 and in band order, the fractions of all
codes of the same class, with every code that counts for no class added to BACKGROUND (classes.py,
code_targets), and then takes the argmax over [background, class 1, class 2, ...]. Ties go to the
lowest id (background first), and missing values are not treated specially, as numpy's argmax does
upstream. Mixed pixels can therefore get a class that no single code dominates (e.g. 30 % wheat +
30 % barley beats 40 % maize).
"""
import numpy as np

from classes import BACKGROUND

LABEL_RULE = "class-level majority as upstream SwissCrop25, upstream class ids (src/label_rule.py)"


def class_majority_label(coverage: np.ndarray, band_codes: np.ndarray, targets: dict[int, int],
                         n_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label of every pixel by upstream's rule (see the module docstring).

    coverage: (n_bands, H, W) float32 fractions; band_codes: (n_bands,) LNF code of each band;
    targets: classes.code_targets; n_classes: K, the largest class id.
    Returns class_id (H, W) uint8 (BACKGROUND = no label), the LNF code with the largest fraction
    within the winning class (H, W) int16 (0 for background; for inspection only), and the summed
    fraction of the winning class in percent, clipped to 0..100, (H, W) uint8.
    """
    group = np.array([targets.get(int(c), BACKGROUND) for c in band_codes])
    aggregated = np.zeros((n_classes + 1, *coverage.shape[1:]), dtype=np.float32)
    for band, g in enumerate(group):                     # same order and dtype as upstream
        aggregated[g] += coverage[band]
    winner = np.argmax(aggregated, axis=0)
    # the code of the winning class with the largest fraction; bands of other classes cannot win
    member = group[:, None, None] == winner[None]
    own = np.where(member, np.nan_to_num(coverage, nan=-1e30, posinf=1e30, neginf=-1e30), -np.inf)
    code = np.where(member.any(axis=0), band_codes[np.argmax(own, axis=0)], 0)
    lnf = np.where(winner != BACKGROUND, code, 0).astype(np.int16)
    share = np.take_along_axis(aggregated, winner[None], axis=0)[0]
    pct = np.round(np.clip(np.nan_to_num(share, nan=0.0), 0, 1) * 100).astype(np.uint8)
    return winner.astype(np.uint8), lnf, pct
