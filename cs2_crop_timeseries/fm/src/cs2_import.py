"""Predictions of case study 2 (TSViT) in the tile order of this case study.

Both case studies use upstream's class ids (classes.py), so the predictions are used as saved; only
the tiles are put in the order of data/labels/<year>.npz, by position.
"""
import numpy as np


def place_tiles(pred: np.ndarray, left: np.ndarray, top: np.ndarray, year_left: np.ndarray,
                year_top: np.ndarray, out: np.ndarray, filled: np.ndarray) -> None:
    """Write the (n, H, W) tiles `pred` with corners (left, top) into `out` (N, H, W), at the index of
    the same corner in (year_left, year_top), and mark them in the (N,) bool `filled`.

    Asserts that every corner exists in the year and that no tile is filled twice.
    """
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(year_left, year_top))}
    assert len(pred) == len(left) == len(top), "predictions and tile table differ in length"
    for tile, x, y in zip(pred, left, top):
        i = index.get((int(x), int(y)))
        assert i is not None, f"tile at ({x}, {y}) is not a tile of the year"
        assert not filled[i], f"tile at ({x}, {y}) is predicted twice"
        out[i], filled[i] = tile, True
