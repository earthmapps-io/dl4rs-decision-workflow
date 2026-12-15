"""Tiles -> one map of the whole region.

The tiles of a year form a complete grid of adjacent, non-overlapping 128 x 128 tiles at 10 m in
EPSG:32632; `left`, `top` are the upper-left corner of each tile (metres), row 0 of a tile is its
northern edge. Putting them side by side is therefore the exact inverse of the tiling: nothing is
resampled or blended. Each tile keeps the prediction it got on its own (zero padding at its edges,
as in training and evaluation), so the map shows exactly the predictions that were scored.
"""
import numpy as np

TILE = 128          # pixels per tile side
PIXEL_M = 10        # metres per pixel


def tile_grid(left: np.ndarray, top: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, int]]:
    """Grid position of every tile.

    left, top: (N,) upper-left corners in metres (EPSG:32632).
    Returns (rows, cols) in tiles, the grid shape (n_rows, n_cols) in tiles and the upper-left
    corner (x, y) of the region in metres. The tiles must fill the grid exactly once.
    """
    step = TILE * PIXEL_M
    x0, y0 = int(left.min()), int(top.max())
    assert ((left - x0) % step == 0).all() and ((y0 - top) % step == 0).all(), "tiles are off the tile grid"
    rows, cols = (y0 - top) // step, (left - x0) // step       # north to south, west to east
    shape = (int(rows.max()) + 1, int(cols.max()) + 1)
    assert len(set(zip(rows.tolist(), cols.tolist()))) == len(rows), "two tiles at the same position"
    assert len(rows) == shape[0] * shape[1], f"{shape[0] * shape[1] - len(rows)} grid positions have no tile"
    return rows.astype(int), cols.astype(int), shape, (x0, y0)


def assemble(tiles: np.ndarray, rows: np.ndarray, cols: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(N, ..., T, T) tiles -> (..., n_rows * T, n_cols * T) mosaic, same dtype."""
    t = tiles.shape[-1]
    mosaic = np.empty(tiles.shape[1:-2] + (shape[0] * t, shape[1] * t), dtype=tiles.dtype)
    for i, (r, c) in enumerate(zip(rows, cols)):
        mosaic[..., r * t:(r + 1) * t, c * t:(c + 1) * t] = tiles[i]
    return mosaic
