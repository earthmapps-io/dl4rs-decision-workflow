"""Pure geometry of native-resolution rasters. Nothing here resamples pixels.

Conventions: AREA_OR_POINT=Area (an affine maps pixel-*corner* coordinates; pixel (i, j) covers [i, i + 1) × [j, j + 1),
its centre is (i + 0.5, j + 0.5)), coordinates in the local metres of the dataset. A pixel window is (col_off, row_off, width,
height). Pixel boxes are [x0, y0, x1, y1] in corner coordinates (x = column, y = row); world boxes are axis-aligned
[x0, y0, x1, y1] with y pointing north.

Part 1 (tiling): north-up grids (`Grid`). Part 2 (D-FINE, future MS): general affines with rotation and skew,
MS covering windows, dihedral augmentation, and the RGB feature-cell → MS feature-grid mapping.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from rasterio import Affine

EPS = 1e-6  # pixels: an edge exactly on a pixel boundary must not be pushed one pixel outward

Bounds = tuple[float, float, float, float]       # left, bottom, right, top
PixelWindow = tuple[int, int, int, int]          # col_off, row_off, width, height


# ------------------------------------------------------------------------------------------------ part 1: north-up
@dataclass(frozen=True)
class Grid:
    """North-up raster grid: (x0, y0) is the outer corner of pixel (0, 0); gx, gy > 0 are pixel sizes (m)."""
    x0: float
    y0: float
    gx: float
    gy: float
    width: int
    height: int


def grid_from_transform(transform, width: int, height: int) -> Grid:
    """Grid of a rasterio Affine; refuses rotated or south-up rasters."""
    if transform.b != 0 or transform.d != 0 or transform.e >= 0:
        raise ValueError(f"expected a north-up raster, got {transform}")
    return Grid(transform.c, transform.f, transform.a, -transform.e, width, height)


def window_bounds(g: Grid, col: int, row: int, w: int, h: int) -> Bounds:
    """World bounds of an integer pixel window."""
    left, top = g.x0 + col * g.gx, g.y0 - row * g.gy
    return left, top - h * g.gy, left + w * g.gx, top


def covering_window(g: Grid, bounds: Bounds) -> PixelWindow:
    """Smallest pixel window of `g` that contains `bounds` (floor on left/top, ceil on right/bottom).

    Used to cut the MS window for an RGB tile: it never drops real ground, unlike rounding to the nearest edge."""
    left, bottom, right, top = bounds
    col0 = math.floor((left - g.x0) / g.gx + EPS)
    row0 = math.floor((g.y0 - top) / g.gy + EPS)
    col1 = math.ceil((right - g.x0) / g.gx - EPS)
    row1 = math.ceil((g.y0 - bottom) / g.gy - EPS)
    return col0, row0, col1 - col0, row1 - row0


# ------------------------------------------------------------------------------------------------ part 2: any affine
def pixel_to_world(affine: Affine, cols, rows) -> tuple[np.ndarray, np.ndarray]:
    """Pixel corner coordinates → world coordinates (arrays of any shape)."""
    c, r = np.asarray(cols, float), np.asarray(rows, float)
    return affine.a * c + affine.b * r + affine.c, affine.d * c + affine.e * r + affine.f


def world_to_pixel(affine: Affine, x, y) -> tuple[np.ndarray, np.ndarray]:
    """World coordinates → fractional pixel corner coordinates (col, row)."""
    return pixel_to_world(~affine, x, y)


def window_affine(affine: Affine, col_off: float, row_off: float) -> Affine:
    """Affine of a window whose pixel (0, 0) is pixel (col_off, row_off) of the raster."""
    return affine * Affine.translation(col_off, row_off)


def pixel_to_pixel(src: Affine, dst: Affine) -> Affine:
    """The affine that takes pixel corner coordinates of raster `src` to those of raster `dst` (same world point),
    e.g. RGB pixels of a tile → pixels of its MS window. `boxes_px_to_world` with it moves boxes between grids."""
    return ~dst * src


def boxes_px_to_world(boxes_px: np.ndarray, affine: Affine) -> np.ndarray:
    """(N, 4) pixel boxes → (N, 4) axis-aligned world boxes (the bounding box of the 4 mapped corners)."""
    b = np.asarray(boxes_px, float).reshape(-1, 4)
    x, y = pixel_to_world(affine, b[:, [0, 2, 2, 0]], b[:, [1, 1, 3, 3]])
    return np.stack([x.min(1), y.min(1), x.max(1), y.max(1)], 1).reshape(-1, 4)


def footprint_corners(affine: Affine, width: int, height: int) -> np.ndarray:
    """(4, 2) world coordinates of the outer corners of a width × height raster or window."""
    x, y = pixel_to_world(affine, [0, width, width, 0], [0, 0, height, height])
    return np.stack([x, y], 1)


def covering_window_affine(footprint_xy: np.ndarray, affine: Affine) -> PixelWindow:
    """`covering_window` for any affine: smallest integer window of the raster `affine` containing every point of
    `footprint_xy` (K, 2). Floor on the low side, ceil on the high side: real ground is never cut."""
    c, r = world_to_pixel(affine, footprint_xy[:, 0], footprint_xy[:, 1])
    c0, r0 = math.floor(c.min() + EPS), math.floor(r.min() + EPS)
    c1, r1 = math.ceil(c.max() - EPS), math.ceil(r.max() - EPS)
    return c0, r0, c1 - c0, r1 - r0


def dihedral_affine(affine: Affine, width: int, height: int, k: int) -> Affine:
    """Affine of an image after dihedral transform `k` (bit 0 horizontal flip, bit 1 vertical flip, bit 2 transpose,
    in that order; `samples.dihedral_arrays`). Every pixel keeps its world position: A' = A ∘ T⁻¹."""
    inverse = Affine.identity()
    if k & 1:
        inverse = inverse * Affine(-1, 0, width, 0, 1, 0)
    if k & 2:
        inverse = inverse * Affine(1, 0, 0, 0, -1, height)
    if k & 4:
        inverse = inverse * Affine(0, 1, 0, 1, 0, 0)
    return affine * inverse
