"""The windows of a map (sliced inference over the orthomosaic, after SAHI): the build's lattice within the scoring
region buffered by a margin, their multispectral covering windows, their neighbours (the window core of
`merge.core_mask` reaches the edge where a window has none) and where their pixels are read from.

A window is an integer pixel window of the RGB orthomosaic, T × T native pixels (T from the build: 768, 544 in
aoi10), at offsets k · T/2 from the raster origin: the `view_overlap50` nodes of `tile_index_v1`, so the model sees
the window size, position grid and edge statistics it was trained on, and nothing is resampled. The lattice is
anchored on the raster, not on a polygon: changing the scoring region never moves a window. A window must lie inside
the RGB raster (the readers refuse anything else; no fill values).

Pixels come from two places, in this order: the tile build (`samples.NativeTiles`) and, for the windows the build
did not write, the orthomosaics (`samples.SourceTiles`). Both give the same pixels and affines. Nothing here reads
pixels.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import Affine

from ..geometry import covering_window_affine, footprint_corners, grid_from_transform, window_affine


def inference_extent(region, buffer_m: float = 10.0):
    """Scoring region ⊕ buffer (mitre joins): the windows of a map lie within it."""
    return shapely.buffer(region, buffer_m, join_style="mitre")


def map_extent(region, surveys: list, buffer_m: float = 10.0):
    """The extent of a map: `inference_extent` of the region, clipped to the `inference_extent` of the survey
    polygons of its areas. A mitre corner of a validation core can reach past its survey's extent (by up to 27 m² in
    aoi8). The clip removes only ground farther than `buffer_m` from the survey, hence from the region it holds, so
    every crown within `buffer_m` of the region keeps its windows; for a held-out map (region = survey) it changes
    nothing."""
    return inference_extent(region, buffer_m).intersection(
        shapely.union_all([inference_extent(s, buffer_m) for s in surveys]))


def window_id(aoi: str, tile_px: int, col: int, row: int) -> str:
    """The build's tile id of a window, e.g. `aoi8_rgb768_c019200_r006144`."""
    return f"{aoi}_rgb{tile_px}_c{int(col):06d}_r{int(row):06d}"


def lattice_windows(transform: Affine, raster_hw: tuple[int, int], tile_px: int, stride_px: int, extent,
                    aoi: str) -> pd.DataFrame:
    """Windows of the lattice (offsets k · stride_px from the raster origin) that lie inside the raster
    (`raster_hw` = (height, width)) and within `extent` (local metres; 1 µm tolerance): tile_id, aoi, rgb_col_off,
    rgb_row_off, rgb_width_px, rgb_height_px, left, bottom, right, top, rgb_gsd_m."""
    g = grid_from_transform(transform, raster_hw[1], raster_hw[0])
    x0, y0, x1, y1 = extent.bounds
    c0 = max(0, math.floor((x0 - g.x0) / g.gx / stride_px) * stride_px)
    r0 = max(0, math.floor((g.y0 - y1) / g.gy / stride_px) * stride_px)
    c1 = min(g.width - tile_px, math.ceil((x1 - g.x0) / g.gx))
    r1 = min(g.height - tile_px, math.ceil((g.y0 - y0) / g.gy))
    cols, rows = np.meshgrid(np.arange(c0, c1 + 1, stride_px), np.arange(r0, r1 + 1, stride_px))
    cols, rows = cols.ravel(), rows.ravel()
    left, top = g.x0 + cols * g.gx, g.y0 - rows * g.gy
    right, bottom = left + tile_px * g.gx, top - tile_px * g.gy
    inside = shapely.within(shapely.box(left, bottom, right, top), shapely.buffer(extent, 1e-6, join_style="mitre"))
    return pd.DataFrame({"tile_id": [window_id(aoi, tile_px, c, r) for c, r in zip(cols[inside], rows[inside])],
                         "aoi": aoi, "rgb_col_off": cols[inside], "rgb_row_off": rows[inside],
                         "rgb_width_px": tile_px, "rgb_height_px": tile_px, "left": left[inside],
                         "bottom": bottom[inside], "right": right[inside], "top": top[inside], "rgb_gsd_m": g.gx})


def ms_windows(windows: pd.DataFrame, rgb_transform: Affine, ms_transform: Affine) -> pd.DataFrame:
    """The MS covering window of every RGB window (`geometry.covering_window_affine`: floor on the low side, ceil on
    the high side, so no ground of the RGB window is cut): ms_col_off, ms_row_off, ms_width_px, ms_height_px,
    ms_left, ms_top, ms_gsd_m."""
    out = []
    for w in windows.itertuples():
        corners = footprint_corners(window_affine(rgb_transform, w.rgb_col_off, w.rgb_row_off), w.rgb_width_px,
                                    w.rgb_height_px)
        col, row, width, height = covering_window_affine(corners, ms_transform)
        left, top = ms_transform * (col, row)
        out.append((col, row, width, height, left, top))
    ms = pd.DataFrame(out, columns=["ms_col_off", "ms_row_off", "ms_width_px", "ms_height_px", "ms_left", "ms_top"],
                      index=windows.index).assign(ms_gsd_m=abs(ms_transform.a))
    return windows.join(ms)


def map_lattice(rgb: tuple[Affine, tuple[int, int]], ms: tuple[Affine, tuple[int, int]], tile_px: int, extent,
                aoi: str) -> pd.DataFrame:
    """The windows of a map in one area: the 50 % lattice (stride tile_px / 2) within `extent` whose RGB window lies
    inside the RGB raster and whose MS covering window lies inside the MS raster, so that one window set serves the
    RGB, MS and RGB + MS models (the build's index holds the same rule). `rgb`, `ms`: (affine, (height, width))."""
    w = ms_windows(lattice_windows(*rgb, tile_px, tile_px // 2, extent, aoi), rgb[0], ms[0])
    (ms_h, ms_w) = ms[1]
    inside = (w.ms_col_off >= 0) & (w.ms_row_off >= 0) & (w.ms_col_off + w.ms_width_px <= ms_w) \
        & (w.ms_row_off + w.ms_height_px <= ms_h)
    return w[inside].reset_index(drop=True)


def window_neighbours(windows: pd.DataFrame, stride_px: int | None = None) -> np.ndarray:
    """(n, 4) bool: the window has a window of the set at ± stride on its left, right, top, bottom (rows grow
    downwards). `stride_px` None: half of each window's own width (the 50 % lattice of its area)."""
    keys = set(zip(windows.aoi, windows.rgb_col_off, windows.rgb_row_off))
    s = windows.rgb_width_px // 2 if stride_px is None else pd.Series(stride_px, index=windows.index)
    steps = ((-1, 0), (1, 0), (0, -1), (0, 1))
    return np.array([[(a, c + dc * k, r + dr * k) in keys for dc, dr in steps]
                     for a, c, r, k in zip(windows.aoi, windows.rgb_col_off, windows.rgb_row_off, s)], bool).reshape(-1, 4)


def split_by_source(windows: pd.DataFrame, tiles_on_disk: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Where each window is read from: `disk` (the build wrote it; its rows of the build table) and `mosaic` (the
    rest, read from the orthomosaics; the rows as given)."""
    on_disk = windows.tile_id.isin(set(tiles_on_disk.tile_id))
    disk = tiles_on_disk.set_index("tile_id").loc[windows.tile_id[on_disk]].reset_index()
    return {"disk": disk, "mosaic": windows[~on_disk]}


def raster_header(path) -> dict:
    """What the lattice needs of a raster: affine (6 numbers), width and height."""
    with rasterio.open(path) as ds:
        return {"transform": list(ds.transform)[:6], "width": ds.width, "height": ds.height}


def header_affine(header: dict) -> tuple[Affine, tuple[int, int]]:
    """(affine, (height, width)) of a `raster_header`."""
    return Affine(*header["transform"]), (header["height"], header["width"])
