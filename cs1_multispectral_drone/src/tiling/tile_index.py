"""Tile index: one immutable row per node of a quarter-step lattice over the surveyed polygon of each area.

The lattice is anchored on the RGB raster's pixel grid (not on the survey polygon), so editing the polygon never moves
or renames a tile. Overlap settings are views of the same lattice: every 4th node = 0 %, every 3rd = 25 %,
every 2nd = 50 % overlap (per axis).
"""
from __future__ import annotations

import math

import pandas as pd
import shapely

from ..geometry import Grid, covering_window, window_bounds


def lattice_range(lo: float, hi: float, origin: float, pixel: float, q: int) -> range:
    """Pixel offsets of lattice nodes (multiples of q) whose tile starts before `hi` and that cover from `lo`."""
    start = (math.floor((lo - origin) / pixel) // q) * q
    return range(start, math.ceil((hi - origin) / pixel), q)


def tile_record(aoi: str, rgb: Grid, ms: Grid, col: int, row: int, n: int, ms_canvas: int) -> dict:
    """Geometry of one tile: RGB window, MS covering window, world bounds and view flags."""
    bounds = window_bounds(rgb, col, row, n, n)
    mc, mr, mw, mh = covering_window(ms, bounds)
    if mw > ms_canvas or mh > ms_canvas:
        raise ValueError(f"{aoi}: MS window {mw}x{mh} exceeds canvas {ms_canvas}")
    inside = 0 <= col and 0 <= row and col + n <= rgb.width and row + n <= rgb.height and \
        0 <= mc and 0 <= mr and mc + mw <= ms.width and mr + mh <= ms.height
    if not inside:
        raise ValueError(f"{aoi}: tile at col {col}, row {row} leaves the raster extent")
    i, j = col // (n // 4), row // (n // 4)
    return {"tile_id": f"{aoi}_rgb{n}_c{col:06d}_r{row:06d}", "aoi": aoi,
            "rgb_col_off": col, "rgb_row_off": row, "rgb_width_px": n, "rgb_height_px": n,
            "ms_col_off": mc, "ms_row_off": mr, "ms_width_px": mw, "ms_height_px": mh, "ms_canvas_px": ms_canvas,
            "left": bounds[0], "bottom": bounds[1], "right": bounds[2], "top": bounds[3],
            "rgb_gsd_m": rgb.gx, "ms_gsd_m": ms.gx, "ms_left": ms.x0 + mc * ms.gx, "ms_top": ms.y0 - mr * ms.gy,
            "view_overlap0": i % 4 == 0 and j % 4 == 0, "view_overlap25": i % 3 == 0 and j % 3 == 0,
            "view_overlap50": i % 2 == 0 and j % 2 == 0}


def build_tile_index(aoi: str, rgb: Grid, ms: Grid, survey, n: int, ms_canvas: int) -> pd.DataFrame:
    """All n×n RGB-pixel lattice tiles of one AOI that touch the survey polygon."""
    if n % 4:
        raise ValueError("tile size must be divisible by 4 for the quarter-step lattice")
    minx, miny, maxx, maxy = survey.bounds
    cols = lattice_range(minx, maxx, rgb.x0, rgb.gx, n // 4)
    rows = lattice_range(-maxy, -miny, -rgb.y0, rgb.gy, n // 4)          # rows count downwards from y0
    records = [tile_record(aoi, rgb, ms, c, r, n, ms_canvas) for r in rows for c in cols
               if shapely.box(*window_bounds(rgb, c, r, n, n)).intersects(survey)]
    index = pd.DataFrame(records)
    boxes = shapely.box(index.left, index.bottom, index.right, index.top)
    index["survey_fraction"] = shapely.area(shapely.intersection(boxes, survey)) / shapely.area(boxes)
    return index
