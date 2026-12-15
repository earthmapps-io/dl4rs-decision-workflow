"""Per-tile labels: the raster of invalid pixels, and where the boxes of a tile come from.

Every tile is written with a label raster on the RGB grid and one on the MS grid: 255 (`SEM_INVALID`) where a pixel is
outside the surveyed polygon or holds no image (alpha = 0), 0 elsewhere. Pixel-centre rule, no resampling. Trees are
annotated inside the surveyed polygon only, so what the model predicts outside it is neither right nor wrong.

The boxes of a tile come from `manifests/tile_labels.parquet`: one row per record whose label geometry intersects the
tile, with its box clipped to the tile (RGB and MS pixels), the fraction of the crown inside the tile and its status in
that tile. A reference tree cut by the tile edge keeps the status `positive` in that tile if at least half of its
crown area lies inside the tile or the part inside has an equivalent diameter of at least 0.5 m, and the clipped box
is at least 16 px wide; a crown recorded as unhealthy needs at least a quarter of its area inside. Otherwise the cut
crown is `ignore` in that tile, never background. The table was made from the crown outlines of the field survey.
The published dataset holds the boxes of the crowns, not their outlines, and the area of a cut box differs from the
area of a cut crown, so the build reads the table instead of applying the rule again.
"""
from __future__ import annotations

import numpy as np
from affine import Affine
from rasterio.features import rasterize

from ..tile_io import SEM_INVALID


def invalid_raster(survey, transform: Affine, shape: tuple[int, int], alpha_valid: np.ndarray) -> np.ndarray:
    """(1, H, W) uint8 label raster of one tile: `SEM_INVALID` outside the surveyed polygon or where alpha = 0."""
    in_survey = rasterize([(survey, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    return np.where(in_survey & alpha_valid, 0, SEM_INVALID).astype(np.uint8)[None]
