"""The tile format shared by tiling (writes it) and detection (reads it).

Band names, the folder layout, the label-raster codes, and bit-exact native window reads and tile writes with the
affine of the window (no resampling, no fill values). Coordinates are the local metres of the published dataset.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window

RGB_BANDS = ("Red", "Green", "Blue", "Alpha")
MS_BANDS = ("Green", "Red", "RedEdge", "NIR", "Alpha")
SEM_IGNORE, SEM_INVALID = 254, 255    # label rasters: ignore region (not written by this build); outside the survey or no data


def source_raster(data_dir: Path, aoi: str, modality: str) -> Path:
    """Path of an area's orthomosaic in the published dataset (`modality` = rgb or ms): <data>/<aoi>/<aoi>_<modality>.tif."""
    return Path(data_dir) / aoi / f"{aoi}_{modality}.tif"


def tile_dir(root: Path, aoi: str, rgb_row_off: int) -> Path:
    """Folder of a tile: one sub-folder per lattice row.

    Folders with tens of thousands of entries make exFAT (and other file systems) ~10× slower."""
    return Path(root) / "tiles" / aoi / f"r{int(rgb_row_off):06d}"


def check_bands(ds, expected: tuple[str, ...]) -> None:
    """Band order is declared in the source files; refuse anything else instead of assuming positions."""
    if tuple(ds.descriptions) != expected:
        raise ValueError(f"{ds.name}: band descriptions {ds.descriptions} != {expected}")


def read_native(ds, col: int, row: int, w: int, h: int) -> np.ndarray:
    """All bands of an integer window, exactly as stored. Refuses windows outside the raster (no fill)."""
    if col < 0 or row < 0 or col + w > ds.width or row + h > ds.height:
        raise ValueError(f"window ({col}, {row}, {w}, {h}) outside {ds.name}")
    return ds.read(window=Window(col, row, w, h))


def write_geotiff(path: Path, arr: np.ndarray, transform: Affine, crs, descriptions: tuple[str, ...],
                  predictor: int = 2) -> str:
    """Write a (bands, H, W) array as a deflate GeoTIFF via a temporary file; return the file's SHA-256."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    profile = {"driver": "GTiff", "height": arr.shape[1], "width": arr.shape[2], "count": arr.shape[0],
               "dtype": arr.dtype.name, "crs": crs, "transform": transform, "compress": "deflate",
               "predictor": predictor, "zlevel": 6}
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr)
        dst.descriptions = descriptions
        dst.update_tags(AREA_OR_POINT="Area")
    os.replace(tmp, path)          # atomic: an interrupted build never leaves a half-written tile
    return hashlib.sha256(path.read_bytes()).hexdigest()
