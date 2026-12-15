"""Helpers for AlphaEarth embeddings: int8 quantization and tile grids. No Earth Engine import.

AlphaEarth (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL) vectors have unit length. Earth Engine serves
them as float64, but they were produced by int8 quantization, so re-quantizing is lossless:

    q = round(sign(x) * sqrt(|x|) * 127.5)       x = sign(q) * (q / 127.5) ** 2

(checked on real tiles: max abs round-trip error 0.0; the notebook repeats the check).
q uses -127..127; -128 is our marker for no-data (NaN in Earth Engine).
"""
import io

import numpy as np

BANDS = [f"A{i:02d}" for i in range(64)]
QUANT_SCALE = 127.5
NODATA = -128


def quantize(x: np.ndarray) -> np.ndarray:
    """float embedding values in [-1, 1] (NaN = no-data) -> int8, NaN -> NODATA (-128)."""
    x = np.asarray(x, dtype=np.float64)
    q = np.round(np.sign(x) * np.sqrt(np.abs(x)) * QUANT_SCALE)
    return np.where(np.isnan(x), NODATA, np.clip(q, -127, 127)).astype(np.int8)


def dequantize(q: np.ndarray) -> np.ndarray:
    """int8 -> float32 embedding values, NODATA -> NaN."""
    q = np.asarray(q)
    x = np.sign(q) * (q.astype(np.float32) / QUANT_SCALE) ** 2
    return np.where(q == NODATA, np.float32(np.nan), x).astype(np.float32)


def tile_grid(left: float, top: float, size: int = 128, resolution: float = 10.0,
              crs: str = "EPSG:32632") -> dict:
    """`grid` argument of ee.data.computePixels for a north-up tile with upper-left corner
    (left, top) in `crs` metres: size x size pixels of `resolution` m."""
    return {
        "dimensions": {"width": size, "height": size},
        "affineTransform": {"scaleX": resolution, "shearX": 0, "translateX": float(left),
                            "shearY": 0, "scaleY": -resolution, "translateY": float(top)},
        "crsCode": crs,
    }


def grid_offset(left: float, top: float, crs_transform: list[float]) -> tuple[float, float]:
    """Offset (m) of a tile corner from the pixel grid of a source image, in x and y.

    crs_transform is [scaleX, 0, originX, 0, scaleY, originY] as reported by Earth Engine. An
    offset of (0, 0) means the tile's pixels coincide with the source pixels (no resampling).
    """
    res_x, _, x0, _, res_y, y0 = crs_transform
    dx, dy = (left - x0) % abs(res_x), (top - y0) % abs(res_y)
    # report the smaller of the two signed distances to the nearest grid line
    return tuple(min(d, abs(r) - d) for d, r in ((dx, res_x), (dy, res_y)))


def parse_npy(raw: bytes, bands: list[str] = BANDS) -> np.ndarray:
    """Earth Engine NPY payload (structured array, one field per band) -> (n_bands, H, W) float64."""
    table = np.load(io.BytesIO(raw))
    return np.stack([table[b] for b in bands])
