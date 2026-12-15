"""Collect the AlphaEarth annual embeddings (Google Satellite Embedding V1) for the label tiles.

    python scripts/01_data_collection/collect_ae_embeddings.py --project <your Earth Engine project>
    python scripts/01_data_collection/collect_ae_embeddings.py --project <...> --limit 4     # smoke test

Needs an Earth Engine account (`earthengine authenticate` once) and the tile list of select_tiles.py
(<data>/cube_list.parquet) and the labels of extract_labels.py (<data>/labels/<year>.npz); <data> is
CS2_FM_DATA_DIR (default fm/data). The embeddings are not redistributed: this script fetches them.

Per year and tile, one request with ee.data.computePixels on the tile's own 128 x 128 grid at 10 m in
EPSG:32632, so nothing is resampled (checked first: every tile corner lies on the embedding pixel grid). The
values are stored as int8, which is lossless for these embeddings (src/embeddings.py; checked on one tile
before extracting). Output in <data>/embeddings/: <year>.npy (tile, 64, 128, 128) int8 in the tile order
of cube_list.parquet, <year>_index.npz, <year>.done once a year is complete, and meta.json with the
dataset and model versions over the region. At the end, a few tiles per year are fetched again and must be
identical to what was stored.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import embeddings as emb  # noqa: E402
from config import DATA_DIR  # noqa: E402

COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
YEARS = [2021, 2022, 2023, 2024, 2025]
ROI_PATH = ROOT.parent / "CH_ROI.parquet"           # the region (shipped with Crop-Task)
CUBE_LIST = DATA_DIR / "cube_list.parquet"
LABELS_DIR = DATA_DIR / "labels"


def year_collection(year: int, roi: ee.Geometry) -> ee.ImageCollection:
    return ee.ImageCollection(COLLECTION).filterDate(f"{year}-01-01", f"{year + 1}-01-01").filterBounds(roi)


def year_image(year: int, roi: ee.Geometry) -> ee.Image:
    """All embedding images of the year over the region as one image, bands A00..A63."""
    return year_collection(year, roi).mosaic().select(emb.BANDS)


def fetch_tile(image: ee.Image, left: int, top: int, retries: int = 6) -> np.ndarray:
    """(64, 128, 128) float64 embedding of the tile with upper-left corner (left, top)."""
    for attempt in range(retries):
        try:
            raw = ee.data.computePixels({"expression": image, "fileFormat": "NPY", "grid": emb.tile_grid(left, top)})
            return emb.parse_npy(raw)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)     # also covers rate-limit errors


def versions_over_roi(years: list[int], roi: ee.Geometry) -> dict:
    """Number of images and their dataset, model and UTM-zone versions per year; every year must have images."""
    out = {}
    for y in years:
        c = year_collection(y, roi)
        n = c.size().getInfo()
        out[y] = {"n_images": n} | {k: sorted(set(c.aggregate_array(k).getInfo()))
                                    for k in ("DATASET_VERSION", "MODEL_VERSION", "UTM_ZONE")}
        print(y, out[y])
        if n == 0:
            raise SystemExit(f"no embeddings over the region for {y}")
    return out


def check_grids(years: list[int], versions: dict, roi: ee.Geometry, cube_list: gpd.GeoDataFrame) -> None:
    """Every tile corner must lie on the pixel grid of every embedding image: then nothing is resampled."""
    transforms = set()
    for y in years:
        c = year_collection(y, roi)
        for i in range(versions[y]["n_images"]):
            p = ee.Image(c.toList(c.size()).get(i)).select("A00").projection().getInfo()
            transforms.add((p["crs"], tuple(p["transform"])))
    if any(crs != "EPSG:32632" for crs, _ in transforms):
        raise SystemExit("the embeddings are not in EPSG:32632")
    for _, tf in sorted(transforms):
        offsets = np.array([emb.grid_offset(l, t, list(tf)) for l, t in zip(cube_list.left, cube_list.top)])
        print(f"grid origin {tf[2]}, {tf[5]}: largest offset of a tile corner from the pixel grid = {offsets.max(0)} m")
        if not (offsets == 0).all():
            raise SystemExit("the tiles are not aligned with the embedding grid")


def check_int8(year: int, roi: ee.Geometry) -> None:
    """int8 storage must be lossless: checked on the tile with the most label codes of the first year."""
    labels = np.load(LABELS_DIR / f"{year}.npz")
    k = int(np.argmax([len(np.unique(t)) for t in labels["lnf_code"]]))
    x = fetch_tile(year_image(year, roi), int(labels["left"][k]), int(labels["top"][k]))
    err = np.nanmax(np.abs(emb.dequantize(emb.quantize(x)).astype(np.float64) - x))
    print(f"int8 round trip on one tile: largest error {err}")
    if err >= 1e-6:
        raise SystemExit("int8 storage is not lossless")


def extract_year(year: int, tiles, out_dir: Path, image: ee.Image, workers: int, overwrite: bool) -> None:
    """Fetch every tile of the year in parallel into an int8 .npy; a year is complete once <year>.done exists."""
    path, done = out_dir / f"{year}.npy", out_dir / f"{year}.done"
    if done.exists() and not overwrite:
        print(f"{year}: already complete ({np.load(path, mmap_mode='r').shape[0]} tiles); --overwrite redoes it")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    done.unlink(missing_ok=True)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.int8, shape=(len(tiles), 64, 128, 128))
    nodata_share = np.zeros(len(tiles))

    def work(i: int) -> None:
        q = emb.quantize(fetch_tile(image, int(tiles.left.iloc[i]), int(tiles.top.iloc[i])))
        nd = q == emb.NODATA
        assert (nd.all(0) == nd.any(0)).all(), "no-data in only some of the 64 bands"
        out[i] = q                                   # tiles are independent, so threads never overlap
        nodata_share[i] = nd[0].mean()

    with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(work, range(len(tiles))), total=len(tiles), desc=str(year)))
    out.flush()
    np.savez(out_dir / f"{year}_index.npz", left=tiles.left.to_numpy(np.int32), top=tiles.top.to_numpy(np.int32),
             labels_tile=tiles.labels_tile.to_numpy(str), nodata_share=nodata_share)
    done.touch()
    print(f"{year}: {len(tiles)} tiles, {nodata_share.mean():.3%} of pixels without embedding")


def verify(years: list[int], out_dir: Path, roi: ee.Geometry, seed: int = 0) -> None:
    """Shape, dtype and tile order against the label files, and three tiles per year fetched again."""
    rng = np.random.default_rng(seed)
    for y in years:
        data = np.load(out_dir / f"{y}.npy", mmap_mode="r")
        idx, lab = np.load(out_dir / f"{y}_index.npz"), np.load(LABELS_DIR / f"{y}.npz")
        n = len(idx["left"])
        assert data.shape == (n, 64, 128, 128) and data.dtype == np.int8
        assert np.array_equal(idx["left"], lab["left"][:n]) and np.array_equal(idx["top"], lab["top"][:n]), \
            "tile order differs from the label file"
        image = year_image(y, roi)
        for i in rng.choice(n, size=min(3, n), replace=False):
            fresh = emb.quantize(fetch_tile(image, int(idx["left"][i]), int(idx["top"][i])))
            assert np.array_equal(fresh, data[i]), f"{y} tile {i}: stored data differ from a fresh download"
        print(f"{y}: {data.shape}, no-data {idx['nodata_share'].mean():.3%}, re-downloaded tiles identical")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="your Google Earth Engine (cloud) project")
    ap.add_argument("--years", type=int, nargs="+", default=YEARS)
    ap.add_argument("--limit", type=int, help="only the first N tiles per year (smoke test, written to embeddings/smoke)")
    ap.add_argument("--workers", type=int, default=6, help="parallel Earth Engine requests")
    ap.add_argument("--overwrite", action="store_true", help="redo years that are already complete")
    args = ap.parse_args()
    ee.Initialize(project=args.project)
    roi = ee.Geometry.Rectangle(list(gpd.read_parquet(ROI_PATH).total_bounds), proj="EPSG:32632", geodesic=False)
    out_dir = DATA_DIR / "embeddings" / ("smoke" if args.limit else "")
    cube_list = gpd.read_parquet(CUBE_LIST)
    versions = versions_over_roi(args.years, roi)
    check_grids(args.years, versions, roi, cube_list)
    check_int8(args.years[0], roi)
    for y in args.years:
        tiles = cube_list[cube_list.year == y]
        extract_year(y, tiles.head(args.limit) if args.limit else tiles, out_dir, year_image(y, roi), args.workers,
                     args.overwrite)
    meta = {"collection": COLLECTION, "access_date": date.today().isoformat(), "years": args.years,
            "versions_over_roi": versions, "band_order": emb.BANDS,
            "storage": {"dtype": "int8", "layout": "(tile, band, row, col)",
                        "quantize": "q = round(sign(x) * sqrt(|x|) * 127.5)",
                        "dequantize": "x = sign(q) * (q / 127.5) ** 2", "nodata": emb.NODATA},
            "grid": {"crs": "EPSG:32632", "resolution_m": 10, "tile_size": 128, "resampling": "none (grids aligned)"},
            "tile_order": "cube_list.parquet order per year (sorted by left, top); see <year>_index.npz",
            "limit": args.limit,
            "attribution": "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and "
                           "Google DeepMind.",
            "licence": "CC BY 4.0"}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    verify(args.years, out_dir, roi)


if __name__ == "__main__":
    main()
