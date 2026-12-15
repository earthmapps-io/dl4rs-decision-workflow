"""Build native-resolution RGB + MS tiles, their labels and the fold manifests (tiles_v1) from the published dataset.

Reads the orthomosaics and annotations of the dataset (`earthmapps/dl-workflow-cs1-tree-data`, see
scripts/download_data.py) and the three manifests of this repository (manifests/: validation blocks, labels per tile,
split of the records). Writes only under --out (never overwritten). Every tile is a bit-exact window of its
orthomosaic, written with the affine of that window, in the local metres of the dataset.

    python scripts/prepare_data.py --data <dataset folder> --out <new folder> [--workers 8] [--resume] [--subset 200]

Written: tables/ (tile index, tiles, labels per tile, fold manifests, records and their splits, the surveyed
polygons and validation regions) and tiles/<aoi>/r<row>/<tile>_{rgb,ms,lbl,lbl_ms}.tif (about 36,000 tiles).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import yaml
from affine import Affine
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.geometry import grid_from_transform  # noqa: E402
from src.tile_io import (MS_BANDS, RGB_BANDS, check_bands, read_native, source_raster, tile_dir,  # noqa: E402
                         write_geotiff)
from src.tiling.labels import annotations_file, load_trees  # noqa: E402
from src.tiling.splits import (build_manifests, check_manifest_invariants, record_splits, val_blocks,  # noqa: E402
                               val_regions)
from src.tiling.tile_index import build_tile_index  # noqa: E402
from src.tiling.tile_labels import invalid_raster  # noqa: E402
from src.utils import code_hashes, load_config, setup_logging  # noqa: E402

MANIFESTS = ROOT / "manifests"
DONE_COLUMNS = ["tile_id", "rgb_valid_fraction", "ms_valid_fraction", "label_valid_fraction"]
_WORKER: dict = {}     # per-process state of the pixel workers (open rasters, surveyed polygons)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "tiles_v1.yaml")
    ap.add_argument("--data", type=Path, help="the dataset folder (default: CS1_DATA_DIR)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset", type=int, default=0, help="write only about N tiles (a quick check, not the paper)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue an interrupted build")
    return ap.parse_args()


def tiling_code() -> list[Path]:
    """The files that define a build (hashed into BUILD.json): src/tiling, the shared modules and this script."""
    shared = [ROOT / "src" / f for f in ("geometry.py", "tile_io.py", "utils.py")]
    return sorted((ROOT / "src" / "tiling").glob("[!_]*.py")) + shared + [Path(__file__)]


def build_index(cfg: dict, data: Path) -> tuple[pd.DataFrame, dict]:
    """Tile index of all areas and their surveyed polygons."""
    surveys, parts = {}, []
    for aoi in cfg["aois"]:
        surveys[aoi] = shapely.union_all(gpd.read_file(annotations_file(data, aoi), layer="survey_area").geometry.values)
        with rasterio.open(source_raster(data, aoi, "rgb")) as rgb, rasterio.open(source_raster(data, aoi, "ms")) as ms:
            check_bands(rgb, RGB_BANDS)
            check_bands(ms, MS_BANDS)
            parts.append(build_tile_index(aoi, grid_from_transform(rgb.transform, rgb.width, rgb.height),
                                          grid_from_transform(ms.transform, ms.width, ms.height), surveys[aoi],
                                          cfg["tile_size"][aoi], cfg["ms_canvas"][aoi]))
    return pd.concat(parts, ignore_index=True), surveys


def tile_labels(tiles: pd.DataFrame, trees: gpd.GeoDataFrame) -> pd.DataFrame:
    """The labels per tile (manifests/tile_labels.parquet) with the class code, role and instance id of each record.
    Refused if the table names a tile or a record that the build does not have."""
    labels = pd.read_parquet(MANIFESTS / "tile_labels.parquet")
    if not set(labels.tile_id) <= set(tiles.tile_id) or not set(labels.record_id) <= set(trees.record_id):
        raise RuntimeError("manifests/tile_labels.parquet does not match the tiles and records of this dataset")
    by_record = trees.set_index("record_id")
    return labels.assign(code=labels.record_id.map(by_record.code), record_role=labels.record_id.map(by_record.role),
                         tree_idx=labels.record_id.map(by_record.tree_idx).astype(np.int32))


def select_subset(tiles: pd.DataFrame, labels: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A seeded sample of about `n` tiles per build: per area, tiles with reference trees, with ignore rows only,
    and empty tiles, in equal parts."""
    rng = np.random.default_rng(seed)
    per_aoi = max(9, n // tiles.aoi.nunique())
    with_trees = set(labels.tile_id[labels.tile_status == "positive"])
    with_rows = set(labels.tile_id)
    picks = []
    for _, t in tiles.groupby("aoi"):
        strata = [t[t.tile_id.isin(with_trees)], t[t.tile_id.isin(with_rows - with_trees)], t[~t.tile_id.isin(with_rows)]]
        picks += [s.sample(min(len(s), per_aoi // 3), random_state=int(rng.integers(1 << 31))) for s in strata]
    return pd.concat(picks)


def write_tables(out: Path, trees, index, tiles, labels, manifests, record_split, regions: dict) -> None:
    """All tables are written before the pixels, so an interrupted build is still self-describing."""
    t = out / "tables"
    keep = set(tiles.tile_id)
    wkt = shapely.to_wkt(trees.geometry.values)
    pd.DataFrame(trees.drop(columns=["geometry", "label_geom"])).assign(geometry_wkt=wkt, label_geom_wkt=wkt
                                                                        ).to_parquet(t / "trees_v1.parquet", index=False)
    index.to_parquet(t / "tile_index_v1.parquet", index=False)
    labels[labels.tile_id.isin(keep)].to_parquet(t / "tile_trees_v1.parquet", index=False)
    manifests[manifests.tile_id.isin(keep)].to_parquet(t / "manifests_v1.parquet", index=False)
    record_split.to_parquet(t / "tree_split_v1.parquet", index=False)
    for layer, polygons in regions.items():
        gpd.GeoDataFrame({"aoi": list(polygons), "kind": layer}, geometry=list(polygons.values()), crs=None
                         ).to_file(t / "partitions_v1.gpkg", layer=layer)


def init_worker(cfg: dict, data: str, out_dir: str, surveys: dict) -> None:
    """Open each orthomosaic once per worker process."""
    _WORKER.update(out=Path(out_dir), surveys=surveys, rasters={})
    for aoi in cfg["aois"]:
        for modality in ("rgb", "ms"):
            _WORKER["rasters"][aoi, modality] = rasterio.open(source_raster(data, aoi, modality))


def process_tile(tile: dict) -> dict:
    """Read the native RGB and MS windows and write the 4 GeoTIFFs of one tile."""
    aoi, tid = tile["aoi"], tile["tile_id"]
    rgb_ds, ms_ds = _WORKER["rasters"][aoi, "rgb"], _WORKER["rasters"][aoi, "ms"]
    n, mw, mh = tile["rgb_width_px"], tile["ms_width_px"], tile["ms_height_px"]
    rgb_window = Window(tile["rgb_col_off"], tile["rgb_row_off"], n, n)
    ms_window = Window(tile["ms_col_off"], tile["ms_row_off"], mw, mh)
    rgb_tf = Affine(tile["rgb_gsd_m"], 0, tile["left"], 0, -tile["rgb_gsd_m"], tile["top"])
    ms_tf = Affine(tile["ms_gsd_m"], 0, tile["ms_left"], 0, -tile["ms_gsd_m"], tile["ms_top"])
    # The index must agree with the rasters' own window transforms (guards against a stale index).
    if not (rgb_ds.window_transform(rgb_window).almost_equals(rgb_tf, 1e-9)
            and ms_ds.window_transform(ms_window).almost_equals(ms_tf, 1e-9)):
        raise RuntimeError(f"{tid}: window transform does not match the orthomosaic")
    rgb = read_native(rgb_ds, tile["rgb_col_off"], tile["rgb_row_off"], n, n)
    ms = read_native(ms_ds, tile["ms_col_off"], tile["ms_row_off"], mw, mh)
    survey = _WORKER["surveys"][aoi]
    labels = invalid_raster(survey, rgb_tf, (n, n), rgb[3] > 0)
    labels_ms = invalid_raster(survey, ms_tf, (mh, mw), ms[4] > 0)
    folder = tile_dir(_WORKER["out"], aoi, tile["rgb_row_off"])
    write_geotiff(folder / f"{tid}_rgb.tif", rgb, rgb_tf, None, RGB_BANDS)
    write_geotiff(folder / f"{tid}_ms.tif", ms, ms_tf, None, MS_BANDS)
    write_geotiff(folder / f"{tid}_lbl.tif", labels, rgb_tf, None, ("semantic",), 1)
    write_geotiff(folder / f"{tid}_lbl_ms.tif", labels_ms, ms_tf, None, ("semantic",), 1)
    return {"tile_id": tid, "rgb_valid_fraction": float((rgb[3] > 0).mean()),
            "ms_valid_fraction": float((ms[4] > 0).mean()), "label_valid_fraction": float((labels[0] != 255).mean())}


def write_pixels(out: Path, tiles: pd.DataFrame, worker_args: tuple, workers: int, resume: bool, log) -> pd.DataFrame:
    """Write all tiles in parallel; every finished tile is appended to logs/tiles_done.csv (resumable)."""
    for folder in tiles.rel_dir.unique():
        (out / folder).mkdir(parents=True, exist_ok=True)
    done_path = out / "logs" / "tiles_done.csv"
    done = set(pd.read_csv(done_path).tile_id) if resume and done_path.exists() else set()
    todo = [t for t in tiles.to_dict("records") if t["tile_id"] not in done]
    log.info(f"pixels: {len(todo)} tiles to write ({len(done)} already done)")
    new_file = not done_path.exists()
    with open(done_path, "a", encoding="utf-8") as f, \
            Pool(workers, initializer=init_worker, initargs=worker_args) as pool:
        if new_file:
            f.write(",".join(DONE_COLUMNS) + "\n")
        start = time.time()
        for k, result in enumerate(pool.imap_unordered(process_tile, todo, chunksize=4), 1):
            f.write(",".join(str(result[c]) for c in DONE_COLUMNS) + "\n")
            if k % 500 == 0 or k == len(todo):
                f.flush()
                rate = k / (time.time() - start)
                log.info(f"  {k}/{len(todo)} tiles, {rate:.1f} tiles/s, ETA {(len(todo) - k) / rate / 60:.1f} min")
    return pd.read_csv(done_path)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config.resolve())                       # ${CS1_DATA_DIR} in the config
    data, out = args.data or cfg["data_dir"], args.out
    if not data:
        raise SystemExit("no dataset: set CS1_DATA_DIR or pass --data (scripts/download_data.py fetches it)")
    data = Path(data)
    missing = [str(p) for aoi in cfg["aois"] for p in (source_raster(data, aoi, "rgb"), source_raster(data, aoi, "ms"),
                                                       annotations_file(data, aoi)) if not p.exists()]
    if missing:
        raise SystemExit(f"files of the dataset are missing: {missing}")
    cfg["data_dir"] = str(data)                                    # config_used.yaml records the folder actually read
    if out.exists() and not args.resume:
        raise SystemExit(f"{out} exists; use --resume to continue an interrupted build (never overwritten)")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    log = setup_logging(out / "logs" / "build_log.txt")
    start = time.time()
    log.info(f"build {cfg['version']} → {out} (subset={args.subset}, workers={args.workers}, resume={args.resume})")

    trees = load_trees(data, list(cfg["aois"]))
    index, surveys = build_index(cfg, data)
    blocks = val_blocks(MANIFESTS / "val_blocks.csv", list(cfg["aois"]))
    cores, supports = val_regions(blocks, surveys, cfg["split"]["gap_m"])
    manifests = build_manifests(index, supports, cfg["split"]["min_survey_fraction_train"])
    record_split = record_splits(MANIFESTS / "record_splits.csv", trees.record_id)
    tiles = index[index[cfg["write_view"]]].copy()
    labels = tile_labels(tiles, trees)
    invariants = check_manifest_invariants(tiles, manifests[manifests.tile_id.isin(set(tiles.tile_id))], labels,
                                           record_split, cores, cfg["split"]["gap_m"])
    log.info(f"index: {len(index)} lattice tiles, {len(tiles)} in {cfg['write_view']}; invariants OK {invariants}")
    if args.subset:
        tiles = select_subset(tiles, labels, args.subset, cfg["seed"])
    tiles["rel_dir"] = [tile_dir(Path("."), a, r).as_posix() for a, r in zip(tiles.aoi, tiles.rgb_row_off)]

    write_tables(out, trees, index, tiles, labels, manifests, record_split,
                 {"survey": surveys, "val_core": cores, "val_support": supports})
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (out / "BUILD.json").write_text(json.dumps({
        "version": cfg["version"], "subset": args.subset, "n_tiles": len(tiles),
        "manifests_sha256": code_hashes(sorted(MANIFESTS.iterdir())),
        "code_sha256": code_hashes(tiling_code()), "invariants": invariants,
        "versions": {"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
                     "shapely": shapely.__version__, "numpy": np.__version__, "pandas": pd.__version__}}, indent=1),
        encoding="utf-8")

    written = write_pixels(out, tiles, (cfg, str(data), str(out), surveys), args.workers, args.resume, log)
    final = tiles.merge(written, on="tile_id", how="left")
    if final.rgb_valid_fraction.isna().any():
        raise RuntimeError(f"{final.rgb_valid_fraction.isna().sum()} tiles missing after the pixel phase")
    final.to_parquet(out / "tables" / "tiles_v1.parquet", index=False)
    size_gb = sum(p.stat().st_size for p in (out / "tiles").rglob("*.tif")) / 1e9
    (out / "BUILD_COMPLETE.json").write_text(json.dumps(
        {"n_tiles": len(final), "size_gb": round(size_gb, 2), "seconds": round(time.time() - start, 1)}, indent=1))
    log.info(f"done: {len(final)} tiles, {size_gb:.1f} GB, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
