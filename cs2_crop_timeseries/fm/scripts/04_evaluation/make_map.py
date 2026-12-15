"""Class map of the whole region for one run and one year, as a GeoTIFF.

  1. take the seed of the run with the highest val selection_metric (configs/base.yaml, macro IoU;
     src/evaluation.best_seed; val only,
     so the test year never decides which model draws the map),
  2. read the tile extent (left, top of every tile) of the year,
  3. put that seed's saved tile predictions side by side (src/mosaic.py) and write the map.

The map shows exactly the predictions that were scored (metrics.csv): each tile was predicted on
its own, with the zero padding at its edges of training and evaluation. Run evaluate.py for the
split first; train.py already writes the val predictions.

Usage:
    python scripts/04_evaluation/evaluate.py --run-dir results/<run_id> --split test
    python scripts/04_evaluation/make_map.py --run-dir results/<run_id> --split test
    python scripts/04_evaluation/make_map.py --run-dir results/<run_id of import_cs2_run.py> --split test --seed 7778
Output: <run-dir>/map_<split>_seed<s>.tif   uint8 class ids (classes.py, 0 = background), nodata 255
                                            (no embedding), EPSG:32632, 10 m
        <run-dir>/map_<split>_seed<s>.json  run, seed and its val selection_metric, year, grid
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from classes import BACKGROUND, NO_DATA, load_class_table  # noqa: E402
from config import DATA_DIR  # noqa: E402
from evaluation import SELECTION_METRIC, best_seed  # noqa: E402
from mosaic import PIXEL_M, assemble, tile_grid  # noqa: E402

EPSG = 32632
# provisional colours by class id for GIS viewing only (0 = background, grey); the figure palette is to
# be agreed across case studies
PALETTE = ((0.8, 0.8, 0.8),) + matplotlib.colormaps["tab20"].colors + matplotlib.colormaps["tab20b"].colors


def write_geotiff(path: Path, class_ids: np.ndarray, origin: tuple[int, int], names: dict[int, str]) -> None:
    """Single-band uint8 GeoTIFF with nodata = NO_DATA, a colour map and the class names as tags."""
    profile = {"driver": "GTiff", "height": class_ids.shape[0], "width": class_ids.shape[1], "count": 1,
               "dtype": "uint8", "crs": f"EPSG:{EPSG}", "transform": from_origin(*origin, PIXEL_M, PIXEL_M),
               "nodata": NO_DATA, "compress": "deflate", "tiled": True}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(class_ids, 1)
        dst.set_band_description(1, "class_id (classes.py; 0 = background)")
        dst.update_tags(1, **{f"class_{i}": name for i, name in names.items()})
        dst.write_colormap(1, {i: tuple(int(round(255 * v)) for v in PALETTE[i]) + (255,) for i in names})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--seed", type=int, default=None,
                        help="seed of the map, for runs without val rows here (e.g. an imported case study 2 run, "
                             "whose seed was chosen on val there); default: the best val seed of the run")
    args = parser.parse_args()

    if args.seed is None:
        seed, val_score = best_seed(args.run_dir)
        seed_choice = f"highest val {SELECTION_METRIC} of the run"
    else:
        seed, val_score = args.seed, float("nan")
        seed_choice = json.loads((args.run_dir / "config.json").read_text()).get("map_seed_choice", "given with --seed")
    pred_path = args.run_dir / f"predictions_{args.split}_seed{seed}.npy"
    if not pred_path.exists():
        sys.exit(f"No predictions at {pred_path}: run evaluate.py --run-dir {args.run_dir} --split {args.split} first.")
    cfg = json.loads((args.run_dir / "config.json").read_text())
    (year,) = cfg["fold_years"][args.split]
    table = load_class_table()
    assert cfg["n_classes"] == len(table) < len(PALETTE), "the run was trained with a different class table"
    names = {BACKGROUND: "background (not evaluated)"} | dict(zip(table.class_id.tolist(), table.name))

    # predictions are in the tile order of the year's labels / embeddings (checked by TileDataset)
    index = np.load(DATA_DIR / "embeddings" / f"{year}_index.npz")
    pred = np.load(pred_path)
    assert len(pred) == len(index["left"]), f"{len(pred)} predicted tiles, {len(index['left'])} tiles in {year}"
    rows, cols, shape, origin = tile_grid(index["left"], index["top"])
    class_ids = assemble(pred, rows, cols, shape)

    stem = args.run_dir / f"map_{args.split}_seed{seed}"
    write_geotiff(stem.with_suffix(".tif"), class_ids, origin, names)
    stem.with_suffix(".json").write_text(json.dumps({
        "run": args.run_dir.name, "seed": seed, f"val_{SELECTION_METRIC}": None if args.seed is not None else val_score,
        "seed_choice": seed_choice, "split": args.split, "year": year,
        "predictions": pred_path.name, "crs": f"EPSG:{EPSG}", "pixel_m": PIXEL_M, "upper_left": origin,
        "grid_tiles": shape}, indent=2))
    print(f"{args.run_dir.name}: seed {seed} ({seed_choice}), {args.split} year {year}, "
          f"grid {shape[0]} x {shape[1]} tiles = {class_ids.shape[0]} x {class_ids.shape[1]} px")
    print(f"saved {stem.with_suffix('.tif')} and .json")


if __name__ == "__main__":
    main()
