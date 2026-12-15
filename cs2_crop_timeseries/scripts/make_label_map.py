"""Map of the reference labels (lv2) of one split, as a GeoTIFF, to set beside a class map in QGIS.

The labels are the ones the predictions were scored against: `predictions_<split>_labels.npy`, saved by
scripts/predict.py with the tile positions. They are therefore the same for every seed and every run of a
split (excluded classes, Rice, are background, 0). The tiles are placed side by side exactly as in
scripts/make_map.py, with the same class ids, colours, CRS and no-data value, so both maps overlay
pixel for pixel. Grid positions without a tile (the 8 cubes of 2025 left out of the split) are no-data.

Usage (from the case-study folder; run scripts/predict.py for the split first):
    python scripts/make_label_map.py --run-dir results/<run_id> --split val
Output: <run-dir>/labels_<split>.tif   uint8 class ids (lv2, 0 = background / no label), nodata 255,
                                         EPSG:32632, 10 m
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the case-study folder, so `import src` works

from make_map import class_names, region_tiles, write_geotiff  # noqa: E402  (same folder)
from src.common import load_config, repo_path  # noqa: E402
from src.mosaic import assemble, tile_grid  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="any run with predictions for the split")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    args = parser.parse_args()
    if not args.run_dir.exists():  # a path relative to the case-study folder, run from elsewhere
        args.run_dir = repo_path(args.run_dir)

    labels_path = args.run_dir / f"predictions_{args.split}_labels.npy"
    if not labels_path.exists():
        sys.exit(f"No {labels_path.resolve()}: run scripts/predict.py --run-dir {args.run_dir} --split {args.split} first.")
    (year,) = load_config(args.run_dir / "config.json")["years"][args.split]  # the run's fold (E10.x: its own)
    tiles = pd.read_csv(args.run_dir / f"predictions_{args.split}_tiles.csv")
    labels = np.load(labels_path)
    assert len(labels) == len(tiles), f"{len(labels)} label tiles, {len(tiles)} tiles listed"
    assert (tiles.cube_id.str[:4].astype(int) == year).all(), f"labels are not all of {year}"

    labels, all_tiles = region_tiles(year, tiles, labels)
    rows, cols, shape, origin = tile_grid(all_tiles.left.to_numpy(), all_tiles.top.to_numpy())
    class_ids = assemble(labels, rows, cols, shape)

    out = args.run_dir / f"labels_{args.split}.tif"
    write_geotiff(out, class_ids, origin, class_names())
    print(f"{args.split} year {year}: {len(tiles)} labelled tiles, {len(all_tiles) - len(tiles)} without; "
          f"grid {shape[0]} x {shape[1]} tiles = {class_ids.shape[0]} x {class_ids.shape[1]} px")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
