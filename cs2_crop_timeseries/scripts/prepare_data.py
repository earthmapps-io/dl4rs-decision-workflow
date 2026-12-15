"""Prepare the data: every step before training, one subcommand per step, in this order.

Run from cs2_crop_timeseries/ on Linux, with the SwissCrop25 download in CS2_DATA_DIR (configs/base.yaml):
    python scripts/prepare_data.py roi-copy        [--force]   # ~1 h; the compact copy of the region training reads
    python scripts/prepare_data.py label-counts inventory lv2   # share of each class in the region
    python scripts/prepare_data.py ndvi --partition test        # NDVI profiles of the 2025 test year
The tile index (configs/data/roi_tiles.csv), the split (configs/splits/generated/roi_loyo.json), the
normalisation statistics (configs/data/norm_stats/) and the pixel counts (results/audit/) used in the paper
are included. These steps rebuild them:
    python scripts/prepare_data.py tile-index configs/data/roi.yaml
    python scripts/prepare_data.py label-counts counts configs/data/roi.yaml results/audit/roi_label_pixel_counts.parquet
    python scripts/prepare_data.py split           [--force]   # configs/splits/generated/<split_id>.json
    python scripts/prepare_data.py stats           [--force]   # ~25 min; normalisation statistics

Steps that write a generated input (tile index, split, statistics, audit tables) refuse to overwrite it
without --force. What each step does, and why, is in the docstring of its module:
    tile-index       src/data/tile_index.py
    roi-copy         src/data/extract_roi.py
    label-counts     src/audit/label_counts.py
    split            src/splits.py
    stats            src/data/stats.py
    ndvi             src/audit/ndvi_profiles.py
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the case-study folder, so `import src` works

STEPS = {
    "tile-index": "src.data.tile_index",
    "roi-copy": "src.data.extract_roi",
    "label-counts": "src.audit.label_counts",
    "split": "src.splits",
    "stats": "src.data.stats",
    "ndvi": "src.audit.ndvi_profiles",
}


def main(argv: list[str]) -> None:
    """Run one step: its module's main() gets the remaining arguments."""
    if not argv or argv[0] not in STEPS:
        sys.exit(__doc__ + f"\nUnknown or missing step; one of: {', '.join(STEPS)}")
    importlib.import_module(STEPS[argv[0]]).main(argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
