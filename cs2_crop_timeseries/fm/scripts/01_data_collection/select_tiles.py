"""Select the SwissCrop25 tiles (128x128 cubes at 10 m, EPSG:32632) inside the ROI polygon.

Downloads metadata/tiles.parquet and metadata/crop_classes.csv from a pinned Hugging Face revision,
keeps the tiles of the chosen years that lie fully inside the ROI, checks that every year has the
same tiles, and writes the cube list to disk. Later scripts read this file instead of re-querying.

Usage:
    python scripts/01_data_collection/select_tiles.py
Output:
    data/cube_list.parquet   one row per tile x year (geometry, labels_tile, labels_tar, ...)
    data/swisscrop25/metadata/{tiles.parquet,crop_classes.csv}
"""

import sys
from pathlib import Path

import geopandas as gpd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from config import DATA_DIR  # noqa: E402

ROI_PATH = ROOT.parent / "CH_ROI.parquet"     # the region, shipped with Crop-Task
HF_DIR = DATA_DIR / "swisscrop25"
OUT_PATH = DATA_DIR / "cube_list.parquet"

HF_REPO = "EOA-team/SwissCrop25"
# Pinned so the cube list is reproducible even if the dataset is updated (sha of 2026-09-10).
HF_REVISION = "5e68643e82aecd5716c2eab69fcf8b5f87d44c78"

YEARS = [2021, 2022, 2023, 2024, 2025]  # train: 2021-2023, val: 2024, test: 2025


def select_tiles(tiles: gpd.GeoDataFrame, roi, years: list[int]) -> gpd.GeoDataFrame:
    """Return the rows of `tiles` for `years` that lie fully inside `roi`.

    Both inputs must be in EPSG:32632. `within` (not `intersects`) so tiles that only touch
    the ROI border are excluded.
    """

    selected = tiles[tiles.year.isin(years) & tiles.within(roi)]
    selected = selected.sort_values(["year", "left", "top"]).reset_index(drop=True)

    # the same cubes must exist in every year (shared cube list across splits)
    cubes = {y: set(zip(g.left, g.top)) for y, g in selected.groupby("year")}
    assert set(cubes) == set(years), f"years missing: {set(years) - set(cubes)}"
    assert all(c == cubes[years[0]] for c in cubes.values()), "tile sets differ between years"
    return selected


def main() -> None:
    # the class sheet, read by extract_labels.py and src/classes.py, comes from the same revision
    hf_hub_download(HF_REPO, "metadata/crop_classes.csv", repo_type="dataset", revision=HF_REVISION, local_dir=HF_DIR)
    tiles_path = hf_hub_download(HF_REPO, "metadata/tiles.parquet", repo_type="dataset",
                                 revision=HF_REVISION, local_dir=HF_DIR)
    tiles = gpd.read_parquet(tiles_path)
    roi_gdf = gpd.read_parquet(ROI_PATH)
    assert tiles.crs == roi_gdf.crs, f"CRS mismatch: {tiles.crs.to_epsg()} vs {roi_gdf.crs.to_epsg()}"

    cube_list = select_tiles(tiles, roi_gdf.geometry.iloc[0], YEARS)
    cube_list.to_parquet(OUT_PATH)

    print(f"saved {OUT_PATH}")
    print(f"tiles per year: {cube_list.groupby('year').size().to_dict()}")
    print(f"label archives: {sorted(cube_list.labels_tar.unique())}")


if __name__ == "__main__":
    main()
