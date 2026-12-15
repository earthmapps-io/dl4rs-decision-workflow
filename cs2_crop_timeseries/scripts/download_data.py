"""Download the parts of SwissCrop25 that the crop case study reads: the files that hold the region, 2021-2025.

    python scripts/download_data.py --list                       # file names and sizes, nothing downloaded
    python scripts/download_data.py --out $CS2_DATA_DIR          # everything: about 645 GB
    python scripts/download_data.py --out $CS2_DATA_DIR --years 2024 2025

SwissCrop25 (EOA-team/SwissCrop25 on the Hugging Face Hub, CC BY 4.0) stores every Swiss tile of a year in
shared .tar shards. The region of this case study (CH_ROI.parquet, 1,681 tiles of 128 x 128 px at 10 m) lies in
19 Sentinel-2 shards per year (configs/data/roi_tiles.csv, column sentinel2_tar). Per year this script fetches
those shards and the year's index (sentinel2/<year>.json), the labels and the temperature (one .tar and its
index each), and the metadata. The revision is the one the paper used (REVISION; --revision overrides it). Files
already in --out are not fetched again. scripts/prepare_data.py roi-copy then cuts the region out of them.

Crop-FM does not need this download: its scripts fetch the labels and the metadata themselves (fm/scripts/01_data_collection/).
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = "EOA-team/SwissCrop25"
REVISION = "5e68643e82aecd5716c2eab69fcf8b5f87d44c78"
YEARS = [2021, 2022, 2023, 2024, 2025]
METADATA = ["metadata/crop_classes.csv", "metadata/tiles.parquet"]


def needed_files(years: list[int]) -> list[str]:
    """Paths in the dataset repository of every file the region needs in these years."""
    tiles = pd.read_csv(ROOT / "configs" / "data" / "roi_tiles.csv")
    files = list(METADATA)
    for year in years:
        shards = sorted(tiles.loc[tiles.year == year, "sentinel2_tar"].unique())
        if not shards:
            raise SystemExit(f"no tile of the region in {year}")
        files += [f"sentinel2/{year}.json", *[f"sentinel2/{shard}" for shard in shards],
                  f"labels/{year}.tar.json", f"labels/{year}.tar", f"temperature/{year}.tar.json", f"temperature/{year}.tar"]
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="the download folder (CS2_DATA_DIR of configs/base.yaml)")
    ap.add_argument("--years", type=int, nargs="+", default=YEARS, choices=YEARS)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--list", action="store_true", help="only list the files and their sizes")
    args = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    files = needed_files(args.years)
    info = HfApi().repo_info(REPO, repo_type="dataset", revision=args.revision, files_metadata=True)
    size = {s.rfilename: s.size or 0 for s in info.siblings}
    missing = [f for f in files if f not in size]
    if missing:
        raise SystemExit(f"not in {REPO}@{args.revision[:12]}: {missing[:5]}")
    print(f"{len(files)} files, {sum(size[f] for f in files) / 1e9:.0f} GB ({REPO}@{args.revision[:12]})")
    if args.list:
        for f in files:
            print(f"  {f}  {size[f] / 1e9:.2f} GB")
        return
    if args.out is None:
        raise SystemExit("give --out (the folder named by CS2_DATA_DIR)")
    for f in files:
        target = args.out / f
        if target.exists() and target.stat().st_size == size[f]:
            continue
        hf_hub_download(REPO, f, repo_type="dataset", revision=args.revision, local_dir=args.out)
        print("done", f, flush=True)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
