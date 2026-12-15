"""Download the dataset of the tree case study from the Hugging Face Hub.

    python scripts/download_data.py --out <dataset folder>                       # all four areas, 49.5 GB
    python scripts/download_data.py --out <dataset folder> --aoi aoi9            # one area (repeatable)
    python scripts/download_data.py --out <dataset folder> --annotations-only    # the reference trees only, 1.3 MB

The dataset is `earthmapps/dl-workflow-cs1-tree-data`, at the revision this code was checked against (REVISION;
`--revision main` takes the latest one). Per area: `<aoi>/<aoi>_rgb.tif` (Red, Green, Blue, Alpha; uint8),
`<aoi>/<aoi>_ms.tif` (Green, Red, RedEdge, NIR, Alpha; uint16) and `<aoi>/<aoi>_annotations.gpkg` (layers `trees`
and `survey_area`), all in local metres without a coordinate reference system. Files that are already in --out are
not downloaded again.

The folder is what the other scripts take as `--data` (or CS1_DATA_DIR). A copy of the dataset obtained in another
way works as well, as long as it has this layout.
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = "earthmapps/dl-workflow-cs1-tree-data"
REVISION = "0a3de3b5f87fbd51d07ca493f28ab57df7a8a758"
AOIS = ("aoi7", "aoi8", "aoi9", "aoi10")


def dataset_files(aois: list[str], annotations_only: bool = False) -> list[str]:
    """The files of these areas, as paths in the dataset repository."""
    kinds = ["annotations.gpkg"] if annotations_only else ["rgb.tif", "ms.tif", "annotations.gpkg"]
    return [f"{aoi}/{aoi}_{kind}" for aoi in aois for kind in kinds]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the dataset folder (created if needed)")
    ap.add_argument("--aoi", action="append", choices=AOIS, help="only this area (repeatable); default: all four")
    ap.add_argument("--annotations-only", action="store_true", help="no orthomosaics")
    ap.add_argument("--revision", default=REVISION, help="another revision of the dataset repository, e.g. main")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    files = dataset_files(args.aoi or list(AOIS), args.annotations_only)
    snapshot_download(REPO, repo_type="dataset", revision=args.revision, local_dir=args.out,
                      allow_patterns=files + ["README.md"])
    missing = [name for name in files if not (args.out / name).exists()]
    if missing:
        raise SystemExit(f"not in {REPO}@{args.revision}: {missing}")
    size_gb = sum((args.out / name).stat().st_size for name in files) / 1e9
    print(f"{len(files)} files, {size_gb:.1f} GB, {REPO}@{args.revision[:12]} → {args.out}")


if __name__ == "__main__":
    main()
