"""Write the split file: which tiles train, validate and test in every leave-one-year-out fold.

The folds follow from configs/base.yaml (split; src/splits.py) and are the folds of case study 2. The
file has the layout of case study 2's split file (../configs/splits/generated/roi_loyo.json),
with tiles in place of cubes. Per fold and partition it holds:
- the explicit list of tile ids, "<year>/<left>_<top>" (upper-left corner in m, EPSG:32632)
- the class distribution (labelled pixels per class id, 0 = background) of those tiles
- for val and test, a leakage report: the share of evaluation tiles whose location is also a training
  tile (in other years; 1.0 by design) and the share that shares its year with training data (0.0)
plus the strategy, its parameters and the hashes of the inputs and of this code.

It is written once and committed, so every run uses the same tiles; runs read it through
splits.fold_years. Also printed, per fold: the classes of its val and test years that have no pixels in
its train years (the model cannot learn them; they score 0 there).

Usage:
    python scripts/02_data_preparation/make_splits.py            # refuses to overwrite an existing file
    python scripts/02_data_preparation/make_splits.py --force    # rewrite (only before any run used it)
Input:  data/labels/<year>.npz (extract_labels.py), configs/base.yaml
Output: configs/splits/<split_id>.json
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from classes import CLASS_LEVEL, load_class_table  # noqa: E402
from label_rule import LABEL_RULE  # noqa: E402
from splits import FOLDS, PARTITIONS, SPLIT, SPLIT_FILE  # noqa: E402
from config import DATA_DIR  # noqa: E402



def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def year_tiles(year: int, n_classes: int) -> tuple[list[str], np.ndarray]:
    """Tile ids of a year, in the order of its label file, and its (K+1,) labelled pixels per class id."""
    labels = np.load(DATA_DIR / "labels" / f"{year}.npz")
    assert str(labels["label_rule"]) == LABEL_RULE, f"labels of {year} were not made with {LABEL_RULE}"
    tiles = [f"{year}/{int(x)}_{int(y)}" for x, y in zip(labels["left"], labels["top"])]
    return tiles, np.bincount(labels["class_id"].ravel(), minlength=n_classes + 1)


def location(tile: str) -> str:
    return tile.split("/")[1]


def partition(years: list[int], tiles: dict, counts: dict) -> dict:
    """Summary and tile list of the partition made of these years."""
    ids = [t for y in years for t in tiles[y]]
    pixels = sum(counts[y] for y in years)
    return {"n_tiles": len(ids), "n_locations": len({location(t) for t in ids}), "years": years,
            "class_distribution": {CLASS_LEVEL: {str(i): int(n) for i, n in enumerate(pixels) if n > 0}},
            "tiles": ids}  # last, so the summary fields stay readable at the top


def leakage(train: dict, evaluate: dict) -> dict:
    train_locations = {location(t) for t in train["tiles"]}
    return {"n_units": evaluate["n_tiles"],
            "share_location_in_train": round(float(np.mean([location(t) in train_locations for t in evaluate["tiles"]])), 4),
            "share_with_same_year_training": round(float(np.mean([y in train["years"] for y in evaluate["years"]])), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()
    if SPLIT_FILE.exists() and not args.force:
        raise SystemExit(f"{SPLIT_FILE} exists; it is written once. Use --force only if no run has used it yet.")

    table = load_class_table()
    names = dict(zip(table.class_id, table.name))
    tiles, counts = {}, {}
    for year in SPLIT["years"]:
        tiles[year], counts[year] = year_tiles(year, len(table))
    first = SPLIT["years"][0]
    for year in SPLIT["years"]:     # the same locations every year: a partition of any years holds all of them
        assert sorted(map(location, tiles[year])) == sorted(map(location, tiles[first])), f"{year}: other tile locations"

    folds = {}
    for name, years in FOLDS.items():
        parts = {p: partition(years[p], tiles, counts) for p in PARTITIONS}
        for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
            assert not set(parts[a]["tiles"]) & set(parts[b]["tiles"]), f"{name}: {a} and {b} share tiles"
        folds[name] = {"leakage": {p: leakage(parts["train"], parts[p]) for p in ("val", "test")}, "partitions": parts}

    label_files = [DATA_DIR / "labels" / f"{y}.npz" for y in SPLIT["years"]]
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    SPLIT_FILE.write_text(json.dumps({
        "split_id": SPLIT["split_id"], "strategy": SPLIT["strategy"], "data_slice": "roi",
        "params": {k: v for k, v in SPLIT.items() if k not in ("split_id", "strategy")},
        "seed": None,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": {"files": {p: sha256_file(ROOT / p) for p in ("src/splits.py", "scripts/02_data_preparation/make_splits.py")}},
        "inputs": {f"data/labels/{p.name}": sha256_file(p) for p in label_files},     # as under fm/data/
        "label_rule": LABEL_RULE,
        "left_out": {"reason": "none: all tiles of every year are used (case study 2 leaves out 8 tiles of 2025 "
                               "whose Sentinel-2 series ends in July)", "tiles": []},
        "folds": folds}, indent=1))

    for name, f in folds.items():
        p = f["partitions"]
        print(f"{name}: train {p['train']['years']} ({p['train']['n_tiles']} tiles), val {p['val']['years']}, "
              f"test {p['test']['years']} ({p['test']['n_tiles']} tiles each)")
        in_train = set(p["train"]["class_distribution"][CLASS_LEVEL]) - {"0"}
        for part in ("val", "test"):
            missing = sorted(set(p[part]["class_distribution"][CLASS_LEVEL]) - {"0"} - in_train, key=int)
            if missing:
                print(f"  {part}: classes in no train year (score 0): " + ", ".join(f"{i} {names[int(i)]}" for i in missing))
    print(f"saved {SPLIT_FILE}")


if __name__ == "__main__":
    main()
