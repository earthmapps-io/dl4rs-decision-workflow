"""Label pixels per class, tile and year, and the class inventory built from them (pipeline step 3).

    python scripts/prepare_data.py label-counts counts configs/data/roi.yaml results/audit/roi_label_pixel_counts.parquet
    python scripts/prepare_data.py label-counts inventory lv2

counts     Decodes every label tile of a data slice (src/common.py, LabelYear) and counts the pixels of
           every class at every taxonomy level, plus "lnf": the raw dominant LNF code, stored as the
           code itself. Long format: year, tile, left, top, level, class_id, pixels. The ROI table
           (results/audit/roi_label_pixel_counts.parquet, included) was made the same way by an
           earlier notebook.
inventory  From the ROI counts, one row per class at one level: pixels per year, total, share of the
           labelled pixels, smallest yearly count, years present. Written to
           results/audit/roi_class_inventory_<level>.csv. The inventory lists every class, also those
           training excludes (labels.excluded_classes in configs/base.yaml, decided from this table).
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.common import LabelYear, class_tables, load_config, repo_path

BASE = load_config("configs/base.yaml")
ROI_COUNTS = f"{BASE['paths']['audit']}/roi_label_pixel_counts.parquet"
N_WORKERS = 8


def tile_counts(reader: LabelYear, labels_tile: str) -> dict[str, np.ndarray]:
    """{level: pixels per class id}, plus "lnf": pixels per channel (LNF code)."""
    maps = reader.class_maps(labels_tile)
    counts = {"lnf": np.bincount(maps["lnf"].ravel(), minlength=len(reader.bands))}
    for level, M in reader.mats.items():
        counts[level] = np.bincount(maps[level].ravel(), minlength=M.shape[0])
    return counts


def count_tiles(tiles: pd.DataFrame) -> pd.DataFrame:
    """tiles: a tile index table (configs/data/*_tiles.csv)."""
    rows = []
    for year, g in tiles.groupby("year"):
        t0 = time.time()
        reader = LabelYear(year, g.labels_tile.iloc[0])
        with ThreadPoolExecutor(N_WORKERS) as ex:
            results = list(ex.map(lambda tile: tile_counts(reader, tile), g.labels_tile))
        for r, counts in zip(g.itertuples(), results):
            for level, n in counts.items():
                for k in np.flatnonzero(n):
                    class_id = int(reader.bands[k]) if level == "lnf" else int(k)
                    rows.append((year, r.labels_tile, r.left, r.top, level, class_id, int(n[k])))
        print(year, f"{len(g)} tiles, {time.time() - t0:.0f} s", flush=True)
    counts = pd.DataFrame(rows, columns=["year", "tile", "left", "top", "level", "class_id", "pixels"])
    per_level = counts.groupby(["level", "year"]).pixels.sum()  # every level accounts for every pixel
    expected = tiles.groupby("year").size() * BASE["tile_size"] ** 2
    assert (per_level.unstack(0).sub(expected, axis=0) == 0).all().all(), "pixel totals are off"
    return counts


def inventory(level: str) -> pd.DataFrame:
    """Pixels per class and year at one taxonomy level, with support statistics."""
    ids, _ = class_tables()
    names = {0: "background", **{i: name for name, i in ids[level].items()}}
    counts = pd.read_parquet(repo_path(ROI_COUNTS))
    counts = counts[counts.level == level]
    years = sorted(counts.year.unique())
    table = (counts.pivot_table(index="class_id", columns="year", values="pixels", aggfunc="sum", fill_value=0)
             .reindex(index=sorted(names), fill_value=0))
    table.insert(0, "class", [names[i] for i in table.index])
    table["total"] = table[years].sum(axis=1)
    table["share_of_labelled_%"] = (100 * table.total / table.total.drop(index=0).sum()).round(3)
    table.loc[0, "share_of_labelled_%"] = None  # background is not a labelled class
    table["min_year"] = table[years].min(axis=1)
    table["years_present"] = (table[years] > 0).sum(axis=1)
    return table.sort_values("total", ascending=False)


def main(args: list[str]) -> None:
    """counts <slice config> <output parquet>, or inventory <level>."""
    if args[0] == "counts":
        slice_config, out = args[1:]
        tiles = pd.read_csv(repo_path(load_config(slice_config)["output"]))
        count_tiles(tiles).to_parquet(repo_path(out), index=False)
        print("wrote", out)
    elif args[0] == "inventory":
        out = f"{BASE['paths']['audit']}/roi_class_inventory_{args[1]}.csv"
        table = inventory(args[1])
        table.to_csv(repo_path(out))
        print(table.to_string())
        print("wrote", out)
    else:
        raise SystemExit(__doc__)
