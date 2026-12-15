"""The records of the published dataset as the tile build uses them.

The dataset holds one axis-aligned box per record of the field survey (`<aoi>/<aoi>_annotations.gpkg`, layer `trees`)
with its `role` and the visibility of the plant in the RGB and in the multispectral image:

- `reference`: a tree to detect. In the code its role is `positive`.
- `ignore`: a zone in which a detection is neither right nor wrong (plants rated not visible in both images, dead
  plants, records with an incomplete annotation). In the code its role is `ignore`.

All coordinates are local metres (the dataset has no coordinate reference system; the origin of an area is arbitrary).
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROLE = {"reference": "positive", "ignore": "ignore"}
VISIBILITY = ("high", "medium", "low", "not_visible", "outside_survey", "missing")
CODE = "TREE"                      # the single class of the case study (configs/class_maps.yaml)


def record_id(aoi: str, number: int) -> str:
    """The id of a record across areas: `<aoi>_<id>` with the `id` of the published layer, e.g. aoi9_0042."""
    return f"{aoi}_{int(number):04d}"


def annotations_file(data: Path, aoi: str) -> Path:
    return Path(data) / aoi / f"{aoi}_annotations.gpkg"


def load_trees(data: Path, aois: list[str]) -> gpd.GeoDataFrame:
    """One row per published record of the areas `aois`: `record_id`, `aoi`, `role` (positive | ignore), `vis_rgb`,
    `vis_ms`, `code`, `tree_idx` (a running number over all areas, the instance id) and `label_geom`. `geometry` and
    `label_geom` are both the published box."""
    parts = []
    for aoi in aois:
        layer = gpd.read_file(annotations_file(data, aoi), layer="trees")
        unknown = set(layer.role) - set(ROLE)
        if unknown or not set(layer.visibility_rgb) | set(layer.visibility_ms) <= set(VISIBILITY):
            raise ValueError(f"{aoi}: unexpected role or visibility values in the annotations ({sorted(unknown)})")
        parts.append(pd.DataFrame({"record_id": [record_id(aoi, n) for n in layer.id], "aoi": aoi,
                                   "role": layer.role.map(ROLE).to_numpy(), "vis_rgb": layer.visibility_rgb.to_numpy(),
                                   "vis_ms": layer.visibility_ms.to_numpy(), "code": CODE,
                                   "geometry": layer.geometry.to_numpy()}))
    trees = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=None)
    if trees.record_id.duplicated().any():
        raise ValueError("duplicate record ids in the annotations")
    trees["tree_idx"] = np.arange(1, len(trees) + 1, dtype=np.int32)
    trees["label_geom"] = trees.geometry.to_numpy()
    return trees
