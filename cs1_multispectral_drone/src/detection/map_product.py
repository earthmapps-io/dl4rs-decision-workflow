"""The map product of one region: every merged detection as a tree box (layer `trees`) and, above the threshold, as a
tree centre (`tree_centres`), the reference crowns with `hit` or `missed` at the threshold (`reference`), the ignore
zones where a detection is excused (`ignore`), the windows that were inferred (`windows`), the scoring region
(`region`), the inference extent (`extent`) and the provenance of the run (`provenance`), in one GeoPackage, in the
local metres of the dataset (no coordinate reference system). In QGIS: `trees` filtered on `above_threshold` and styled by `outcome` (tp / fp / ignored /
unscored), `reference` styled by `outcome` (hit / missed).

The scores are a view of this map: a detection centred outside the scoring region that matched no tree is kept with
`in_region = False` and outcome `unscored` (unlabelled ground, never a false positive); a detection centred outside
that matched a tree inside is a hit. Every file is written once (`write_map` refuses to overwrite).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..utils import append_metrics

BOX = ["x0", "y0", "x1", "y1"]
READY = "READY"            # written last into a stage: everything else in it is complete
ROW_PROVENANCE = ("run_id", "split", "checkpoint_sha256", "git_sha", "git_sha_scoring")   # on every tree row


def tree_attributes(merged: pd.DataFrame, matched: pd.DataFrame, region, threshold: float) -> pd.DataFrame:
    """One row per merged detection (`det_id` = its row): the outcome of the scoring (`matched`: det_id, outcome,
    record_id), or `unscored` where it was not scored; in_region (centre in the region), above_threshold, the
    record of the matched tree, centre and size in metres."""
    cx, cy = ((merged.x0 + merged.x1) / 2).to_numpy(), ((merged.y0 + merged.y1) / 2).to_numpy()
    scored = matched.set_index("det_id")
    det_id = np.arange(len(merged))
    outcome = scored.outcome.reindex(det_id).fillna("unscored").to_numpy()
    record = scored.record_id.reindex(det_id).to_numpy() if "record_id" in scored else np.full(len(merged), None)
    return merged.assign(det_id=det_id, in_region=shapely.contains_xy(region, cx, cy),
                         above_threshold=(merged.score >= threshold).to_numpy(), outcome=outcome, record_id=record,
                         centre_x=cx, centre_y=cy, width_m=(merged.x1 - merged.x0).to_numpy(),
                         height_m=(merged.y1 - merged.y0).to_numpy())


REFERENCE_COLUMNS = ("record_id", "aoi", "code", "vis_rgb", "vis_ms")


def reference_attributes(gt: pd.DataFrame, matched: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One row per reference tree of the region (`gt` order): the merged detection matched to it (`det_id`, -1: none)
    and that detection's score; `outcome` at the threshold: `hit` (matched by a detection scoring at or above it) or
    `missed`. Greedy one-to-one matching by score gives the same pairs at every threshold, so these are the pairs
    behind the scores at the threshold."""
    hits = matched[matched.gt_index >= 0]
    by_tree = pd.DataFrame({"det_id": hits.det_id.to_numpy(), "det_score": hits.score.to_numpy(float)},
                           index=hits.gt_index.to_numpy()).reindex(range(len(gt)))
    found = by_tree.det_score.fillna(-np.inf).to_numpy() >= threshold
    keep = [c for c in REFERENCE_COLUMNS if c in gt]
    return gt[keep].reset_index(drop=True).assign(det_id=by_tree.det_id.fillna(-1).astype(int).to_numpy(),
                                                  det_score=by_tree.det_score.to_numpy(),
                                                  outcome=np.where(found, "hit", "missed"))


def reference_layers(reference: dict, matched: pd.DataFrame, threshold: float, crs, rows: dict) -> dict:
    """The layers `reference` (crown outlines, `reference_attributes`) and `ignore` (the excused zones) of a region;
    a layer with no feature is left out."""
    out = {}
    if len(reference["gt"]):
        out["reference"] = frame(reference_attributes(reference["gt"], matched, threshold), reference["crowns"], crs,
                                 rows)
    if len(reference["ignore"]):
        out["ignore"] = frame(pd.DataFrame({"zone": np.arange(len(reference["ignore"]))}), reference["ignore"], crs,
                              rows)
    return out


def window_layer(windows: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """One row per inferred window: tile_id, aoi, source (disk / store / mosaic), raw detections and those in its
    core."""
    n_raw = raw.groupby("tile_id").size()
    n_core = raw[raw.in_core].groupby("tile_id").size() if "in_core" in raw else pd.Series(dtype=int)
    return windows[["tile_id", "aoi", "source", "left", "bottom", "right", "top"]].assign(
        n_raw=windows.tile_id.map(n_raw).fillna(0).astype(int).to_numpy(),
        n_in_core=windows.tile_id.map(n_core).fillna(0).astype(int).to_numpy())


def frame(df: pd.DataFrame, geometry, crs, provenance: dict) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(df.reset_index(drop=True).assign(**provenance), geometry=geometry, crs=crs)


def map_layers(merged: pd.DataFrame, matched: pd.DataFrame, region, extent, windows: pd.DataFrame, raw: pd.DataFrame,
               threshold: float, provenance: dict, crs, reference: dict | None = None) -> dict[str, gpd.GeoDataFrame]:
    """The layers of `write_map`. `provenance` (run, split, fold, seed, inputs, checkpoint, threshold and where it was
    chosen, merge rule, map settings, code) is a column set of the small layers and of `provenance`; the tree and
    reference layers carry `ROW_PROVENANCE` only, to keep the file small. `reference` (the common target of the region:
    `gt`, `crowns` in `gt` order, `ignore`) adds the layers `reference` and `ignore`."""
    trees = tree_attributes(merged, matched, region, threshold)
    rows = {k: provenance.get(k) for k in ROW_PROVENANCE}
    above = trees[trees.above_threshold]
    win = window_layer(windows, raw)
    ref = reference_layers(reference, matched, threshold, crs, rows) if reference is not None else {}
    return {"trees": frame(trees, list(shapely.box(*trees[BOX].to_numpy().T)) if len(trees) else [], crs, rows),
            "tree_centres": frame(above, list(shapely.points(above.centre_x, above.centre_y)) if len(above) else [],
                                  crs, rows),
            **ref,
            "windows": frame(win, list(shapely.box(win.left, win.bottom, win.right, win.top)), crs, provenance),
            "region": frame(pd.DataFrame({"name": ["scoring_region"]}), [region], crs, provenance),
            "extent": frame(pd.DataFrame({"name": ["inference_extent"]}), [extent], crs, provenance),
            "provenance": frame(pd.DataFrame({"n_trees": [len(trees)], "n_windows": [len(win)]}),
                                [shapely.envelope(extent)], crs, provenance)}


def write_map(path: Path, layers: dict[str, gpd.GeoDataFrame]) -> None:
    """All layers into one GeoPackage, `trees` first (the layer read by default); never overwrites."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    for name, layer in layers.items():
        layer.to_file(path, layer=name, driver="GPKG")


# ------------------------------------------------------------------------------------------------ atomic writing
def stage_dir(out: Path, split: str) -> Path:
    """Where the files of one region are written before they are published into the run folder."""
    return Path(out) / f".{split}_tmp"


def write_stage(stage: Path, out: Path, files: dict, metrics: list[tuple[str, dict]], seed: int, split: str) -> None:
    """Every file of a region into `stage`, by extension (.gpkg: layers for `write_map`; .parquet, .csv: frames;
    .json: a dict), metrics.csv as the run's rows plus the new ones, and the marker `READY` last. Nothing is
    written into the run folder: a scoring cut off here leaves no file there."""
    stage.mkdir()
    for name, content in files.items():
        if name.endswith(".gpkg"):
            write_map(stage / name, content)
        elif name.endswith(".parquet"):
            content.to_parquet(stage / name, index=False)
        elif name.endswith(".csv"):
            content.to_csv(stage / name, index=False)
        else:
            (stage / name).write_text(json.dumps(content, indent=1, default=str))
    if (Path(out) / "metrics.csv").exists():
        shutil.copyfile(Path(out) / "metrics.csv", stage / "metrics.csv")
    for prefix, scores in metrics:
        append_metrics(stage / "metrics.csv", seed, split, scores, prefix=prefix)
    (stage / READY).write_text(json.dumps({"split": split, "files": sorted(files),
                                           "written": time.strftime("%Y-%m-%d %H:%M:%S")}))


def publish(stage: Path, out: Path) -> list[str]:
    """Move the files of a complete stage (`READY`) into the run folder, each by an atomic rename that refuses to
    overwrite; metrics.csv (the run's rows plus the new ones) replaces the run's last; then the stage is removed.
    Run again after an interruption, it finishes the job: files already moved are no longer in the stage."""
    if not (stage / READY).exists():
        raise RuntimeError(f"{stage} is not complete: nothing to publish")
    names = sorted(p.name for p in stage.iterdir() if p.name not in (READY, "metrics.csv"))
    for name in names:
        if (Path(out) / name).exists():
            raise FileExistsError(Path(out) / name)
        os.replace(stage / name, Path(out) / name)
    if (stage / "metrics.csv").exists():
        os.replace(stage / "metrics.csv", Path(out) / "metrics.csv")
    (stage / READY).unlink()
    stage.rmdir()
    return names


def finish_or_discard(out: Path, split: str) -> str | None:
    """What an interrupted scoring of `split` left in the run folder: a complete stage is published (`published`:
    computed in full before the interruption, so nothing is scored again), an incomplete one removed (`discarded`:
    nothing of it had reached the run folder). None if there is no stage."""
    stage = stage_dir(out, split)
    if not stage.exists():
        return None
    if (stage / READY).exists():
        publish(stage, out)
        return "published"
    shutil.rmtree(stage)
    return "discarded"
