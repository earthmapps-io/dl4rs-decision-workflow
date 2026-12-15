"""Class map of the whole region for one run and one split, as a GeoTIFF.

  1. take the seed of the run with the highest val f1_macro (validation macro F1 at the tested epoch,
     src/metrics/scores.py; val only, so the test year never decides which model draws the map),
  2. read that seed's predictions and the position (left, top) of every predicted tile,
  3. put the tiles side by side (src/mosaic.py) and write the map.

The map shows exactly the predictions that were scored: each tile was predicted on its own, by
upstream's evaluation pass (src/prediction.py). Grid positions without a prediction (the 8 cubes of
2025 left out of the split, `min_series_end`) are no-data. Run scripts/predict.py for the split first.

Usage (from the case-study folder):
    python scripts/predict.py --run-dir results/<run_id> --split val
    python scripts/make_map.py --run-dir results/<run_id> --split val
Output: <run-dir>/map_<split>_seed<s>.tif   uint8 class ids (lv2, 0 = background), nodata 255, EPSG:32632, 10 m
        <run-dir>/map_<split>_seed<s>.json  run, seed and its val f1_macro, year, grid

--incomplete also fills the left-out cubes, with that seed's predictions from
`scripts/predict.py ... --incomplete` (their series ends early: lower quality, never scored). That map is
written apart, as map_<split>_with_incomplete_seed<s>.tif and .json; the .json lists those tiles, so a
figure can mark them. The scored map is not changed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the case-study folder, so `import src` works

from src.common import class_tables, load_config, repo_path  # noqa: E402  (after the path is set)
from src.metrics.scores import scores_on_validation  # noqa: E402
from src.mosaic import PIXEL_M, assemble, tile_grid  # noqa: E402
from src.plotting import CLASS_COLOURS  # noqa: E402

EPSG = 32632
NO_DATA = 255
SELECTION_METRIC = "f1_macro"


def validation_score(seed_dir: Path) -> float | None:
    """Validation f1_macro of a tested seed: from its training log, or, for a published checkpoint
    (scripts/fetch_checkpoints.py), the same score from published_metrics.json; None if untested."""
    if (seed_dir / "test_metrics.json").exists():
        return scores_on_validation(str(seed_dir))[SELECTION_METRIC]
    if (seed_dir / "published_metrics.json").exists():
        return json.loads((seed_dir / "published_metrics.json").read_text(encoding="utf-8"))["val"][SELECTION_METRIC]
    return None


def best_seed(run_dir: Path, split: str) -> tuple[int, float]:
    """The seed with predictions for the split and the highest validation f1_macro, and that score."""
    scores = {}
    for seed_dir in sorted(run_dir.glob("seed*")):
        seed = int(seed_dir.name.removeprefix("seed"))
        score = validation_score(seed_dir)
        if score is not None and (run_dir / f"predictions_{split}_seed{seed}.npy").exists():
            scores[seed] = score
    if not scores:
        sys.exit(f"No predictions_{split}_seed*.npy with a tested seed in {run_dir.resolve()}: "
                 f"run scripts/predict.py --run-dir {run_dir} --split {split} first.")
    seed = max(scores, key=scores.get)
    return seed, scores[seed]


def class_names() -> dict[int, str]:
    """lv2 class name of every id, 0 = background (not evaluated)."""
    return {0: "background (not evaluated)", **{i: n for n, i in class_tables()[0]["lv2"].items()}}


def write_geotiff(path: Path, class_ids: np.ndarray, origin: tuple[int, int], names: dict[int, str]) -> None:
    """Single-band uint8 GeoTIFF with nodata 255, the figures' class colours and the class names as tags."""
    profile = {"driver": "GTiff", "height": class_ids.shape[0], "width": class_ids.shape[1], "count": 1,
               "dtype": "uint8", "crs": f"EPSG:{EPSG}", "transform": from_origin(*origin, PIXEL_M, PIXEL_M),
               "nodata": NO_DATA, "compress": "deflate", "tiled": True}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(class_ids, 1)
        dst.set_band_description(1, "class_id (lv2; 0 = background)")
        dst.update_tags(1, **{f"class_{i}": name for i, name in names.items()})
        dst.write_colormap(1, {i: tuple(int(round(255 * v)) for v in CLASS_COLOURS[i][:3]) + (255,) for i in names})


def region_tiles(year: int, predicted: pd.DataFrame, pred: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """The predictions plus a no-data tile at every grid position of the region without a prediction."""
    tiles = pd.read_csv(repo_path("configs/data/roi_tiles.csv"))
    region = tiles[tiles.year == year]
    missing = region[~region.cube_id.isin(predicted.cube_id)][["cube_id", "left", "top"]]
    empty = np.full((len(missing),) + pred.shape[1:], NO_DATA, dtype=np.uint8)
    return np.concatenate([pred, empty]), pd.concat([predicted, missing], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--incomplete", action="store_true",
                        help="also the left-out cubes (series ends early; not scored), as a separate map")
    args = parser.parse_args()
    if not args.run_dir.exists():  # a path relative to the case-study folder, run from elsewhere
        args.run_dir = repo_path(args.run_dir)

    seed, val_score = best_seed(args.run_dir, args.split)
    pred_path = args.run_dir / f"predictions_{args.split}_seed{seed}.npy"
    (year,) = load_config(args.run_dir / "config.json")["years"][args.split]  # the run's fold (E10.x: its own)
    predicted = pd.read_csv(args.run_dir / f"predictions_{args.split}_tiles.csv")
    pred = np.load(pred_path)
    assert len(pred) == len(predicted), f"{len(pred)} predicted tiles, {len(predicted)} tiles listed"
    assert (predicted.cube_id.str[:4].astype(int) == year).all(), f"predictions are not all of {year}"
    incomplete = pd.DataFrame(columns=["cube_id", "left", "top"])
    if args.incomplete:
        extra_path = args.run_dir / f"predictions_{args.split}_incomplete_seed{seed}.npy"
        if not extra_path.exists():
            sys.exit(f"No {extra_path.resolve()}: run scripts/predict.py --run-dir {args.run_dir} --split {args.split} "
                     f"--seeds {seed} --incomplete first.")
        incomplete = pd.read_csv(args.run_dir / f"predictions_{args.split}_incomplete_tiles.csv")
        pred = np.concatenate([pred, np.load(extra_path)])
        predicted = pd.concat([predicted, incomplete], ignore_index=True)
        assert len(pred) == len(predicted) and not predicted.cube_id.duplicated().any(), "tiles do not match"

    pred, tiles = region_tiles(year, predicted, pred)
    rows, cols, shape, origin = tile_grid(tiles.left.to_numpy(), tiles.top.to_numpy())
    class_ids = assemble(pred, rows, cols, shape)

    stem = f"map_{args.split}_with_incomplete_seed{seed}" if args.incomplete else f"map_{args.split}_seed{seed}"
    write_geotiff(args.run_dir / f"{stem}.tif", class_ids, origin, class_names())
    (args.run_dir / f"{stem}.json").write_text(json.dumps({
        "run": args.run_dir.name, "seed": seed, f"val_{SELECTION_METRIC}": val_score,
        "seed_choice": f"highest val {SELECTION_METRIC} of the run", "split": args.split, "year": year,
        "predictions": pred_path.name, "tiles_predicted": len(predicted),
        "tiles_without_prediction": len(tiles) - len(predicted),
        "incomplete_tiles": incomplete.to_dict(orient="records"),
        "incomplete_note": "left out of the split (Sentinel-2 series ends early); predicted for the map only, "
                           "never scored" if args.incomplete else None,
        "crs": f"EPSG:{EPSG}", "pixel_m": PIXEL_M, "upper_left": origin, "grid_tiles": shape}, indent=2))
    print(f"{args.run_dir.name}: seed {seed} (best val {SELECTION_METRIC} {val_score:.2f}), {args.split} year {year}, "
          f"grid {shape[0]} x {shape[1]} tiles = {class_ids.shape[0]} x {class_ids.shape[1]} px "
          f"({len(incomplete)} incomplete-series tiles, not scored; {len(tiles) - len(predicted)} without prediction)")
    print(f"saved {args.run_dir / stem}.tif and .json")


if __name__ == "__main__":
    main()
