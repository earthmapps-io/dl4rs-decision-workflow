"""Predict every tile of the validation or test year with the tested model of a run, for the class map.

For each seed: load results/<run_id>/seed<seed>/model.pth (the epoch with the best validation mIoU),
rebuild the model as it was trained, predict the split's year (all tiles) and save the class ids. How:
src/prediction.py. scripts/make_map.py then turns the predictions into a map of the region.

Run from cs2_crop_timeseries/ on Linux (needs the ROI copy and model.pth):
    python scripts/predict.py --run-dir results/E10.2_test_2025 --split val
    python scripts/predict.py --run-dir results/E10.2_test_2025 --split test --seeds 7777 7778
    python scripts/predict.py --run-dir results/smoke/E10.2_test_2021 --split val --n-tiles 4      # smoke test
Output: <run-dir>/predictions_<split>_seed<seed>.npy   uint8 (N, 128, 128) class ids (lv2, 0 = background)
        <run-dir>/predictions_<split>_tiles.csv        cube_id, left, top of the N tiles, in that order
It also prints the scores of the predictions on the split. Predicting the test year is an explicit,
separate step (--split test): make every decision on validation first.

For the map only, --incomplete predicts the cubes the split leaves out instead (2025: 8 cubes whose
Sentinel-2 series ends on 27 July). They were never trained or scored on, and the model never saw a series
that ends in July, so their predictions are of lower quality; they are saved apart and never scored:
    python scripts/predict.py --run-dir results/E10.2_test_2025 --split test --seeds 7778 --incomplete
Output: <run-dir>/predictions_test_incomplete_seed<seed>.npy and predictions_test_incomplete_tiles.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the case-study folder, so `import src` works

from src.prediction import predict  # noqa: E402  (after the path is set)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--run-dir", type=Path, required=True, help="results/<run_id>")
    cli.add_argument("--split", choices=["val", "test"], required=True)
    cli.add_argument("--seeds", type=int, nargs="+", default=None,
                     help="seeds to predict (default: all seeds in the run's config.json)")
    cli.add_argument("--n-tiles", type=int, default=None, help="only the first n tiles (smoke test)")
    cli.add_argument("--incomplete", action="store_true",
                     help="the cubes the split leaves out (series ends early) instead; for the map only, never scored")
    a = cli.parse_args()
    for out in predict(a.run_dir, a.split, a.seeds, a.n_tiles, a.incomplete):
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
