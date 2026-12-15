"""The cost of each model next to its scores: training time and memory, parameters, inference time and memory.

    python scripts/cost_table.py --matches <results>/matches

No model is run. The table is put together from what the other tools saved:
- training (per experiment, over its runs): hours per run, epochs until the run stopped, the epoch of the kept
  checkpoint, and the peak GPU memory. These are in the info.json of every exported run (export_matches.py), which
  copies them from the run's summary.json;
- inference (per experiment, from one run): every cost_inference*.csv in `<matches>/../summary_tiles`
  (benchmark_inference.py): parameters, and per batch size the time per tile, the model time per hectare and the
  peak GPU memory.

Times depend on the hardware: the device of the inference benchmark is in the table, and training times are those
of the GPU the runs were trained on. Parameters and operation counts are no substitute for measured time, so only
measured values are reported. Output: <matches>/../summary_tiles/cost_table.csv (or `--out`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection.match_files import exported_runs, read_info  # noqa: E402

TRAINING = ("hours", "epochs", "best_epoch", "peak_memory_gb")


def training_cost(matches: Path) -> pd.DataFrame:
    """One row per experiment: `runs`, the mean over its runs of `train_hours`, `epochs` and `best_epoch`, and
    `train_memory_gb` (the largest peak of any run). Runs exported without their training cost are left out."""
    rows = [{"experiment": info["experiment"], **info["training"]} for info in map(read_info, exported_runs(matches))
            if info.get("training") and all(info["training"].get(key) is not None for key in TRAINING)]
    if not rows:
        return pd.DataFrame(columns=["experiment", "runs", "train_hours", "epochs", "best_epoch", "train_memory_gb"])
    by = pd.DataFrame(rows).groupby("experiment")
    return pd.DataFrame({"runs": by.size(), "train_hours": by.hours.mean(), "epochs": by.epochs.mean(),
                         "best_epoch": by.best_epoch.mean(), "train_memory_gb": by.peak_memory_gb.max()}).reset_index()


def inference_cost(files: list[Path]) -> pd.DataFrame:
    """One row per experiment from the benchmark files: `parameters`, `device`, `tile_px`, and per batch size b the
    columns `ms_per_tile_b<b>`, `s_per_ha_b<b>` and `infer_memory_gb_b<b>`. An experiment timed twice is refused."""
    if not files:
        return pd.DataFrame(columns=["experiment"])
    rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    twice = rows[rows.duplicated(["experiment", "batch_size"], keep=False)]
    if len(twice):
        raise SystemExit(f"timed more than once: {sorted(twice.experiment.unique())} (keep one benchmark file each)")
    out = rows.groupby("experiment")[["parameters", "device", "tile_px"]].first()
    for column, name in (("ms_per_tile", "ms_per_tile"), ("s_per_ha", "s_per_ha"), ("peak_memory_gb", "infer_memory_gb")):
        wide = rows.pivot(index="experiment", columns="batch_size", values=column)
        out = out.join(wide.rename(columns=lambda b, name=name: f"{name}_b{b}"))
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", type=Path, required=True, help="the folder written by export_matches.py")
    ap.add_argument("--out", type=Path, help="default: <matches>/../summary_tiles/cost_table.csv")
    args = ap.parse_args()
    tables = args.matches.parent / "summary_tiles"
    table = training_cost(args.matches).merge(inference_cost(sorted(tables.glob("cost_inference*.csv"))),
                                              on="experiment", how="outer")
    if table.empty:
        raise SystemExit(f"no exported run in {args.matches} and no cost_inference*.csv in {tables}")
    out = args.out or tables / "cost_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.round(2).to_string(index=False))
    print(f"\nTraining: mean over the runs of an experiment, memory = the largest peak. Inference: one run per "
          f"experiment (benchmark_inference.py).\n→ {out}")


if __name__ == "__main__":
    main()
