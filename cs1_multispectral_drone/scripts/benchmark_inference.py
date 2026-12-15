"""Inference time and memory of trained models, one run per experiment, all measured the same way.

    python scripts/benchmark_inference.py --results <results>                  # one run of every experiment
    python scripts/benchmark_inference.py --run <results>/<run_id> [<results>/<run_id> ...]

For each run: best.pt on `--tiles` validation tiles of the most common tile size, held in memory, at each of
`--batch-sizes` (src/detection/timing.py: passes that are not timed first, then the median of `--repeats` timed
passes, with the GPU finished before the clock is read). The time covers moving a batch to the device, the model
and decoding its boxes, in full precision as every evaluation here; reading tiles from disk is not in it. The speed
of a model does not depend on its seed or fold, so with `--results` one run per experiment is timed (`--fold`,
`--seed`).

Columns: experiment, run_id, tile_px, batch_size, n_tiles, ms_per_tile, tiles_per_s, seconds_min, seconds_max (the
fastest and slowest pass: other jobs on the node add noise), peak_memory_gb, s_per_ha (model time for one hectare
on the 50 % lattice of the map-level inference), parameters, device, torch, precision.
Only validation tiles are read. Output: <results>/summary_tiles/cost_inference.csv, or `--out`. The paper's times
were measured on one NVIDIA B200, each model alone on the GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import rasterio  # noqa: F401  (import before torch: Windows DLL order)
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_matches import load_run, trained_runs  # noqa: E402
from src.detection.dfine import predict  # noqa: E402
from src.detection.experiments import experiment_name  # noqa: E402
from src.detection.samples import NativeTiles, collate_for, ms_reading  # noqa: E402
from src.detection.timing import benchmark  # noqa: E402


def benchmark_run(run: Path, device: torch.device, batch_sizes: list[int], n_tiles: int, warmup: int, repeats: int,
                  tiles_root: Path | None = None) -> pd.DataFrame:
    """The rows of one run: its model on `n_tiles` of its validation tiles of the most common tile size."""
    cfg, _, det, tables, fold, code_to_class = load_run(run, device, tiles_root)
    tiles = fold.val_eval[fold.val_eval.rgb_width_px == fold.val_eval.rgb_width_px.mode().max()].head(n_tiles)
    dataset = NativeTiles(Path(cfg["tiles_root"]), tiles, tables["tile_trees"], code_to_class, fold=fold.name,
                          **ms_reading(cfg))
    samples = [dataset[i] for i in range(len(dataset))]
    rows = benchmark(lambda batch: predict(det, batch, device, cfg["score_floor"]), samples, collate_for(cfg), device,
                     batch_sizes, float((tiles.right - tiles.left).median()), warmup, repeats)
    return pd.DataFrame(rows).assign(
        experiment=experiment_name(cfg), run_id=cfg["run_id"],
        tile_px=int(tiles.rgb_width_px.max()), parameters=sum(p.numel() for p in det.model.parameters()),
        precision="fp32")


def one_per_experiment(runs: list[Path]) -> list[Path]:
    """The first run (by folder name) of each experiment among `runs`."""
    first = {}
    for run in sorted(runs):
        first.setdefault(experiment_name(json.loads((run / "config.json").read_text())["config"]), run)
    return list(first.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, nargs="+", help="run folders")
    ap.add_argument("--results", type=Path, help="a results folder: one run per experiment")
    ap.add_argument("--fold", default="F9", help="with --results: the fold of the timed runs")
    ap.add_argument("--seed", type=int, default=0, help="with --results: the seed of the timed runs")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--tiles", type=int, default=64, help="tiles of the benchmark")
    ap.add_argument("--warmup", type=int, default=2, help="passes that are not timed")
    ap.add_argument("--repeats", type=int, default=3, help="timed passes (the median is reported)")
    ap.add_argument("--tiles-root", type=Path, help="the tile build, if it is not where the run recorded it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, help="default: <results>/summary_tiles/cost_inference.csv")
    args = ap.parse_args()
    if bool(args.run) == bool(args.results):
        raise SystemExit("give --run or --results")
    if args.run:
        runs, results = args.run, args.run[0].parent
    else:
        runs = one_per_experiment(trained_runs(args.results, fold=args.fold, seed=args.seed))
        results = args.results
        if not runs:
            raise SystemExit(f"no trained run in {args.results} for fold {args.fold}, seed {args.seed}")
    tables = []
    for run in runs:
        tables.append(benchmark_run(run, torch.device(args.device), args.batch_sizes, args.tiles, args.warmup,
                                    args.repeats, args.tiles_root))
        print(tables[-1][["experiment", "batch_size", "ms_per_tile", "s_per_ha", "peak_memory_gb", "parameters"]]
              .round(3).to_string(index=False), flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                      # the next run may be a larger model
    out = args.out or results / "summary_tiles" / "cost_inference.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(out, index=False)
    print(f"{len(runs)} model(s) on {tables[0].device.iloc[0]} → {out}")


if __name__ == "__main__":      # the data-loader workers import this file again on Windows
    main()
