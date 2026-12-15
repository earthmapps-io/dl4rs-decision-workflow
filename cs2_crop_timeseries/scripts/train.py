"""Train one run, or list the runs of experiments.

Run from cs2_crop_timeseries/ on Linux:
    python scripts/train.py configs/experiments/E10.2.yaml --seed 7777 --fold test_2021   # TSViT, one fold and seed
    python scripts/train.py configs/experiments/E1.0b.yaml --seed 7777 --month 8           # one month of the date sweep
    python scripts/train.py configs/experiments/E10.1.yaml --seed 7777 --fold test_2021   # U-Net, after the sweep
    python scripts/train.py configs/experiments/E10.2.yaml --seed 7777 --fold test_2021 --resume   # continue a run
    python scripts/train.py configs/experiments/E10.2.yaml --seed 7777 --fold test_2021 --smoke    # quick check
    python scripts/train.py --list configs/experiments/*.yaml [--todo]                     # one command per run

--list prints one training command per run (for a cluster job array or a loop on one machine); with
--todo only the runs without test results. --smoke trains the same run for one epoch on a few cubes,
into results/smoke/; its scores mean nothing. What a run is and what it writes: src/training.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the case-study folder, so `import src` works

from src.training import list_runs, train  # noqa: E402  (after the path is set)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("experiments", nargs="+", help="configs/experiments/<run_id>.yaml (several only with --list)")
    cli.add_argument("--seed", type=int)
    cli.add_argument("--month", type=int, help="the month of one E1.0b run (or of a single-date smoke test)")
    cli.add_argument("--fold", help="the fold of one run of a leave-one-year-out experiment (E10.x), e.g. test_2021")
    cli.add_argument("--learning-rate", type=float, help="a grid point of a tuning experiment (or of a smoke test)")
    cli.add_argument("--weight-decay", type=float, help="a grid point of a tuning experiment (or of a smoke test)")
    cli.add_argument("--resume", action="store_true", help="continue an interrupted run after its last completed epoch")
    cli.add_argument("--smoke", action="store_true", help="one epoch on a few cubes, into results/smoke/")
    cli.add_argument("--list", action="store_true", help="print the runs of the experiments instead of training")
    cli.add_argument("--todo", action="store_true", help="with --list: only runs without test results")
    a = cli.parse_args()

    if a.list:
        for path in a.experiments:
            for command, done in list_runs(path):
                if not (a.todo and done):
                    print(command)
    elif len(a.experiments) == 1 and a.seed is not None:
        point = {k: v for k, v in {"learning_rate": a.learning_rate, "weight_decay": a.weight_decay}.items()
                 if v is not None}
        train(a.experiments[0], a.seed, a.month, a.resume, a.smoke, point or None, a.fold)
    else:
        cli.error("training needs exactly one experiment and --seed")


if __name__ == "__main__":
    main()
