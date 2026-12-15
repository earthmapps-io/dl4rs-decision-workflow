"""Macro F1 of the two maps per held-out year, estimated from the probability sample, with the census.

For each test year and map: the area-weighted macro F1 from the stratified sample (estimate_map_accuracy.py)
with its 95% bootstrap interval (within strata, percentile), and the census value, i.e. the macro F1 over
all labeled pixels of the region (= the test score of the map's seed in metrics.csv, map_census.py).
Right of the line: the mean over the test years. Its interval comes from averaging the bootstrap replicates
of the years draw by draw; the years have independent samples, so this covers the sampling uncertainty
of the five maps only, not the variation between years.

The bootstrap is recomputed here with the settings of estimate_map_accuracy.py (2,000 draws, seed 0),
because not every year saved its replicates, and checked against the interval saved in accuracy.csv.

Usage:
    python scripts/05_figures/plot_map_scores.py --run-a results/<tsvit run> --run-b results/<aef run>
Input:  <run>/test_<year>/map_validation/{design.csv, sample.csv, accuracy.csv}, <run>/test_<year>/metrics.csv
        and map_test_seed<s>.json (the seed of the map)
Output: results/comparisons/map_scores.csv and results/comparisons/figures/map_scores.png and .pdf
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from map_validation import accuracy_estimates, bootstrap_estimates, error_matrix_counts  # noqa: E402

YEARS = (2021, 2022, 2023, 2024, 2025)
N_BOOT, BOOT_SEED, CONFIDENCE = 2000, 0, 0.95      # as estimate_map_accuracy.py
COLOURS = ("#7b5ea7", "#2a9d8f")                  # map A (Crop-Task), map B (Crop-FM), as plot_model_scores.py
LABELS = ("Crop-Task", "Crop-FM")
FIGURE_WIDTH_IN = 3.5                             # one column of the magazine
BAR_WIDTH = 0.38
OFFSET = 0.2                                      # distance of each bar from the centre of its year
MEAN_GAP = 0.8                                    # extra space between the last year and the mean
INK = "0.15"


def year_scores(run: Path, year: int) -> tuple[dict, np.ndarray]:
    """Macro F1 of one map: estimate, interval and census (fractions), and its (N_BOOT,) bootstrap replicates."""
    folder = run / f"test_{year}" / "map_validation"
    design = pd.read_csv(folder / "design.csv").sort_values("stratum")
    sample = pd.read_csv(folder / "sample.csv")
    k = len(design) - 1
    counts = error_matrix_counts(sample.map_class, sample.reference_class, k)
    assert counts.sum(axis=1).tolist() == design.n.tolist(), f"{folder}: sample.csv does not match design.csv"
    n_pixels = design.pixels.to_numpy()

    estimate = accuracy_estimates(counts, n_pixels)["f1_macro"]
    reps = bootstrap_estimates(counts, n_pixels, N_BOOT, np.random.default_rng(BOOT_SEED))["f1_macro"]
    low, high = np.percentile(reps, [50 * (1 - CONFIDENCE), 50 * (1 + CONFIDENCE)])

    saved = pd.read_csv(folder / "accuracy.csv").query("metric == 'f1_macro'").iloc[0]
    assert np.allclose([estimate, low, high], [saved.estimate, saved.ci_low, saved.ci_high]), \
        f"{folder}: recomputed interval differs from accuracy.csv"

    (seed_file,) = (run / f"test_{year}").glob("map_test_seed*.json")
    seed = int(seed_file.stem.removeprefix("map_test_seed"))
    metrics = pd.read_csv(run / f"test_{year}" / "metrics.csv")
    census = metrics.query("seed == @seed and split == 'test' and metric == 'f1_macro'").value.item()
    return {"year": year, "map_seed": seed, "n_sample": int(counts.sum()), "estimate": estimate,
            "ci_low": low, "ci_high": high, "census": census}, reps


def map_table(run: Path, name: str) -> pd.DataFrame:
    """One row per test year and one for the mean over the years, scores as fractions."""
    rows, reps = zip(*(year_scores(run, y) for y in YEARS))
    table = pd.DataFrame(rows)
    mean_reps = np.mean(reps, axis=0)               # draw by draw over the years' independent samples
    low, high = np.percentile(mean_reps, [50 * (1 - CONFIDENCE), 50 * (1 + CONFIDENCE)])
    mean = {"year": "mean", "map_seed": np.nan, "n_sample": table.n_sample.sum(), "estimate": table.estimate.mean(),
            "ci_low": low, "ci_high": high, "census": table.census.mean()}
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)
    table.insert(0, "map", name)
    table["census_in_interval"] = (table.ci_low <= table.census) & (table.census <= table.ci_high)
    return table


def plot(tables: list[pd.DataFrame]) -> plt.Figure:
    """tables: map_table of map A and map B."""
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "0.3", "xtick.color": "0.3", "ytick.color": "0.3"})
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.4))
    x = np.append(np.arange(len(YEARS), dtype=float), len(YEARS) + MEAN_GAP)
    for table, shift, colour in zip(tables, (OFFSET, -OFFSET), COLOURS):
        s = 100 * table[["estimate", "ci_low", "ci_high", "census"]]
        ax.bar(x + shift, s.estimate, BAR_WIDTH, color=colour, linewidth=0, zorder=3)
        ax.errorbar(x + shift, s.estimate, yerr=[s.estimate - s.ci_low, s.ci_high - s.estimate], fmt="none",
                    ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=4)
        # census: a white-edged black line across the bar, so it stays visible where it meets the whisker
        ax.hlines(s.census, x + shift - BAR_WIDTH / 2, x + shift + BAR_WIDTH / 2, color="white", linewidth=2.6,
                  zorder=5)
        ax.hlines(s.census, x + shift - BAR_WIDTH / 2, x + shift + BAR_WIDTH / 2, color=INK, linewidth=1.2,
                  zorder=6)

    ax.axvline(len(YEARS) - 1 + (MEAN_GAP + 1) / 2, color="0.6", linewidth=0.8)
    ax.set_xticks(x, [f"\N{RIGHT SINGLE QUOTATION MARK}{y % 100:02d}" for y in YEARS] + ["Mean"])
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Map macro F1 (%)")
    ax.set_xlabel("Held-out test year")
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)

    handles = [Patch(color=COLOURS[1], label=LABELS[1]), Patch(color=COLOURS[0], label=LABELS[0]),
               Line2D([], [], color=INK, linewidth=1.2, label="Census")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-a", type=Path, required=True, help="run of map A (Crop-Task, TSViT)")
    parser.add_argument("--run-b", type=Path, required=True, help="run of map B (Crop-FM, AEF head)")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "comparisons")
    args = parser.parse_args()

    tables = [map_table(args.run_a, LABELS[0]), map_table(args.run_b, LABELS[1])]
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(args.out / "map_scores.csv", index=False)
    print(result.assign(**{c: (100 * result[c]).round(1) for c in ("estimate", "ci_low", "ci_high", "census")})
          .to_string(index=False))

    fig = plot(tables)
    (args.out / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / "figures" / f"map_scores.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {args.out / 'map_scores.csv'} and {args.out / 'figures' / 'map_scores'}.png and .pdf")


if __name__ == "__main__":
    main()
