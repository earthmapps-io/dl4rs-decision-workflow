"""Two models over the leave-one-year-out folds: macro F1, precision and recall, and their difference.

One column per metric. Bottom: score of each model per test year, the seed mean with whiskers +- the
standard deviation over the seeds (ddof 1), and right of the line the mean over the test years of the
seed-mean score with the 95% interval of Nadeau and Bengio (2003), from model_evaluation.py. Top:
mean difference A - B, paired by test year, with its Nadeau-Bengio interval. The seed whiskers show
training noise within a year only; the intervals of the mean are made of the variation between the
years.

Usage:
    python scripts/05_figures/plot_model_scores.py --comparison results/comparisons/model_evaluation_<a>__vs__<b>
Input:  <comparison>/corrected_t_test.csv, per_seed.csv, model_evaluation.json
Output: <comparison>/figures/model_scores.png and .pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

METRICS = {"f1_macro": "Macro F1", "precision": "Macro precision", "recall": "Macro recall"}
COLOURS = ("#7b5ea7", "#2a9d8f")        # model A, model B; as plot_model_comparison.py for A = TSViT, B = AEF
LABELS = {"TSViT": "Crop-Task", "AEF": "Crop-FM"}        # names of the experiments in the paper
FIGURE_WIDTH_IN = 7.16                  # both columns of the magazine
BAR_WIDTH = 0.38
OFFSET = 0.2                            # distance of each bar from the centre of its group
MEAN_GAP = 0.8                          # extra space between the last year and the mean
INK = "0.15"


def seed_stats(per_seed: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seed mean and seed standard deviation (ddof 1) in %, as (test year x experiment) tables."""
    grouped = per_seed.groupby(["test_year", "experiment"])[metric]
    return 100 * grouped.mean().unstack(), 100 * grouped.std(ddof=1).unstack()


def draw_column(top: plt.Axes, bottom: plt.Axes, mean: pd.DataFrame, sd: pd.DataFrame, t: pd.DataFrame,
                a: str, b: str) -> None:
    """One metric. mean, sd: (test year x experiment) in %; t: mean, low, high in % by quantity."""
    years = list(mean.index)
    x_years = np.arange(len(years), dtype=float)
    x_mean = len(years) + MEAN_GAP
    whisker = dict(ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=5)

    # top: mean paired difference (Nadeau-Bengio interval)
    r = t.loc["difference"]
    top.errorbar(x_mean, r["mean"], yerr=[[r["mean"] - r.low], [r.high - r["mean"]]], fmt="o", color=COLOURS[0],
                 markersize=4, ecolor=COLOURS[0], elinewidth=1.3, capsize=0, zorder=5)
    top.text(x_mean, r.high + 0.5, f"{r['mean']:+.1f}", ha="center", va="bottom", fontsize=6)
    top.axhline(0, color="0.3", linestyle=":", linewidth=1)

    # bottom: score of each model per year and its mean
    for model, shift, colour in ((b, -OFFSET, COLOURS[1]), (a, OFFSET, COLOURS[0])):
        bottom.bar(x_years + shift, mean[model], BAR_WIDTH, color=colour, linewidth=0)
        bottom.errorbar(x_years + shift, mean[model], yerr=sd[model], fmt="none", **whisker)
        r = t.loc[model]
        bottom.bar(x_mean + shift, r["mean"], BAR_WIDTH, color=colour, linewidth=0)
        bottom.errorbar(x_mean + shift, r["mean"], yerr=[[r["mean"] - r.low], [r.high - r["mean"]]], fmt="none",
                        **whisker)

    separator = len(years) - 1 + (MEAN_GAP + 1) / 2
    for ax in (top, bottom):
        ax.axvline(separator, color="0.6", linewidth=0.8)
    bottom.set_xticks([*x_years, x_mean], [f"\N{RIGHT SINGLE QUOTATION MARK}{y % 100:02d}" for y in years] + ["Mean"])


def plot(t: pd.DataFrame, per_seed: pd.DataFrame, a: str, b: str) -> plt.Figure:
    """t: mean, low, high in % by (metric, quantity); per_seed: rows of per_seed.csv (scores as fractions)."""
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "0.3", "xtick.color": "0.3", "ytick.color": "0.3"})
    fig, axes = plt.subplots(2, len(METRICS), figsize=(FIGURE_WIDTH_IN, 3.2), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1, 1.7], "hspace": 0.15, "wspace": 0.08})
    for column, (metric, title) in enumerate(METRICS.items()):
        top, bottom = axes[:, column]
        mean, sd = seed_stats(per_seed, metric)
        draw_column(top, bottom, mean, sd, t.loc[metric], a, b)
        top.set_title(title, fontsize=8)

    label_a, label_b = LABELS.get(a, a), LABELS.get(b, b)
    intervals = t.xs("difference", level="quantity").loc[list(METRICS)]
    axes[0, 0].set_ylim(min(0, intervals.low.min()) - 1.5, intervals.high.max() + 3)
    axes[0, 0].set_ylabel(f"{label_a} \N{MINUS SIGN}\n{label_b}, pp")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].set_ylabel("score (%)")
    for ax in axes.flat:
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes[0]:
        ax.spines["bottom"].set_visible(False)
    fig.supxlabel("Held-out test year", fontsize=7, y=0.0)

    # the whiskers (seed SD per year, Nadeau-Bengio interval for the mean) are explained in the caption
    handles = [Patch(color=COLOURS[1], label=label_b), Patch(color=COLOURS[0], label=label_a)]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparison", type=Path, required=True, help="output folder of model_evaluation.py")
    args = parser.parse_args()

    info = json.loads((args.comparison / "model_evaluation.json").read_text())
    t = pd.read_csv(args.comparison / "corrected_t_test.csv").set_index(["metric", "quantity"])[["mean", "low", "high"]]
    per_seed = pd.read_csv(args.comparison / "per_seed.csv")
    fig = plot(100 * t, per_seed, info["name_a"], info["name_b"])

    out = args.comparison / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"model_scores.{ext}", dpi=600 if ext == "pdf" else 300, bbox_inches="tight")
    print(f"saved {out / 'model_scores'}.png and .pdf")


if __name__ == "__main__":
    main()
