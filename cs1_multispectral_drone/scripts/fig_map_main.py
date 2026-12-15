"""Main result figure of the tree case study: the evaluation on the merged tree maps of the held-out areas, for
D-FINE-S with the three inputs (Tree-Task) and the frozen DINOv3 backbone with the same detection head (Tree-FM).

    python scripts/fig_map_main.py --maps <results>/summary_maps [--out figures]

Two panels in one row, from map_runs_test.csv and map_paired_test_common_cell25.csv (scripts/bootstrap_maps.py):
(a) Average precision per held-out area and its mean over the four areas: bar = mean of the three seeds, whisker =
    ± 1 standard deviation of the three seeds (in the last group, of the mean of the areas for each seed).
(b) Paired differences A − B in the mean AP of the four maps: point = difference of the seed means, bar = 95 %
    interval of the paired bootstrap over 25 m cells (the same draws for A and B), and at the right the number of
    held-out areas in which A had the higher AP.
F1, precision, recall and the count ratio are in the map table (scripts/make_tables.py). Writes fig_map_main_s.pdf
and .png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

DOUBLE_COLUMN_IN = 7.16                    # IEEE two-column width
INK, INK_SECONDARY, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#ffffff"
FOLDS = {"F7": "aoi7", "F8": "aoi8", "F9": "aoi9", "F10": "aoi10"}
AREAS, LAST = list(FOLDS.values()), "all"
AREA_LABEL = {"aoi7": "AOI7", "aoi8": "AOI8", "aoi9": "AOI9", "aoi10": "AOI10"}
S, FM = "dfine_{}_v1 s", "fm_v1 dinov3_sat_vitl16_frozen"
LOOK = {S.format("rgb"): ("Tree-Task, RGB", "#D6C4E4"), S.format("ms"): ("Tree-Task, MS", "#AD89C9"),
        S.format("fusion"): ("Tree-Task, RGB + MS", "#7030A0"), FM: ("Tree-FM, RGB", "#1E9E8A")}
PAIRS = [(S.format("ms"), S.format("rgb"), "MS − RGB"),
         (S.format("fusion"), S.format("rgb"), "RGB + MS − RGB"),
         (S.format("fusion"), S.format("ms"), "RGB + MS − MS"),
         (FM, S.format("rgb"), "Tree-FM −\nTree-Task (RGB)")]
DIFFERENCE_XLIM = (-0.012, 0.036)          # holds every 95 % interval of the four map differences
NAME = "fig_map_main_s"


def apply_style() -> None:
    """Sans-serif text sized for a figure printed at about two thirds of its size, hairline grid, recessive axes."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 10,
        "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
        "lines.linewidth": 1.5, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 300,
        "savefig.bbox": "tight", "legend.frameon": False,
    })


def seed_scores(runs: pd.DataFrame, experiment: str, metric: str) -> dict[str, list[float]]:
    """Area → the score of each seed; LAST → the mean of the four maps for each seed."""
    part = runs[(runs.experiment == experiment) & (runs.target == "common") & (runs.area != "all")]
    counts = part.groupby(["fold", "area"]).seed.nunique()
    if len(part) == 0 or (counts != 3).any() or set(part.area) != set(AREAS):
        raise SystemExit(f"{experiment}: not mapped with three seeds in every held-out area")
    per_area = part.groupby(["area", "seed"])[metric].mean().unstack("seed")
    return {**{a: per_area.loc[a].tolist() for a in AREAS}, LAST: part.groupby("seed")[metric].mean().tolist()}


def paired_rows(paired: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """The rows of the pair (a, b), read as A − B whichever way the table holds the pair."""
    rows = paired[(paired.experiment_a == a) & (paired.experiment_b == b)]
    if len(rows):
        return rows
    rows = paired[(paired.experiment_a == b) & (paired.experiment_b == a)]
    return rows.assign(experiment_a=a, experiment_b=b, difference=-rows.difference, ci_low=-rows.ci_high,
                       ci_high=-rows.ci_low)


def bars(ax, seeds: dict[str, dict[str, list[float]]], groups: list[str], labels: list[str]) -> None:
    """One group of bars per entry of `groups`, the last one (the mean) set apart; per experiment a bar of the mean
    of its seed scores with a whisker of ± 1 standard deviation. seeds: experiment → group → score of each seed."""
    centre = {g: i + (0.35 if i == len(groups) - 1 else 0) for i, g in enumerate(groups)}
    step = 0.86 / len(seeds)                                # a group fills 0.86 of the distance between groups
    for k, experiment in enumerate(seeds):
        colour = LOOK[experiment][1]
        x = [centre[g] + (k - (len(seeds) - 1) / 2) * step for g in groups]
        scores = [pd.Series(seeds[experiment][g]) for g in groups]
        ax.bar(x, [s.mean() for s in scores], width=step - 0.025, zorder=2, color=colour, edgecolor=colour, lw=0)
        ax.errorbar(x, [s.mean() for s in scores], yerr=[s.std(ddof=1) for s in scores], fmt="none",
                    ecolor=INK, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4)
    ax.axvline((centre[groups[-2]] + centre[groups[-1]]) / 2, color=AXIS, lw=0.6)
    ax.set_xticks([centre[g] for g in groups], labels)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.55, centre[groups[-1]] + 0.55)


def difference_panel(ax, rows: list[tuple[str, float, float, float]], ahead: list[int], areas: int,
                     xlim: tuple[float, float]) -> None:
    """One row per comparison: (label, difference A − B, lower and upper limit of its 95 % paired interval), as a
    point on a bar, with a line at zero, and the number of the `areas` held-out areas in which A scored higher in a
    column at the right."""
    for i, (_, difference, low, high) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([low, high], [y, y], color=INK, lw=2.2, solid_capstyle="butt", zorder=2)
        ax.plot(difference, y, marker="o", ms=5.5, color=INK, ls="", zorder=3)
        ax.text(1.14, y, f"{ahead[i]}/{areas}", transform=ax.get_yaxis_transform(), ha="center", va="center",
                fontsize=10, color=INK)
    ax.text(1.14, 1.0, "Areas with\nA > B", transform=ax.transAxes, ha="center", va="top", fontsize=9,
            fontweight="bold", color=INK)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.05)                     # room for the heading of the counts
    low, high = min(0, min(r[2] for r in rows)), max(r[3] for r in rows)
    if low < xlim[0] or high > xlim[1]:
        raise SystemExit(f"an interval ({low:.3f} to {high:.3f}) leaves the fixed axis {xlim}")
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(MultipleLocator(0.01))       # a tick every 0.01, so that two decimals name it exactly
    ax.xaxis.set_major_formatter("{x:.2f}")
    ax.grid(axis="y", visible=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=Path, required=True, help="the summary_maps folder written by bootstrap_maps.py")
    ap.add_argument("--out", type=Path, default=Path("figures"), help="folder of the figure")
    args = ap.parse_args()
    apply_style()
    runs = pd.read_csv(args.maps / "map_runs_test.csv")
    paired = pd.read_csv(args.maps / "map_paired_test_common_cell25.csv")
    paired = paired[paired.metric == "ap"]
    scores = {e: seed_scores(runs, e, "ap") for e in LOOK}
    differences, ahead = [], []
    for a, b, label in PAIRS:
        part = paired_rows(paired, a, b)
        mean, areas = part[part.fold == "mean"].iloc[0], part[part.fold.isin(list(FOLDS))]
        if len(areas) != len(FOLDS):
            raise SystemExit(f"{a} − {b}: {len(areas)} folds in the paired table, not {len(FOLDS)}")
        differences.append((label, mean.difference, mean.ci_low, mean.ci_high))
        ahead.append(int((areas.difference > 0).sum()))
        from_runs = sum(scores[a][LAST]) / 3 - sum(scores[b][LAST]) / 3      # the two tables must agree
        if abs(mean.difference - from_runs) > 2e-3:
            raise SystemExit(f"{label}: {mean.difference:.4f} in the paired table, {from_runs:.4f} from the runs")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_IN, 2.9),
                                 gridspec_kw={"width_ratios": [1.6, 1.05], "wspace": 0.56})
    bars(ax, scores, AREAS + [LAST], [AREA_LABEL[a] for a in AREAS] + ["Mean"])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Held-out area")
    ax.set_ylabel("Average precision")
    ax.set_title("(a) Average precision on the merged maps", loc="left")
    ax.legend([Patch(facecolor=colour, edgecolor=colour, lw=0) for _, colour in LOOK.values()],
              [label for label, _ in LOOK.values()], loc="lower left", bbox_to_anchor=(-0.02, 1.12), ncol=4,
              handlelength=1.3, columnspacing=1.0, handletextpad=0.5, borderaxespad=0)
    difference_panel(bx, differences, ahead, len(AREAS), DIFFERENCE_XLIM)
    bx.set_xlabel("Difference in AP (A − B)")
    # starts above the row labels, left of the axes, so that the title stays inside the figure
    bx.set_title("(b) Paired differences, mean of held-out areas", loc="left", x=-0.6)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"{NAME}.{ext}")
    print(f"→ {args.out / (NAME + '.pdf')}")
    for e in LOOK:                                           # the drawn values, to compare with the map table
        print(f"{e:32s} AP " + " ".join(f"{sum(scores[e][g]) / 3:.3f}" for g in AREAS + [LAST]) + "   seed SD "
              + " ".join(f"{pd.Series(scores[e][g]).std(ddof=1):.3f}" for g in AREAS + [LAST]))
    print("paired differences in mean AP [95 % paired interval], areas with A > B:\n  " + "\n  ".join(
        f"{label.replace(chr(10), ' '):28s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {n} of {len(AREAS)}"
        for (label, d, lo, hi), n in zip(differences, ahead)))


if __name__ == "__main__":
    main()
