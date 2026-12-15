"""LaTeX table of the per-class map accuracy of the 2025 maps (appendix B, Table B.III).

Reads the map validation of the two maps in the paper (TSViT seed 7778, AEF head seed 7779):
user's accuracy (precision), producer's accuracy (recall) and F1 per class, estimated from the
stratified sample, with 95% intervals (UA, PA: Olofsson et al. 2014; F1: bootstrap within strata).
Because every pixel of the region has a label, each estimate has a true value (census.csv). Intervals
that do not contain it are marked with a dagger.

Usage (from cs2_crop_timeseries/fm/), with the map_validation folders of the two 2025 maps
(after estimate_map_accuracy.py and map_census.py):
    python scripts/05_figures/table_map_classes.py \
        --task results/<TSViT import run>/test_2025/map_validation \
        --fm results/<AEF head run>/test_2025/map_validation \
        --out results/comparisons/table_map_classes_2025.tex
"""
import argparse
from pathlib import Path

import pandas as pd

LABELS = {"task": r"\CropTask{} (TSViT)", "fm": r"\CropFM{}"}  # column labels of the two maps
# Same order as the class table of appendix B (tab:cs2_classes): by share of the labelled area.
ORDER = ["Forest", "Meadow", "Water", "Winter Cereals", "Temporary Grassland", "Pasture", "Alpine Pasture",
         "Summer Cereals", "Oilseeds", "Built-up", "Root Crops", "Unproductive Area", "Annual Horticulture",
         "Orchard", "Pulses", "Wetland", "Spring Cereals", "Woody Crops", "Perennial Horticulture", "Greenhouses"]
METRICS = [("precision", "UA"), ("recall", "PA"), ("f1", "F1")]
MISS = r"$^\dagger$"


def cell(row: pd.Series) -> str:
    """'54 (44--64)' in percent, with MISS if the interval does not contain the census value.

    Normal-approximation intervals are clipped to 0-100 for display only; the census value lies in
    0-1, so clipping does not change whether it is contained.
    """
    lo, hi = max(row.ci_low, 0.0), min(row.ci_high, 1.0)
    miss = MISS if not row.ci_low <= row.census <= row.ci_high else ""
    return f"{100 * row.estimate:.0f} ({100 * lo:.0f}--{100 * hi:.0f}){miss}"


def per_class(folder: str) -> pd.DataFrame:
    """Rows: class name; columns: UA, PA, F1 as formatted cells."""
    acc = pd.read_csv(Path(folder) / "accuracy.csv")
    # Rice is excluded from every fold (configs: labels.excluded_classes); its rows are all zero
    acc = acc[acc.class_name.notna() & (acc.class_name != "Rice") & acc.metric.isin([m for m, _ in METRICS])]
    census = pd.read_csv(Path(folder) / "census.csv").rename(columns={"value": "census"})
    acc = acc.merge(census[["metric", "class_name", "census"]], on=["metric", "class_name"], how="left",
                    validate="one_to_one")
    assert acc.census.notna().all(), acc[acc.census.isna()]
    out = {label: acc[acc.metric == m].set_index("class_name").apply(cell, axis=1) for m, label in METRICS}
    return pd.DataFrame(out)


def sentence_case(name: str) -> str:
    return name[0] + name[1:].lower()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, required=True, help="map_validation folder of the Crop-Task (TSViT) map")
    p.add_argument("--fm", type=Path, required=True, help="map_validation folder of the Crop-FM map")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    tables = {LABELS[k]: per_class(getattr(args, k)) for k in LABELS}
    for t in tables.values():
        assert sorted(t.index) == sorted(ORDER), sorted(set(t.index) ^ set(ORDER))

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-class accuracy of the two 2025 maps, estimated from the stratified random sample "
        r"(\CropTask{} seed 7778, \CropFM{} seed 7779): user's accuracy (UA), producer's accuracy (PA) and F1 "
        r"in \%, with 95\% intervals (UA and PA: stratified estimators of \cite{Olofsson_2014}; F1: bootstrap "
        r"within strata). Each map class was sampled with at least 100 pixels. PA intervals that extend "
        r"beyond 0--100\% are clipped. The reference is the SwissCrop25 label, so the values describe "
        r"agreement with the labels. Because every pixel of the region has a label, each estimate can be "
        r"compared with its true value from the census of all labeled pixels. $^\dagger$Interval does not "
        r"contain the census value.}",
        r"\label{tab:cs2_map_classes}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "c" * 6 + "}",
        r"\hline",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{k}}}" for k in tables) + r" \\",
        r"\cline{2-4}\cline{5-7}",
        "Class & " + " & ".join(label for _ in tables for _, label in METRICS) + r" \\",
        r"\hline",
    ]
    for name in ORDER:
        cells = [tables[k].loc[name, label] for k in tables for _, label in METRICS]
        lines.append(f"{sentence_case(name):<23}& " + " & ".join(cells) + r" \\")
    n_miss = sum(c.endswith(MISS) for t in tables.values() for c in t.to_numpy().ravel())
    n_cells = sum(t.size for t in tables.values())
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}", ""]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}: {n_miss} of {n_cells} intervals do not contain the census value")


if __name__ == "__main__":
    main()
