"""The result tables of the tree case study, written from the summary files of the two bootstrap scripts.

    python scripts/make_tables.py --maps <results>/summary_maps --tiles <matches>/../summary_tiles --out tables
    python scripts/make_tables.py --maps <results>/summary_maps --size l --out tables       # D-FINE-L, maps only

Tables (LaTeX `tabular` and the same numbers as CSV):
- tab_map_results: the configurations on the merged maps of the held-out areas. Average precision per area (mean of
  the seeds), the mean of the four areas and their standard deviation (n − 1); at the threshold of each run's
  validation map the mean F1, precision and recall, and the count ratio per area and pooled over the areas.
- tab_differences: A − B as the mean of the four areas, in average precision and in F1-score (at the threshold of
  each run's validation map) on the maps, and in average precision on the tiles, with the 95 % interval of the
  paired bootstrap (within the areas), the standard deviation of the four per-area differences and the number of
  areas in which A scored higher (between the areas). Needs --tiles for its last part.
- tab_tile_results (with --tiles): average precision on the non-overlapping tiles of the held-out areas, and the
  inference time per tile when --cost names a table of scripts/cost_table.py.

Inputs: map_runs_test.csv, map_summary_test_common.csv, map_bootstrap_test_common_cell25.csv and
map_paired_test_common_cell25.csv (scripts/bootstrap_maps.py); bootstrap_block5.csv and paired_block5.csv
(scripts/bootstrap_tiles.py). Nothing is typed by hand: every cell is read from these files.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

FOLDS = {"F7": "aoi7", "F8": "aoi8", "F9": "aoi9", "F10": "aoi10"}
AREA_LABEL = {"aoi7": "AOI7", "aoi8": "AOI8", "aoi9": "AOI9", "aoi10": "AOI10"}
INPUT_LABEL = {"rgb": "RGB", "ms": "MS", "fusion": "RGB\\,+\\,MS"}
FM = "fm_v1 dinov3_sat_vitl16_frozen"


def configurations(size: str) -> list[tuple[str, str, str]]:
    """(experiment, model, input) of the columns: D-FINE of `size` with the three inputs and, for the size of the
    paper (s), the frozen DINOv3 backbone with the same detection head."""
    dfine = [(f"dfine_{name}_v1 {size}", f"D-FINE-{size.upper()}", INPUT_LABEL[name]) for name in INPUT_LABEL]
    return dfine + ([(FM, "DINOv3 (frozen)", "RGB")] if size == "s" else [])


def pairs(size: str) -> list[tuple[str, str, str]]:
    """(A, B, label) of the compared pairs."""
    name = "dfine_{}_v1 " + size
    out = [(name.format("ms"), name.format("rgb"), "MS $-$ RGB"),
           (name.format("fusion"), name.format("rgb"), "RGB\\,+\\,MS $-$ RGB"),
           (name.format("fusion"), name.format("ms"), "RGB\\,+\\,MS $-$ MS")]
    return out + ([(FM, name.format("rgb"), "DINOv3 $-$ D-FINE-S (RGB)")] if size == "s" else [])


def signed(value: float) -> str:
    return f"${value:+.3f}$"


def bracket(low: float, high: float) -> str:
    return f"[${low:+.3f}$, ${high:+.3f}$]"


def tabular(spec: str, head: list[str], rows: list[str]) -> str:
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *head, "\\midrule", *rows, "\\bottomrule",
                      "\\end{tabular}"]) + "\n"


def model_head(models: list[str], inputs: list[str]) -> list[str]:
    """The head of a table with one column per configuration: one cell per run of columns of the same model, a rule
    under each, and a second line with the inputs. The first column holds the row labels."""
    spans, rules, first = [], [], 2
    for model, run in itertools.groupby(models):
        width = len(list(run))
        spans.append(f"\\multicolumn{{{width}}}{{c}}{{{model}}}")
        rules.append(f"\\cmidrule(lr){{{first}-{first + width - 1}}}")
        first += width
    return [" & " + " & ".join(spans) + " \\\\", " ".join(rules), " & " + " & ".join(inputs) + " \\\\"]


def paired_rows(paired: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """The rows of the pair (a, b) of a paired table, which may hold it as (a, b) or as (b, a): in the second case
    the differences and their limits are negated and swapped, so that the result always reads A − B."""
    rows = paired[(paired.experiment_a == a) & (paired.experiment_b == b)]
    if len(rows):
        return rows
    rows = paired[(paired.experiment_a == b) & (paired.experiment_b == a)]
    if rows.empty:
        raise SystemExit(f"the pair {a} − {b} is not in the paired table")
    return rows.assign(experiment_a=a, experiment_b=b, difference=-rows.difference, ci_low=-rows.ci_high,
                       ci_high=-rows.ci_low)


def area_means(runs: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """Seed means of one experiment per held-out area, in the order of the folds (index: area)."""
    part = runs[(runs.experiment == experiment) & (runs.target == "common") & (runs.area != "all")]
    if part.empty:
        raise SystemExit(f"no runs of {experiment!r} in map_runs_test.csv")
    means = part.groupby("area").mean(numeric_only=True)
    return means.loc[[a for a in FOLDS.values() if a in means.index]]


def map_results(maps: Path, size: str) -> tuple[str, pd.DataFrame]:
    """tab_map_results: its LaTeX and its numbers (one row per table row, one column per configuration)."""
    runs = pd.read_csv(maps / "map_runs_test.csv")
    summary = pd.read_csv(maps / "map_summary_test_common.csv").set_index(["experiment", "metric"])
    boot = pd.read_csv(maps / "map_bootstrap_test_common_cell25.csv")
    columns = configurations(size)
    rows: dict[tuple[str, str], list[float]] = {}
    for experiment, _, _ in columns:
        means = area_means(runs, experiment)
        mean = boot[(boot.experiment == experiment) & (boot.area == "mean")].set_index("metric").estimate
        if abs(means.ap.mean() - mean["ap"]) > 5e-4:
            raise SystemExit(f"{experiment}: the mean of the area APs is not the mean AP of the bootstrap table")
        values = {("Average precision", AREA_LABEL[a]): means.ap[a] for a in means.index}
        values |= {("Average precision", "Mean"): mean["ap"], ("Average precision", "SD (areas)"): means.ap.std(),
                   ("At the threshold", "F1-score"): mean["f1"],
                   ("At the threshold", "Precision"): summary.loc[(experiment, "precision"), "mean_of_areas"],
                   ("At the threshold", "Recall"): summary.loc[(experiment, "recall"), "mean_of_areas"]}
        values |= {("Count ratio", AREA_LABEL[a]): means.count_ratio[a] for a in means.index}
        values[("Count ratio", "Pooled")] = summary.loc[(experiment, "count_ratio"), "pooled_mean"]
        for key, value in values.items():
            rows.setdefault(key, []).append(float(value))
    n = len(columns) + 1

    def lines(block: str, digits: int, indent: bool = True) -> list[str]:
        return [" & ".join([("\\quad " if indent else "") + label, *(f"{v:.{digits}f}" for v in values)]) + " \\\\"
                for (b, label), values in rows.items() if b == block]
    body = [f"\\multicolumn{{{n}}}{{l}}{{\\emph{{Average precision}}}} \\\\", *lines("Average precision", 3),
            "\\midrule", f"\\multicolumn{{{n}}}{{l}}{{\\emph{{At the threshold of the validation map}}}} \\\\",
            *lines("At the threshold", 3, indent=False), f"\\multicolumn{{{n}}}{{l}}{{Count ratio}} \\\\",
            *lines("Count ratio", 2)]
    data = pd.DataFrame([{"block": b, "row": label, **dict(zip([c[0] for c in columns], values))}
                         for (b, label), values in rows.items()])
    return tabular("l" + "c" * len(columns), model_head([c[1] for c in columns], [c[2] for c in columns]), body), data


def differences(maps: Path, tiles: Path | None, size: str) -> tuple[str, pd.DataFrame]:
    """tab_differences: its LaTeX and its numbers (one row per part of the table and pair)."""
    on_maps = pd.read_csv(maps / "map_paired_test_common_cell25.csv")
    parts = {"Merged maps, average precision": (on_maps, "ap"),
             "Merged maps, F1-score at the threshold of the validation map": (on_maps, "f1")}
    if tiles is not None:
        table = pd.read_csv(tiles / "paired_block5.csv")
        parts["Tiles, average precision"] = (table[table.split == "test"], "ap")
    data = []
    for level, (table, metric) in parts.items():
        for a, b, label in pairs(size):
            part = paired_rows(table[table.metric == metric], a, b)
            mean, areas = part[part.fold == "mean"].iloc[0], part[part.fold.isin(list(FOLDS))]
            if len(areas) != len(FOLDS):
                raise SystemExit(f"{level}, {a} − {b}: {len(areas)} held-out areas in the paired table")
            data.append({"level": level, "a": a, "b": b, "label": label, "difference": mean.difference,
                         "ci_low": mean.ci_low, "ci_high": mean.ci_high, "sd_areas": areas.difference.std(),
                         "areas_a_higher": int((areas.difference > 0).sum()), "n_areas": len(areas)})
    data = pd.DataFrame(data)
    body = []
    for level in parts:
        body += ([] if not body else ["\\midrule"]) + [f"\\multicolumn{{5}}{{l}}{{\\emph{{{level}}}}} \\\\"]
        body += [" & ".join([f"\\quad {r.label}", signed(r.difference), bracket(r.ci_low, r.ci_high),
                             f"{r.sd_areas:.3f}", f"{r.areas_a_higher} of {r.n_areas}"]) + " \\\\"
                 for r in data[data.level == level].itertuples()]
    head = [" & & Within the areas & \\multicolumn{2}{c}{Between the areas} \\\\",
            "\\cmidrule(lr){3-3} \\cmidrule(lr){4-5}",
            "Comparison ($A - B$) & Difference & 95\\% interval & SD & Areas with $A > B$ \\\\"]
    return tabular("lcccc", head, body), data.drop(columns="label")


def tile_results(tiles: Path, cost: Path | None, size: str) -> tuple[str, pd.DataFrame]:
    """tab_tile_results: its LaTeX and its numbers."""
    boot = pd.read_csv(tiles / "bootstrap_block5.csv")
    boot = boot[(boot.split == "test") & (boot.metric == "ap") & (boot.seed.astype(str) == "mean")]
    times = pd.read_csv(cost).set_index("experiment").ms_per_tile_b8 if cost else None
    columns = configurations(size)
    rows: dict[str, list[str]] = {}
    for experiment, _, _ in columns:
        ap = boot[boot.experiment == experiment].set_index("fold").estimate
        if not set(FOLDS) | {"mean"} <= set(ap.index):
            raise SystemExit(f"{experiment}: not every held-out area in bootstrap_block5.csv")
        for fold, aoi in FOLDS.items():
            rows.setdefault(AREA_LABEL[aoi], []).append(f"{ap[fold]:.3f}")
        rows.setdefault("Mean", []).append(f"{ap['mean']:.3f}")
        rows.setdefault("SD (areas)", []).append(f"{ap[list(FOLDS)].std():.3f}")
        if times is not None:
            rows.setdefault("Inference time (ms per tile)", []).append(f"{times[experiment]:.1f}")
    body = [f"\\multicolumn{{{len(columns) + 1}}}{{l}}{{\\emph{{Average precision}}}} \\\\"]
    body += [" & ".join([f"\\quad {label}", *values]) + " \\\\" for label, values in rows.items()
             if not label.startswith("Inference")]
    if times is not None:
        body += ["\\midrule", " & ".join(["Inference time (ms per tile)", *rows["Inference time (ms per tile)"]]) + " \\\\"]
    data = pd.DataFrame([{"row": label, **dict(zip([c[0] for c in columns], values))} for label, values in rows.items()])
    return tabular("l" + "c" * len(columns), model_head([c[1] for c in columns], [c[2] for c in columns]), body), data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=Path, required=True, help="the summary_maps folder of scripts/bootstrap_maps.py")
    ap.add_argument("--tiles", type=Path, help="the summary_tiles folder of scripts/bootstrap_tiles.py")
    ap.add_argument("--cost", type=Path, help="cost_table.csv of scripts/cost_table.py (inference time per tile)")
    ap.add_argument("--size", default="s", choices=["s", "l"], help="D-FINE size of the columns (s: the paper)")
    ap.add_argument("--out", type=Path, default=Path("tables"))
    args = ap.parse_args()
    tables = {"tab_map_results": map_results(args.maps, args.size),
              "tab_differences": differences(args.maps, args.tiles, args.size)}
    if args.tiles is not None:
        tables["tab_tile_results"] = tile_results(args.tiles, args.cost, args.size)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.size == "s" else f"_{args.size}"
    for name, (tex, data) in tables.items():
        (args.out / f"{name}{suffix}.tex").write_text(f"% {name}: written by scripts/make_tables.py. Do not edit.\n" + tex,
                                                      encoding="utf-8")
        data.to_csv(args.out / f"{name}{suffix}.csv", index=False)
        print(f"→ {args.out / (name + suffix + '.tex')}\n{tex}")


if __name__ == "__main__":
    main()
