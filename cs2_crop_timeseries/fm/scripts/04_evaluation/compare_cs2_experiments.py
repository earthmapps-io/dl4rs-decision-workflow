"""Corrected t-test (Nadeau and Bengio 2003) between two case study 2 experiments, e.g. TSViT (E10.2)
and U-Net (E10.1), from case study 2's own test scores.

Both are scored by case study 2 on the same tiles: all of a test year, except the 8 incomplete cubes
of 2025, for which the U-Net has no predictions. TSViT can therefore differ slightly from
model_evaluation.py, which includes those cubes. Seed mean per test year, then the test over the
years, paired for the difference A - B (src/pooled_evaluation.corrected_t_test).

Usage:
    python scripts/04_evaluation/compare_cs2_experiments.py --src results/predictions_tsvit_cs2_cv --a E10.2 --b E10.1
Output: results/comparisons/cs2_<a>__vs__<b>/per_year.csv (metric, test_year, a, b, difference) and
        corrected_t_test.csv (metric, quantity, mean, low, high, t, p), fractions
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pooled_evaluation import corrected_t_test  # noqa: E402
from splits import FOLDS, fold_years  # noqa: E402

METRICS = {"f1_macro": "f1_macro", "iou": "iou_macro", "precision": "precision_macro", "recall": "recall_macro"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="folder with <experiment>_test_<year>/ of case study 2")
    parser.add_argument("--a", required=True, help="experiment A, e.g. E10.2 (TSViT)")
    parser.add_argument("--b", required=True, help="experiment B, e.g. E10.1 (U-Net)")
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()

    rows, ratios = [], set()
    for fold in FOLDS:
        years = fold_years(fold)
        ratios.add(len(years["test"]) / len(years["train"]))
        dirs = {"a": args.src / f"{args.a}_{fold}", "b": args.src / f"{args.b}_{fold}"}
        cfg = {k: json.loads((d / "config.json").read_text()) for k, d in dirs.items()}
        assert cfg["a"]["years"] == cfg["b"]["years"] == years and cfg["a"]["seed"] == cfg["b"]["seed"], fold
        tiles = [pd.read_csv(d / "predictions_test_tiles.csv") for d in dirs.values()]
        labels = [np.load(d / "predictions_test_labels.npy") for d in dirs.values()]
        assert len(tiles[0]) == len(tiles[1]) and np.array_equal(*labels), f"{fold}: different test tiles or labels"
        scores = {}
        for k, d in dirs.items():
            if (d / "metrics.csv").exists():
                m = pd.read_csv(d / "metrics.csv")
                m = m[(m.split == "test") & m.seed.isin(cfg[k]["seed"])]
            else:  # a published checkpoint (scripts/fetch_checkpoints.py): the test scores published with it
                m = pd.DataFrame([{"seed": s, "metric": metric, "value": value} for s in cfg[k]["seed"]
                                  for metric, value in json.loads((d / f"seed{s}" / "published_metrics.json")
                                                                  .read_text())["test"].items()])
            scores[k] = m.pivot(index="seed", columns="metric", values="value").loc[cfg[k]["seed"]].mean() / 100
        for metric, column in METRICS.items():
            a, b = scores["a"][column], scores["b"][column]
            rows.append({"metric": metric, "test_year": years["test"][0], "tiles": len(tiles[0]), "a": a, "b": b,
                         "difference": a - b})
    (ratio,) = ratios
    per_year = pd.DataFrame(rows).sort_values(["metric", "test_year"])
    tests = pd.DataFrame([{"metric": metric, "quantity": {"a": args.a, "b": args.b}.get(q, q),
                           **corrected_t_test(per_year[per_year.metric == metric][q], ratio, args.confidence)}
                          for metric in METRICS for q in ("a", "b", "difference")])
    tests.loc[tests.quantity != "difference", ["t", "p"]] = np.nan       # score = 0 is not a question

    out = ROOT / "results" / "comparisons" / f"cs2_{args.a}__vs__{args.b}"
    out.mkdir(parents=True, exist_ok=True)
    per_year.to_csv(out / "per_year.csv", index=False)
    tests.to_csv(out / "corrected_t_test.csv", index=False)
    print(per_year.to_string(index=False, float_format="%.4f"))
    print(tests.to_string(index=False, float_format="%.5f", na_rep=""))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
