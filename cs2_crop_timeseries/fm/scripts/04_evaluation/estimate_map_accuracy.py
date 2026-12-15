"""Accuracy of a class map and its uncertainty, from the stratified sample of sample_map.py.

  4. Estimating map accuracy: the sample counts become an error matrix of estimated area
     proportions (p_ij = W_i n_ij / n_i+), from which overall accuracy, precision, recall, F1 and
     macro F1 follow (src/map_validation.py).
  5. Sampling uncertainty: standard errors of overall accuracy, precision and recall from the
     variance estimators of Olofsson et al. (2014), CI = estimate +- z * se (z = 1.96 for 95%). F1, IoU and the
     macro averages (f1_macro; precision, recall and iou with an empty class_id) have no such estimator:
     bootstrap within the strata, percentile interval.
     Reference uncertainty (errors in the LNF labels) is not included in these intervals.
The overall accuracy interval is then compared with the required accuracy (--required-oa).
For contrast, accuracy.json also holds overall accuracy and macro F1 from the raw sample counts,
ignoring the stratum weights: the wrong estimator for this design, shown only to illustrate why the
weights matter.

Usage:
    python scripts/04_evaluation/estimate_map_accuracy.py --sample-dir results/<run_id>/map_validation
Input:  <sample-dir>/sample.csv and design.csv (sample_map.py)
Output: <sample-dir>/accuracy.csv      metric, class_id, class_name, estimate, se, ci_low, ci_high, ci_method
                                       (per class id 1..K that is mapped or in the reference;
                                       class_id empty = overall or macro)
        <sample-dir>/error_matrix.csv  estimated area proportions by class id, rows = map (0 = no class),
                                       columns = reference (0 stays empty)
        <sample-dir>/accuracy.json     settings, the comparison with the required accuracy and the
                                       unweighted contrast
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from map_validation import (accuracy_estimates, bootstrap_estimates, error_matrix_counts,  # noqa: E402
                            olofsson_standard_errors, unweighted_estimates)


def decision(ci_low: float, ci_high: float, required: float) -> str:
    """Whether the interval shows that the map meets the required accuracy (Figure map_accuracy)."""
    if ci_low >= required:
        return "sufficient"
    if ci_high < required:
        return "insufficient"
    return "inconclusive"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-dir", type=Path, required=True, help="results/<run_id>/map_validation")
    parser.add_argument("--required-oa", type=float, default=0.80, help="overall accuracy the intended use requires")
    parser.add_argument("--confidence", type=float, default=0.95, help="confidence level of the intervals")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap samples for f1 and f1_macro")
    parser.add_argument("--seed", type=int, default=0, help="seed of the bootstrap")
    args = parser.parse_args()

    design = pd.read_csv(args.sample_dir / "design.csv").sort_values("stratum")
    sample = pd.read_csv(args.sample_dir / "sample.csv")
    k = len(design) - 1                                       # strata = map class ids 0..K
    assert design.stratum.tolist() == list(range(k + 1))
    counts = error_matrix_counts(sample.map_class, sample.reference_class, k)
    assert counts.sum(axis=1).tolist() == design.n.tolist(), "sample.csv does not match design.csv"
    n_pixels = design.pixels.to_numpy()

    est = accuracy_estimates(counts, n_pixels)
    se = olofsson_standard_errors(counts, n_pixels)
    boot = bootstrap_estimates(counts, n_pixels, args.n_boot, np.random.default_rng(args.seed))
    z = NormalDist().inv_cdf(0.5 + args.confidence / 2)          # 1.96 for 95%
    lo, hi = 50 * (1 - args.confidence), 50 * (1 + args.confidence)   # bootstrap percentiles

    rows = []

    def add(metric, class_id, name, value, s, low, high, method):
        rows.append({"metric": metric, "class_id": class_id, "class_name": name, "estimate": value,
                     "se": s, "ci_low": low, "ci_high": high, "ci_method": method})

    oa, oa_se = est["overall_accuracy"], se["overall_accuracy"]
    add("overall_accuracy", "", "", oa, oa_se, oa - z * oa_se, oa + z * oa_se, "olofsson")
    f1m = boot["f1_macro"]
    add("f1_macro", "", "", est["f1_macro"], f1m.std(ddof=1), *np.percentile(f1m, [lo, hi]), "bootstrap")
    # macro averages, named as in metrics.csv (class_id empty = macro); no Olofsson formula, so bootstrap
    for metric in ("precision", "recall", "iou"):
        b = boot[f"{metric}_macro"]
        add(metric, "", "", est[f"{metric}_macro"], b.std(ddof=1), *np.percentile(b, [lo, hi]), "bootstrap")
    reference_area = est["proportions"].sum(axis=0)
    for c, name, mapped in zip(design.stratum[1:], design.name[1:], design.pixels[1:]):   # ids 1..K; est index c - 1
        if mapped == 0 and reference_area[c] == 0:               # neither mapped nor in the reference (e.g. Rice)
            continue
        for metric in ("precision", "recall"):
            v, s = est[metric][c - 1], se[metric][c - 1]
            add(metric, c, name, v, s, v - z * s, v + z * s, "olofsson")
        for metric in ("f1", "iou"):
            b = boot[metric][:, c - 1]
            add(metric, c, name, est[metric][c - 1], b.std(ddof=1), *np.percentile(b, [lo, hi]), "bootstrap")
    accuracy = pd.DataFrame(rows)
    accuracy.to_csv(args.sample_dir / "accuracy.csv", index=False)

    matrix = pd.DataFrame(est["proportions"], index=pd.Index(design.name, name="map \\ reference"),
                          columns=design.name)
    matrix.to_csv(args.sample_dir / "error_matrix.csv")

    oa_row = accuracy.iloc[0]
    raw = unweighted_estimates(counts)
    verdict = decision(oa_row.ci_low, oa_row.ci_high, args.required_oa)
    (args.sample_dir / "accuracy.json").write_text(json.dumps({
        "confidence": args.confidence, "z": z, "n_boot": args.n_boot, "bootstrap_seed": args.seed, "n_sample": int(counts.sum()),
        "required_overall_accuracy": args.required_oa, "overall_accuracy": oa,
        "overall_accuracy_ci": [oa_row.ci_low, oa_row.ci_high], "decision": verdict,
        "unweighted": {"overall_accuracy": raw["overall_accuracy"], "f1_macro": raw["f1_macro"],
                       "note": "raw sample counts without the stratum weights: wrong for this design"},
        "not_in_the_intervals": "reference uncertainty (errors in the LNF labels)"}, indent=2))

    print(f"n = {counts.sum()} sampled pixels in {(counts.sum(axis=1) > 0).sum()} strata")
    print(f"overall_accuracy {oa:.3f} +- {z * oa_se:.3f}  [{oa_row.ci_low:.3f}, {oa_row.ci_high:.3f}]"
          f"  required {args.required_oa:.2f}: {verdict}")
    f1_row = accuracy.iloc[1]
    print(f"f1_macro         {f1_row.estimate:.3f}  [{f1_row.ci_low:.3f}, {f1_row.ci_high:.3f}] (bootstrap)")
    print(f"unweighted (wrong): overall_accuracy {raw['overall_accuracy']:.3f}, f1_macro {raw['f1_macro']:.3f}")
    print(f"saved {args.sample_dir}/accuracy.csv, error_matrix.csv, accuracy.json")


if __name__ == "__main__":
    main()
