"""Does the map-accuracy estimator work? Repeat the stratified sample many times on a map whose
accuracy is known.

Every repeat draws a new stratified random sample with the design of sample_map.py (same strata
and sample size per stratum), from the census error matrix of map_census.py: drawing n_i pixels
without replacement from stratum i is a multivariate hypergeometric draw from row i
(map_validation.repeated_sample_counts). Per repeat:
  - weighted macro F1 (p_ij = W_i n_ij / n_i+, as estimate_map_accuracy.py) with its 95% interval from
    the bootstrap within the strata (--n-boot samples),
  - unweighted macro F1 from the raw counts (the wrong estimator, B3),
  - both also for overall accuracy (no interval).
Summary: mean and SD of the estimates, bias = mean - census value, and the coverage: the share of
weighted intervals that contain the census macro F1.

Usage:
    python scripts/04_evaluation/repeated_sampling.py --sample-dir results/<run_id>/test_2025/map_validation
Input:  <sample-dir>/design.csv (sample_map.py), census_error_matrix.csv and census.json (map_census.py)
Output: <sample-dir>/repeated_samples.csv  repeat, f1_macro_weighted, ci_low, ci_high, covers_census,
                                           f1_macro_unweighted, overall_accuracy_weighted,
                                           overall_accuracy_unweighted
        <sample-dir>/repeated_sampling.json summary and settings
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bootstrap import percentile_interval  # noqa: E402
from map_validation import (accuracy_estimates, bootstrap_estimates, repeated_sample_counts,  # noqa: E402
                            unweighted_estimates)


def summary(values: np.ndarray, census: float) -> dict:
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)), "bias": float(values.mean() - census)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-dir", type=Path, required=True, help="results/<run_id>/test_<year>/map_validation")
    parser.add_argument("--n-repeats", type=int, default=1000, help="independent samples")
    parser.add_argument("--n-boot", type=int, default=500, help="bootstrap samples per repeat")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1, help="seed of the repeats (sample_map.py uses 0)")
    args = parser.parse_args()

    design = pd.read_csv(args.sample_dir / "design.csv").sort_values("stratum")
    census_counts = pd.read_csv(args.sample_dir / "census_error_matrix.csv", index_col=0).to_numpy()
    census = json.loads((args.sample_dir / "census.json").read_text())
    n_pixels, n_h = design.pixels.to_numpy(), design.n.to_numpy()
    assert (census_counts.sum(axis=1) == n_pixels).all(), "design.csv and the census differ in pixels per stratum"
    true_f1, true_oa = census["f1_macro"], census["overall_accuracy"]

    rng = np.random.default_rng(args.seed)
    rows = []
    for r in range(args.n_repeats):
        counts = repeated_sample_counts(census_counts, n_h, rng)
        est, raw = accuracy_estimates(counts, n_pixels), unweighted_estimates(counts)
        lo, hi = percentile_interval(bootstrap_estimates(counts, n_pixels, args.n_boot, rng)["f1_macro"],
                                     args.confidence)
        rows.append({"repeat": r, "f1_macro_weighted": est["f1_macro"], "ci_low": lo, "ci_high": hi,
                     "covers_census": bool(lo <= true_f1 <= hi), "f1_macro_unweighted": raw["f1_macro"],
                     "overall_accuracy_weighted": est["overall_accuracy"],
                     "overall_accuracy_unweighted": raw["overall_accuracy"]})
        if (r + 1) % 100 == 0:
            print(f"  {r + 1} of {args.n_repeats} samples")
    rep = pd.DataFrame(rows)
    rep.to_csv(args.sample_dir / "repeated_samples.csv", index=False)

    result = {
        "census": {"f1_macro": true_f1, "overall_accuracy": true_oa},
        "f1_macro_weighted": summary(rep.f1_macro_weighted, true_f1) | {"coverage": float(rep.covers_census.mean())},
        "f1_macro_unweighted": summary(rep.f1_macro_unweighted, true_f1),
        "overall_accuracy_weighted": summary(rep.overall_accuracy_weighted, true_oa),
        "overall_accuracy_unweighted": summary(rep.overall_accuracy_unweighted, true_oa),
        "n_repeats": args.n_repeats, "n_boot": args.n_boot, "confidence": args.confidence, "seed": args.seed,
        "n_per_repeat": int(n_h.sum()), "design": "strata and n per stratum of design.csv; within a stratum, "
        "simple random sampling without replacement (multivariate hypergeometric from the census error matrix)"}
    (args.sample_dir / "repeated_sampling.json").write_text(json.dumps(result, indent=2))
    for key in ("f1_macro_weighted", "f1_macro_unweighted", "overall_accuracy_weighted", "overall_accuracy_unweighted"):
        s = result[key]
        extra = f", coverage {s['coverage']:.3f}" if "coverage" in s else ""
        print(f"{key:<28} mean {s['mean']:.4f}  sd {s['sd']:.4f}  bias {s['bias']:+.4f}{extra}")
    print(f"census f1_macro {true_f1:.4f}, overall_accuracy {true_oa:.4f}; saved {args.sample_dir}/repeated_samples.csv")


if __name__ == "__main__":
    main()
