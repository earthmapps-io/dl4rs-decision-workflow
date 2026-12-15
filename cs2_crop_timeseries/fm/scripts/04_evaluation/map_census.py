"""Accuracy of a class map on every pixel of the population.

Here every reference label is known, so the value that the stratified sample (sample_map.py,
estimate_map_accuracy.py) estimates can be computed exactly: the population value, without
sampling uncertainty. Population = the frame of sample_map.py: map pixels with a reference label
of the map's year; a map pixel without a class (background or no-data) inside it is an error.
Pixels are 10 m in UTM (EPSG:32632), so every pixel has the same area.

Usage:
    python scripts/04_evaluation/map_census.py --map results/<run_id>/test_2025/map_test_seed<s>.tif
Output (in <fold-dir>/<out-dir>, default map_validation):
    census_error_matrix.csv  pixel counts by class id, rows = map (0 = no class), columns = reference
    census.csv               metric, class_id, class_name, value (overall_accuracy, f1_macro; per class
                             precision, recall, f1)
    census.json              pixel counts of the population and the pixels left out
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import BACKGROUND, load_class_table  # noqa: E402
from map_validation import accuracy_estimates, error_matrix_counts  # noqa: E402
from sample_map import reference_map  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, required=True, help="results/<run_id>/test_<year>/map_test_seed<s>.tif")
    parser.add_argument("--out-dir", default="map_validation", help="folder name next to the map")
    args = parser.parse_args()

    info = json.loads(args.map.with_suffix(".json").read_text())
    assert info["crs"] == "EPSG:32632" and info["pixel_m"] == 10, "pixels are not equal-area 10 m UTM pixels"
    table = load_class_table()
    k = len(table)
    with rasterio.open(args.map) as src:
        mapped, transform = src.read(1), src.transform
    reference, origin = reference_map(info["year"])
    assert mapped.shape == reference.shape and (transform.c, transform.f) == origin, "map and labels are not aligned"

    in_population = reference != BACKGROUND
    map_class = np.where(mapped <= k, mapped, BACKGROUND)          # no-data -> no class, as sample_map.py
    counts = error_matrix_counts(map_class[in_population], reference[in_population], k)
    est = accuracy_estimates(counts, counts.sum(axis=1))         # every pixel "sampled": W_i n_ij / n_i+ = N_ij / N

    # the census is the test score of the map's seed in metrics.csv (same pixels, same rules)
    m = pd.read_csv(args.map.parent / "metrics.csv")
    saved = m[(m.split == info["split"]) & (m.seed == info["seed"])].set_index("metric").value
    for metric in ("overall_accuracy", "f1_macro"):
        assert abs(saved[metric] - est[metric]) < 1e-9, f"{metric}: census {est[metric]} vs metrics.csv {saved[metric]}"

    names = {BACKGROUND: "no class"} | dict(zip(table.class_id, table.name))
    rows = [{"metric": "overall_accuracy", "class_id": "", "class_name": "", "value": est["overall_accuracy"]},
            {"metric": "f1_macro", "class_id": "", "class_name": "", "value": est["f1_macro"]}]
    present = (counts[:, 1:].sum(axis=0) > 0) | (counts[1:].sum(axis=1) > 0)    # in the reference or mapped
    for c in np.flatnonzero(present) + 1:
        rows += [{"metric": metric, "class_id": c, "class_name": names[c], "value": est[metric][c - 1]}
                 for metric in ("precision", "recall", "f1")]

    out = args.map.parent / args.out_dir
    out.mkdir(exist_ok=True)
    labels = [names[i] for i in range(k + 1)]
    pd.DataFrame(counts, index=pd.Index(labels, name="map \\ reference"), columns=labels).to_csv(
        out / "census_error_matrix.csv")
    pd.DataFrame(rows).to_csv(out / "census.csv", index=False)
    (out / "census.json").write_text(json.dumps({
        "map": args.map.name, "year": info["year"], "map_seed": info["seed"], "unit": "pixel (10 m, EPSG:32632)",
        "map_pixels": int(mapped.size), "population_pixels": int(in_population.sum()),
        "excluded_pixels": int((~in_population).sum()),
        "excluded_because": "no reference label in that year (background: not declared, excluded LNF codes, "
                            "or classes left out such as Rice), so the response design cannot label them",
        "population_pixels_mapped_as_no_class": int(counts[BACKGROUND].sum()),
        "overall_accuracy": est["overall_accuracy"], "f1_macro": est["f1_macro"],
        "equals": f"metrics.csv, split {info['split']}, seed {info['seed']}"}, indent=2))
    print(f"population: {in_population.sum():,} of {mapped.size:,} map pixels ({(~in_population).sum():,} without a "
          f"reference label left out)")
    print(f"census overall_accuracy {est['overall_accuracy']:.4f}, f1_macro {est['f1_macro']:.4f} (= metrics.csv)")
    print(f"saved {out}/census_error_matrix.csv, census.csv, census.json")


if __name__ == "__main__":
    main()
