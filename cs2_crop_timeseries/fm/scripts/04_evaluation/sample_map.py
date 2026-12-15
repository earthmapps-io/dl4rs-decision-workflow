"""Sampling and response design for validating one class map (make_map.py) by stratified random sampling.

Here every reference label is known, so a sample is not needed; it is drawn to show how map
validation works, and the estimates can later be compared with the values of the whole map.

  1. Sampling frame: the map pixels that have a reference label in the map's year. Pixels without
     a label (background, e.g. Rice or an excluded code) cannot be labelled by the response design,
     so they are left out of the frame and of the area weights W_i.
  2. Sampling design: strata = map class ids, with stratum 0 for frame pixels the map gives no
     class (background or no-data; scored as errors, as in metrics.csv). Sample size from Olofsson
     et al. (2014, Eq. 13): n = (sum_i W_i S_i / S(O))^2, S_i = sqrt(U_i (1 - U_i)), with W_i the
     mapped area share and S(O) the target standard error of overall accuracy (--target-se). The
     anticipated user's accuracy U_i of map class i is its precision on the fold's val year, for the
     seed that drew the map (per_class.csv): known before the test year is looked at. U = 0 for
     stratum 0 (always an error), 0.5 (the largest S_i) for a class never predicted on val.
     Allocation (Olofsson et al. 2014, Section 5.1.2): `--minimum` pixels for every class whose area
     share of n is smaller, the rest of n by area. Eq. 13 assumes the best allocation; the minimums
     move the allocation away from it, so n is raised until the anticipated standard error of this
     allocation (Eq. 5) reaches the target (src/map_validation.plan_sample), as Olofsson et al.
     iterate the allocation. Simple random sample within each stratum, seeded.
  3. Response design: the reference class of a sampled pixel is its label of that year, the class_id
     of data/labels/<year>.npz that the run was scored on (label_rule.py). A class the model never
     learnt is kept (always an error). The test year was not used for training or model selection.
     The LNF labels are farmers' declarations, not field visits; their errors are assumed negligible.

Usage:
    python scripts/04_evaluation/sample_map.py --map results/<run_id>/test_<year>/map_test_seed<s>.tif
    python scripts/04_evaluation/sample_map.py --map ... --target-se 0.005 --out-dir map_validation_se0.005
Output (in <fold-dir>/<out-dir>, default map_validation; another --out-dir keeps several designs side by side):
        design.csv   per stratum: class, pixels in the frame, W, anticipated U, n
        sample.csv   per sampled pixel: row, col, x, y (centre), map and reference class
        design.json  the settings above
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
from classes import BACKGROUND, NO_DATA, load_class_table  # noqa: E402
from config import DATA_DIR  # noqa: E402
from label_rule import LABEL_RULE  # noqa: E402
from map_validation import anticipated_se, plan_sample, sample_size, stratified_sample  # noqa: E402

UNKNOWN_U = 0.5         # anticipated user's accuracy of a class never predicted on val (largest S_i)
from mosaic import assemble, tile_grid  # noqa: E402



def reference_map(year: int) -> tuple[np.ndarray, tuple[int, int]]:
    """(H, W) reference class ids of `year` (0 = BACKGROUND, no label), put together from the label
    tiles like the map, and its upper-left corner (x, y) in metres."""
    labels = np.load(DATA_DIR / "labels" / f"{year}.npz")
    assert str(labels["label_rule"]) == LABEL_RULE, f"labels of {year} were not made with {LABEL_RULE}"
    rows, cols, shape, origin = tile_grid(labels["left"], labels["top"])
    return assemble(labels["class_id"], rows, cols, shape), origin


def anticipated_user_accuracies(fold_dir: Path, seed: int, n_classes: int) -> np.ndarray:
    """(K+1,) anticipated user's accuracy per map class id: the val precision of `seed` in the fold
    folder (per_class.csv); 0 for id 0 (no class, always an error), UNKNOWN_U for a class the model
    never predicted on val."""
    rows = pd.read_csv(fold_dir / "per_class.csv")
    rows = rows[(rows.split == "val") & (rows.seed == seed)].set_index("class_id")
    assert len(rows), f"{fold_dir}/per_class.csv has no val rows of seed {seed}"
    u = np.full(n_classes + 1, UNKNOWN_U)
    u[BACKGROUND] = 0.0
    predicted = rows[(rows.tp + rows.fp) > 0]
    u[predicted.index.to_numpy()] = predicted.precision.to_numpy()
    return u


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, required=True, help="results/<run_id>/map_<split>_seed<s>.tif")
    parser.add_argument("--target-se", type=float, default=0.01, help="target standard error of overall accuracy")
    parser.add_argument("--minimum", type=int, default=100, help="minimum sample size per map class")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="map_validation",
                        help="folder name inside the run folder (next to the map), e.g. map_validation_d0.01")
    args = parser.parse_args()

    map_info = json.loads(args.map.with_suffix(".json").read_text())
    year, map_seed = map_info["year"], map_info["seed"]
    table = load_class_table()
    k = len(table)
    with rasterio.open(args.map) as src:
        mapped, transform = src.read(1), src.transform
    reference, origin = reference_map(year)
    assert mapped.shape == reference.shape and (transform.c, transform.f) == origin, "map and labels are not aligned"

    # 1. sampling frame and strata
    in_frame = reference != BACKGROUND
    map_class = np.where(mapped <= k, mapped, BACKGROUND)    # no-data -> no class (0), as in metrics.py
    strata = np.where(in_frame, map_class, NO_DATA)
    n_pixels = np.bincount(strata[in_frame], minlength=k + 1)

    # 2. sampling design
    weights = n_pixels / n_pixels.sum()
    u = anticipated_user_accuracies(args.map.parent, map_seed, k)
    n_eq13 = sample_size(weights, u, args.target_se)
    n_planned, n_h = plan_sample(n_pixels, u, args.target_se, args.minimum)
    rows, cols, stratum = stratified_sample(strata, n_h, np.random.default_rng(args.seed))

    # 3. response design
    ref = reference[rows, cols]
    names = {BACKGROUND: "no class"} | dict(zip(table.class_id, table.name))
    sample = pd.DataFrame({
        "stratum": stratum, "row": rows, "col": cols,
        "x": transform.c + (cols + 0.5) * transform.a, "y": transform.f + (rows + 0.5) * transform.e,
        "map_class": map_class[rows, cols], "map_name": [names[i] for i in map_class[rows, cols]],
        "reference_class": ref, "reference_name": [names[i] for i in ref]})
    assert (sample.map_class == sample.stratum).all()
    design = pd.DataFrame({"stratum": np.arange(k + 1), "name": [names[i] for i in range(k + 1)], "pixels": n_pixels,
                           "area_weight": weights, "anticipated_user_accuracy": u, "n": n_h})

    out = args.map.parent / args.out_dir
    out.mkdir(exist_ok=True)
    design.to_csv(out / "design.csv", index=False)
    sample.to_csv(out / "sample.csv", index_label="sample_id")
    (out / "design.json").write_text(json.dumps({
        "map": args.map.name, "year": year, "unit": "pixel (10 m)",
        "frame": "map pixels with a reference label (class id 1..K)", "frame_pixels": int(n_pixels.sum()),
        "strata": "map class ids 0..K (0 = no class: background or no-data)",
        "sample_size": "n = (sum_i W_i S_i / S(O))^2, S_i = sqrt(U_i (1 - U_i)) (Olofsson et al. 2014, Eq. 13)",
        "target_se_overall_accuracy": args.target_se,
        "anticipated_user_accuracy": f"val precision of map seed {map_seed} (per_class.csv); 0 for no class, "
                                     f"{UNKNOWN_U} for classes never predicted on val",
        "anticipated_overall_accuracy": float((weights * u).sum()),
        "n_eq13": n_eq13, "n_planned": n_planned, "minimum_per_class": args.minimum, "n_total": int(n_h.sum()),
        "anticipated_se_overall_accuracy": anticipated_se(weights, u, n_h, n_pixels),
        "allocation": "minimum_per_class for classes whose area share of n_planned is smaller, the rest by "
                      "area (Olofsson et al. 2014, Section 5.1.2)", "seed": args.seed,
        "reference": f"class_id of data/labels/{year}.npz ({LABEL_RULE})"}, indent=2))

    print(f"frame: {n_pixels.sum():,} labelled map pixels of {mapped.size:,} ({year})")
    print(f"anticipated overall accuracy {(weights * u).sum():.3f} (val precision of seed {map_seed}, by map area)")
    print(f"Eq. 13: n = {n_eq13}; with at least {args.minimum} per class raised to n = {n_planned} for "
          f"anticipated S(O) = {anticipated_se(weights, u, n_h, n_pixels):.4f} (target {args.target_se})")
    print(f"{n_h.sum()} pixels after allocation ({(n_h == np.minimum(args.minimum, n_pixels))[n_pixels > 0].sum()} "
          f"of {(n_pixels > 0).sum()} non-empty strata at the minimum {args.minimum}; {n_pixels[BACKGROUND]:,} frame "
          f"pixels mapped as no class)")
    print(f"reference = map in {(sample.reference_class == sample.map_class).mean():.3f} of the sample (unweighted)")
    print(f"saved {out}/design.csv, sample.csv, design.json")


if __name__ == "__main__":
    main()
