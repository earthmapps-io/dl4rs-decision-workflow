"""Leave-one-year-out folds (configs/base.yaml, split), the same folds as case study 2.

A fold is named after its test year (test_2021, ...). Its partitions (train, val, test) hold whole
years: every tile of a year is in the same partition, and every partition holds all tile locations.
Spatial overlap between partitions is intended (repeated mapping of the same landscape); temporal
overlap is not allowed.

FOLDS follows from the config; the split file (configs/splits/<split_id>.json, make_splits.py) is the
saved copy that runs read, checked against FOLDS by fold_years.
"""
import json
from pathlib import Path

from config import BASE, CONFIG_DIR

SPLIT = BASE["split"]
SPLIT_FILE = CONFIG_DIR / "splits" / f"{SPLIT['split_id']}.json"
PARTITIONS = ("train", "val", "test")


def loyo_folds(years: list[int]) -> dict[str, dict[str, list[int]]]:
    """{fold: {"train": years, "val": [year], "test": [year]}}, one fold per year: test year Y, val Y - 1
    (for the first year: the next year), train the remaining years."""
    years, folds = sorted(years), {}
    assert len(years) >= 3, "leave one year out needs a train, a val and a test year"
    for i, test in enumerate(years):
        val = years[i - 1] if i > 0 else years[i + 1]
        folds[f"test_{test}"] = {"train": [y for y in years if y not in (test, val)], "val": [val], "test": [test]}
    return folds


def check_no_year_overlap(partitions: dict[str, list[int]]) -> None:
    """Every year is in at most one partition of a fold (no temporal overlap). Spatial overlap is intended."""
    assert tuple(partitions) == PARTITIONS, f"unexpected partition names: {list(partitions)}"
    years = [y for ys in partitions.values() for y in ys]
    assert len(years) == len(set(years)), f"a year is in more than one partition: {partitions}"


def check_folds(folds: dict[str, dict[str, list[int]]], years: list[int]) -> None:
    """Each fold uses every year once, and every year is the test year of exactly one fold."""
    for name, partitions in folds.items():
        check_no_year_overlap(partitions)
        assert sorted(y for ys in partitions.values() for y in ys) == sorted(years), f"{name} does not use every year"
        assert name == f"test_{partitions['test'][0]}" and len(partitions["test"]) == 1, f"{name}: one test year, in its name"
    assert sorted(y for p in folds.values() for y in p["test"]) == sorted(years), "a year is not tested exactly once"


def folds_from_config(split: dict) -> dict[str, dict[str, list[int]]]:
    """The folds of the `split` block of configs/base.yaml (only the rule of case study 2 is implemented)."""
    rule = (split["strategy"], split["validation"], split["validation_fallback"])
    assert rule == ("held_out_date", "previous_year", "next_year"), f"split rule {rule} is not implemented"
    folds = loyo_folds(split["years"])
    check_folds(folds, split["years"])
    return folds


FOLDS = folds_from_config(SPLIT)


def fold_years(fold: str, split_file: Path = SPLIT_FILE) -> dict[str, list[int]]:
    """{"train": [...], "val": [...], "test": [...]}: the years of `fold`, read from the saved split file
    and checked against the config, so a run never uses a split that differs from the committed one."""
    if not split_file.exists():
        raise SystemExit(f"no split file {split_file}: run scripts/02_data_preparation/make_splits.py")
    folds = json.loads(split_file.read_text())["folds"]
    if fold not in folds:
        raise SystemExit(f"fold {fold!r} is not in {split_file.name}; folds: {', '.join(folds)}")
    years = {p: folds[fold]["partitions"][p]["years"] for p in PARTITIONS}
    assert years == FOLDS[fold], f"{split_file.name} differs from configs/base.yaml for {fold}: make_splits.py --force?"
    return years
