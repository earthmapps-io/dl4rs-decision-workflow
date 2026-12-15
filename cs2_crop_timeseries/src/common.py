"""Helpers shared by all of src/: paths and configs, seeds, provenance hashes, reading the dataset files.

Reading the dataset. SwissCrop25 ships its cubes in large .tar shards, one per year and source
(sentinel2/, labels/, temperature/), each with a kerchunk index (a .json file) that says where in the
tar every array of every cube is. `open_kerchunk` turns an index into a zarr group: group[tile_name]
is one cube, read lazily from the tar.

Decoding labels (`LabelYear`). A label tile holds, per LNF crop code, the fraction of every pixel that
the code's parcels cover: an array (n_codes, 128, 128), channel 0 = background. To get one class per
pixel at a taxonomy level, the fractions of all codes mapping to the same class are summed and the
largest wins. This is exactly upstream's decoding (checked against upstream's own decoding loop).
Class ids are upstream's: order of first appearance in crop_classes.csv after dropping the rows marked
Exclude; 0 = background, which also receives excluded and unknown codes.
"""
import hashlib
import json
import os
import random
import re
import subprocess
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import torch
import yaml
import zarr

REPO = Path(__file__).resolve().parents[1]  # the repository root: this file is <root>/src/common.py


# ~~~ paths and configs ~~~ #
def repo_path(path: str | Path) -> Path:
    """Absolute path of a path given relative to the repository root."""
    return REPO / path


ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def expand_env(value):
    """`${VAR}` or `${VAR:default}` -> environment value, so the configs hold no local paths."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str):
        def sub(m):
            if m.group(1) in os.environ:
                return os.environ[m.group(1)]
            if m.group(2) is not None:
                return m.group(2)
            raise KeyError(f"environment variable {m.group(1)} is not set")
        return ENV.sub(sub, value)
    return value


def load_config(path: str | Path) -> dict:
    """Read a YAML file given relative to the repository root; `${VAR:default}` is filled from the environment."""
    with open(REPO / path) as f:
        return expand_env(yaml.safe_load(f))


def set_seed(seed: int) -> None:
    """Seed Python, numpy and torch (CPU and GPU): the one place where seeds are set.

    Upstream's training loop seeds numpy and torch again from the same value; seeding here as well
    covers everything that happens before it (data loading, model construction in our code).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ~~~ provenance ~~~ #
def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file given relative to the repository root."""
    h = hashlib.sha256()
    with open(REPO / path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_version(files: list[str]) -> dict:
    """Git commit if the repository has one, plus the hash of every generating source file.

    The hashes keep a record meaningful while the repository is not under version control.
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    return {"git_commit": commit, "files": {str(f): sha256_file(f) for f in sorted(files)}}


# ~~~ reading the dataset ~~~ #
def kerchunk_refs(index_path: str) -> dict:
    """The parsed kerchunk index (a .json file) of one tar shard."""
    with open(REPO / index_path) as f:
        return json.load(f)


def kerchunk_tile_names(refs: dict) -> set[str]:
    """Names of the cubes (top-level groups) listed in a kerchunk index."""
    return {k.split("/")[0] for k in refs["refs"] if "/" in k and not k.startswith(".")}


def open_kerchunk(index_path: str) -> zarr.Group:
    """Open a kerchunk index as a zarr group.

    The index holds tar paths relative to its own folder; they are made absolute here, as upstream's
    SatelliteDataset does, so the working directory does not matter.
    """
    refs = kerchunk_refs(index_path)
    base = os.path.dirname(REPO / index_path)
    refs["templates"] = {k: v if os.path.isabs(v) or "://" in v else os.path.join(base, v)
                         for k, v in refs.get("templates", {}).items()}
    mapper = fsspec.filesystem("reference", fo=refs).get_mapper("")
    return zarr.open_group(mapper, mode="r")


# ~~~ decoding labels ~~~ #
def class_tables() -> tuple[dict[str, dict[str, int]], dict[str, dict[int, int]]]:
    """ids[level]: class name -> id; target[level]: LNF code -> id. As upstream, at every taxonomy level."""
    base = load_config("configs/base.yaml")
    sheet = pd.read_csv(repo_path(base["paths"]["class_sheet"]))
    keep = sheet[sheet["Exclude"] != True]  # same filter as upstream
    ids, target = {}, {}
    for level, column in base["taxonomy_levels"].items():
        ids[level] = {name: i + 1 for i, name in enumerate(keep[column].unique())}
        target[level] = {int(c): ids[level][v] for c, v in zip(keep.LNF_code, keep[column])}
        target[level][0] = 0
    return ids, target


class LabelYear:
    """Decodes the label tiles of one year (their LNF code list differs between years)."""

    def __init__(self, year: int, any_tile: str):
        base = load_config("configs/base.yaml")
        self.year = year
        self.store = open_kerchunk(f"{base['paths']['dataset']}/labels/{year}.tar.json")
        self.bands = self.store[any_tile]["band"][:].astype(int)  # LNF code of every channel
        ids, target = class_tables()
        self.mats = {}  # per level, a (n_classes + 1, n_codes) 0/1 matrix: M @ fractions sums them per class
        for level in base["taxonomy_levels"]:
            M = np.zeros((len(ids[level]) + 1, len(self.bands)), dtype=np.float32)
            for j, code in enumerate(self.bands):
                M[target[level].get(int(code), 0), j] = 1
            self.mats[level] = M

    def coverage(self, labels_tile: str) -> np.ndarray:
        """(n_codes, 128, 128) coverage fractions of one tile."""
        z = self.store[labels_tile]
        assert np.array_equal(z["band"][:].astype(int), self.bands), labels_tile
        return z["lnf_code"][:]

    def class_maps(self, labels_tile: str) -> dict[str, np.ndarray]:
        """{level: (128, 128) class-id raster}, plus "lnf": the index of the dominant code."""
        cov = self.coverage(labels_tile)
        flat = cov.reshape(len(self.bands), -1)
        maps = {"lnf": flat.argmax(0).reshape(cov.shape[1:])}
        for level, M in self.mats.items():
            maps[level] = (M @ flat).argmax(0).reshape(cov.shape[1:])
        return maps
