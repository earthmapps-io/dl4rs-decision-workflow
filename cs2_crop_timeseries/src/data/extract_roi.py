"""Extract the ROI from the SwissCrop25 download into a compact copy.

    python scripts/prepare_data.py roi-copy            # extracts every (source, year) not yet extracted
    python scripts/prepare_data.py roi-copy --force    # re-extracts everything

Why: the download stores every Swiss tile of a year in shared shards, and the shards holds a lot of data we do not use. The
copy keeps exactly what training needs, in the same format, so upstream's loader reads it unchanged:

    <roi_data>/sentinel2/<year>.tar + <year>.json          10 bands (configs/base.yaml), s2_mask, time
    <roi_data>/labels/<year>.tar + <year>.tar.json          everything (crop-code coverage fractions)
    <roi_data>/temperature/<year>.tar + <year>.tar.json     everything (daily cumulative GDD)

Only the ROI tiles of configs/data/roi_tiles.csv are copied. Each stored chunk is copied byte for byte
(nothing is decoded or re-compressed); the new index points to its new place in the new tar. The only
rewritten file is each Sentinel-2 cube's consolidated metadata (.zmetadata), which must stop listing
the arrays that were left out. After each (source, year), a few cubes are decoded from both the
download and the copy and must be identical.

<roi_data> is paths.roi_data in configs/base.yaml. src/data/roi_dataset.py reads from it.
"""
import io
import json
import os
import sys
import tarfile
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.common import code_version, kerchunk_refs, load_config, open_kerchunk, repo_path, sha256_file

BASE = load_config("configs/base.yaml")
DATA = BASE["paths"]["dataset"]
ROI_DATA = BASE["paths"]["roi_data"]
TILES = "configs/data/roi_tiles.csv"
SOURCES = {"sentinel2": ("sentinel2_tile", "{year}.json"),
           "labels": ("labels_tile", "{year}.tar.json"),
           "temperature": ("temperature_tile", "{year}.tar.json")}
S2_ARRAYS = set(BASE["bands"]) | {"s2_mask", "time"}  # what upstream's loader reads from a cube


def kept(source: str, key: str) -> bool:
    """Whether a key of a cube ("<tile>/<array>/<chunk>" or "<tile>/.zattrs") is copied."""
    parts = key.split("/")
    return source != "sentinel2" or len(parts) == 2 or parts[1] in S2_ARRAYS


def filter_zmetadata(raw: bytes | str) -> str:
    """Drop the left-out arrays from a cube's consolidated metadata."""
    meta = json.loads(raw)
    meta["metadata"] = {k: v for k, v in meta["metadata"].items() if "/" not in k or k.split("/")[0] in S2_ARRAYS}
    return json.dumps(meta).encode()


def extract(source: str, year: int, tiles: list[str], out_root: str) -> tuple[str, str]:
    """Copy the given tiles of one (source, year) into <out_root>/<source>/<year>.tar plus its index."""
    index_name = SOURCES[source][1].format(year=year)
    src_index = f"{DATA}/{source}/{index_name}"
    refs = kerchunk_refs(src_index)
    templates = {f"{{{{{k}}}}}": os.path.join(os.path.dirname(repo_path(src_index)), v)
                 for k, v in refs.get("templates", {}).items()}
    tiles = set(tiles)
    selected = {k: v for k, v in refs["refs"].items()
                if "/" not in k or (k.split("/")[0] in tiles and kept(source, k))}
    missing = tiles - {k.split("/")[0] for k in selected if "/" in k}
    assert not missing, f"{source} {year}: {len(missing)} tiles not in the index, e.g. {sorted(missing)[:3]}"

    out_dir = repo_path(f"{out_root}/{source}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path, index_path = out_dir / f"{year}.tar", out_dir / index_name
    new_refs = {k: v for k, v in selected.items() if not isinstance(v, list)}  # small values stored inline
    chunks = sorted(((templates.get(v[0], v[0]), v[1], v[2], k) for k, v in selected.items() if isinstance(v, list)))
    files = {}
    with tarfile.open(f"{tar_path}.partial", "w") as tar:
        for path, offset, size, key in chunks:  # sorted by file and offset: sequential reading
            f = files.get(path) or files.setdefault(path, open(path, "rb"))
            f.seek(offset)
            data = f.read(size)
            if source == "sentinel2" and key.endswith("/.zmetadata"):
                data = filter_zmetadata(data)
            info = tarfile.TarInfo(key)
            info.size = len(data)
            # the member's bytes start right after its header (tarfile records this only when reading)
            data_offset = tar.offset + len(info.tobuf(tar.format, tar.encoding, tar.errors))
            tar.addfile(info, io.BytesIO(data))
            new_refs[key] = ["{{a}}", data_offset, len(data)]
    for f in files.values():
        f.close()
    with open(f"{index_path}.partial", "w") as f:
        json.dump({"version": 1, "templates": {"a": tar_path.name}, "refs": new_refs}, f)
    os.replace(f"{tar_path}.partial", tar_path)
    os.replace(f"{index_path}.partial", index_path)
    return src_index, f"{out_root}/{source}/{index_name}"


def check_identical(source: str, src_index: str, new_index: str, tiles: list[str], n: int = 3, seed: int = 0) -> None:
    """Decode a few cubes from the download and from the copy; every kept array must be identical."""
    old, new = open_kerchunk(src_index), open_kerchunk(new_index)
    keys = kerchunk_refs(new_index)["refs"]
    for tile in np.random.default_rng(seed).choice(sorted(tiles), n, replace=False):
        # array names from the index (zarr does not list arrays reliably over a kerchunk store)
        names = sorted({k.split("/")[1] for k in keys if k.startswith(f"{tile}/") and k.count("/") >= 2})
        assert names and all(kept(source, f"{tile}/{a}/x") for a in names), f"{tile}: arrays {names}"
        if source == "sentinel2":
            assert set(names) == S2_ARRAYS, f"{tile}: arrays {names}"
        for a in names:
            assert np.array_equal(old[tile][a][:], new[tile][a][:]), f"{source} {tile}/{a} differs"
        assert dict(old[tile].attrs) == dict(new[tile].attrs), f"{source} {tile}: attributes differ"


def main(args: list[str]) -> None:
    """Extract every (source, year) not extracted yet (--force: all of them)."""
    force = "--force" in args
    tiles = pd.read_csv(repo_path(TILES))
    done = []
    for source, (column, index_name) in SOURCES.items():
        for year, g in tiles.groupby("year"):
            out_index = repo_path(f"{ROI_DATA}/{source}/{index_name.format(year=year)}")
            if out_index.exists() and not force:
                print(f"{source} {year}: exists, kept")
                continue
            t0 = time.time()
            src_index, new_index = extract(source, year, g[column], ROI_DATA)
            check_identical(source, src_index, new_index, g[column])
            size = repo_path(f"{ROI_DATA}/{source}/{year}.tar").stat().st_size / 1e9
            print(f"{source} {year}: {len(g)} cubes, {size:.1f} GB, {time.time() - t0:.0f} s, checked", flush=True)
            done.append(f"{source}/{year}")
    with open(repo_path(f"{ROI_DATA}/extract_info.json"), "w") as f:
        json.dump({"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "source": DATA, "sentinel2_arrays": sorted(S2_ARRAYS),
                   "inputs": {TILES: sha256_file(TILES)},
                   "code_version": code_version(["src/common.py", "src/data/extract_roi.py"]),
                   "extracted_this_time": done}, f, indent=1)
