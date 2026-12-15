"""Extract the label raster of every tile in the cube list, one .npz per year.

SwissCrop25 stores labels per tile as a zarr group inside a ~4 GB tar on Hugging Face. The
`lnf_code` array has shape (n_bands, 128, 128): the coverage fraction of each LNF class in each
10 m pixel (band k belongs to LNF code band[k]). We fetch only the bytes of each needed tile
with an HTTP range request, decode them, and label each pixel exactly as case study 2 (upstream
SwissCrop25) does: the fractions are summed per Crop_Label_lv2 class, with every code without a
class counted as background, and the largest sum wins (src/label_rule.py). Neighbouring tiles
are fetched together in one request, and several requests run at the same time, to stay below the
Hugging Face rate limit.

Usage:
    python scripts/01_data_collection/extract_labels.py                       # all tiles, all years
    python scripts/01_data_collection/extract_labels.py --limit 3 --out-dir data/labels/smoke   # smoke test

Input:  data/cube_list.parquet (created with select_tiles.py), data/swisscrop25/metadata/crop_classes.csv;
        the byte-offset index data/swisscrop25/labels/<year>.tar.json is downloaded from Hugging Face if missing
Output: <out-dir>/<year>.npz with
    class_id   (N, 128, 128) uint8  the label: upstream class id, 0 = background / no label (src/classes.py)
    lnf_code   (N, 128, 128) int16  the LNF code with the largest fraction within the winning class
                                    (0 for background); for inspection only
    coverage   (N, 128, 128) uint8  summed fraction of the winning class in the pixel, percent
    left, top  (N,) int32           tile upper-left corner, EPSG:32632 (metres); pixel size 10 m
    labels_tile (N,) str            tile name in the SwissCrop25 label archive
    label_rule  str                 the rule above
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from numcodecs import Blosc
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from classes import class_table, code_targets  # noqa: E402
from config import DATA_DIR  # noqa: E402
from label_rule import LABEL_RULE, class_majority_label  # noqa: E402

CUBE_LIST = DATA_DIR / "cube_list.parquet"
HF_DIR = DATA_DIR / "swisscrop25"
DEFAULT_OUT = DATA_DIR / "labels"

HF_REPO = "EOA-team/SwissCrop25"
HF_REVISION = "5e68643e82aecd5716c2eab69fcf8b5f87d44c78"  # same pin as select_tiles.py
URL = "https://huggingface.co/datasets/" + HF_REPO + "/resolve/" + HF_REVISION + "/labels/{year}.tar"


def assemble_chunks(chunks: dict[tuple[int, int, int], bytes], zarray: dict) -> np.ndarray:
    """Decode blosc chunks of a 3-D zarr v2 float32 array into one array of zarray['shape'].

    Chunks that are not stored hold the array's fill_value, as zarr (and so upstream) reads them;
    NaN if it has none. A few pixels (<1 %) overshoot (e.g. +2.09 on the real class, -1.09 on the
    background band); they are kept as stored, as upstream does.
    """
    assert zarray["dtype"] == "<f4" and zarray["compressor"]["id"] == "blosc", zarray
    shape, chunk = zarray["shape"], zarray["chunks"]
    fill = zarray.get("fill_value")
    out = np.full(shape, np.nan if fill is None else float(fill), dtype=np.float32)
    codec = Blosc()
    for (i, j, k), raw in chunks.items():
        block = np.frombuffer(codec.decode(raw), dtype="<f4").reshape(chunk)
        # edge chunks are stored full-size: crop to the array bounds
        sl = tuple(slice(idx * c, min((idx + 1) * c, s)) for idx, c, s in zip((i, j, k), chunk, shape))
        out[sl] = block[tuple(slice(0, s.stop - s.start) for s in sl)]
    return out


def decode_tile(raw: bytes, base: int, entries: dict[str, tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Decode one tile from the bytes fetched for it.

    raw: bytes starting at tar offset `base`. entries: {key inside the tile group: (offset, length)}.
    Returns coverage (n_bands, 128, 128) float32 and band_codes (n_bands,) int64.
    """
    def get(key: str) -> bytes:
        off, length = entries[key]
        return raw[off - base: off - base + length]

    zarray = json.loads(get("lnf_code/.zarray"))
    codes = np.frombuffer(Blosc().decode(get("band/0")), dtype="<i8")
    chunks = {tuple(int(p) for p in key.split("/")[1].split(".")): get(key)
              for key in entries if key.startswith("lnf_code/") and not key.split("/")[1].startswith(".")}
    return assemble_chunks(chunks, zarray), codes


def group_entries(refs: dict, tiles: set[str]) -> dict[str, dict[str, tuple[int, int]]]:
    """Byte ranges {key: (offset, length)} of the lnf_code and band arrays, per wanted tile.

    One pass over the (millions of) index entries, not one pass per tile.
    """
    out: dict[str, dict[str, tuple[int, int]]] = {t: {} for t in tiles}
    for full_key, ref in refs.items():
        tile, _, key = full_key.partition("/")
        # kerchunk stores some small entries inline as plain strings; we need [file, offset, length]
        if tile in out and key.startswith(("lnf_code/", "band/0")) and isinstance(ref, list):
            out[tile][key] = (ref[1], ref[2])
    return out


def make_session() -> requests.Session:
    """Session that retries 429, 5xx and connection errors with backoff (and waits as long as Retry-After says)."""
    session = requests.Session()
    retry = Retry(total=8, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_range(url: str, start: int, end: int, session: requests.Session) -> bytes:
    """GET bytes [start, end)."""
    r = session.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
    r.raise_for_status()
    assert r.status_code == 206 and len(r.content) == end - start, (r.status_code, len(r.content))
    return r.content


def merge_ranges(spans: list[tuple[int, int]], max_gap: int = 256_000,
                 max_size: int = 16_000_000) -> list[list[int]]:
    """Group byte spans (start, end) that lie close together into one read each.

    Tiles that are neighbours in the ROI are neighbours in the tar, so this turns ~1700
    requests per year into ~tens and stays below the Hugging Face rate limit.
    Returns lists of indices into `spans`; a group never exceeds `max_size` bytes.
    """
    groups: list[list[int]] = []
    group_start = group_end = 0
    for i in sorted(range(len(spans)), key=lambda i: spans[i][0]):
        start, end = spans[i]
        if groups and start - group_end <= max_gap and end - group_start <= max_size:
            groups[-1].append(i)
            group_end = max(group_end, end)
        else:
            groups.append([i])
            group_start, group_end = start, end
    return groups


def extract_year(year: int, tiles, out_dir: Path, targets: dict[int, int], n_classes: int, workers: int = 4) -> None:
    """Label raster of every tile of `tiles` (one year) into <out_dir>/<year>.npz; targets:
    classes.code_targets, n_classes: the largest class id."""
    # byte-offset index of the label tar (~67 MB), downloaded on first use
    index_path = hf_hub_download(HF_REPO, f"labels/{year}.tar.json", repo_type="dataset",
                                 revision=HF_REVISION, local_dir=HF_DIR)
    with open(index_path) as f:
        index = json.load(f)["refs"]
    names = list(tiles.labels_tile)
    all_entries = group_entries(index, set(names))
    del index
    assert all(all_entries[t] for t in names), f"some tiles are not in the {year} label index"

    # one request per group of neighbouring tiles, several groups at the same time
    spans = [(min(o for o, _ in all_entries[t].values()),
              max(o + n for o, n in all_entries[t].values())) for t in names]
    groups = merge_ranges(spans)
    url, session = URL.format(year=year), make_session()

    def process(group: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        g_start, g_end = min(spans[i][0] for i in group), max(spans[i][1] for i in group)
        raw = fetch_range(url, g_start, g_end, session)
        return {i: class_majority_label(*decode_tile(raw, g_start, all_entries[names[i]]), targets, n_classes)
                for i in group}

    done: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with ThreadPoolExecutor(workers) as pool, tqdm(total=len(names), desc=str(year)) as bar:
        for part in pool.map(process, groups):
            done.update(part)
            bar.update(len(part))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{year}.npz",
        class_id=np.stack([done[i][0] for i in range(len(names))]),
        lnf_code=np.stack([done[i][1] for i in range(len(names))]),
        coverage=np.stack([done[i][2] for i in range(len(names))]),
        left=tiles.left.to_numpy(np.int32), top=tiles.top.to_numpy(np.int32),
        labels_tile=tiles.labels_tile.to_numpy(str), label_rule=np.array(LABEL_RULE),
    )
    print(f"{year}: saved {len(names)} tiles to {out_dir / f'{year}.npz'} ({len(groups)} requests)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N tiles per year")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true", help="re-extract years that already exist")
    args = parser.parse_args()

    cube_list = gpd.read_parquet(CUBE_LIST)
    sheet = pd.read_csv(HF_DIR / "metadata" / "crop_classes.csv")
    targets, n_classes = code_targets(sheet), len(class_table(sheet))
    for year, tiles in cube_list.groupby("year"):
        if (args.out_dir / f"{year}.npz").exists() and not args.overwrite:
            print(f"{year}: {args.out_dir / f'{year}.npz'} exists, skipping (--overwrite to redo)")
            continue
        extract_year(int(year), tiles.head(args.limit) if args.limit else tiles, args.out_dir, targets, n_classes)


if __name__ == "__main__":
    main()
