"""Data for the detector: one `Sample` per native tile, one `Batch` per model call, batch sampling, label policy.

Images are never resized. RGB is read from the tile files of a build (exact windows of the orthomosaics,
scripts/prepare_data.py); MS, when requested, is the native covering window with its own affine and size. Augmentation is one of
the 8 flips / 90° rotations, applied to arrays, boxes *and* affines, so every pixel keeps its world position.

Nothing else is augmented: no change of brightness, hue, saturation or contrast, no resizing (the pixel size is a
property of the flight), and no mixing or pasting of images.

Labels: `labels` are class indices 0..C−1 (D-FINE convention). Don't-care pixels — never background — are ignore and
invalid label pixels (254, 255), alpha = 0, ignore fragments and ignore records, any extra `ignore_records` (e.g. gap
trees during validation) and, in a `Batch`, the padding.

Three kinds of model input (`model_inputs`, from the `bands` of the run config):
- `rgb`: the RGB tile. Boxes, don't-care mask and predictions are on the RGB grid.
- `ms`: the MS window alone. The model trains on the MS grid (boxes from `ms_xmin…`, don't-care from `_lbl_ms.tif`,
  both written by the tile build); its predictions are moved to the RGB grid before scoring (`dfine.predict`).
- `rgb+ms`: the RGB tile as above, plus the MS window on its own grid and the affine that takes RGB pixels to MS
  pixels. The fusion happens on feature maps (`fusion.py`); no image is resampled.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import rasterio  # imported before torch on purpose (Windows DLL order)
import torch
import yaml
from rasterio import Affine
from rasterio.windows import Window
from torch.utils.data import Dataset, Sampler

from ..geometry import dihedral_affine, pixel_to_pixel
from ..tile_io import SEM_IGNORE, SEM_INVALID
from ..tile_io import MS_BANDS, RGB_BANDS, check_bands, read_native, tile_dir

BOX_COLUMNS = ["rgb_xmin", "rgb_ymin", "rgb_xmax", "rgb_ymax"]       # tile_trees_v1: boxes in RGB pixels of the tile
MS_BOX_COLUMNS = ["ms_xmin", "ms_ymin", "ms_xmax", "ms_ymax"]        # the same boxes in pixels of the MS window
RGB, MS = list(RGB_BANDS[:3]), list(MS_BANDS[:4])                    # band names and order of the tile files


def model_inputs(bands) -> str:
    """What a model reads, from the `bands` of its config: `rgb`, `ms`, or `rgb+ms` (both, each on its own grid).
    Names and order must be those of the tile files; anything else is refused, never reordered silently."""
    for inputs, expected in (("rgb", RGB), ("ms", MS), ("rgb+ms", {"rgb": RGB, "ms": MS})):
        if bands == expected:
            return inputs
    raise ValueError(f"bands {bands!r}: supported are {RGB}, {MS}, or both as {{rgb: {RGB}, ms: {MS}}}")


# ------------------------------------------------------------------------------------------------ classes and labels
def class_index(class_map: dict[str, str]) -> tuple[dict[str, int], list[str]]:
    """Fine code → class index 1..K (order of first appearance in the map), and the class names."""
    names = list(dict.fromkeys(class_map.values()))
    return {code: names.index(cls) + 1 for code, cls in class_map.items()}, names


def rgb_invisible_records(trees: pd.DataFrame) -> set:
    """Reference trees not visible in the RGB image (`vis_rgb == 'not_visible'`; visible in MS only)."""
    return set(trees[(trees.role == "positive") & (trees.vis_rgb == "not_visible")].record_id)


def rgb_training_ignore(trees: pd.DataFrame, cfg: dict) -> set:
    """Records to treat as don't care in RGB training: none with `labels.rgb_invisible: positive` (default), the
    RGB-invisible trees with `ignore`. Evaluation always reports both the common target and the RGB-observable subset."""
    policy = cfg["labels"]["rgb_invisible"]
    if policy not in ("positive", "ignore"):
        raise ValueError("labels.rgb_invisible must be 'positive' or 'ignore'")
    return rgb_invisible_records(trees) if policy == "ignore" else set()


# ------------------------------------------------------------------------------------------------ don't care
def dontcare_mask(semantic: np.ndarray, alpha: np.ndarray, ignore_boxes: np.ndarray) -> np.ndarray:
    """Ignore (254) and invalid (255) label pixels, alpha = 0, and the boxes of ignore fragments / records."""
    mask = (semantic == SEM_IGNORE) | (semantic == SEM_INVALID) | (alpha == 0)
    for x0, y0, x1, y1 in np.round(ignore_boxes).astype(int):
        mask[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return mask


def dontcare_integral(mask: torch.Tensor) -> torch.Tensor:
    """(H, W) bool → (H + 1, W + 1) float32 integral image (exact up to 2^24 pixels)."""
    integral = torch.zeros(mask.shape[0] + 1, mask.shape[1] + 1, device=mask.device)
    integral[1:, 1:] = mask.float().cumsum(0).cumsum(1)
    return integral


def dontcare_fraction(boxes: torch.Tensor, integral: torch.Tensor) -> torch.Tensor:
    """Fraction of each (N, 4) pixel box on don't-care pixels or outside the image; `integral` is the (H+1, W+1)
    integral image of the don't-care mask."""
    h, w = integral.shape[0] - 1, integral.shape[1] - 1
    boxes = boxes.float()
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp(min=1e-6)
    x0, x1 = boxes[:, 0].clamp(0, w), boxes[:, 2].clamp(0, w)
    y0, y1 = boxes[:, 1].clamp(0, h), boxes[:, 3].clamp(0, h)
    inside = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    c0, c1, r0, r1 = (v.round().long() for v in (x0, x1, y0, y1))
    pixels = integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]
    on_mask = pixels * inside / ((c1 - c0) * (r1 - r0)).clamp(min=1).float()     # correct for pixel rounding
    return ((on_mask + area - inside) / area).clamp(0, 1)


# ------------------------------------------------------------------------------------------------ samples and batches
@dataclass
class Sample:
    tile_id: str
    aoi: str
    rgb: torch.Tensor                 # (3, H, W) uint8, native pixels
    rgb_affine: Affine                # pixel corners → local metres of the area (after augmentation)
    valid_rgb: torch.Tensor           # (H, W) bool, alpha > 0
    dontcare: torch.Tensor            # (H, W) bool
    boxes: torch.Tensor               # (K, 4) float32 xyxy, RGB pixel corners
    labels: torch.Tensor              # (K,) int64, 0..C−1
    tree_idx: torch.Tensor            # (K,) int64, global instance id (trees_v1.tree_idx)
    fold: str | None = None
    augment_code: int = 0             # dihedral code 0..7 (0 = none)
    ms: torch.Tensor | None = None    # (4, h, w) Green, Red, RedEdge, NIR — native, own grid; uint16 as stored,
    ms_affine: Affine | None = None   # or float32 after the factors per band when the dataset has `ms_scale`
    valid_ms: torch.Tensor | None = None
    ms_boxes: torch.Tensor | None = None      # (K, 4) the same boxes in pixel corners of the MS window
    ms_dontcare: torch.Tensor | None = None   # (h, w) bool, the don't-care mask on the MS grid


@dataclass
class Batch:
    """One model call. `pixel_values`, `dontcare`, `image_hw` and `boxes` are on the grid the model predicts on
    (`grid`): the RGB grid for inputs `rgb` and `rgb+ms`, the MS grid for `ms`. An `rgb+ms` batch also carries the
    MS windows and the affine that takes RGB pixels to MS pixels."""
    pixel_values: torch.Tensor        # (B, 3, Hp, Wp) float32 = rgb / 255, or (B, 4, hp, wp) normalised MS; zero padding
    dontcare: torch.Tensor            # (B, Hp, Wp) bool, padding included
    image_hw: list[tuple[int, int]]   # unpadded (H, W) of each image
    boxes: list[torch.Tensor]
    labels: list[torch.Tensor]
    samples: list[Sample]
    inputs: str = "rgb"               # rgb | ms | rgb+ms (`model_inputs`)
    ms_values: torch.Tensor | None = None     # rgb+ms: (B, 4, hp, wp) normalised MS, zero padding
    rgb_to_ms: torch.Tensor | None = None     # … and (B, 2, 3) RGB pixel corners → MS pixel corners

    @property
    def padded_hw(self) -> tuple[int, int]:
        return tuple(self.pixel_values.shape[-2:])

    @property
    def grid(self) -> str:
        """`rgb` or `ms`: the grid of `pixel_values` and `boxes`, which is the grid the model predicts on."""
        return "ms" if self.inputs == "ms" else "rgb"


def dihedral_arrays(arrays: list[np.ndarray], k: int) -> list[np.ndarray]:
    """Dihedral transform k (bit 0 horizontal flip, bit 1 vertical flip, bit 2 transpose) of (H, W) or (C, H, W)
    arrays. Pure index permutations; non-square arrays are allowed."""
    out = []
    for a in arrays:
        if k & 1:
            a = a[..., ::-1]
        if k & 2:
            a = a[..., ::-1, :]
        if k & 4:
            a = np.swapaxes(a, -1, -2)
        out.append(np.ascontiguousarray(a))
    return out


def dihedral_boxes(boxes: np.ndarray, width: int, height: int, k: int) -> np.ndarray:
    """The same transform for (K, 4) xyxy boxes of a width × height image."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    if k & 1:
        b[:, [0, 2]] = width - b[:, [2, 0]]
    if k & 2:
        b[:, [1, 3]] = height - b[:, [3, 1]]
    if k & 4:
        b = b[:, [1, 0, 3, 2]]
    return b


def augment(sample: Sample, k: int) -> Sample:
    """Dihedral transform k of a sample: RGB, masks, boxes, MS and both affines."""
    if k == 0:
        return sample
    h, w = sample.rgb.shape[-2:]
    rgb, valid, dc = dihedral_arrays([sample.rgb.numpy(), sample.valid_rgb.numpy(), sample.dontcare.numpy()], k)
    out = Sample(sample.tile_id, sample.aoi, torch.from_numpy(rgb), dihedral_affine(sample.rgb_affine, w, h, k),
                 torch.from_numpy(valid), torch.from_numpy(dc),
                 torch.from_numpy(dihedral_boxes(sample.boxes.numpy(), w, h, k)), sample.labels, sample.tree_idx,
                 sample.fold, k)
    if sample.ms is not None:
        mh, mw = sample.ms.shape[-2:]
        ms, vms = dihedral_arrays([sample.ms.numpy(), sample.valid_ms.numpy()], k)
        out.ms, out.valid_ms = torch.from_numpy(ms), torch.from_numpy(vms)
        out.ms_affine = dihedral_affine(sample.ms_affine, mw, mh, k)
        if sample.ms_boxes is not None:
            out.ms_boxes = torch.from_numpy(dihedral_boxes(sample.ms_boxes.numpy(), mw, mh, k))
            out.ms_dontcare = torch.from_numpy(dihedral_arrays([sample.ms_dontcare.numpy()], k)[0])
    return out


def load_ms_scale(path) -> dict[str, list[float]]:
    """aoi → one factor per band (Green, Red, RedEdge, NIR) from configs/ms_scale_v1.yaml. The band order of the
    file is checked, not assumed."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if tuple(cfg["bands"]) != MS_BANDS[:4]:
        raise ValueError(f"{path}: bands {cfg['bands']} != {MS_BANDS[:4]}")
    return {aoi: [float(v) for v in area["scale"]] for aoi, area in cfg["areas"].items()}


def scaled_ms(values: np.ndarray, aoi: str, ms_scale: dict | None) -> np.ndarray:
    """(4, h, w) MS values after the factor per band of `ms_scale` (1 for an area without factors): float32 for
    every area, so that all areas have one dtype. Without `ms_scale`: the stored uint16, unchanged."""
    if ms_scale is None:
        return values
    factors = ms_scale.get(aoi)
    return values.astype(np.float32) * np.asarray(factors or [1.0] * 4, np.float32).reshape(4, 1, 1)


def check_ms_scale(ms_scale: dict | None) -> None:
    """`ms_scale` (aoi → one factor per band) must hold four positive factors per area."""
    for aoi, factors in (ms_scale or {}).items():
        if len(factors) != 4 or min(factors) <= 0:
            raise ValueError(f"ms_scale of {aoi} must be four positive factors (Green, Red, RedEdge, NIR): {factors}")


class NativeTiles(Dataset):
    """Samples of `tiles` (rows of `tiles_v1.parquet`) read from a build.

    With `ms_scale` (aoi → one factor per band, from `load_ms_scale`) the multispectral values of those areas are
    multiplied by their factors and every tile's `ms` is float32; without it `ms` is the stored uint16. With MS, a
    sample also carries its boxes and its don't-care mask on the MS grid (`ms_boxes`, `ms_dontcare`), as the tile
    build wrote them.

    Rows of `tile_trees` with `tile_status == 'positive'`, a code in `code_to_class` and a record not in
    `ignore_records` become boxes; every other row of the tile becomes don't-care. `code_to_class` maps fine codes to
    1..C (as `class_index`); labels are stored as 0..C−1.

    `augment_`: one of the 8 flips / rotations per tile and pass (training tiles only)."""

    def __init__(self, root, tiles: pd.DataFrame, tile_trees: pd.DataFrame, code_to_class: dict[str, int], *,
                 fold: str | None = None, augment_: bool = False, seed: int = 0, ignore_records: set | None = None,
                 load_ms: bool = False, ms_scale: dict | None = None):
        if load_ms:
            check_ms_scale(ms_scale)
        self.ms_scale = ms_scale
        self.root, self.tiles, self.fold = root, tiles.reset_index(drop=True), fold
        self.augment, self.seed, self.load_ms, self.code_to_class = augment_, seed, load_ms, code_to_class
        rows = tile_trees[tile_trees.tile_id.isin(set(self.tiles.tile_id))]
        is_box = (rows.tile_status == "positive") & rows.code.isin(code_to_class.keys()) \
            & ~rows.record_id.isin(ignore_records or set())
        self.boxes = dict(tuple(rows[is_box].groupby("tile_id")))
        self.ignores = dict(tuple(rows[~is_box].groupby("tile_id")))

    def __len__(self) -> int:
        return len(self.tiles)

    def read(self, i: int) -> Sample:
        """The tile without augmentation."""
        tile = self.tiles.iloc[i]
        folder = tile_dir(self.root, tile.aoi, tile.rgb_row_off)
        with rasterio.open(folder / f"{tile.tile_id}_rgb.tif") as ds:
            check_bands(ds, RGB_BANDS)
            rgba, rgb_affine = ds.read(), ds.transform
        if rgba.dtype != np.uint8:           # the model input is rgb / 255: another dtype would be scaled wrongly
            raise TypeError(f"{tile.tile_id}: the RGB tile is {rgba.dtype}, not uint8")
        with rasterio.open(folder / f"{tile.tile_id}_lbl.tif") as ds:
            semantic = ds.read(1)
        pos = self.boxes.get(tile.tile_id, pd.DataFrame(columns=BOX_COLUMNS + MS_BOX_COLUMNS + ["code", "tree_idx"]))
        ign = self.ignores.get(tile.tile_id, pd.DataFrame(columns=BOX_COLUMNS + MS_BOX_COLUMNS))
        boxes = pos[BOX_COLUMNS].to_numpy(np.float32).reshape(-1, 4)
        labels = np.array([self.code_to_class[c] - 1 for c in pos.code], np.int64)
        tree_idx = pos.tree_idx.to_numpy(np.int64)
        dc = dontcare_mask(semantic, rgba[3], ign[BOX_COLUMNS].to_numpy(np.float32).reshape(-1, 4))
        keep = (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)
        sample = Sample(tile.tile_id, tile.aoi, torch.from_numpy(np.ascontiguousarray(rgba[:3])), rgb_affine,
                        torch.from_numpy(rgba[3] > 0), torch.from_numpy(dc), torch.from_numpy(boxes[keep]),
                        torch.from_numpy(labels[keep]), torch.from_numpy(tree_idx[keep]), self.fold)
        if self.load_ms:
            with rasterio.open(folder / f"{tile.tile_id}_ms.tif") as ds:
                check_bands(ds, MS_BANDS)
                ms, sample.ms_affine = ds.read(), ds.transform
            if ms.dtype != np.uint16:        # the factors and input scales of a run were measured on uint16 values
                raise TypeError(f"{tile.tile_id}: the MS tile is {ms.dtype}, not uint16")
            with rasterio.open(folder / f"{tile.tile_id}_lbl_ms.tif") as ds:
                semantic_ms = ds.read(1)
            sample.ms = torch.from_numpy(scaled_ms(ms[:4], tile.aoi, self.ms_scale))
            sample.valid_ms = torch.from_numpy(ms[4] > 0)
            sample.ms_boxes = torch.from_numpy(pos[MS_BOX_COLUMNS].to_numpy(np.float32).reshape(-1, 4)[keep])
            sample.ms_dontcare = torch.from_numpy(dontcare_mask(
                semantic_ms, ms[4], ign[MS_BOX_COLUMNS].to_numpy(np.float32).reshape(-1, 4)))
        return sample

    def __getitem__(self, key) -> Sample:
        # key = tile index, or (tile index, pass) from BucketBatchSampler: the pass number travels with the index
        # because persistent DataLoader workers hold their own copy of this dataset.
        i, epoch = (int(key), 0) if np.isscalar(key) else (int(key[0]), int(key[1]))
        sample = self.read(i)
        if self.augment:
            rng = np.random.default_rng((self.seed, epoch, i))
            sample = augment(sample, int(rng.integers(8)))
        return sample


class SourceTiles(Dataset):
    """Inference-only samples read straight from the orthomosaics (native windows, no labels): the windows of a map
    that the tile build did not write. `raster_paths`: aoi → path of
    the RGB orthomosaic. With `ms_paths` (aoi → MS orthomosaic) the MS window of the tile is read as well, and
    `ms_scale` puts it on the same scale as `NativeTiles` does."""

    def __init__(self, rows: pd.DataFrame, raster_paths: dict, fold: str | None = None, ms_paths: dict | None = None,
                 ms_scale: dict | None = None):
        self.tiles, self.raster_paths, self.fold = rows.reset_index(drop=True), raster_paths, fold
        self.ms_paths, self.ms_scale = ms_paths, ms_scale

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i) -> Sample:
        tile = self.tiles.iloc[int(i) if np.isscalar(i) else int(i[0])]
        with rasterio.open(self.raster_paths[tile.aoi]) as ds:
            check_bands(ds, RGB_BANDS)
            rgba = read_native(ds, tile.rgb_col_off, tile.rgb_row_off, tile.rgb_width_px, tile.rgb_height_px)
            affine = ds.window_transform(Window(tile.rgb_col_off, tile.rgb_row_off, tile.rgb_width_px,
                                                tile.rgb_height_px))
        valid = torch.from_numpy(rgba[3] > 0)
        sample = Sample(tile.tile_id, tile.aoi, torch.from_numpy(np.ascontiguousarray(rgba[:3])), affine, valid,
                        ~valid, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                        self.fold)
        if self.ms_paths:
            with rasterio.open(self.ms_paths[tile.aoi]) as ds:
                check_bands(ds, MS_BANDS)
                ms = read_native(ds, tile.ms_col_off, tile.ms_row_off, tile.ms_width_px, tile.ms_height_px)
                sample.ms_affine = ds.window_transform(Window(tile.ms_col_off, tile.ms_row_off, tile.ms_width_px,
                                                              tile.ms_height_px))
            sample.ms = torch.from_numpy(scaled_ms(ms[:4], tile.aoi, self.ms_scale))
            sample.valid_ms = torch.from_numpy(ms[4] > 0)
            sample.ms_boxes, sample.ms_dontcare = torch.zeros(0, 4), ~sample.valid_ms
        return sample


# ------------------------------------------------------------------------------------------------ MS as model input
def ms_band_scale(dataset: NativeTiles, n_tiles: int, percentile: float, seed: int, step: int = 8) -> list[float]:
    """One scale per MS band for the model input: the `percentile` of the valid pixels (every `step`-th row and
    column) of `n_tiles` random tiles of `dataset`. Pass the training tiles of the fold: normalisation statistics
    never come from validation or test areas, and they are saved with the run."""
    pick = np.sort(np.random.default_rng(seed).choice(len(dataset), min(n_tiles, len(dataset)), replace=False))
    values = []
    for i in pick:
        s = dataset.read(int(i))
        values.append(s.ms[:, ::step, ::step][:, s.valid_ms[::step, ::step]].float().numpy())
    return [round(float(v), 2) for v in np.percentile(np.concatenate(values, 1), percentile, axis=1)]


def normalised_ms(sample: Sample, ms_norm: list[float]) -> torch.Tensor:
    """(4, h, w) float32 model input: each band divided by its scale (`ms_band_scale`), no-data pixels set to 0.
    Most values then lie in 0–1, the range the pretrained network expects from rgb / 255."""
    return sample.ms.float() / torch.tensor(ms_norm, dtype=torch.float32).view(4, 1, 1) * sample.valid_ms


def model_rgb(sample: Sample) -> torch.Tensor:
    """(3, H, W) float32 model input: rgb / 255, no-data pixels set to 0. No-data (alpha = 0) is stored as 255 in
    the RGB tiles: it is masked like the padding, not shown as white."""
    return sample.rgb.float() / 255.0 * sample.valid_rgb


def ms_canvas(ms_hw: tuple[int, int], size_divisible: int) -> int:
    """Side of the square canvas an MS window is padded to: the next multiple of `size_divisible` above its longer
    side (480 px for the 452–453 px windows of `tiles_v1`, 352 px for the 320–321 px windows of aoi10: the build's
    `ms_canvas_px`). MS windows of one area differ by a pixel, and a 320 px window is itself a multiple of 32, so
    padding to the largest window of the batch would give the same tile a 320 or a 352 px canvas depending on its
    batch mates. The canvas must depend on the tile alone."""
    return size_divisible * (max(ms_hw) // size_divisible + 1)


def pad_stack(images: list[torch.Tensor], masks: list[torch.Tensor], size_divisible: int, canvas: int | None = None):
    """Images (C, H, W) of one batch stacked with zero padding to a multiple of `size_divisible` (or to a square
    `canvas`), their don't-care masks with the padding set, and the unpadded sizes. Nothing is resized."""
    hw = [tuple(image.shape[-2:]) for image in images]
    hp = canvas or -(-max(h for h, _ in hw) // size_divisible) * size_divisible
    wp = canvas or -(-max(w for _, w in hw) // size_divisible) * size_divisible
    pixels = torch.zeros(len(images), images[0].shape[0], hp, wp)
    dontcare = torch.ones(len(images), hp, wp, dtype=torch.bool)
    for b, (image, mask, (h, w)) in enumerate(zip(images, masks, hw)):
        pixels[b, :, :h, :w] = image
        dontcare[b, :h, :w] = mask
    return pixels, dontcare, hw


def affine_rows(transforms: list) -> torch.Tensor:
    """(B, 2, 3) float32: the first two rows of each pixel-to-pixel affine."""
    return torch.tensor([[[m.a, m.b, m.c], [m.d, m.e, m.f]] for m in transforms], dtype=torch.float32)


def collate_samples(samples: list[Sample], size_divisible: int = 32, inputs: str = "rgb",
                    ms_norm: list[float] | None = None) -> Batch:
    """Stack tiles into a padded batch for a model with these `inputs` (see the module text). Padding and no-data
    pixels are zeros and don't-care; nothing is resized. `ms_norm` (one scale per MS band) is needed whenever MS is
    an input. RGB tiles of a batch have one size (the samplers batch by tile size); MS windows are padded to the
    canvas of their tile (`ms_canvas`)."""
    labels = [s.labels for s in samples]
    canvas = None if inputs == "rgb" else max(ms_canvas(s.ms.shape[-2:], size_divisible) for s in samples)
    if inputs == "ms":
        pixels, dontcare, hw = pad_stack([normalised_ms(s, ms_norm) for s in samples],
                                         [s.ms_dontcare for s in samples], size_divisible, canvas)
        return Batch(pixels, dontcare, hw, [s.ms_boxes for s in samples], labels, samples, inputs)
    pixels, dontcare, hw = pad_stack([model_rgb(s) for s in samples], [s.dontcare for s in samples], size_divisible)
    batch = Batch(pixels, dontcare, hw, [s.boxes for s in samples], labels, samples, inputs)
    if inputs == "rgb+ms":
        batch.ms_values = pad_stack([normalised_ms(s, ms_norm) for s in samples], [~s.valid_ms for s in samples],
                                    size_divisible, canvas)[0]
        batch.rgb_to_ms = affine_rows([pixel_to_pixel(s.rgb_affine, s.ms_affine) for s in samples])
    return batch


def ms_reading(cfg: dict) -> dict:
    """`NativeTiles` arguments for the inputs of a run config: MS is read, on one scale, unless the model is RGB
    only (also the default without `bands`). The factors per band are the ones recorded in the run's config
    (`ms.factors`)."""
    return {} if model_inputs(cfg.get("bands", RGB)) == "rgb" else {"load_ms": True, "ms_scale": cfg["ms"]["factors"]}


def collate_for(cfg: dict) -> Callable[[list[Sample]], Batch]:
    """`collate_samples` for the inputs of a run config, with the MS scales recorded in it (`ms.norm`)."""
    inputs = model_inputs(cfg.get("bands", RGB))
    return functools.partial(collate_samples, inputs=inputs, ms_norm=None if inputs == "rgb" else cfg["ms"]["norm"])


# ------------------------------------------------------------------------------------------------ batch sampling
class BucketBatchSampler(Sampler):
    """Each pass: every tile with trees plus a random draw of empty tiles (`empty_ratio` × as many), shuffled and
    batched by tile size, so a batch never pads a 544 px tile to 768 px. Yields (tile index, pass) pairs."""

    def __init__(self, sizes: np.ndarray, has_tree: np.ndarray, batch_size: int, empty_ratio: float, seed: int):
        self.sizes, self.has_tree, self.batch_size = sizes, has_tree, batch_size
        self.empty_ratio, self.seed = empty_ratio, seed
        self.epoch = 0      # pass number
        self.skip = 0       # batches of the current pass to skip when resuming

    def batches(self) -> list[list[tuple[int, int]]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        with_trees, empty = np.where(self.has_tree)[0], np.where(~self.has_tree)[0]
        n_empty = min(len(empty), int(round(self.empty_ratio * len(with_trees))))
        chosen = np.concatenate([with_trees, rng.choice(empty, n_empty, replace=False)])
        batches = []
        for size in np.unique(self.sizes[chosen]):
            group = rng.permutation(chosen[self.sizes[chosen] == size])
            batches += [[(int(i), self.epoch) for i in group[k:k + self.batch_size]]
                        for k in range(0, len(group) - self.batch_size + 1, self.batch_size)]
        return [batches[k] for k in rng.permutation(len(batches))]

    def __iter__(self):
        skip, self.skip = self.skip, 0
        yield from self.batches()[skip:]
        self.epoch += 1     # next pass: new empty-tile draw and new augmentations

    def __len__(self) -> int:
        return len(self.batches())


def inference_batches(tiles: pd.DataFrame, batch_size: int) -> list[list[int]]:
    """Deterministic batches of tile indices, one tile size per batch."""
    sizes = tiles.rgb_width_px.to_numpy()
    batches = []
    for size in np.unique(sizes):
        idx = np.where(sizes == size)[0]
        batches += [idx[k:k + batch_size].tolist() for k in range(0, len(idx), batch_size)]
    return batches
