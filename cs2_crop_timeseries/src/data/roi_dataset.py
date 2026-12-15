"""RoiDataset: SatelliteDataset restricted to one partition of a committed split.

SatelliteDataset (SwissCrop25-main/src/dataset.py) is used unmodified. This
subclass changes seven things and leaves everything else (choosing the clearest date, thermal-time
selection, label decoding, augmentation, batching) to upstream:

1. Which cubes. The data come from the ROI copy (paths.roi_data, src/data/extract_roi.py); the cube
   list from a split file (configs/splits/generated/<split_id>.json: one fold, one partition).
   `_get_available_tiles` keeps exactly the partition's cubes. Anything missing or unreadable is an
   error, never a silently dropped cube.
2. Normalisation statistics. Read from configs/data/norm_stats/<split>__<fold>__<pixels>.json, computed
   from the fold's training partition only (src/data/stats.py), over the pixels the model sees: "all"
   (every pixel except the fill value, clouds included, as upstream) without cloud masking, "clear"
   (s2_mask == 0) with it (`normalisation_pixels`). Train, val and test of a fold read the same file; the
   statistics cannot be passed by hand.
3. Class pixel counts. Class weights and the output-bias initialisation use the pixel counts of exactly
   this dataset's cubes (src/data/stats.py), not upstream's per-year files.
4. Calendar months (optional, `months=[6]`). Only acquisitions from these months are passed on, before
   upstream picks the dates. With upstream's `temporal_length=1` the model then sees the clearest date
   of that month, needed for the single-date runs.
5. Excluded classes (`labels.excluded_classes` in configs/base.yaml). The crop codes of these classes are
   removed from upstream's code-to-class mapping. Upstream's decoding then counts their coverage as
   background, exactly as for the codes its class sheet marks "Exclude": the pixels are ignored by the
   loss and the metrics, and left out of the class pixel counts. Class ids do not change.
6. Date groups (`date_groups` in configs/base.yaml). Upstream picks the dates of a time series by
   cutting the year's acquisitions into groups of T // n and keeping the first n groups, which can
   leave the end of the year unused (in 2021 everything after August). With `whole_year`, the n groups
   are near-equal and hold every acquisition; the clearest of each group is taken, as in upstream.
7. Time-series augmentation (optional, `series_augmentation`, experiments E8.x): jittering and window
   warping of training samples (src/data/augmentation.py), applied after upstream's own augmentation and
   only where upstream augments (training).
8. No-data and cloud masking. A pixel holding the cube's fill value ("missing data fill value", 65535:
   no acquisition there, in every band at once) is always no-data; upstream would pass it on as if it
   were a reflectance of 6.55. It is found in the dates upstream has picked (`fill_value_pixels`). With
   `cloud_masking: linear` (configs/base.yaml or an experiment; off by default) a pixel the cloud band
   does not mark clear (s2_mask != 0: cloud, shadow, snow, other; fill-value pixels are 4) is no-data
   too; those are set to NaN when the cube is loaded, while the cloud band itself is passed on untouched,
   so upstream picks exactly the same dates either way. Once upstream has picked and normalised the
   dates, every no-data value is filled by linear interpolation in time between the pixel's nearest valid
   dates (`fill_no_data`). Applied to every partition (it is part of the input, not an augmentation); with
   cloud masking, the clear-pixel normalisation statistics go with it (2.).

Example:
    ds = RoiDataset("roi_loyo", "test_2025", "train", bands=BASE["bands"],
                    label_columns=BASE["labels"]["columns"])
    ds[i]            -> ((images, timestamps), labels, alpine_mask), exactly as upstream
    ds.cube_ids[i]   -> "2023/S2_311260_5151660", the cube (one tile's acquisitions over one year) behind index i

Other keyword arguments go to upstream's SatelliteDataset unchanged. `label_columns` is required:
upstream's default ("4th_tier_ENG") is not a column of the class sheet, and the taxonomy level must be
an explicit choice.
"""
import json
import os
from collections import defaultdict
from datetime import date, timedelta

import numpy as np
import pandas as pd
import torch

from src.common import load_config, repo_path, sha256_file
from src.data.augmentation import augment
from src.data.stats import GDD_VAR, PIXEL_COUNTS, POLICIES, stats_path
from src.dataset import SatelliteDataset  # upstream's, see src/__init__.py

BASE = load_config("configs/base.yaml")
TILES = "configs/data/roi_tiles.csv"
UPSTREAM_DATASET = f"{BASE['paths']['upstream']}/src/dataset.py"
CLOUD_MASKING = (None, "linear")  # off, or masked and filled by linear interpolation in time


def cube_id_of(s2_path: str) -> str:
    """'<year>/S2_<left>_<top>' from an upstream sentinel2 path (.../<year>.json/S2_x_y_start_end.zarr)."""
    parts = os.path.basename(s2_path).split("_")
    return f"{parts[3][:4]}/{'_'.join(parts[:3])}"


def acquisition_dates(time_array) -> list[date]:
    """Calendar date of every acquisition. The cube's time axis counts days since a reference date
    that its "units" attribute names, e.g. "days since 2021-01-04"."""
    start = date.fromisoformat(time_array.attrs["units"].split("since ")[1][:10])
    return [start + timedelta(days=int(d)) for d in time_array[:]]


def acquisition_months(time_array) -> np.ndarray:
    """Calendar month of every acquisition."""
    return np.array([d.month for d in acquisition_dates(time_array)])


def normalisation_pixels(cloud_masking: str | None) -> str:
    """The pixels the normalisation statistics are computed over: those the model sees.

    Without cloud masking the model sees every pixel ("all"); with it, only clear pixels keep their value
    and the rest is filled from them ("clear").
    """
    if cloud_masking not in CLOUD_MASKING:
        raise ValueError(f"cloud_masking must be one of {CLOUD_MASKING}, got {cloud_masking!r}")
    return "all" if cloud_masking is None else "clear"


def fill_value_pixels(images: torch.Tensor, means: torch.Tensor, stds: torch.Tensor, fill: float) -> torch.Tensor:
    """(T, C, H, W) normalised bands -> (T, H, W) bool: pixels where any band holds the fill value.

    means, stds: (C,) the statistics the bands were normalised with, in digital numbers (DN). DN are
    integers, and normalising and back is exact to far below 0.5 DN, so the fill value is found exactly.
    Placeholder dates (all zeros) are the training mean, never the fill value.
    """
    view = (1, -1, 1, 1)
    dn = images * stds.view(view) + means.view(view)
    return ((dn - fill).abs() < 0.5).any(dim=1)


def fill_linear(images: torch.Tensor, times) -> torch.Tensor:
    """Masked pixels filled by linear interpolation in time, per pixel and band.

    images: (T, C, H, W), normalised, NaN where a pixel has no usable observation (the same pixels in
            every band).
    times:  (T,) the time of each date, in time order (day of the year; z-scored days give the same
            result, because interpolation does not change under a linear rescaling of time).

    A masked value is interpolated between the pixel's nearest clear dates before and after it, weighted
    by the time between them, so unevenly spaced dates are handled. Before the first or after the last
    clear date the nearest clear value is held. A pixel with no clear date at all gets 0, the training
    mean. Only the dates passed in are used: the fill adds no observation the model would not otherwise
    see. Interpolating normalised values equals normalising interpolated reflectances.
    """
    x = images.numpy()
    t = np.asarray(times, dtype=np.float64)
    n_dates = x.shape[0]
    clear = ~np.isnan(x[:, 0])                                                             # (T, H, W)
    steps = np.arange(n_dates)[:, None, None]
    before = np.maximum.accumulate(np.where(clear, steps, -1), axis=0)                     # last clear date <= t
    after = np.minimum.accumulate(np.where(clear, steps, n_dates)[::-1], axis=0)[::-1]    # next clear date >= t
    has_before, has_after = before >= 0, after < n_dates
    i0, i1 = np.clip(before, 0, n_dates - 1), np.clip(after, 0, n_dates - 1)

    span = t[i1] - t[i0]
    weight = np.where(span > 0, (t[steps] - t[i0]) / np.where(span > 0, span, 1.0), 0.0)  # 0 on clear dates
    x0 = np.take_along_axis(x, np.broadcast_to(i0[:, None], x.shape), axis=0)
    x1 = np.take_along_axis(x, np.broadcast_to(i1[:, None], x.shape), axis=0)

    both, only_before = (has_before & has_after)[:, None], (has_before & ~has_after)[:, None]
    only_after, never = (~has_before & has_after)[:, None], (~has_before & ~has_after)[:, None]
    filled = np.select([both, only_before, only_after, never],
                       [x0 + weight[:, None] * (x1 - x0), x0, x1, 0.0])
    return torch.from_numpy(filled.astype(np.float32))


def fill_no_data(images: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """`fill_linear` over the real dates of a series; placeholder dates are neither filled nor used.

    images: (T, C, H, W), normalised, NaN where no-data. times: (T,) day of year (or z-scored day of year).
    With thermal-time date selection upstream puts a placeholder into each window without an acquisition:
    all bands exactly 0 after normalisation, which TSViT recognises and ignores. A placeholder is not an
    observation, so it is left out of the interpolation and stays 0. A real date is never all zeros (a
    no-data pixel is NaN, not 0).
    """
    if not torch.isnan(images).any():
        return images
    real = ~(images == 0).all(dim=(1, 2, 3))
    t = torch.as_tensor(times, dtype=torch.float64)[real]
    if (torch.diff(t) < 0).any():
        raise ValueError(f"the dates of a series must be in time order to be interpolated: {t.tolist()}")
    series = images[real]                                   # (T', C, H, W), a copy
    gaps = torch.isnan(series[:, 0]).any(dim=0)             # (H, W): pixels with at least one no-data date
    series[:, :, gaps] = fill_linear(series[:, :, gaps].unsqueeze(-1), t)[..., 0]  # only those pixels: faster
    out = images.clone()
    out[real] = series
    return out


class RoiDataset(SatelliteDataset):

    # derived from the split and its normalisation file, never passed by the caller
    _DERIVED = ("satellite_paths", "gt_paths", "temp_paths", "filter_years", "mode", "band_stats", "temp_stats")

    def __init__(self, split_id: str, fold: str, partition: str, months: list[int] | None = None,
                 max_cubes: int | None = None, series_augmentation: dict | None = None,
                 cloud_masking: str | None = BASE["cloud_masking"], cubes: list[str] | None = None, **kwargs):
        """One partition ("train", "val" or "test") of one fold of a split file.

        months: only acquisitions from these calendar months (single-date runs). max_cubes: keep only the
        first n cubes of the partition, for the smoke test; the statistics stay those of the full fold.
        cubes: these cubes instead of the partition's, for prediction only (e.g. the split's `left_out`
        cubes, never trained or scored on); they must be of the partition's years.
        series_augmentation: jittering and/or window warping of training samples (src/data/augmentation.py);
        applied only where upstream augments (its `augmentation` argument, on for training only).
        cloud_masking: None (off) or "linear" (8. in the module docstring); default: configs/base.yaml.
        Other keyword arguments go to upstream's SatelliteDataset.
        """
        self.series_augmentation = series_augmentation
        self.cloud_masking = cloud_masking
        pixels = normalisation_pixels(cloud_masking)
        derived = [k for k in self._DERIVED if k in kwargs]
        if derived:
            raise TypeError(f"{derived} are derived from the split file and cannot be passed")
        if "label_columns" not in kwargs:
            raise TypeError("label_columns is required: the taxonomy level is an explicit choice")
        if kwargs.get("sample_percentage", 1.0) != 1.0:
            raise ValueError("sample_percentage must be 1.0: upstream subsamples cubes uniformly at random; "
                            "build the subset as its own split file instead")

        kwargs.setdefault("label_sheet_file", str(repo_path(BASE["paths"]["class_sheet"])))

        # 1. the split: which cubes
        self.split_id, self.fold, self.partition = split_id, fold, partition
        self.split_file = f"{BASE['paths']['splits']}/{split_id}.json"
        with open(repo_path(self.split_file)) as f:
            split = json.load(f)
        part = split["folds"][fold]["partitions"][partition]
        self.split_sha256 = sha256_file(self.split_file)
        self.upstream_sha256 = sha256_file(UPSTREAM_DATASET)
        self._listed = list(part["cubes"])[:max_cubes]  # the partition's cubes (the first n for a smoke test)
        if cubes is not None:  # prediction only: other cubes of the partition's years
            other_years = sorted({c for c in cubes if int(c[:4]) not in part["years"]})
            if other_years:
                raise ValueError(f"cubes not of the {partition} years {part['years']}: {other_years}")
            self._listed = list(cubes)
        self._check_split_inputs(split)
        self._check_roi_data(part["years"])

        # 2. normalisation statistics of the fold's training partition, over the pixels the model sees
        self.months = months
        norm = self._load_norm_stats(pixels, kwargs.get("temp_mean_var", GDD_VAR))

        root = repo_path(BASE["paths"]["roi_data"])  # the ROI copy (src/data/extract_roi.py), linux path
        years = part["years"]
        super().__init__(
            satellite_paths=[str(root / "sentinel2" / f"{y}.json") for y in years],
            gt_paths=[str(root / "labels" / f"{y}.tar.json") for y in years],
            temp_paths=[str(root / "temperature" / f"{y}.tar.json") for y in years],
            band_stats=norm["bands"],
            temp_stats={"mean": norm["gdd"]["mean"], "std": norm["gdd"]["std"]},
            **kwargs,
        )
        if self.is_webdataset:
            raise RuntimeError("RoiDataset expects kerchunk .json indexes, not WebDataset shards")

    @property
    def cube_ids(self) -> list[str]:
        """Cube behind each index, aligned with self.data_files (also after upstream's upsampling)."""
        return [cube_id_of(s2[0]) for s2, _, _ in self.data_files]

    # ~~~ checks run before upstream opens anything ~~~ #
    def _check_split_inputs(self, split):
        """The tile index on disk must be the one the split was generated from."""
        if split["inputs"].get(TILES) != sha256_file(TILES):
            raise RuntimeError(f"{TILES} differs from the version {self.split_file} was generated from")

    def _check_roi_data(self, years):
        """The ROI copy must exist for these years and be made from the current tile index."""
        unknown = sorted(set(self._listed) - set(pd.read_csv(repo_path(TILES)).cube_id))
        if unknown:
            raise KeyError(f"{len(unknown)} cubes of the split are not in {TILES}, e.g. {unknown[:3]}")
        root = repo_path(BASE["paths"]["roi_data"])
        needed = [root / s / f"{y}{ext}" for y in years for s in ("sentinel2", "labels", "temperature")
                  for ext in (".tar", ".tar.json" if s != "sentinel2" else ".json")]
        missing = [str(p) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(f"ROI copy incomplete, e.g. {missing[:2]}; run `python scripts/prepare_data.py roi-copy`")
        with open(root / "extract_info.json") as f:
            if json.load(f)["inputs"].get(TILES) != sha256_file(TILES):
                raise RuntimeError(f"the ROI copy in {root} was made from another version of {TILES}")

    def _load_norm_stats(self, pixels, gdd_var):
        if pixels not in POLICIES:
            raise ValueError(f"norm_pixels must be one of {POLICIES}, got {pixels!r}")
        self.norm_pixels = pixels
        self.norm_stats_file = stats_path(self.split_id, self.fold, pixels)
        if not repo_path(self.norm_stats_file).exists():
            raise FileNotFoundError(f"{self.norm_stats_file} missing; run `python scripts/prepare_data.py stats`")
        with open(repo_path(self.norm_stats_file)) as f:
            norm = json.load(f)
        if norm["inputs"].get(self.split_file) != self.split_sha256:
            raise RuntimeError(f"{self.norm_stats_file} was computed from another version of {self.split_file}")
        if norm["gdd"]["variable"] != gdd_var:
            raise ValueError(f"GDD statistics are for {norm['gdd']['variable']}, the dataset uses {gdd_var}")
        self.norm_stats_sha256 = sha256_file(self.norm_stats_file)
        return norm

    # ~~~ upstream hooks ~~~ #
    def _map_lnf_code_to_ground_truth(self, label_columns):
        """Upstream's code-to-class mapping, without the crop codes of the excluded classes."""
        super()._map_lnf_code_to_ground_truth(label_columns)
        excluded = BASE["labels"]["excluded_classes"]
        unknown = set(excluded) - set(self.mapping_dict[0])
        if unknown:
            raise KeyError(f"excluded_classes {sorted(unknown)} are not {label_columns[0]} classes")
        sheet = pd.read_csv(self.label_sheet_file)
        codes = sheet.loc[sheet[label_columns[0]].isin(excluded), "LNF_code"].astype(int)
        for mapping in self.target_mapping:  # one per label column; a missing code decodes to 0
            for code in codes:
                mapping.pop(code, None)
        self.excluded_codes = sorted(codes)

    def _sliding_window_subsample(self, time_stamps, cloud_mask):
        """The clearest acquisition of each of n groups (n = temporal_length); see `date_groups`.

        Upstream's version (date_groups: upstream) uses groups of T // n acquisitions and keeps the
        first n. Here the groups are n near-equal consecutive slices of all T acquisitions. Within a
        group the choice is upstream's: most clear pixels (or, with condition "cloud", fewest cloud
        pixels); ties go to the earliest acquisition.
        """
        if BASE["date_groups"] == "upstream":
            return super()._sliding_window_subsample(time_stamps, cloud_mask)
        if BASE["date_groups"] != "whole_year":
            raise ValueError(f"date_groups must be 'upstream' or 'whole_year', got {BASE['date_groups']!r}")
        if self.condition == "cloud":
            score = -np.sum(cloud_mask == 1, axis=(1, 2))
        else:
            score = np.sum(cloud_mask == 0, axis=(1, 2))
        groups = np.array_split(np.arange(len(time_stamps)), self.temporal_length)
        chosen = [g[np.argmax(score[g])] for g in groups if len(g)]
        return np.array(time_stamps)[chosen]

    def _get_available_tiles(self):
        """Upstream's tile list (S2 ∩ labels ∩ temperature), reduced to exactly the split's cubes."""
        listed = set(self._listed)
        kept = [f for f in super()._get_available_tiles() if cube_id_of(f[0][0]) in listed]
        missing = sorted(listed - {cube_id_of(f[0][0]) for f in kept})
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} cubes of {self.split_id}/{self.fold}/{self.partition} are missing from the "
                f"sentinel2, labels or temperature index, e.g. {missing[:3]}")
        assert len(kept) == len(listed), "a cube was listed twice by the upstream index"
        return kept

    def _filter_corrupted_tiles(self, data_files):
        kept = super()._filter_corrupted_tiles(data_files)
        if len(kept) != len(data_files):
            raise RuntimeError(
                f"upstream's corrupted_temperature_tiles.txt (in {os.getcwd()}) would drop "
                f"{len(data_files) - len(kept)} cubes of the split; a split's cube list is final")
        return kept

    def _load_and_merge_sensor_data(self, s2_paths):
        """Loads one cube, as upstream does, then applies the optional month filter and cloud mask.

        Records the cube's fill value, which __getitem__ masks once upstream has picked the dates.
        Months: only acquisitions from self.months are kept (all arrays cut along time).
        Cloud masking: every pixel the cloud band does not mark clear is set to NaN in every band; it stays
        NaN through upstream's normalisation and is filled in __getitem__. The cloud band is passed on
        untouched, so the dates are the same as without masking. Upstream reads the result like the zarr
        group it would otherwise get: arrays by name.
        """
        s2 = super()._load_and_merge_sensor_data(s2_paths)
        self._fill_value = getattr(s2, "attrs", {}).get("missing data fill value")
        if self._fill_value is None:
            raise KeyError(f"{s2_paths}: no 'missing data fill value' attribute, so no-data cannot be found")
        if self.months is None and self.cloud_masking is None:
            return s2
        keep = slice(None)
        if self.months is not None:
            keep = np.isin(acquisition_months(s2["time"]), self.months)
            if not keep.any():
                raise RuntimeError(f"no acquisition in months {self.months} for {s2_paths}")
        cloud_mask = s2[self.cloud_band][:][keep]
        cube = {"time": s2["time"][:][keep], self.cloud_band: cloud_mask}
        bands = [s2[band][:][keep] for band in self.bands]
        if self.cloud_masking:
            bands = [np.where(cloud_mask != 0, np.float32(np.nan), values.astype(np.float32)) for values in bands]
        cube.update(zip(self.bands, bands))
        return cube

    def _load_pixel_counts(self, pixel_count_files=None, target_mapping_override=None):
        """Class pixel counts for upstream's class weights, bias initialisation and upsampling.

        Upstream reads one counts file per year and adds each location's counts once for every time
        the location occurs in the dataset, which multiplies all counts by the number of training years.
        Here every cube contributes its own counts exactly once (twice if upstream's upsampling
        duplicated it). Returns upstream's tuple: (per-cube counts, per-class counts, total pixels).
        """
        if pixel_count_files is not None:
            raise TypeError("pixel counts come from configs/base.yaml (paths.pixel_counts), not from an argument")
        if not repo_path(PIXEL_COUNTS).exists():
            raise FileNotFoundError(f"{PIXEL_COUNTS} missing; run `python scripts/prepare_data.py stats`")
        counts = pd.read_parquet(repo_path(PIXEL_COUNTS))
        cubes = self.cube_ids
        counts = counts[counts.cube_id.isin(set(cubes))]
        per_cube = {c: dict(zip(g.lnf_code, g["count"])) for c, g in counts.groupby("cube_id")}
        missing = set(cubes) - set(per_cube)
        if missing:
            raise KeyError(f"pixel counts missing for {len(missing)} cubes, e.g. {sorted(missing)[:3]}")

        # upstream's upsampling matches counts to cubes by location name (without year)
        all_tile_counts = [(c.split("/")[1], per_cube[c]) for c in cubes]
        to_class = target_mapping_override if target_mapping_override is not None else self.target_mapping[0]
        class_pixel_counts = defaultdict(float)
        for _, tile_counts in all_tile_counts:
            for code, n in tile_counts.items():
                if code in to_class:
                    class_pixel_counts[to_class[code]] += n
        total = sum(n for k, n in class_pixel_counts.items() if k not in (0, self.ignore_index))
        return all_tile_counts, dict(class_pixel_counts), total

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        if sample is None:  # upstream caught an exception and printed its traceback above
            raise RuntimeError(f"cube {self.cube_ids[idx]} ({self.split_id}/{self.fold}/{self.partition}) "
                               "failed to load; see the traceback printed above")
        means = torch.as_tensor(np.asarray(self.channel_means), dtype=torch.float32)
        stds = torch.as_tensor(np.asarray(self.channel_stds), dtype=torch.float32)
        (images, dates), *rest = sample
        # the cube's fill value, recorded by _load_and_merge_sensor_data during this very call
        images = images.masked_fill(fill_value_pixels(images, means, stds, self._fill_value)[:, None], float("nan"))
        doy = dates[1] if isinstance(dates, (tuple, list)) else dates  # upstream's (GDD, day of year)
        sample = ((fill_no_data(images, doy), dates), *rest)
        if self.series_augmentation and self.augmentation:
            sample = augment(sample, self.series_augmentation, means, stds)
        return sample
