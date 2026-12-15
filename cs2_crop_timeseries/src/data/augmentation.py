"""Time-series augmentation of training samples, kept within what the sensor and the crops can produce.

Two augmentations from the time-series literature (Iglesias et al. 2023, "Data augmentation techniques
in time series domain: a survey and taxonomy"), adapted to Sentinel-2 surface reflectance and thermal
time. Both act on one training sample, after upstream has loaded and normalised it, and only in training
(RoiDataset applies them only when upstream's own augmentation, the random rotations and flips, is on).
They are set per experiment with `series_augmentation` (configs/experiments/E8.x).

Jittering (`jitter`): Gaussian noise added to every band of every observed date and pixel, independently,
as sensor and atmospheric-correction noise would. The noise is set in reflectance units (`sigma_reflectance`,
e.g. 0.01) and converted to the stored digital numbers (`dn_per_reflectance`: SwissCrop25 stores reflectance
x 10000) and then to normalised units with each band's training statistics, so it has the same physical
size in every band. Kept physical:
  - reflectance never becomes negative: a noisy value below 0 is set to 0;
  - dates without an observation are not touched (upstream fills a thermal-time window without an
    acquisition with zeros, which TSViT masks; noise would turn them into fake observations). Pixels with
    the fill value no longer exist here: RoiDataset has filled them before augmenting;
  - only the bands are jittered, never the timestamps.

Window warping (`window_warp`): the crop develops faster or slower in thermal time during part of the
season. The textbook version resamples the values of a window of a series by a factor 1/2 or 2. Here the
dates carry explicit timestamps (cumulative growing degree days, GDD, in E4.2), so the window's
*timestamps* are stretched or compressed instead and the observed spectra are left exactly as they were:
no reflectance is interpolated. A window of `window_dates` consecutive observed dates is stretched by a
factor s; the rest of the season is compressed or stretched by r so that the first and the last date keep
their GDD. Dates stay in order and within the season's observed range. Kept physical: s and r both lie
within [1 / max_factor, max_factor]; with max_factor 1.25 and a window of a quarter of the season, a date
moves by at most (1.25 - 1) x a quarter of the season, ~6 % of its GDD range (~250 GDD of ~4000, about
two weeks in summer): an assumed size of the differences in development between fields and years. Only the GDD timestamps are warped: in E4.2
the model's time encoding is GDD (`use_gdd_pe`); the day of year it also returns is not used.

Randomness comes from torch, which DataLoader seeds per worker from the run's seed (src.common.set_seed).
"""
import math

import torch


def observed_dates(images: torch.Tensor) -> torch.Tensor:
    """(T, C, H, W) normalised bands -> (T,) bool: dates with an observation (not all zeros), as TSViT decides."""
    return images.abs().sum(dim=(1, 2, 3)) > 0


def jitter(images: torch.Tensor, means: torch.Tensor, stds: torch.Tensor, sigma_reflectance: float,
           dn_per_reflectance: float) -> torch.Tensor:
    """(T, C, H, W) normalised bands -> the same with Gaussian noise of sigma_reflectance on every observed date.

    means, stds: (C,) the training statistics the bands were normalised with, in digital numbers (DN).
    Dates without an observation (all zeros) are left alone. Noisy values below reflectance 0 are set to 0.
    """
    view = (1, -1, 1, 1)
    dn = images * stds.view(view) + means.view(view)
    valid = observed_dates(images).view(-1, 1, 1, 1).expand_as(images)
    noisy = torch.clamp(dn + torch.randn_like(dn) * sigma_reflectance * dn_per_reflectance, min=0.0)
    return torch.where(valid, (noisy - means.view(view)) / stds.view(view), images)


def warp_times(times: torch.Tensor, start: float, end: float, factor: float) -> torch.Tensor:
    """Stretch the interval [start, end] of `times` by `factor`, keeping the first and last time fixed.

    times: (N,) increasing. The parts before and after the window are scaled by one common factor r so that
    the total range is unchanged; every time moves along a piecewise-linear, increasing map.
    """
    first, last = times[0], times[-1]
    window, rest = end - start, (last - first) - (end - start)
    r = (rest + window - factor * window) / rest
    before = first + r * (times - first)
    inside = first + r * (start - first) + factor * (times - start)
    after = first + r * (start - first) + factor * window + r * (times - end)
    return torch.where(times <= start, before, torch.where(times <= end, inside, after))


def window_warp(timestamps: torch.Tensor, observed: torch.Tensor, window_dates: int,
                max_factor: float) -> torch.Tensor:
    """(T,) timestamps -> the same with a random window of observed dates stretched or compressed.

    Only observed dates move; the others keep their value. The window is `window_dates` consecutive
    observed dates; its stretch factor s is drawn log-uniformly from [1/max_factor, max_factor] and then
    limited so that the rest of the season changes by a factor within the same range. A series with too
    few observed dates for a window and a rest is returned unchanged.
    """
    idx = torch.nonzero(observed).flatten()
    if len(idx) < window_dates + 2:
        return timestamps
    times = timestamps[idx].double()
    first = int(torch.randint(0, len(idx) - window_dates + 1, (1,)))
    start, end = float(times[first]), float(times[first + window_dates - 1])
    window, total = end - start, float(times[-1] - times[0])
    if window <= 0 or total - window <= 0:
        return timestamps
    s = math.exp((2 * float(torch.rand(1)) - 1) * math.log(max_factor))
    # r = (total - s * window) / (total - window) must lie in [1/max_factor, max_factor]
    s_high = (total - (total - window) / max_factor) / window
    s_low = (total - max_factor * (total - window)) / window
    s = min(max(s, s_low, 1 / max_factor), s_high, max_factor)
    warped = timestamps.clone()
    warped[idx] = warp_times(times, start, end, s).to(timestamps.dtype)
    return warped


def augment(sample: tuple, settings: dict, means: torch.Tensor, stds: torch.Tensor) -> tuple:
    """Apply the configured augmentations to one sample ((images, timestamps), labels, extra) of upstream's.

    settings: {"jitter": {...}} and/or {"window_warp": {...}} (see the module docstring).
    timestamps: upstream's (GDD, day of year) pair; only the GDD is warped.
    """
    (images, timestamps), labels, extra = sample
    observed = observed_dates(images)
    if "jitter" in settings:
        images = jitter(images, means, stds, **settings["jitter"])
    if "window_warp" in settings:
        if not isinstance(timestamps, (tuple, list)):
            raise TypeError("window warping needs upstream's (GDD, day of year) timestamps")
        timestamps = (window_warp(timestamps[0], observed, **settings["window_warp"]), *timestamps[1:])
    unknown = set(settings) - {"jitter", "window_warp"}
    if unknown:
        raise ValueError(f"unknown series_augmentation {sorted(unknown)}")
    return (images, timestamps), labels, extra
