"""Inference time and memory of a detector, measured the same way for every model.

What is timed: one call per batch of a function `predict_fn(batch) -> detections` on batches that are already in
memory, so the time covers moving the batch to the device, the model, and decoding its boxes. Reading tiles from
disk is not in it. On a GPU the clock is read after the device has finished its work (`torch.cuda.synchronize`), and
the first passes are thrown away (start-up cost). The median of the timed passes is reported, with the fastest
and the slowest pass, because other jobs on the same node add noise.

Like match_files.py, this file imports nothing from the package, so that every model is timed by the same lines.
"""
from __future__ import annotations

import statistics
import time
from typing import Callable

import torch


def time_inference(predict_fn: Callable, batches: list, device: torch.device, warmup: int = 2, repeats: int = 3) -> dict:
    """{n_tiles, ms_per_tile, tiles_per_s, seconds_min, seconds_max, peak_memory_gb} of `predict_fn` over `batches`
    (objects with `.samples`, one per tile): `warmup` passes that are not timed, then `repeats` timed passes.
    `peak_memory_gb` is the largest GPU memory allocated during the timed passes (NaN on a CPU)."""
    if not batches or repeats < 1:
        raise ValueError("at least one batch and one timed pass")
    on_gpu = device.type == "cuda"
    n_tiles = sum(len(batch.samples) for batch in batches)

    def one_pass() -> float:
        if on_gpu:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for batch in batches:
            predict_fn(batch)
        if on_gpu:
            torch.cuda.synchronize(device)
        return time.perf_counter() - start
    with torch.no_grad():
        for _ in range(warmup):
            one_pass()
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(device)
        passes = [one_pass() for _ in range(repeats)]
    seconds = statistics.median(passes)
    return {"n_tiles": n_tiles, "ms_per_tile": 1000 * seconds / n_tiles, "tiles_per_s": n_tiles / seconds,
            "seconds_min": min(passes), "seconds_max": max(passes),
            "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30 if on_gpu else float("nan")}


def seconds_per_hectare(ms_per_tile: float, side_m: float, overlap: float = 0.5) -> float:
    """Model time to map one hectare with square tiles of `side_m` metres on a lattice with `overlap` (0.5: every
    point lies in four tiles, as in the map-level inference)."""
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap {overlap}: from 0 to below 1")
    return ms_per_tile / 1000 * 10_000 / (side_m * (1 - overlap)) ** 2


def benchmark(predict_fn: Callable, samples: list, collate: Callable, device: torch.device, batch_sizes: list[int],
              side_m: float, warmup: int = 2, repeats: int = 3) -> list[dict]:
    """One row per batch size: `time_inference` of `predict_fn` on `samples` (tiles in memory) batched by
    `collate`, with `batch_size`, `s_per_ha` (`seconds_per_hectare` for tiles of `side_m`), the device and the
    torch version. The same tiles are used for every batch size."""
    rows = []
    for size in batch_sizes:
        batches = [collate(samples[k:k + size]) for k in range(0, len(samples), size)]
        timed = time_inference(predict_fn, batches, device, warmup, repeats)
        rows.append({"batch_size": size, **timed, "s_per_ha": seconds_per_hectare(timed["ms_per_tile"], side_m),
                     "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                     "torch": torch.__version__})
    return rows
