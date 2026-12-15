"""How the runs are grouped into experiments in the summary tables, and which experiments are compared by default.

An experiment is one model configuration; its runs differ in fold and seed only.
"""
from __future__ import annotations

INPUTS = ("rgb", "ms", "fusion")
DEFAULT_PAIRS = (("ms", "rgb"), ("fusion", "ms"), ("fusion", "rgb"))        # A − B
FM_VERSION = "fm_v1"                 # the runs with the frozen DINOv3 backbone: RGB, with a D-FINE-S head
FM_AGAINST = "dfine_rgb_v1 s"        # compared with D-FINE-S on RGB, the same detection head


def experiment_name(cfg: dict) -> str:
    """The experiment of a run config. D-FINE: `<version> <model size>`, e.g. `dfine_rgb_v1 s`, followed by the
    run's tag when it has one (a run that changed a setting, e.g. `dfine_rgb_v1 s lr1e-4`); the tag `size_<size>` of
    the published checkpoints is not repeated. Foundation-model runs: `fm_v1 <backbone>_<fine-tuning mode>`, e.g.
    `fm_v1 dinov3_sat_vitl16_frozen`, likewise followed by a tag."""
    version, tag = cfg["version"], cfg.get("tag") or ""
    if version == FM_VERSION:
        return f"{version} {cfg['backbone']}_{cfg['finetune']}" + (f" {tag}" if tag else "")
    size = cfg["model_size"]
    return f"{version} {size}" + ("" if tag in ("", f"size_{size}") else f" {tag}")


def default_pairs(experiments: list[str]) -> list[tuple[str, str]]:
    """(A, B) for MS − RGB, RGB + MS − MS and RGB + MS − RGB, for every model size (and tag) that has runs of all
    three inputs, and every foundation-model experiment against D-FINE-S on RGB."""
    groups = {}
    for experiment in experiments:
        version, _, rest = experiment.partition(" ")
        if rest and version in {f"dfine_{name}_v1" for name in INPUTS}:
            groups.setdefault(rest, set()).add(version.split("_")[1])
    pairs = [(f"dfine_{a}_v1 {rest}", f"dfine_{b}_v1 {rest}") for rest in sorted(groups) if groups[rest] == set(INPUTS)
             for a, b in DEFAULT_PAIRS]
    return pairs + [(a, FM_AGAINST) for a in experiments
                    if a.partition(" ")[0] == FM_VERSION and FM_AGAINST in experiments]
