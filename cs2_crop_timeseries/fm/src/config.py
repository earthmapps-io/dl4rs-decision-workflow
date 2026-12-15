"""Config files: configs/base.yaml (data and protocol, shared with case study 2) + a model config
(configs/aspp.yaml), then command-line overrides. The same pattern as case studies 1 and 3.1.

load_config, expand_env, parse_value and apply_overrides follow cs1_multispectral_drone/src/utils.py
(case study 1); they are copied, not imported, so this case study does not depend on that code.

BASE is configs/base.yaml, read once: the modules that own a shared setting (classes.py,
splits.py, evaluation.py) take it from here, so the value is written in one place only.
"""
import os
import re
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
# labels, embeddings, tile list and SwissCrop25 metadata (written by scripts/01_data_collection/)
DATA_DIR = Path(os.environ.get("CS2_FM_DATA_DIR") or ROOT / "data")
ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def expand_env(value):
    """`${VAR}` or `${VAR:default}` -> environment value (configs never hold local absolute paths)."""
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


def load_config(path: Path) -> dict:
    return expand_env(yaml.safe_load(Path(path).read_text()))


def parse_value(text: str):
    """A command-line value as YAML (null, true, 4, [1, 2], {a: 1}); also `1e-4`, which YAML 1.1 reads as a string."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def apply_overrides(cfg: dict, items: list[str]) -> dict:
    """`key=value` or `a.b=value` overrides (in the order given; the last wins). Only existing keys can be set,
    so a typo fails instead of being silently ignored. Returns {key: value} as applied."""
    applied = {}
    for item in items:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not key=value")
        *parents, last = key.split(".")
        node = cfg
        for p in parents:
            if not isinstance(node.get(p), dict):
                raise KeyError(f"override {key}: {p} is not a section of the config")
            node = node[p]
        if last not in node:
            raise KeyError(f"override {key}: no such key in the config")
        node[last] = applied[key] = parse_value(text)
    return applied


def merged_config(model_config: Path, base_config: Path = CONFIG_DIR / "base.yaml") -> dict:
    """base.yaml + the model config. A model config may not repeat a key of base.yaml: shared settings
    are changed in base.yaml only."""
    cfg, model = load_config(base_config), load_config(model_config)
    if set(cfg) & set(model):
        raise ValueError(f"{Path(model_config).name} repeats keys of base.yaml: {sorted(set(cfg) & set(model))}")
    return cfg | model


def run_id(cfg: dict, tag: str | None = None, smoke: bool = False, now: time.struct_time | None = None) -> str:
    """<YYYYmmdd_HHMMSS>_<version>_<model>[_smoke][_<tag>]; the full settings are in the run's config.json."""
    if tag and not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise ValueError(f"tag {tag!r}: use letters, digits, '.', '_' or '-'")
    stamp = time.strftime("%Y%m%d_%H%M%S", now or time.localtime())
    return f"{stamp}_{cfg['version']}_{cfg['model']}{'_smoke' if smoke else ''}{'_' + tag if tag else ''}"


BASE = load_config(CONFIG_DIR / "base.yaml")
