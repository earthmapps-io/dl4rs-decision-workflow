"""Small shared helpers: seeds, logging and console progress, file hashes and provenance, configuration with
environment variables, the learning-rate schedule, frozen BatchNorm statistics, metrics.csv."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

CODE_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ seeds
def set_seed(seed: int, deterministic: bool = False) -> None:
    """The single place where random seeds are set. Seeds Python, NumPy and PyTorch (CPU + CUDA)."""
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


# ------------------------------------------------------------------------------------------------ logging and progress
class ConsoleHandler(logging.Handler):
    """Prints through tqdm, so that a line appears above a live progress bar instead of breaking it."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def setup_logging(path: Path, name: str = "cs1") -> logging.Logger:
    """Console + a timestamped log file in the run folder."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    console, file = ConsoleHandler(), logging.FileHandler(path, encoding="utf-8")
    console.setFormatter(logging.Formatter("%(message)s"))         # no time stamp: tables align with the live bars
    file.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(console)
    logger.addHandler(file)
    return logger


WIDTH = 11                                     # characters per table column
LOSSES = {"loss": "loss", "loss_vfl": "vfl", "loss_bbox": "l1", "loss_giou": "giou"}
# D-FINE loss name → column: the final decoder layer, ordinary queries; every other term (its FGL, the auxiliary
# layers, encoder proposals, denoising) is in the total
SCORES = ("precision", "recall", "f1", "ap")


def row(values) -> str:
    """One fixed-width table row; floats with 4 significant digits."""
    return "".join(f"{v:>{WIDTH}.4g}" if isinstance(v, float) else f"{v:>{WIDTH}}" for v in values)


def bar(iterable=None, total: int | None = None, desc: str = "") -> tqdm:
    """Live progress bar (Ultralytics style), trimmed to the terminal width; off when the console is not a terminal."""
    return tqdm(iterable, total=total, desc=desc, leave=False, disable=None, dynamic_ncols=True,
                bar_format="{l_bar}{bar:10}{r_bar}")


def log_scores(log: logging.Logger, scores: dict, names: list[str]) -> None:
    """Per-class table: `all` (class-agnostic, keys `*_loc`) and one row per class (keys `*_<class>`)."""
    log.info(row(["class", "trees", *SCORES]))
    log.info(row(["all", scores["n_gt"], *(scores[f"{s}_loc"] for s in SCORES)]))
    for name in names:
        k = name.lower()
        log.info(row([name, scores[f"support_{k}"], *(scores[f"{s}_{k}"] for s in SCORES)]))


class TrainProgress:
    """Live bar over the steps up to the next evaluation, with running-mean losses (Ultralytics: one per epoch)."""

    def __init__(self, n_steps: int, stop_at: int, log: logging.Logger, columns: dict = LOSSES):
        self.stop_at, self.log, self.n, self.start = stop_at, log, 0, time.time()
        self.columns = columns                  # loss name → column header
        self.sums = dict.fromkeys(columns, 0.0)
        log.info(row(["step", "gpu_mem", *columns.values(), "boxes"]))
        self.bar = bar(total=n_steps)

    def update(self, step: int, losses: dict, targets: list[dict]) -> None:
        """After one optimiser step; `boxes` = training boxes in this batch."""
        import torch
        self.n += 1
        for k in self.columns:
            self.sums[k] += losses.get(k, 0.0)
        memory = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
        self.text = row([f"{step}/{self.stop_at}", f"{memory:.3g}G", *(s / self.n for s in self.sums.values()),
                         sum(len(t["boxes"]) for t in targets)])
        self.bar.set_description(self.text, refresh=False)
        self.bar.update()

    def close(self) -> None:
        """End the bar and log its last row with the time taken."""
        self.bar.close()
        seconds = time.time() - self.start
        self.log.info(f"{self.text}   {seconds / 60:.1f} min, {seconds / self.n:.2f} s/step")


# ------------------------------------------------------------------------------------------------ hashes and provenance
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifests_sha256(tiles_root: Path) -> str:
    """SHA-256 of the fold manifests of a tile build, taken over their content (fold, tile, split, in sorted
    order) and not over the file, so that two builds with the same folds give the same value."""
    table = pd.read_parquet(Path(tiles_root) / "tables" / "manifests_v1.parquet", columns=["fold", "tile_id", "split"])
    table = table.sort_values(["fold", "tile_id"])
    lines = "\n".join(f"{f},{t},{s}" for f, t, s in zip(table.fold, table.tile_id, table.split))
    return hashlib.sha256(lines.encode()).hexdigest()


def code_hashes(paths: list[Path]) -> dict[str, str]:
    return {Path(p).name: sha256_file(p) for p in paths}


def git_info() -> dict:
    """Commit and state of the code folder; both None where git cannot tell (no repository, no git), so a copy of
    the folder without `.git` is never recorded as a clean commit."""
    def git(*args):
        done = subprocess.run(["git", *args], cwd=CODE_ROOT, capture_output=True, text=True)
        if done.returncode != 0:
            raise OSError(done.stderr.strip())
        return done.stdout.strip()
    try:
        return {"sha": git("rev-parse", "HEAD") or None, "dirty_or_untracked": bool(git("status", "--porcelain", "."))}
    except OSError:
        return {"sha": None, "dirty_or_untracked": None}


def versions() -> dict:
    import rasterio
    import scipy
    import shapely
    import torch
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "rasterio": rasterio.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__,      # solves the matching inside the D-FINE loss
            "shapely": shapely.__version__, "platform": platform.platform(),
            "cuda": torch.version.cuda,      # is_available() can be True with no visible device (CUDA_VISIBLE_DEVICES="")
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() else None}


def provenance(det, tiles_root: Path) -> dict:
    """What a run folder records besides its config: checkpoint, loading report, git, versions, data and code hashes."""
    build = json.loads((Path(tiles_root) / "BUILD.json").read_text())
    code = sorted((CODE_ROOT / "src").rglob("*.py")) + sorted((CODE_ROOT / "scripts").rglob("*.py"))
    return {"checkpoint": det.checkpoint, "loading_report": det.loading, "git": git_info(), "versions": versions(),
            "tiles_build": {k: build.get(k) for k in ("version", "code_sha256", "manifests_sha256")},
            "manifests_sha256": manifests_sha256(tiles_root),
            "code_sha256": {p.relative_to(CODE_ROOT).as_posix(): sha256_file(p) for p in code}}


# ------------------------------------------------------------------------------------------------ configuration
ENV = re.compile(r"\$\{(\w+)(?::([^}]*))?\}")


def expand_env(value):
    """`${VAR}` or `${VAR:default}` → environment value (configs never hold local absolute paths)."""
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
            raise KeyError(f"environment variable {m.group(1)} is not set (see the README)")
        return ENV.sub(sub, value)
    return value


def load_config(path: Path) -> dict:
    return expand_env(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def recorded_run(run: Path, tiles_root: Path | None = None, data_dir: Path | None = None) -> dict:
    """The record of a run folder (`config.json`), to continue or to score it.

    `tiles_root` / `data_dir` replace the paths recorded when the run started (the environment variables
    CS1_TILES_ROOT and CS1_DATA_DIR do the same), for data that were moved since or for a run folder made from a
    published checkpoint. Wherever the tiles are read from, they must hold the fold manifests the run was trained
    on: their hash is compared with the one in the record."""
    record = json.loads((Path(run) / "config.json").read_text())
    cfg = record["config"]
    given = {"tiles_root": tiles_root or os.environ.get("CS1_TILES_ROOT"),
             "data_dir": data_dir or os.environ.get("CS1_DATA_DIR")}
    cfg |= {key: str(value) for key, value in given.items() if value}
    if not cfg.get("tiles_root"):
        raise SystemExit(f"{run}: no tile build named (--tiles-root or CS1_TILES_ROOT)")
    found = manifests_sha256(cfg["tiles_root"])
    if found != record["manifests_sha256"]:
        raise SystemExit(f"the fold manifests in {cfg['tiles_root']} ({found[:12]}…) are not the ones this run was "
                         f"trained on ({record['manifests_sha256'][:12]}…)")
    return record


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
    """`key=value` or `a.b=value` overrides (the order given; the last wins). Only existing keys can be set, so a
    typo fails instead of being silently ignored. Returns {key: value} as applied."""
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


def append_metrics(path: Path, seed: int, split: str, scores: dict, prefix: str = "") -> None:
    """metrics.csv: one row per seed, split, metric; appended, never overwritten."""
    rows = pd.DataFrame([{"seed": seed, "split": split, "metric": prefix + k, "value": v}
                         for k, v in scores.items() if isinstance(v, (int, float, np.integer, np.floating))])
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


# ------------------------------------------------------------------------------------------------ training helpers
def lr_factor(step: int, warmup: int, max_steps: int) -> float:
    """Linear warm-up, then cosine decay to 1 % of the base learning rate."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, max_steps - warmup)))


def freeze_bn_stats(model) -> None:
    """Keep BatchNorm running statistics fixed: a batch holds tiles of one size only, so aoi10 (544 px) never
    shares a batch with the other areas, and batch statistics would follow the area."""
    from torch import nn
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
