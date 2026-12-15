"""Training loop for the D-FINE detector (plain PyTorch; RGB, MS or RGB + MS inputs, the same loop for all three):
AdamW with the official D-FINE parameter groups,
warm-up + cosine schedule, gradient accumulation and clipping, bf16 autocast on CUDA (fp32 on CPU), model EMA,
early stopping on validation within the fold, and a resume point with every RNG state.

Recipe reference (Peterande/D-FINE, configs/dfine/include/optimizer.yml and the size's own config): AdamW, betas
(0.9, 0.999), no weight decay on norm / bn / bias, gradient clip 0.1, linear warm-up 500 iterations, EMA decay 0.9999
with 1,000 warm-up updates. Learning rates and weight decay depend on the size and are in the run config (D-FINE-S:
lr 2e-4, backbone 1e-4, decay 1e-4; D-FINE-L: lr 2.5e-4, backbone 1.25e-5, decay 1.25e-4). Deviations: cosine decay
(`utils.lr_factor`) instead of the step schedule, because our run length is set in steps; an EMA horizon in epochs
(`resolve_schedule`); bf16 autocast where the published code uses fp16.

Learning curves: `train_log` holds training-batch losses (means over `log_every` steps) and `eval_log` one row per
validation, both with a fractional `epoch`. The validation schedule is set in epochs (`resolve_schedule`).
"""
from __future__ import annotations

import copy
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import rasterio  # noqa: F401  (before torch: Windows DLL order)
import torch
from torch import nn

from .dfine import Detector, compute_loss
from .samples import collate_samples
from ..utils import TrainProgress, freeze_bn_stats, lr_factor


@dataclass
class EngineState:
    stop_at: int
    step: int = 0                   # optimiser steps
    pass_index: int = 0
    batch_in_pass: int = 0
    best: float = -1.0
    best_step: int = 0
    since_best: int = 0
    bad_steps: int = 0
    seconds: float = 0.0
    peak_memory_gb: float = 0.0
    train_log: list = field(default_factory=list)
    eval_log: list = field(default_factory=list)
    interval_sums: dict = field(default_factory=dict)    # training losses since the last train_log row
    interval_steps: int = 0


FINAL_TERMS = ("loss_vfl", "loss_bbox", "loss_giou")
# The final decoder layer's terms: the only ones D-FINE computes in eval mode (no auxiliary layers, no denoising), so
# `loss_final` is comparable between the training probe and validation (both eval mode, in eval_log). In train_log
# the same names are the same terms of the same (ordinary) queries, but in train mode and on augmented batches, so
# they are a training curve of their own, not the eval-mode quantity.


def head_lr(opt) -> float:
    """The learning rate of the head groups, which is the `learning_rate` of the config after warm-up and decay (the
    backbone groups run at `backbone_learning_rate`, with the same schedule)."""
    return max(group["lr"] for group in opt.param_groups)


def resolve_schedule(cfg: dict, batches_per_epoch: int) -> dict:
    """Epoch-based settings → optimiser steps, once per run (the result is what config.json records).

    One epoch = one pass of the training sampler: every training tile with trees plus the empty-tile draw. Because
    the 50 % lattice puts each tree in several tiles, one epoch shows each tree about 4–5 times.
    - the budget is `epochs` or `max_steps`, never both (one would silently win); `epochs` → `max_steps`, and
      `min_epochs` → `min_steps`;
    - `eval` {dense_epochs, dense_every, every} → `eval_steps`: dense validation early on, then every `every` epochs,
      always including the last step;
    - `ema.horizon_epochs` (if set) → EMA decay 1 − 1/H and H/10 warm-up updates, H = the horizon in steps (the
      official 0.9999 / 1,000 have the same ratio). A horizon in epochs does not change with the batch size.
    """
    if "eval_steps" in cfg:                 # already resolved (resumed run)
        return cfg
    if (cfg.get("epochs") is None) == (cfg.get("max_steps") is None):
        raise ValueError(f"set the budget as epochs or as max_steps, the other null: epochs={cfg.get('epochs')}, "
                         f"max_steps={cfg.get('max_steps')}")
    out = copy.deepcopy(cfg)
    spe = batches_per_epoch / cfg.get("grad_accum", 1)
    out["steps_per_epoch"] = spe
    if cfg.get("epochs") is not None:
        out["max_steps"] = max(1, round(cfg["epochs"] * spe))
    out["min_steps"] = round(cfg.get("min_epochs", 0) * spe)
    total, ev = out["max_steps"] / spe, cfg["eval"]
    points = [k * ev["dense_every"] for k in range(1, int(ev["dense_epochs"] / ev["dense_every"] + 1e-9) + 1)] \
        if ev["dense_epochs"] else []
    points += [k * ev["every"] for k in range(1, int(total / ev["every"] + 1e-9) + 1)]
    steps = {max(1, round(e * spe)) for e in points}
    out["eval_steps"] = sorted({s for s in steps if s <= out["max_steps"]} | {out["max_steps"]})
    ema = cfg.get("ema")
    if ema and ema.get("horizon_epochs"):
        horizon = ema["horizon_epochs"] * spe
        out["ema"] = {**ema, "decay": 1 - 1 / horizon, "warmups": max(1, round(horizon / 10))}
    return out


def final_loss(terms: dict) -> float:
    return sum(terms[k] for k in FINAL_TERMS)


def param_groups(model: nn.Module, lr: float, backbone_lr: float, weight_decay: float) -> list[dict]:
    """The official D-FINE groups: backbone (lower lr), no weight decay on norm / bn / bias anywhere. The fusion
    layers of an RGB + MS model sit inside its backbone but are new, so they train with the head."""
    groups = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}
    for name, p in model.named_parameters():
        if p.requires_grad:
            no_decay = p.ndim <= 1 or "norm" in name or ".bn" in name or name.endswith(".bias")
            groups[("backbone" in name and "fusion" not in name, not no_decay)].append(p)
    out = []
    for (backbone, decay), params in groups.items():
        if params:
            out.append({"params": params, "lr": backbone_lr if backbone else lr,
                        "weight_decay": weight_decay if decay else 0.0,
                        "name": f"{'backbone' if backbone else 'head'}_{'decay' if decay else 'no_decay'}"})
    return out


def make_optimizer(model: nn.Module, cfg: dict):
    opt = torch.optim.AdamW(param_groups(model, cfg["learning_rate"], cfg["backbone_learning_rate"],
                                         cfg["weight_decay"]), betas=tuple(cfg["betas"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, cfg["warmup_steps"], cfg["max_steps"]))
    return opt, sched


class ModelEMA:
    """Exponential moving average of the weights; decay ramps up as decay · (1 − exp(−updates / warmups))."""

    def __init__(self, model: nn.Module, decay: float, warmups: int):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.warmups, self.updates = decay, warmups, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.warmups))
        src = model.state_dict()
        done = set()
        for k, v in self.module.state_dict().items():
            # Hugging Face registers the class and box heads under two names (the model's and the decoder's): the
            # same tensor must be averaged once per step, not twice (which would square its decay).
            if v.numel() and v.data_ptr() in done:
                continue
            done.add(v.data_ptr())
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1 - d)
            else:
                v.copy_(src[k])


def make_train_loader(dataset, sampler, workers: int, seed: int, pin_memory: bool = False,
                      collate_fn: Callable = collate_samples):
    """DataLoader with its own generator. Creating a DataLoader iterator draws a base seed; from the global torch
    RNG that draw would shift D-FINE's denoising noise after a resume (found by tests/detection/test_engine.py).
    `collate_fn`: `samples.collate_for(cfg)` for MS or RGB + MS inputs."""
    from torch.utils.data import DataLoader
    return DataLoader(dataset, batch_sampler=sampler, num_workers=workers, collate_fn=collate_fn,
                      persistent_workers=workers > 0, pin_memory=pin_memory,
                      generator=torch.Generator().manual_seed(seed))


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_whole(obj, path: Path) -> None:
    """`torch.save` through a temporary file: a job killed while saving (time limit) leaves the previous file, never
    a truncated one."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_resume_point(path: Path, det: Detector, ema: ModelEMA | None, opt, sched, state: EngineState) -> None:
    save_whole({"model": det.model.state_dict(), "ema": ema.module.state_dict() if ema else None,
                "ema_updates": ema.updates if ema else 0, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "state": asdict(state), "rng": rng_state()}, path)


def load_resume_point(path: Path, det: Detector, ema: ModelEMA | None, opt, sched, device) -> EngineState:
    # Loaded on the CPU: `load_state_dict` copies weights and optimiser state to where the model is, and the RNG
    # states must stay CPU tensors (`torch.set_rng_state` refuses a state that was moved to the GPU).
    ck = torch.load(path, map_location="cpu", weights_only=False)
    det.model.load_state_dict(ck["model"])
    if ema is not None and ck["ema"] is not None:
        ema.module.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    set_rng_state(ck["rng"])
    return EngineState(**ck["state"])


def eval_model(det: Detector, ema: ModelEMA | None) -> Detector:
    """The detector to validate and keep: the EMA weights if EMA is on."""
    return det if ema is None else replace(det, model=ema.module)


def fusion_gates(det: Detector) -> dict:
    """The gate of each feature level of an RGB + MS model (0 = MS not used at that level); empty for other models.
    Logged with the training losses: it shows whether, and where, the model takes anything from MS."""
    gates = getattr(det.model.model.backbone, "fusion_gates", None)
    return {} if gates is None else {f"gate_{level}": float(g) for level, g in enumerate(gates.detach())}


def set_train_mode(det: Detector, cfg: dict) -> None:
    det.model.train()
    if cfg.get("freeze_bn_stats", True):
        freeze_bn_stats(det.model)      # batches hold one tile size, so aoi10 never shares a batch with aoi7–9


def train(det: Detector, loader, sampler, validate: Callable[[Detector], dict], cfg: dict, out: Path, log,
          device, resume: bool = False) -> EngineState:
    """Train until `max_steps` or early stopping. `best.pt` holds the weights (EMA if on) with the best
    `early_stop_metric` on the fold's validation tiles; `last.pt` the full resume point."""
    cfg = resolve_schedule(cfg, len(sampler))
    opt, sched = make_optimizer(det.model, cfg)
    ema = ModelEMA(det.model, cfg["ema"]["decay"], cfg["ema"]["warmups"]) if cfg.get("ema") else None
    state = EngineState(stop_at=cfg["max_steps"])
    if resume:
        state = load_resume_point(out / "last.pt", det, ema, opt, sched, device)
        sampler.epoch, sampler.skip = state.pass_index, state.batch_in_pass
        log.info(f"resumed at step {state.step} (pass {state.pass_index}, batch {state.batch_in_pass})")
    amp = cfg["precision"] == "bf16" and device.type == "cuda"
    accum = cfg.get("grad_accum", 1)
    start = time.time() - state.seconds
    set_train_mode(det, cfg)
    progress, micro, running = None, 0, {}
    params = [p for p in det.model.parameters() if p.requires_grad]

    def skip(what: str, batch) -> None:
        """A batch whose loss or gradient is not finite: no update, counted, and the 11th ends the run."""
        nonlocal micro, running
        state.bad_steps += 1
        opt.zero_grad(set_to_none=True)
        micro, running = 0, {}
        log.info(f"skipped a non-finite {what} ({state.bad_steps}) in batch of {[s.tile_id for s in batch.samples]}")
        if state.bad_steps > 10:
            raise RuntimeError("more than 10 non-finite losses or gradients")

    while state.step < state.stop_at:
        state.pass_index = sampler.epoch
        for batch in loader:
            if progress is None:
                next_eval = min([s for s in cfg["eval_steps"] if s > state.step] + [state.stop_at])
                progress = TrainProgress(next_eval - state.step, state.stop_at, log)
            state.batch_in_pass += 1
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    loss, terms = compute_loss(det, batch, device)
            except ValueError as error:
                # The matcher inside the loss refuses boxes and costs that are not finite, before any loss exists.
                raise RuntimeError(f"no loss at step {state.step + 1} (learning rate {head_lr(opt):.2e}): {error}. "
                                   "If this is about boxes or invalid numeric entries, the model outputs are no "
                                   "longer finite: the training diverged") from error
            if not torch.isfinite(loss):
                skip("loss", batch)
                continue
            (loss / accum).backward()
            micro += 1
            for k, v in {"loss": float(loss.detach()), **terms}.items():
                running[k] = running.get(k, 0.0) + v / accum
            if micro < accum:
                continue
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"]))
            if not math.isfinite(grad_norm):      # one update with it would turn every weight, and the EMA, into NaN
                skip("gradient", batch)
                continue
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(det.model)
            micro, losses, running = 0, running, {}
            state.step += 1
            state.seconds = time.time() - start
            if device.type == "cuda":
                state.peak_memory_gb = torch.cuda.max_memory_allocated(device) / 2**30
            progress.update(state.step, losses, [{"boxes": b} for b in batch.boxes])
            for k, v in {**losses, "loss_final": final_loss(losses), "grad_norm": grad_norm}.items():
                state.interval_sums[k] = state.interval_sums.get(k, 0.0) + v
            state.interval_steps += 1
            if state.step % cfg.get("log_every", 50) == 0 or state.step == 1:
                means = {k: v / state.interval_steps for k, v in state.interval_sums.items()}
                means |= fusion_gates(det)
                state.train_log.append({"step": state.step, "epoch": round(state.step / cfg["steps_per_epoch"], 4),
                                        "pass": state.pass_index, "lr": head_lr(opt),
                                        "seconds": round(state.seconds, 1),
                                        "peak_memory_gb": round(state.peak_memory_gb, 3), **means})
                state.interval_sums, state.interval_steps = {}, 0
            if state.step in cfg["eval_steps"] or state.step == state.stop_at:
                progress.close()
                progress = None
                evaluate_and_checkpoint(det, ema, opt, sched, state, validate, cfg, out, log)
                set_train_mode(det, cfg)
            if state.step >= state.stop_at:
                break
        else:
            state.batch_in_pass = 0
    return state


def evaluate_and_checkpoint(det, ema, opt, sched, state: EngineState, validate: Callable, cfg: dict, out: Path,
                            log) -> None:
    """Validate the weights to keep (EMA if on), save best.pt on improvement, apply patience, save last.pt.
    The fusion gates logged here are those of the validated weights (train_log holds the raw weights' gates)."""
    keep = eval_model(det, ema)
    scores = validate(keep) | fusion_gates(keep) | {
        "step": state.step, "epoch": round(state.step / cfg["steps_per_epoch"], 4), "lr": head_lr(opt),
        "seconds": round(state.seconds, 1)}
    state.eval_log.append(scores)
    if cfg["early_stop_metric"] not in scores:      # a mistyped name would otherwise keep the first checkpoint
        raise KeyError(f"early_stop_metric {cfg['early_stop_metric']!r} is not a validation score: {sorted(scores)}")
    score = scores[cfg["early_stop_metric"]]
    score = score if np.isfinite(score) else -1.0
    if score > state.best or not (out / "best.pt").exists():
        state.best, state.best_step, state.since_best = score, state.step, 0
        save_whole(keep.model.state_dict(), out / "best.pt")
    else:
        state.since_best += 1
    log.info(f"step {state.step} (epoch {scores['epoch']:.2f}): {cfg['early_stop_metric']} {score:.4f} | best "
             f"{state.best:.4f} at step {state.best_step} | patience {state.since_best}/{cfg['patience']}")
    if cfg["patience"] is not None and state.step >= cfg["min_steps"] and state.since_best >= cfg["patience"]:
        log.info("early stopping")
        state.stop_at = state.step
    save_resume_point(out / "last.pt", det, ema, opt, sched, state)
    # The curves so far, on disk as well: a run that fails or hits the time limit keeps them.
    pd.DataFrame(state.train_log).to_csv(out / "train_log.csv", index=False)
    pd.DataFrame(state.eval_log).to_csv(out / "eval_log.csv", index=False)
