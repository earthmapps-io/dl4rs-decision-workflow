"""A trained run opened again: its detector with the weights of best.pt."""
from __future__ import annotations

from pathlib import Path

import rasterio  # noqa: F401  (before torch: Windows DLL order)
import torch

from .detection.dfine import Detector, load_detector
from .detection.experiments import FM_VERSION
from .detection.samples import RGB, model_inputs
from .fm.dfine_fm import fm_detector


def trained_detector(run: Path, record: dict, num_classes: int, device) -> Detector:
    """The detector of a run folder as its config.json (`record`) describes it, with best.pt loaded (every weight,
    strictly), in eval mode on `device`: D-FINE for the inputs of a Tree-Task run, or D-FINE on the DINOv3 backbone
    for a Tree-FM run. The pretrained weights the model is built from are those of the revision the run recorded;
    for Tree-FM another backbone checkpoint than the recorded one is refused."""
    cfg = record["config"]
    if cfg["version"] == FM_VERSION:
        det, checkpoint = fm_detector(cfg, num_classes)
        recorded = record["checkpoint"]
        if any(checkpoint[key] != recorded[key] for key in ("revision", "safetensors_sha256")):
            raise SystemExit(f"{run}: trained on {recorded['repo']}@{recorded['revision'][:12]}, but the backbone "
                             f"loaded here is {checkpoint['repo']}@{checkpoint['revision'][:12]} "
                             f"(sha256 {checkpoint['safetensors_sha256'][:12]}…)")
    else:
        det = load_detector(cfg["model_size"], num_classes, cfg["dontcare_frac"], cfg["checkpoint_revision"],
                            feature_levels=cfg.get("feature_levels", 3), inputs=model_inputs(cfg.get("bands", RGB)),
                            fusion=cfg.get("fusion"))
    det.model.load_state_dict(torch.load(Path(run) / "best.pt", map_location="cpu"))
    det.model.to(device).eval()
    return det
