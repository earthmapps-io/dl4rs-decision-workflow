"""D-FINE (the detector of Tree-Task) on a foundation-model backbone, by composition of one model instance.

Start: `load_detector` of Tree-Task: COCO-pretrained D-FINE with its ignore-aware loss and a new class head,
`feature_levels` 3 (strides 8, 16, 32) or 4 (4, 8, 16, 32). Two parts of that instance are replaced; everything else
(hybrid encoder, decoder, loss, every pretrained weight there) is unchanged:

1. `model.model.backbone` (HGNetv2) → `ViTLevels`: RGB in 0..1, normalised with the ViT checkpoint's mean and std
   (D-FINE itself uses no mean and std), → the ViT's stride-16 patch map, handed to each of D-FINE's levels.
2. Each level's input projection (`encoder_input_proj`: 1×1 convolution + BatchNorm from HGNetv2's channels to
   D-FINE's 256) → a `level_adapter` from the ViT map to that level's stride and 256 channels: the simple feature
   pyramid, trained from scratch, the same for every backbone. The pretrained projections are dropped: they were
   trained to read HGNetv2 features, and with `freeze_bn_stats` their BatchNorm would normalise the ViT features
   with HGNetv2's statistics.

Why the adapters sit in `encoder_input_proj` and not in the backbone: the optimiser (engine.param_groups) gives
every parameter whose name contains "backbone" the backbone learning rate. There, only the ViT is named backbone, and
the adapters get the head learning rate like D-FINE's other parts.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..detection.dfine import Detector, load_detector
from .adapter import level_adapter
from .backbones import ViTFeatureMap, load_dinov3, set_finetune


class ViTLevels(nn.Module):
    """D-FINE's backbone slot: (pixel_values (B, 3, H, W) RGB 0..1, pixel_mask (B, H, W)) → [(map, mask)] × levels,
    the same stride-16 ViT map for every level (computed once)."""

    def __init__(self, vit: nn.Module, image_mean: list[float], image_std: list[float], n_levels: int):
        super().__init__()
        self.body = ViTFeatureMap(vit)
        self.register_buffer("mean", torch.tensor(image_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(image_std).view(1, 3, 1, 1), persistent=False)
        self.n_levels = n_levels

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        x = self.body((pixel_values - self.mean) / self.std)
        mask = F.interpolate(pixel_mask[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
        return [(x, mask)] * self.n_levels


def build_dfine(vit: nn.Module, image_mean: list[float], image_std: list[float], num_classes: int, cfg: dict
                ) -> Detector:
    """D-FINE (`model_size`, `feature_levels`, `dontcare_frac`) with the ViT as backbone. The returned Detector
    works with compute_loss, predict, eval_tiles and engine.train, as the detectors of Tree-Task do."""
    det = load_detector(cfg["model_size"], num_classes, cfg["dontcare_frac"], feature_levels=cfg["feature_levels"])
    inner, config = det.model.model, det.model.config
    inner.backbone = ViTLevels(vit, image_mean, image_std, len(config.feat_strides))
    inner.encoder_input_proj = nn.ModuleList(level_adapter(vit.config.hidden_size, config.encoder_hidden_dim, s)
                                             for s in config.feat_strides)
    det.loading["replaced"] = {"model.backbone": "HGNetv2 -> ViTLevels (the ViT)",
                               "model.encoder_input_proj": f"level_adapter at strides {list(config.feat_strides)}, "
                                                           f"{config.encoder_hidden_dim} channels (new)"}
    return det


def fm_detector(cfg: dict, num_classes: int) -> tuple[Detector, dict]:
    """The detector of a run config before training: the pretrained ViT `cfg["backbone"]`, of which `cfg["finetune"]`
    says what is trained, under D-FINE. Returns it with the record of the ViT checkpoint (`load_dinov3`)."""
    vit, checkpoint = load_dinov3(cfg["backbone"])
    set_finetune(vit, cfg["finetune"], cfg["finetune_last_k"])
    return build_dfine(vit, checkpoint["image_mean"], checkpoint["image_std"], num_classes, cfg), checkpoint
