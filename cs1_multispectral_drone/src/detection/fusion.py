"""Multispectral input for D-FINE: the four-band stem (MS-only model) and the RGB + MS fusion backbone.

MS only (`adapt_stem_to_ms`): the pretrained backbone with a first convolution for Green, Red, RedEdge, NIR.

RGB + MS (`MSFusionBackbone`): two backbones, one per sensor, each on its own native grid. At every feature level
each RGB feature cell looks up the MS feature map at its own world position. The position comes from the two affines
of the tile, never from resampling an image. A small deformable attention (`CrossGridAttention`) samples a few points
around that position, with offsets and weights predicted from the RGB feature: the learned offsets let the model
absorb the few centimetres of misregistration between the two orthomosaics. The attended MS feature is added to the
RGB feature through one gate per level that starts at exactly zero, so the fusion model starts as the pretrained RGB
detector, bit for bit, and whatever differs after training is what it learned to take from MS.

The Hugging Face model passes only `pixel_values` to its backbone, so the MS side of a batch is handed over with
`MSFusionBackbone.set_ms` before each call (`dfine.forward` does it) and is used exactly once.
"""
from __future__ import annotations

import copy
import math

import rasterio  # noqa: F401  (before torch: Windows DLL order)
import torch
import torch.nn.functional as F
from torch import nn

# Keys that the `fusion` section of the configs recorded with the published checkpoints also holds, with their only
# value there. They name variants of the model that this code does not build.
RECORDED_ONLY = {"learn_offsets": True, "base": "rgb", "steer": "base", "drop_rgb": 0.0, "drop_ms": 0.0,
                 "warm_start": None}


def fusion_options(section: dict | None) -> dict:
    """The arguments of `attach_ms_fusion` from the `fusion` section of a run config ({points}). A key or value that
    asks for another model than the one of the paper is refused, not ignored."""
    section = dict(section or {})
    other = {key: value for key, value in section.items()
             if key != "points" and (key not in RECORDED_ONLY or value != RECORDED_ONLY[key])}
    if other:
        raise ValueError(f"fusion {other}: not built by this code (`fusion: {{points: 4}}` is the model of the paper)")
    return {"points": section.get("points", 4)}


def adapt_stem_to_ms(backbone: nn.Module) -> dict:
    """Give the backbone's first convolution four input bands (Green, Red, RedEdge, NIR), in place, starting from
    its pretrained Red, Green, Blue filters: Green and Red keep the filters trained for them, RedEdge takes the
    third pretrained filter (Blue) and NIR the mean of the three; all four are scaled by 3/4. No pretrained filter
    is dropped, and an image with the same value in every band gives exactly the response of the RGB network, so
    the layers behind the stem start in the range they were trained for. Returns what was done, for the run record."""
    name, conv = next((n, m) for n, m in backbone.named_modules() if isinstance(m, nn.Conv2d))
    if conv.in_channels != 3 or conv.groups != 1:
        raise ValueError(f"expected an RGB stem convolution, got {name}: {conv}")
    rgb = conv.weight.data                                             # (out, 3, k, k): Red, Green, Blue
    conv.weight = nn.Parameter(torch.stack([rgb[:, 1], rgb[:, 0], rgb[:, 2], rgb.mean(1)], 1) * 0.75)
    conv.in_channels = 4
    for module in backbone.modules():                                  # the embedder checks the channel count
        if getattr(module, "num_channels", None) == 3:
            module.num_channels = 4
    return {"stem": name, "bands": ["Green", "Red", "RedEdge", "NIR"],
            "init": "Green, Red from their own RGB filters, RedEdge from the Blue filter, NIR from the mean; all x 0.75"}


def cell_positions(feature_hw: tuple[int, int], image_hw: tuple[int, int], rgb_to_ms: torch.Tensor,
                   ms_hw: tuple[int, int]) -> torch.Tensor:
    """Where the centre of every cell of an RGB feature map lies in the MS batch, as `grid_sample` coordinates
    (x, y in −1…1, `align_corners=False`): (B, h, w, 2).

    `feature_hw`: the feature map; `image_hw`: the padded RGB batch it was computed from; `rgb_to_ms` (B, 2, 3): RGB
    pixel corners → MS pixel corners of each tile; `ms_hw`: the padded MS batch. The result is valid for any MS
    feature map that covers the padded MS batch exactly."""
    (h, w), (height, width) = feature_hw, image_hw
    device = rgb_to_ms.device
    rows = (torch.arange(h, device=device) + 0.5) * (height / h)        # cell centres in RGB pixel corners
    cols = (torch.arange(w, device=device) + 0.5) * (width / w)
    rr, cc = torch.meshgrid(rows, cols, indexing="ij")
    centres = torch.stack([cc, rr, torch.ones_like(cc)], -1)           # (h, w, 3): col, row, 1
    # Full precision, also inside the bf16 autocast of training: bf16 has 8 significant bits, which would move a
    # position by up to a few MS pixels (einsum is one of the operations autocast converts).
    with torch.autocast(device.type, enabled=False):
        ms_px = torch.einsum("bij,hwj->bhwi", rgb_to_ms.float(), centres)  # (B, h, w, 2): col, row in MS pixels
    return 2 * ms_px / torch.tensor([ms_hw[1], ms_hw[0]], device=device) - 1


class CrossGridAttention(nn.Module):
    """Single-head deformable attention from the cells of one feature map (queries) to a feature map on another grid
    (values). Each query predicts `points` sampling offsets (in value cells) and their weights; the values are read
    there by bilinear interpolation. It starts as the mean of the four corners of half a value cell around the
    nominal position."""

    def __init__(self, channels: int, points: int = 4):
        super().__init__()
        self.points = points
        self.proj = nn.Conv2d(channels, channels, 1)
        self.offsets, self.weights = nn.Conv2d(channels, 2 * points, 1), nn.Conv2d(channels, points, 1)
        for layer in (self.offsets, self.weights):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        angles = (torch.arange(points) + 0.5) * (2 * math.pi / points)           # 4 points: (±0.5, ±0.5)
        self.offsets.bias.data = (0.5 * math.sqrt(2) * torch.stack([angles.cos(), angles.sin()], 1)).flatten()

    def forward(self, query: torch.Tensor, values: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """query (B, C, h, w); values (B, C, hv, wv); ref (B, h, w, 2): the position of every query cell in `values`
        (`cell_positions`). Returns the attended values, (B, C, h, w)."""
        b, c, h, w = query.shape
        k = self.points
        grid = ref[:, None].float().expand(b, k, h, w, 2)
        cell = 2.0 / torch.tensor([values.shape[-1], values.shape[-2]], device=ref.device)       # one value cell
        grid = grid + self.offsets(query).float().view(b, k, 2, h, w).permute(0, 1, 3, 4, 2) * cell
        with torch.autocast(query.device.type, enabled=False):         # sampling in full precision, also under bf16
            sampled = F.grid_sample(values.float(), grid.reshape(b, k * h, w, 2), mode="bilinear",
                                    padding_mode="zeros", align_corners=False).view(b, c, k, h, w)
        sampled = sampled * self.weights(query).float().softmax(1)[:, None]
        return self.proj(sampled.sum(2))


class MSFusionBackbone(nn.Module):
    """D-FINE backbone for RGB + MS: `rgb` and `ms` are two backbones with the same feature levels. The output is
    the RGB feature maps, each plus `fusion_gates[level]` × the MS features attended at the same ground position.
    The model predicts on the RGB grid; with the gates at zero it is the RGB detector."""

    def __init__(self, rgb_backbone: nn.Module, ms_backbone: nn.Module, points: int = 4):
        super().__init__()
        self.rgb, self.ms = rgb_backbone, ms_backbone
        self.intermediate_channel_sizes = rgb_backbone.intermediate_channel_sizes
        self.fusion = nn.ModuleList([CrossGridAttention(c, points) for c in self.intermediate_channel_sizes])
        self.fusion_gates = nn.Parameter(torch.zeros(len(self.fusion)))
        self.ms_input: tuple[torch.Tensor, torch.Tensor] | None = None

    def set_ms(self, ms_values: torch.Tensor, rgb_to_ms: torch.Tensor) -> None:
        """The MS side of the next call: (B, 4, hm, wm) normalised MS, zero padded, and (B, 2, 3) the affine from RGB
        pixel corners to MS pixel corners of each tile (`Batch.ms_values`, `Batch.rgb_to_ms`)."""
        self.ms_input = (ms_values, rgb_to_ms)

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        if self.ms_input is None:
            raise RuntimeError("the fusion backbone needs the MS tiles of this batch (set_ms) before every call")
        (ms_values, rgb_to_ms), self.ms_input = self.ms_input, None    # used once: never the tiles of another batch
        if len(ms_values) != len(pixel_values):
            raise ValueError(f"{len(pixel_values)} RGB tiles but {len(ms_values)} MS tiles")
        feats = self.rgb(pixel_values, pixel_mask)
        ms_feats = self.ms(ms_values, torch.ones(len(ms_values), *ms_values.shape[-2:], device=ms_values.device))
        fused = []
        for level, ((f, mask), (g, _)) in enumerate(zip(feats, ms_feats)):
            ref = cell_positions(f.shape[-2:], pixel_values.shape[-2:], rgb_to_ms, ms_values.shape[-2:])
            fused.append((f + self.fusion_gates[level] * self.fusion[level](f, g, ref), mask))
        return fused


def attach_ms_fusion(model: nn.Module, points: int = 4) -> dict:
    """Replace the backbone of a D-FINE model, in place, by the fusion backbone: its own backbone for RGB, and a copy
    of it with a four-band stem for MS. Returns what was done, for the run record."""
    rgb = model.model.backbone
    if isinstance(rgb, MSFusionBackbone):
        raise ValueError("the model has a fusion backbone already")
    ms = copy.deepcopy(rgb)
    report = adapt_stem_to_ms(ms)
    model.model.backbone = MSFusionBackbone(rgb, ms, points)
    return {"ms_backbone": "copy of the pretrained RGB backbone", "ms_stem": report, "points": points,
            "gates": "zero at the start, one per feature level"}
