"""Simple feature pyramid, one level at a time: the stride-16 ViT map → each of D-FINE's levels (strides 4–32).

As in ViTDet (Li et al., "Exploring plain vision transformer backbones for object detection", ECCV 2022): every
level is built from the last ViT map only, by transposed convolutions (strides 4 and 8), the map itself (16) or max
pooling (32). Each level then gets a 1×1 and a 3×3 convolution to `out_channels`. The adapter is trained from
scratch and is the same for every backbone.
"""
from __future__ import annotations

from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.GroupNorm(32, c_out),
                         nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(32, c_out))


def level_adapter(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
    """(B, C_in, H/16, W/16) → (B, out_channels, H/stride, W/stride), stride 4, 8, 16 or 32 (sizes rounded up).
    Strides 4 and 8 by transposed convolutions (two for 4, as in ViTDet), 32 by max pooling; then a 1×1 and a 3×3
    convolution."""
    if stride == 4:
        scale, c = [nn.ConvTranspose2d(in_channels, in_channels // 2, 2, stride=2), nn.GELU(),
                    nn.ConvTranspose2d(in_channels // 2, in_channels // 4, 2, stride=2), nn.GELU()], in_channels // 4
    elif stride == 8:
        scale, c = [nn.ConvTranspose2d(in_channels, in_channels // 2, 2, stride=2), nn.GELU()], in_channels // 2
    elif stride == 16:
        scale, c = [], in_channels
    elif stride == 32:
        scale, c = [nn.MaxPool2d(2, ceil_mode=True)], in_channels
    else:
        raise ValueError(f"stride {stride}: the ViT map is at stride 16, levels 4, 8, 16 and 32 are supported")
    return nn.Sequential(*scale, conv_block(c, out_channels))
