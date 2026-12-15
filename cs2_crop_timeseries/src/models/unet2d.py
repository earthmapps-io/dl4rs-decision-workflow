"""UNet2D: a 2D U-Net for one date, or for several dates stacked as input channels.

The case study measures what a time series adds over a single image with one network and two inputs:
    1 date     10 input channels (the bands of one date): spatial and spectral information only
    24 dates   240 input channels (24 dates x 10 bands, date after date): the same network, plus time
Everything else is identical, so the difference in accuracy is the value of the time series.

Design: the 2D U-Net of Rustowicz et al. (2019), "Semantic segmentation of crop type in Africa: a novel
dataset and analysis of deep learning methods" (github.com/roserustowicz/crop-type-mapping,
modelling/unet.py), the 2D sibling of the UNet3D in upstream's code (SwissCrop25-main/src/utae/unet3d.py). Two
encoder blocks with max pooling (128 -> 64 -> 32 px), a centre block, two decoder steps that upsample
with transposed convolutions and join the encoder's features at the same resolution (skip connections),
and a head that outputs one score per class and pixel. Written here because neither upstream nor that
repository provides it in a usable form. Differences to their version:
- GroupNorm in every block (they use BatchNorm in the decoder): our effective batch of 64 is reached by
  accumulating gradients over small batches, and BatchNorm statistics over 4 samples are unreliable.
- No log-softmax at the end: upstream's loss expects raw class scores (logits).

The model is called by upstream's training loop (train_utae.py), like U-TAE: model(x, batch_positions,
time_values) with x of shape (batch, dates, bands, height, width). Date positions are not used: in the
stacked input, a date's position is given by its channels.
"""
import torch
import torch.nn as nn


def conv_norm_act(in_channels: int, out_channels: int) -> list[nn.Module]:
    """3 x 3 convolution, GroupNorm (16 channels per group), LeakyReLU."""
    return [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(max(1, out_channels // 16), out_channels),
            nn.LeakyReLU(inplace=True)]


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two conv_norm_act blocks."""
    return nn.Sequential(*conv_norm_act(in_channels, out_channels), *conv_norm_act(out_channels, out_channels))


class UNet2D(nn.Module):
    """in_channels = dates x bands; num_classes outputs per pixel; feats sets the width (16: ~2 M parameters)."""

    def __init__(self, in_channels: int, num_classes: int, feats: int = 16):
        super().__init__()
        self.in_channels = in_channels
        f = feats
        self.pool = nn.MaxPool2d(2)
        self.enc1 = double_conv(in_channels, 4 * f)                        # 128 x 128
        self.enc2 = double_conv(4 * f, 8 * f)                              # 64 x 64
        self.centre = nn.Sequential(*conv_norm_act(8 * f, 16 * f),          # 32 x 32
                                    *conv_norm_act(16 * f, 16 * f),
                                    nn.ConvTranspose2d(16 * f, 8 * f, kernel_size=2, stride=2))
        self.dec2 = nn.Sequential(double_conv(16 * f, 8 * f),              # 64 x 64, after the skip
                                  nn.ConvTranspose2d(8 * f, 4 * f, kernel_size=2, stride=2))
        # named out_conv: upstream's bias initialisation looks for the last convolution there
        self.out_conv = nn.Sequential(*conv_norm_act(8 * f, 4 * f),       # 128 x 128, after the skip
                                      *conv_norm_act(4 * f, 2 * f),
                                      nn.Conv2d(2 * f, num_classes, kernel_size=3, padding=1))

    def forward(self, x: torch.Tensor, batch_positions: torch.Tensor | None = None,
                time_values: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, dates, bands, H, W) -> class scores (batch, num_classes, H, W)."""
        b, t, c, h, w = x.shape
        if t * c != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels (dates x bands), got {t} x {c}")
        x = x.reshape(b, t * c, h, w)  # dates stacked along the channel axis
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d2 = self.dec2(torch.cat([self.centre(self.pool(e2)), e2], dim=1))
        return self.out_conv(torch.cat([d2, e1], dim=1))
