"""The model our code builds, besides the ones upstream builds itself.

    unet2d    our UNet2D (unet2d.py): one date, or several dates stacked as input channels

src/training.py extends upstream's model factory with `build`: for `model: unet2d` it returns our model;
TSViT is built by upstream's train_tsvit.py. UNet2D is trained by upstream's U-TAE training loop
(train_utae.py). Its size comes from `architecture` in configs/models/unet2d.yaml.
"""
from argparse import Namespace

from torch import nn

from src.models.unet2d import UNet2D


def tsvit_class(stack_dates: bool, aligned_output: bool) -> type:
    """The TSViT class a run uses: upstream's, or with dates stacked per token (E1.10, tsvit_stacked.py),
    and/or with each token's predictions on its own pixels (aligned_output, tsvit_aligned.py)."""
    from src.models.tsvit_aligned import AlignedTSViT
    from src.models.tsvit_stacked import AlignedStackedTSViT, StackedTSViT
    from src.tsvit.TSViTdense import TSViT  # upstream's
    return {(False, False): TSViT, (False, True): AlignedTSViT,
            (True, False): StackedTSViT, (True, True): AlignedStackedTSViT}[(bool(stack_dates), bool(aligned_output))]


def build(config: Namespace) -> nn.Module | None:
    """The model named by config.model if it is ours, else None (upstream then builds it)."""
    if config.model == "unet2d":  # dates stacked as channels: dates x bands input channels
        return UNet2D(config.num_bands * config.temporal_length, config.num_classes, **config.architecture)
    return None
