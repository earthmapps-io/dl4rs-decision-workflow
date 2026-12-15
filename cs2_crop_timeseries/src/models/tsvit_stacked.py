"""StackedTSViT: upstream's TSViT with all dates stacked inside each token, so no attention between dates.

Used by the TSViT ablation E1.10, the temporal counterpart of E1.7. E1.7 removes the attention between
tokens (spatial_depth: 0); spatial information then only enters inside a token (its 2 x 2 px). Here the
attention between dates is removed instead, on the same data: each 2 x 2 px token embeds all T dates x C
bands x 4 px at once (one linear layer), so time only enters inside a token, as when UNet2D stacks dates as
channels (E1.2). The temporal transformer still runs, but over a single "date": it has no dates to
attend between. Everything else (spatial attention, size, training) is upstream's TSViT.

Why not `temporal_depth: 0`: TSViT's class tokens read the dates only through temporal attention. Without
it they stay learned constants, and the model would never see its input.

The time encoding is not used: a date's place in the stack stands for its time (the dates of a series are
in time order). The token embedding grows from C x 4 to T x C x 4 inputs (~120 k more parameters at
T = 24, C = 10, dim 128).
"""
import torch

from src.tsvit.TSViTdense import TSViT  # upstream's, see src/__init__.py
from src.models.tsvit_aligned import AlignedTSViT


class StackedTSViT(TSViT):
    """TSViT on [B, T, H, W, C + 1] (bands, then the timestamp channel), with the T dates stacked per token."""

    def __init__(self, model_config: dict):
        self.n_dates = model_config["max_seq_len"]
        n_bands = model_config["num_channels"] - 1  # without the timestamp channel
        super().__init__({**model_config, "max_seq_len": 1, "num_channels": self.n_dates * n_bands + 1})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H, W, _ = x.shape
        if T != self.n_dates:
            raise ValueError(f"StackedTSViT is built for {self.n_dates} dates, got {T}")
        bands = x[..., :-1].permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)  # per pixel: date 1 bands, date 2 bands, ...
        no_time = torch.zeros(B, H, W, 1, dtype=x.dtype, device=x.device)  # one "date" without a timestamp
        return super().forward(torch.cat([bands, no_time], dim=-1).unsqueeze(1))


class AlignedStackedTSViT(StackedTSViT, AlignedTSViT):
    """StackedTSViT with AlignedTSViT's last step (src/models/tsvit_aligned.py).

    StackedTSViT.forward stacks the dates and calls super().forward, which here is AlignedTSViT.forward.
    """
