"""The head on the frozen AlphaEarth embeddings (only the head is trained). Config key `model`: aspp_head."""
from pathlib import Path

import torch
from torch import nn

from embeddings import QUANT_SCALE


class ASPPHead(nn.Module):
    """Atrous spatial pyramid head: the same embeddings are seen at several scales in parallel.

    Branches (each `hidden_dim` channels, ReLU): one 1 x 1 conv (the pixel alone) and one 3 x 3 conv per
    dilation rate r, which sees (2r + 1) x (2r + 1) pixels (r = 1: 3 x 3 = 30 m, r = 8: 17 x 17 = 170 m).
    The branches are concatenated, fused by a 1 x 1 conv (`hidden_dim` channels, ReLU) and a last 1 x 1
    conv gives the classes. Zero padding keeps the output the size of the input; a rate must stay
    small relative to the tile (128 pixels) or the branch mostly sees padding at the tile edge.

    Channels first, like the stored embeddings: (B, n_in, H, W) -> (B, n_classes, H, W) logits.
    """

    def __init__(self, n_in: int, n_classes: int, hidden_dim: int, dilations: tuple[int, ...]):
        super().__init__()
        assert len(dilations) >= 1 and all(r >= 1 for r in dilations)
        self.branches = nn.ModuleList(
            [nn.Conv2d(n_in, hidden_dim, 1)]
            + [nn.Conv2d(n_in, hidden_dim, 3, padding=r, dilation=r) for r in dilations])
        self.fuse = nn.Conv2d(hidden_dim * len(self.branches), hidden_dim, 1)
        self.classifier = nn.Conv2d(hidden_dim, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi_scale = torch.cat([torch.relu(branch(x)) for branch in self.branches], dim=1)
        return self.classifier(torch.relu(self.fuse(multi_scale)))


def save_model(path: Path, state_dict: dict, epoch: int, config: dict) -> None:
    """Save a trained head with the epoch it comes from and the config that rebuilds it."""
    torch.save({"state_dict": state_dict, "epoch": epoch, "config": config}, path)


def load_model(path: Path, device: str) -> tuple[nn.Module, dict]:
    """Rebuild the head saved by save_model and load its weights; returns (model in eval mode,
    checkpoint dict with 'epoch' and 'config')."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = ASPPHead(len(cfg["bands"]), cfg["n_classes"] + 1, cfg["hidden_dim"], tuple(cfg["dilations"]))  # ids 0..K
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def dequantize_torch(q: torch.Tensor) -> torch.Tensor:
    """int8 embedding values -> float32 (same formula as embeddings.dequantize; NODATA is
    not turned into NaN here, callers mask it)."""
    q = q.float()
    return torch.sign(q) * (q / QUANT_SCALE) ** 2
