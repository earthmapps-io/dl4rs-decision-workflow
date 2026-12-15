"""Foundation-model backbones: a pretrained ViT that turns a normalised RGB tile into one feature map at stride 16.

DINOv3 (transformers `DINOv3ViTModel`): the last layer's tokens are [CLS, register tokens, patch tokens]. Only the
patch tokens are kept and put back on the patch grid. DINOv3 uses rotary position embeddings, so the 768 and 544 px
tiles are used at their native size: there is no interpolation of position embeddings and no resizing.

The checkpoints are gated on Hugging Face (manual approval, "DINOv3 License", licence field "other"). The repo and
revision of each config value are pinned here and recorded with every run.
"""
from __future__ import annotations

import torch
from torch import nn

# config value → (Hugging Face repo, pinned revision); revisions read from the hub on 20 November 2026.
# dinov3_sat_vitl16 is the backbone of the paper; dinov3_web_vits16 is a small one for the smoke test.
CHECKPOINTS = {
    "dinov3_web_vits16": ("facebook/dinov3-vits16-pretrain-lvd1689m", "114c1379950215c8b35dfcd4e90a5c251dde0d32"),
    "dinov3_sat_vitl16": ("facebook/dinov3-vitl16-pretrain-sat493m", "f692fa42da72c6797b67cd73494a168d1120d3ee"),
}
FINETUNE = ("frozen", "partial", "full")


class ViTFeatureMap(nn.Module):
    """(B, 3, H, W) normalised RGB, H and W multiples of the patch size → (B, D, H / p, W / p) patch features."""

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit
        self.patch = vit.config.patch_size
        self.skip = 1 + vit.config.num_register_tokens          # CLS + register tokens come before the patches
        self.channels = vit.config.hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if h % self.patch or w % self.patch:
            raise ValueError(f"input {h}×{w} is not a multiple of the patch size {self.patch}: pad, never resize")
        tokens = self.vit(pixel_values=x).last_hidden_state[:, self.skip:]
        return tokens.transpose(1, 2).reshape(b, self.channels, h // self.patch, w // self.patch)


def load_dinov3(name: str) -> tuple[nn.Module, dict]:
    """The pretrained ViT of `name` (CHECKPOINTS) and its record: repo, revision, licence, and the mean and std of
    the checkpoint's own image processor (the normalisation it was trained with; its resizing is never used), and
    the sha256 of the weights file."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, DINOv3ViTModel
    from ..utils import sha256_file
    repo, revision = CHECKPOINTS[name]
    vit = DINOv3ViTModel.from_pretrained(repo, revision=revision)
    processor = AutoImageProcessor.from_pretrained(repo, revision=revision)
    weights = hf_hub_download(repo, "model.safetensors", revision=revision)       # the cached file just loaded
    record = {"name": name, "repo": repo, "revision": revision, "safetensors_sha256": sha256_file(weights),
              "license": "DINOv3 License (gated)",
              "image_mean": list(processor.image_mean), "image_std": list(processor.image_std),
              "parameters": sum(p.numel() for p in vit.parameters())}
    return vit, record


def set_finetune(vit: nn.Module, strategy: str, last_k: int = 0) -> int:
    """Which ViT parameters are trained. `frozen`: none. `partial`: the last `last_k` blocks and the final norm.
    `full`: all. Returns the number of trainable ViT parameters.

    A frozen part needs no torch.no_grad: no parameter in it requires a gradient and the input does not either, so
    autograd stores no activations for it."""
    if strategy not in FINETUNE:
        raise ValueError(f"finetune {strategy!r}: one of {FINETUNE}")
    vit.requires_grad_(strategy == "full")
    if strategy == "partial":
        if not 0 < last_k <= len(vit.layer):
            raise ValueError(f"partial: last_k must be 1..{len(vit.layer)}, got {last_k}")
        for block in vit.layer[-last_k:]:
            block.requires_grad_(True)
        vit.norm.requires_grad_(True)
    return sum(p.numel() for p in vit.parameters() if p.requires_grad)
