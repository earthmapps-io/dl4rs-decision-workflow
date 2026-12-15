"""AlignedTSViT: upstream's TSViT with each token's predictions put back on its own pixels.

TSViT cuts a window into p x p px tokens (p = patch_size = 2) and predicts, per token, the p x p pixels it
covers. Upstream's TSViT (SwissCrop25-main/src/tsvit/TSViTdense.py, forward) cuts the input as the original
TSViT does (Tarasiou et al. 2023, DeepSatModels: Rearrange 'b t c (h p1) (w p2) -> (b h w) t (p1 p2 c)'),
but its last step writes the outputs back with reshape -> permute -> reshape. That pours each token's
p x p values into the next p * p pixels of a row: a token predicts a 1 x 4 strip of its window instead of
its own 2 x 2 block, and only 12.5 % of the pixels are predicted by the token that sees them. With spatial
attention a model can learn to route the information; without it (spatial_depth: 0) a token predicts
pixels it never sees, which shows as horizontal stripes in the maps.

Here the last step is the original TSViT's: the exact inverse of how the input was cut,
    rearrange(x, 'b k (h w) (p1 p2) -> b k (h p1) (w p2)').
Everything else, every weight included, is upstream's: the forward pass below is upstream's, line by line,
up to that step. Upstream's code is not edited; src/training.py builds this class instead of upstream's
TSViT when the model config says `aligned_output: true` (configs/models/tsvit.yaml).
"""
import torch
from einops import rearrange, repeat

from src.tsvit.TSViTdense import TSViT  # upstream's, see src/__init__.py


class AlignedTSViT(TSViT):
    """Upstream's TSViT; only the last step of forward differs (see the module docstring)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # upstream's TSViT.forward, unchanged up to the last step
        x = x.permute(0, 1, 4, 2, 3)   # [B, T, C+1, H, W]
        B, T, C, H, W = x.shape
        xt = x[:, :, -1, 0, 0]          # [B, T] timestamps
        x = x[:, :, :-1]                 # [B, T, C, H, W] spectral only
        is_real = x.abs().sum(dim=(2, 3, 4)) > 0  # (B, T)
        xt = xt.unsqueeze(-1)            # [B, T, 1]
        temporal_pos_embedding = self.to_temporal_embedding_input(xt)  # [B, T, dim]
        x = self.to_patch_embedding(x)  # [(B*num_patches), T, dim]
        x = x.reshape(B, -1, T, self.dim)
        x += temporal_pos_embedding.unsqueeze(1)
        x = x.reshape(-1, T, self.dim)
        cls_temporal_tokens = repeat(self.temporal_token, '() N d -> b N d', b=B * self.num_patches_1d ** 2)
        x = torch.cat((cls_temporal_tokens, x), dim=1)
        B_flat = B * self.num_patches_1d ** 2
        is_real_flat = is_real.unsqueeze(1).expand(B, self.num_patches_1d ** 2, T).reshape(B_flat, T)
        cls_visible = torch.zeros(B_flat, self.num_classes, dtype=torch.bool, device=x.device)
        kpm = torch.cat([cls_visible, ~is_real_flat], dim=1).view(B_flat, 1, 1, -1)
        x = self.temporal_transformer(x, key_padding_mask=kpm)
        x = x[:, :self.num_classes]
        x = (x.reshape(B, self.num_patches_1d ** 2, self.num_classes, self.dim)
              .permute(0, 2, 1, 3)
              .reshape(B * self.num_classes, self.num_patches_1d ** 2, self.dim))
        x += self.space_pos_embedding
        x = self.dropout(x)
        x = self.space_transformer(x)
        x = self.mlp_head(x.reshape(-1, self.dim))
        x = x.reshape(B, self.num_classes, self.num_patches_1d ** 2, self.patch_size ** 2)
        # the original TSViT's last step: each token's p x p outputs back on its own p x p pixels
        return rearrange(x, 'b k (h w) (p1 p2) -> b k (h p1) (w p2)', h=self.num_patches_1d,
                         w=self.num_patches_1d, p1=self.patch_size, p2=self.patch_size)
