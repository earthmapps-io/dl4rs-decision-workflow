"""Tiles of one or more years for training, validation and prediction: one torch Dataset.

Labels and AlphaEarth embeddings come from files written by earlier scripts, and tile order is
checked: tile i of the embeddings is tile i of the labels. Shapes: N tiles of 128 x 128 pixels at
10 m, EPSG:32632. Several years are pooled in the order given.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from classes import BACKGROUND
from embeddings import NODATA


def augment_tile(q: torch.Tensor, y: torch.Tensor, quarter_turns: int, flip: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate a square tile by `quarter_turns` x 90 degrees, then flip it left-right if `flip`, the
    same for the embeddings q (64, H, W) and the labels y (H, W). Together these give all 8 flips /
    rotations (0 turns, no flip: unchanged). The embeddings are per-pixel vectors, so this only
    moves pixels; nothing is interpolated."""
    q, y = torch.rot90(q, quarter_turns, (1, 2)), torch.rot90(y, quarter_turns, (0, 1))
    if flip:
        q, y = torch.flip(q, (2,)), torch.flip(y, (1,))
    return q, y


class TileDataset(Dataset):
    """Tiles of `years`, in that order. Item i = (embeddings (64, 128, 128) int8 with NODATA = -128,
    class ids (128, 128) uint8, BACKGROUND = no label, as in classes.py).

    data_dir: holds labels/<year>.npz (class_id) and embeddings/<year>.npy (+ _index.npz, .done).
    The labels `y` (N, 128, 128) are held in memory; the embeddings stay memory-mapped and are read
    tile by tile.
    n_tiles: only the first n tiles of each year (smoke tests).
    augment: only for training. Then each item is, independently, rotated (by 90, 180 or 270
    degrees, equally likely) with chance `augment_prob` and flipped left-right with chance
    `augment_prob` (augment_tile). Drawn from torch's global generator (seeded by set_seed).
    """

    def __init__(self, years: list[int], data_dir: Path, n_tiles: int | None = None,
                 augment: bool = False, augment_prob: float = 0.2):
        assert 0.0 <= augment_prob <= 1.0, augment_prob
        y, self.emb = [], []
        for year in years:
            labels = np.load(data_dir / "labels" / f"{year}.npz")
            emb_dir = data_dir / "embeddings"
            assert (emb_dir / f"{year}.done").exists(), f"{year}: embedding extraction not complete"
            index = np.load(emb_dir / f"{year}_index.npz")
            assert np.array_equal(index["left"], labels["left"]) and np.array_equal(index["top"], labels["top"]), \
                f"{year}: embedding tiles differ from label tiles"
            self.emb.append(np.load(emb_dir / f"{year}.npy", mmap_mode="r")[:n_tiles])
            y.append(labels["class_id"][:n_tiles])
        self.y = np.concatenate(y)
        self.where = [(e, t) for e, emb in enumerate(self.emb) for t in range(len(emb))]   # item -> (year, tile)
        self.augment_prob = augment_prob if augment else 0.0

    def __len__(self) -> int:
        return len(self.where)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        e, t = self.where[i]
        q, y = torch.from_numpy(np.array(self.emb[e][t])), torch.from_numpy(self.y[i])
        if self.augment_prob > 0:
            turns = int(torch.randint(1, 4, ())) if torch.rand(()) < self.augment_prob else 0
            flip = bool(torch.rand(()) < self.augment_prob)
            q, y = augment_tile(q, y, turns, flip)
        return q, y

    def class_counts(self, n_classes: int) -> np.ndarray:
        """(K + 1,) labelled pixels per class id 0..K that have an embedding: the pixels the loss trains
        on. Index 0 (BACKGROUND) is always 0, as are classes without pixels in these years."""
        has_embedding = np.concatenate([np.asarray(emb[:, 0]) != NODATA for emb in self.emb])
        return np.bincount(self.y[has_embedding & (self.y != BACKGROUND)], minlength=n_classes + 1)
