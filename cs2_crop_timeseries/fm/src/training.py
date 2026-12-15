"""Plain PyTorch training and prediction steps for the head, on whole tiles, channels first.

Both loops take a loader: any iterable of (embeddings (B, 64, H, W) int8, class ids (B, H, W)
uint8) batches, normally a torch DataLoader over data.TileDataset. Each batch is moved to the
model's device, so the tiles themselves never have to fit on the GPU.
"""
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from classes import BACKGROUND, NO_DATA
from embeddings import NODATA
from models import dequantize_torch

IGNORE_TARGET = -100        # target value that cross-entropy skips
Batches = Iterable[tuple[torch.Tensor, torch.Tensor]]


def class_balanced_weights(counts: np.ndarray, beta: float) -> np.ndarray:
    """Loss weight per output (class id 0..K) from the effective number of samples (Cui et al. 2019),
    as upstream SwissCrop25's class-balanced loss (src/dataset.py, get_class_weights), which case study 2
    uses: w_c = (1 - beta) / (1 - beta ** n_c), n_c = training pixels of class c.

    With beta = 0.99999 a class of 10^4 pixels weighs about 10 x a class of >= 10^6 pixels; above
    ~10^5 pixels the weights level off, so only rare classes are raised. Scaled to a mean of 1 over the
    classes with training pixels; 0 for the others (BACKGROUND, an excluded class, a class absent from
    the train years), which never occur as a target. Upstream gives those 1e-6 and scales to a sum of
    K + 1; the training loss is a weighted mean, so only the ratios between the weights matter.

    counts: (K + 1,) training pixels per class id (TileDataset.class_counts); 0 < beta < 1.
    """
    assert 0 < beta < 1, beta
    present = counts > 0
    w = np.zeros(len(counts))
    w[present] = (1 - beta) / (1 - np.power(beta, counts[present].astype(np.float64)))
    return w / w[present].mean()


def power_weights(counts: np.ndarray, power: float) -> np.ndarray:
    """Loss weight per output (class id 0..K): n_c ** -power, scaled to a mean of 1 over the classes with
    training pixels; 0 for the others, as class_balanced_weights. power 0 = no weighting, 0.5 = inverse
    square root of the frequency, 1 = inverse frequency. Unlike the class-balanced weights these never
    level off, so common classes are also weighted against each other.

    counts: (K + 1,) training pixels per class id (TileDataset.class_counts); power >= 0.
    """
    assert power >= 0, power
    present = counts > 0
    w = np.zeros(len(counts))
    w[present] = counts[present].astype(np.float64) ** -power
    return w / w[present].mean()


WEIGHTINGS = ("class_balanced", "power")


def class_weights(counts: np.ndarray, weighting: str, beta: float, power: float) -> np.ndarray:
    """Loss weights (K + 1,) of the config's `class_weighting`: class_balanced (with `beta`) or power
    (with `power`); the parameter of the other weighting is not used."""
    if weighting == "class_balanced":
        return class_balanced_weights(counts, beta)
    if weighting == "power":
        return power_weights(counts, power)
    raise ValueError(f"class_weighting {weighting!r}: use one of {WEIGHTINGS}")


def loss_target(y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """(B, H, W) int64 cross-entropy targets: the class id, or IGNORE_TARGET where the pixel has no
    label (BACKGROUND) or no embedding.

    y: (B, H, W) uint8 class ids; q: (B, 64, H, W) int8 embeddings.
    """
    return y.long().masked_fill((y == BACKGROUND) | (q[:, 0] == NODATA), IGNORE_TARGET)


def train_epoch(model: nn.Module, optimizer: torch.optim.Optimizer, loader: Batches, desc: str = "train",
                class_weights: torch.Tensor | None = None) -> float:
    """One pass over the loader (the loader decides order, batch size and augmentation); returns the
    mean loss over the batches. `desc` labels the progress bar.

    Cross-entropy over every labelled pixel (see loss_target); class_weights (K + 1,) on the model's
    device optionally weights the classes (None = plain cross-entropy).
    """
    model.train()
    device = next(model.parameters()).device
    total, batches = 0.0, 0
    for q, y in tqdm(loader, desc=desc, leave=False):
        q, y = q.to(device), y.to(device)
        logits = model(dequantize_torch(q))
        target = loss_target(y, q)
        if (target == IGNORE_TARGET).all():
            continue
        loss = nn.functional.cross_entropy(logits, target, weight=class_weights, ignore_index=IGNORE_TARGET)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        batches += 1
    return total / max(batches, 1)


@torch.no_grad()
def predict_with_loss(model: nn.Module, loader: Batches, desc: str = "predict",
                      class_weights: torch.Tensor | None = None) -> tuple[np.ndarray, float]:
    """Predictions of all tiles of the loader, in its order, and the mean cross-entropy over them.

    Returns (N, H, W) uint8 class ids (the argmax over all K + 1 outputs, as upstream), with NO_DATA
    where there is no embedding (no prediction possible, an error in the metrics), and the loss in the
    natural class distribution of the year
    (with class_weights: the weighted mean, the same loss as in training). The loss covers the same
    pixels as in training (see loss_target); NaN if there are none.
    """
    model.eval()
    device = next(model.parameters()).device
    preds, total, count = [], 0.0, 0.0
    for q, y in tqdm(loader, desc=desc, leave=False):
        q, y = q.to(device), y.to(device)
        logits = model(dequantize_torch(q))
        pred = logits.argmax(1).to(torch.uint8)
        pred[q[:, 0] == NODATA] = NO_DATA
        preds.append(pred.cpu())
        target = loss_target(y, q)
        total += nn.functional.cross_entropy(logits, target, weight=class_weights,
                                             ignore_index=IGNORE_TARGET, reduction="sum").item()
        seen = target[target != IGNORE_TARGET]
        count += class_weights[seen].sum().item() if class_weights is not None else seen.numel()
    return torch.cat(preds).numpy(), (total / count if count else float("nan"))


def should_stop(val_losses: list[float], patience: int) -> bool:
    """Early stopping: True once the best validation loss is `patience` or more epochs old.

    Only a strictly lower loss counts as an improvement, so patience = 10 stops after 10
    epochs in a row without one.
    """
    best_epoch = int(np.argmin(val_losses))            # first occurrence of the minimum
    return len(val_losses) - 1 - best_epoch >= patience
