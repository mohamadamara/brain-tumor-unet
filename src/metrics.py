"""Dice: the score that does not get fooled by empty scans.

Why not accuracy?
  A tumor covers ~1-2% of the pixels in a scan. A "model" that always says
  "no tumor" gets ~98-99% pixel accuracy while finding nothing at all.

Dice only looks at the tumor outline:
    Dice = 2 * |prediction AND truth| / (|prediction| + |truth|)
  - perfect overlap  -> 1.0
  - no overlap       -> 0.0
  - "always no tumor" -> 0.0  (exposed immediately)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_score(pred_mask: torch.Tensor, true_mask: torch.Tensor, eps: float = 1e-7) -> float:
    """Dice over a whole batch / dataset of BINARY masks (0 or 1).
    All pixels are pooled together ("global" Dice), so empty slices
    don't count as free wins."""
    pred = pred_mask.float().flatten()
    true = true_mask.float().flatten()
    inter = (pred * true).sum()
    total = pred.sum() + true.sum()
    if total == 0:  # nothing predicted, nothing there -> perfect
        return 1.0
    return float((2 * inter + eps) / (total + eps))


def per_slice_dice(pred_mask: torch.Tensor, true_mask: torch.Tensor) -> torch.Tensor:
    """Dice for each slice separately. Shape (N,). Empty-vs-empty = 1."""
    pred = pred_mask.float().flatten(1)
    true = true_mask.float().flatten(1)
    inter = (pred * true).sum(1)
    total = pred.sum(1) + true.sum(1)
    dice = (2 * inter) / total.clamp(min=1)
    dice[total == 0] = 1.0
    return dice


def pixel_accuracy(pred_mask: torch.Tensor, true_mask: torch.Tensor) -> float:
    """The misleading metric - kept only to show how misleading it is."""
    return float((pred_mask.float() == true_mask.float()).float().mean())


class DiceBCELoss(nn.Module):
    """Training loss = BCE + (1 - soft Dice).

    BCE gives smooth, per-pixel gradients (stable early training).
    Soft Dice (on probabilities, not 0/1) directly pushes the outlines to overlap
    and is not swamped by the huge number of background pixels.
    """

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        inter = (probs * target).sum()
        soft_dice = (2 * inter + self.smooth) / (probs.sum() + target.sum() + self.smooth)
        return self.bce_weight * bce + (1 - self.bce_weight) * (1 - soft_dice)
