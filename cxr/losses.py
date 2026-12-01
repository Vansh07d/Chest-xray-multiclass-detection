"""BCE / class-weighted BCE / focal loss for multi-label targets (NaN targets are masked out)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pos_weight(targets: np.ndarray, max_weight: Optional[float] = None) -> torch.Tensor:
    """w_c = (#negatives)/(#positives) on the TRAINING split only."""
    pos = np.nansum(targets, axis=0)
    n = np.sum(~np.isnan(targets), axis=0)
    w = (n - pos) / np.clip(pos, 1.0, None)
    if max_weight is not None:
        w = np.minimum(w, max_weight)
    return torch.tensor(w, dtype=torch.float32)


class MaskedBCE(nn.Module):
    def __init__(self, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits, targets):
        mask = ~torch.isnan(targets)
        t = torch.nan_to_num(targets, nan=0.0)
        loss = F.binary_cross_entropy_with_logits(logits, t, pos_weight=self.pos_weight, reduction="none")
        return (loss * mask).sum() / mask.sum().clamp(min=1)


class FocalLoss(nn.Module):
    """FL(p_t) = -alpha_t (1-p_t)^gamma log(p_t), averaged over labels. alpha=None -> alpha_t = 1."""

    def __init__(self, alpha: Optional[float] = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        mask = ~torch.isnan(targets)
        t = torch.nan_to_num(targets, nan=0.0)
        ce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * t + (1 - p) * (1 - t)
        loss = ce * (1 - p_t) ** self.gamma
        if self.alpha is not None:
            loss = loss * (self.alpha * t + (1 - self.alpha) * (1 - t))
        return (loss * mask).sum() / mask.sum().clamp(min=1)


def build_loss(cfg, train_targets: np.ndarray) -> nn.Module:
    kind = cfg.train.loss
    if kind == "bce":
        return MaskedBCE()
    if kind == "weighted_bce":
        return MaskedBCE(compute_pos_weight(train_targets, cfg.train.max_pos_weight))
    if kind == "focal":
        return FocalLoss(cfg.train.focal_alpha, cfg.train.focal_gamma)
    raise ValueError(kind)
