"""Hook-free Grad-CAM: differentiate class logits w.r.t. the feature map returned by model.forward_features.

    alpha_k^c = mean_{i,j} d y^c / d A^k_ij ;   L^c = ReLU( sum_k alpha_k^c A^k )
Also: model-weight randomisation for the Adebayo/Arun-style sanity check.
"""
from __future__ import annotations

import copy
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    def __init__(self, model: nn.Module):
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

    def __call__(self, x: torch.Tensor, class_idx: Sequence[int]):
        """Returns (probs [B,C] numpy, cams [B,K,h,w] numpy float32, un-normalised, ReLU'd)."""
        m = self.model
        with torch.enable_grad():
            f = m.forward_features(x)
            logits = m.forward_head(f)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            cams = []
            for c in class_idx:
                g, = torch.autograd.grad(logits[:, c].sum(), f, retain_graph=True)
                cams.append(self._cam(f.detach(), g.detach()))
        return probs, torch.stack(cams, 1).cpu().numpy().astype(np.float32)

    @staticmethod
    def _cam(f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        if f.ndim == 4:  # (B, C, h, w)
            w = g.mean(dim=(2, 3), keepdim=True)
            return torch.relu((w * f).sum(1))
        # ViT tokens (B, 1+N, D): drop class token, weights averaged over token positions
        fp, gp = f[:, 1:], g[:, 1:]
        w = gp.mean(dim=1, keepdim=True)
        cam = torch.relu((w * fp).sum(-1))
        s = int(math.isqrt(cam.shape[1]))
        return cam.view(cam.shape[0], s, s)


def reinit_module_(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.MultiheadAttention):
            m._reset_parameters()
        elif hasattr(m, "reset_parameters"):
            m.reset_parameters()


def randomized_copy(model, level: str, seed: int = 0):
    """level='head': re-initialise only the final linear layer; 'full': re-initialise every layer."""
    rm = copy.deepcopy(model)
    g = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        if level == "head":
            reinit_module_(rm.fc)
        elif level == "full":
            reinit_module_(rm)
            if getattr(rm, "backbone_name", "") == "vit_b_16":
                nn.init.normal_(rm.vit.class_token, std=0.02)
                nn.init.normal_(rm.vit.encoder.pos_embedding, std=0.02)
            for n, p in rm.named_parameters():
                if n.endswith("layer_scale"):  # ConvNeXt raw params
                    p.data.fill_(1e-1)
        else:
            raise ValueError(level)
    finally:
        torch.set_rng_state(g)
    return rm.eval()
