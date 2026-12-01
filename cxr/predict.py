"""Batched inference -> probabilities."""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm


@torch.no_grad()
def predict_probs(model, loader, device, amp: bool = True, desc: str = "predict") -> np.ndarray:
    model.eval()
    out = []
    use_amp = amp and device.type == "cuda"
    for x, _, _ in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x.to(device, non_blocking=True))
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))
