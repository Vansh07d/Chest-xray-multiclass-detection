"""Single-image inference with Grad-CAM overlays (research prototype)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cxr.checkpoint import load_run_model
from cxr.config import Config
from cxr.data.imageio import read_gray_u8
from cxr.data.transforms import build_transform
from cxr.evaluate import run_cfg_for_here
from cxr.explain.gradcam import GradCAM
from cxr.explain.localization import normalize_map
from cxr.utils import get_device, load_json

DISCLAIMER = "Research prototype for triage-style exploration. NOT a diagnostic device."


def predict_image(here: Config, run_dir: str | Path, image: str | Path, out_dir: str | Path | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    device = get_device()
    model, rcfg, _ = load_run_model(run_dir, device)
    rcfg = run_cfg_for_here(rcfg, here)
    classes = rcfg.data.classes
    thr = load_json(run_dir / "thresholds.json")["thresholds"]
    base = rcfg.data.cache.size if rcfg.data.cache.enabled else rcfg.data.image_size
    u8 = read_gray_u8(image, base)
    if base != rcfg.data.image_size:
        from cxr.data.imageio import resize_u8
        u8 = resize_u8(u8, rcfg.data.image_size)
    x = build_transform(rcfg, train=False)(u8).unsqueeze(0).to(device)
    probs, cams = GradCAM(model)(x, list(range(len(classes))))
    probs = probs[0]
    res = {c: {"probability": float(probs[i]), "above_threshold": bool(probs[i] >= thr[c])}
           for i, c in enumerate(classes)}
    flagged = [i for i, c in enumerate(classes) if res[c]["above_threshold"]]
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        show = flagged or [int(np.argmax(probs))]
        fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.8), squeeze=False)
        for ax, i in zip(axes[0], show):
            nm = normalize_map(cams[0, i], 256)
            ax.imshow(read_gray_u8(image, 256), cmap="gray")
            ax.imshow(nm, cmap="jet", alpha=0.35)
            ax.set_title(f"{classes[i]} p={probs[i]:.2f}", fontsize=9)
            ax.axis("off")
        fig.suptitle(DISCLAIMER, fontsize=7)
        fig.tight_layout()
        p = out_dir / f"{Path(image).stem}_gradcam.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        res["_overlay"] = str(p)
    res["_disclaimer"] = DISCLAIMER
    return res
