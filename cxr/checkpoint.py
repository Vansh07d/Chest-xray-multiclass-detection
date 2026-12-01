"""Checkpoint save/load helpers (own files only -> weights_only=False is intentional)."""
from __future__ import annotations

from pathlib import Path

import torch

from cxr.config import Config, config_from_dict
from cxr.models.factory import build_model


def save_ckpt(path: Path, **state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic: a killed Colab session never leaves a half-written checkpoint


def load_ckpt(path: Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def load_run_model(run_dir: str | Path, device, which: str = "best"):
    """Rebuild (model, run_cfg, ckpt) from a run directory."""
    run_dir = Path(run_dir)
    ck = load_ckpt(run_dir / f"{which}.pt")
    cfg: Config = config_from_dict(ck["config"])
    cfg.model.pretrained = False  # weights come from the checkpoint
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck
