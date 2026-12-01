"""`cxr grid`: loss ablation on one backbone, then backbone comparison with the loss chosen on VALIDATION."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import List

from cxr.config import Config
from cxr.train import train
from cxr.utils import get_logger, load_json

log = get_logger()


def _variant(cfg: Config, **kw) -> Config:
    c = copy.deepcopy(cfg)
    for k, v in kw.items():
        sec, key = k.split("__")
        setattr(getattr(c, sec), key, v)
    return c


def run_grid(cfg: Config, stage: str = "all") -> List[Path]:
    e = cfg.experiments
    done: List[Path] = []
    best_loss = cfg.train.loss

    if stage in ("losses", "all"):
        val_scores = {}
        for seed in e.seeds:
            for loss in e.losses:
                c = _variant(cfg, model__backbone=e.loss_ablation_backbone, train__loss=loss, train__seed=seed,
                             model__pretrained=True)
                rd = train(c)
                done.append(rd)
                val_scores.setdefault(loss, []).append(load_json(rd / "summary.json")["best_val_macro_auroc"])
        mean = {k: sum(v) / len(v) for k, v in val_scores.items()}
        best_loss = max(mean, key=mean.get)
        log.info("Loss ablation (val macro-AUROC): %s -> using '%s' for the backbone comparison", mean, best_loss)

    if stage in ("backbones", "all"):
        bbs = [b for b in e.backbones if b != e.loss_ablation_backbone or stage == "backbones"]
        if e.include_vit and "vit_b_16" not in bbs:
            bbs.append("vit_b_16")
        for seed in e.seeds:
            for bb in bbs:
                c = _variant(cfg, model__backbone=bb, train__loss=best_loss, train__seed=seed, model__pretrained=True)
                if bb == "vit_b_16":
                    c.data.image_size = 224
                done.append(train(c))

    if stage in ("scratch", "all") and e.include_scratch_baseline:
        for seed in e.seeds:
            c = _variant(cfg, model__backbone=e.loss_ablation_backbone, train__loss=best_loss, train__seed=seed,
                         model__pretrained=False)
            done.append(train(c))
    return done
