"""Evaluation of a trained run on val/test with val-chosen thresholds and patient-level bootstrap CIs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cxr import plots
from cxr.checkpoint import load_run_model
from cxr.config import Config
from cxr.data.dataset import build_dataset, load_split, make_loader
from cxr.metrics import bootstrap_metrics, per_class_metrics, summarize, macro
from cxr.predict import predict_probs
from cxr.utils import get_device, get_logger, load_json, save_json

log = get_logger()


def run_cfg_for_here(run_cfg: Config, here: Config) -> Config:
    """Keep preprocessing from the run, but use the current machine's paths."""
    run_cfg.paths = here.paths
    run_cfg.data.num_workers = here.data.num_workers
    run_cfg.eval = here.eval
    return run_cfg


def predict_dataframe(run_dir: Path, here: Config, df: pd.DataFrame, desc: str = "predict"):
    """Run a trained model on any dataframe with columns image/path/<classes>. Returns (P, run_cfg)."""
    device = get_device()
    model, rcfg, _ = load_run_model(run_dir, device)
    rcfg = run_cfg_for_here(rcfg, here)
    ds = build_dataset(rcfg, df, train=False, use_cache=("split" in df.columns))  # cache covers NIH only
    loader = make_loader(ds, rcfg.eval.batch_size, False, rcfg.data.num_workers)
    return predict_probs(model, loader, device, amp=rcfg.train.amp, desc=desc), rcfg


def _ci_to_dict(ci: dict, classes) -> dict:
    return {k: {"lo": {c: float(v["lo"][i]) for i, c in enumerate(classes)},
                "hi": {c: float(v["hi"][i]) for i, c in enumerate(classes)},
                "macro_lo": v["macro_lo"], "macro_hi": v["macro_hi"]} for k, v in ci.items()}


def evaluate_run(here: Config, run_dir: str | Path, split: str = "test", allow_repeat: bool = False) -> dict:
    run_dir = Path(run_dir)
    classes = here.data.classes
    lock = run_dir / f"{split}_eval.lock"
    if split == "test" and lock.exists() and not allow_repeat:
        raise RuntimeError(f"The test set was already evaluated for {run_dir.name}. The protocol allows one test "
                           f"evaluation per run; pass --allow-repeat only for reporting a re-run, never for tuning.")
    thr_file = run_dir / "thresholds.json"
    if not thr_file.exists():
        raise FileNotFoundError("thresholds.json missing - training must finish first.")
    thr = np.array([load_json(thr_file)["thresholds"][c] for c in classes])

    df = load_split(here, split)
    P, rcfg = predict_dataframe(run_dir, here, df, desc=f"{split}")
    Y = df[classes].to_numpy(dtype=np.float32)

    res = summarize(Y, P, classes, thr)
    ci = bootstrap_metrics(Y, P, df["patient_id"].to_numpy(), thr, here.eval.n_bootstrap, here.eval.ci)
    res["ci"] = _ci_to_dict(ci, classes)
    res["ci_level"] = here.eval.ci

    # subgroup robustness (macro-AUROC) - catches e.g. AP-vs-PA or sex gaps
    sub = {}
    for col in ("sex", "view"):
        if col in df.columns:
            for g, idx in df.groupby(col).indices.items():
                if len(idx) >= 50:
                    sub[f"{col}={g}"] = {"n": int(len(idx)), "macro_auroc": macro(per_class_metrics(Y[idx], P[idx])["auroc"])}
    res["subgroups"] = sub

    save_json(res, run_dir / f"{split}_metrics.json")
    out = df[["image", "patient_id"]].copy()
    for i, c in enumerate(classes):
        out[f"p_{c}"] = P[:, i]
    out.to_csv(run_dir / f"{split}_predictions.csv", index=False)
    plots.curves(Y, P, classes, run_dir / "plots", prefix=f"{split}_")
    plots.auroc_bars(res["per_class"]["auroc"], res["ci"]["auroc"]["lo"], res["ci"]["auroc"]["hi"],
                     run_dir / "plots" / f"{split}_auroc.png", f"{split} AUROC ({int(here.eval.ci * 100)}% CI)")
    if split == "test":
        lock.write_text("evaluated\n")
    log.info("%s macro-AUROC %.4f [%.4f, %.4f]", split, res["macro"]["auroc"], res["ci"]["auroc"]["macro_lo"],
             res["ci"]["auroc"]["macro_hi"])
    return res
