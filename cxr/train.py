"""Two-stage training (frozen head -> full fine-tune) with early stopping, AMP and resumable checkpoints."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import yaml

from cxr import __version__
from cxr.checkpoint import load_ckpt, save_ckpt
from cxr.config import Config
from cxr.data.dataset import build_dataset, load_split, make_loader
from cxr.losses import build_loss
from cxr.metrics import choose_thresholds, macro, per_class_metrics, summarize
from cxr.models.factory import build_model, count_parameters, set_backbone_trainable, set_train_mode
from cxr.predict import predict_probs
from cxr.utils import get_device, get_logger, git_commit, load_json, save_json, seed_everything


def run_name(cfg: Config) -> str:
    tag = "" if cfg.model.pretrained else "_scratch"
    return f"{cfg.model.backbone}_{cfg.train.loss}{tag}_s{cfg.train.seed}"


def _make_optim(model, lr, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(params, lr=lr, weight_decay=cfg.train.weight_decay)


def _make_sched(opt, cfg):
    s = cfg.train.scheduler
    if s == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=cfg.train.plateau_factor,
                                                          patience=cfg.train.plateau_patience)
    if s == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.train.finetune_epochs))
    return None


def _save_val_outputs(run_dir: Path, cfg: Config, val_df: pd.DataFrame, P: np.ndarray, log) -> None:
    classes = cfg.data.classes
    Y = val_df[classes].to_numpy(dtype=np.float32)
    thr = choose_thresholds(Y, P, cfg.eval.threshold_strategy)
    save_json({"strategy": cfg.eval.threshold_strategy, "classes": classes,
               "thresholds": {c: float(t) for c, t in zip(classes, thr)}}, run_dir / "thresholds.json")
    save_json(summarize(Y, P, classes, thr), run_dir / "val_metrics.json")
    out = val_df[["image", "patient_id"]].copy()
    for i, c in enumerate(classes):
        out[f"p_{c}"] = P[:, i]
    out.to_csv(run_dir / "val_predictions.csv", index=False)
    log.info("val macro-AUROC %.4f  thresholds %s", macro(per_class_metrics(Y, P)["auroc"]),
             {c: round(float(t), 3) for c, t in zip(classes, thr)})


def train(cfg: Config, resume: bool = True, name: Optional[str] = None) -> Path:
    run_dir = cfg.runs_dir / (name or run_name(cfg))
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("cxr", run_dir / "train.log")
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = get_device()
    classes = cfg.data.classes
    tcfg = cfg.train

    train_df, val_df = load_split(cfg, "train"), load_split(cfg, "val")
    train_ds = build_dataset(cfg, train_df, train=True)
    val_ds = build_dataset(cfg, val_df, train=False)
    train_loader = make_loader(train_ds, tcfg.batch_size, True, cfg.data.num_workers, tcfg.seed,
                               drop_last=len(train_ds) > tcfg.batch_size)
    val_loader = make_loader(val_ds, cfg.eval.batch_size, False, cfg.data.num_workers, tcfg.seed)

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg, train_ds.targets).to(device)
    Yval = val_ds.targets
    total_epochs = tcfg.head_epochs + tcfg.finetune_epochs

    state = dict(epoch=0, best=-1.0, best_epoch=0, bad=0, history=[], done=False)
    opt = sched = None
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg.amp and device.type == "cuda")
    last_path = run_dir / "last.pt"

    def phase_of(epoch_idx: int) -> str:  # 0-based epoch index
        return "head" if epoch_idx < tcfg.head_epochs else "finetune"

    def setup_phase(phase: str):
        nonlocal opt, sched
        set_backbone_trainable(model, phase == "finetune")
        opt = _make_optim(model, tcfg.lr_head if phase == "head" else tcfg.lr_finetune, cfg)
        sched = _make_sched(opt, cfg) if phase == "finetune" else None

    if resume and last_path.exists():
        ck = load_ckpt(last_path)
        model.load_state_dict(ck["model"])
        state = ck["state"]
        setup_phase(phase_of(state["epoch"]) if state["epoch"] < total_epochs else "finetune")
        opt.load_state_dict(ck["optimizer"])
        if sched is not None and ck.get("scheduler") is not None:
            sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng"]["torch"])
        log.info("Resumed from epoch %d (best val AUROC %.4f @ %d)", state["epoch"], state["best"], state["best_epoch"])
    else:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        setup_phase("head" if tcfg.head_epochs > 0 else "finetune")
        save_json({"version": __version__, "git": git_commit(), "torch": torch.__version__, "device": str(device),
                   "params": count_parameters(model), "n_train": len(train_ds), "n_val": len(val_ds),
                   "split_checksums": _split_checksums(cfg)}, run_dir / "run_info.json")

    writer = None
    if tcfg.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(run_dir / "tb"))
        except Exception:
            log.warning("tensorboard unavailable; continuing without it")

    use_amp = tcfg.amp and device.type == "cuda"
    log.info("Run %s | device=%s | train=%d val=%d | loss=%s | backbone=%s pretrained=%s", run_dir.name, device,
             len(train_ds), len(val_ds), tcfg.loss, cfg.model.backbone, cfg.model.pretrained)

    while state["epoch"] < total_epochs and not state["done"]:
        ep = state["epoch"]
        phase = phase_of(ep)
        if ep == tcfg.head_epochs and tcfg.head_epochs > 0:
            setup_phase("finetune")
            state["bad"] = 0
            log.info("--- stage 2: unfreezing backbone, lr=%g ---", tcfg.lr_finetune)
        set_train_mode(model, backbone_frozen=(phase == "head"))

        t0, running, n = time.time(), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {ep + 1}; lower the LR or disable AMP.")
            scaler.scale(loss).backward()
            if tcfg.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(x)
            n += len(x)
        train_loss = running / max(n, 1)

        P = predict_probs(model, val_loader, device, amp=use_amp, desc="val")
        pc = per_class_metrics(Yval, P)
        val_auc = macro(pc["auroc"])
        score = -1.0 if np.isnan(val_auc) else val_auc
        lr = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step(score) if tcfg.scheduler == "plateau" else sched.step()

        improved = score > state["best"] + 1e-5
        if improved:
            state.update(best=score, best_epoch=ep + 1, bad=0)
            save_ckpt(run_dir / "best.pt", model=model.state_dict(), config=cfg.to_dict(), classes=classes,
                      epoch=ep + 1, val_macro_auroc=score)
        elif phase == "finetune":
            state["bad"] += 1
        rec = {"epoch": ep + 1, "phase": phase, "lr": lr, "train_loss": train_loss, "val_macro_auroc": val_auc,
               "val_macro_auprc": macro(pc["auprc"]), "seconds": time.time() - t0, "best": improved}
        state["history"].append(rec)
        pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
        if writer:
            writer.add_scalar("loss/train", train_loss, ep + 1)
            writer.add_scalar("auroc/val", val_auc, ep + 1)
        log.info("ep %2d/%d [%s] loss %.4f | val AUROC %.4f%s | lr %.1e | %.0fs", ep + 1, total_epochs, phase,
                 train_loss, val_auc, " *" if improved else "", lr, rec["seconds"])

        state["epoch"] = ep + 1
        if phase == "finetune" and state["bad"] >= tcfg.early_stopping_patience:
            log.info("Early stopping (no val AUROC gain for %d epochs).", state["bad"])
            state["done"] = True
        save_ckpt(last_path, model=model.state_dict(), optimizer=opt.state_dict(),
                  scheduler=sched.state_dict() if sched is not None else None, scaler=scaler.state_dict(),
                  state=state, rng={"torch": torch.get_rng_state()}, config=cfg.to_dict())

    if writer:
        writer.close()
    best = load_ckpt(run_dir / "best.pt")
    model.load_state_dict(best["model"])
    P = predict_probs(model, val_loader, device, amp=use_amp, desc="val(best)")
    _save_val_outputs(run_dir, cfg, val_df, P, log)
    save_json({"best_epoch": state["best_epoch"], "best_val_macro_auroc": state["best"],
               "epochs_run": state["epoch"], "total_seconds": float(sum(h["seconds"] for h in state["history"]))},
              run_dir / "summary.json")
    return run_dir


def _split_checksums(cfg: Config) -> dict:
    p = cfg.splits_dir / "data_report.json"
    return load_json(p).get("checksums", {}) if p.exists() else {}
