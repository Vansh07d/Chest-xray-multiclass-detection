"""End-to-end smoke test on synthetic data: prepare -> train(+resume) -> evaluate -> gradcam -> external -> report."""
import copy
import json

import pandas as pd
import pytest

from cxr.data.prepare import prepare
from cxr.evaluate import evaluate_run
from cxr.explain.localization import run_localization
from cxr.external import evaluate_external
from cxr.infer import predict_image
from cxr.report import build_report
from cxr.train import train


def test_prepare_has_no_patient_leakage(workspace):
    rep = prepare(workspace)
    sp = {s: pd.read_csv(workspace.splits_dir / f"{s}.csv") for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(sp[a]["patient_id"]) & set(sp[b]["patient_id"])
    assert set(sp["test"]["image"]) == set((workspace.paths.nih_root and
                                            open(f"{workspace.paths.nih_root}/test_list.txt").read().split()))
    assert (workspace.splits_dir / "boxes.csv").exists()
    assert rep["splits"]["train"]["images"] > rep["splits"]["val"]["images"] > 0
    assert set(rep["boxes"]["classes_without_boxes"]) == {"Consolidation", "Edema"}


def test_pipeline(workspace):
    cfg = workspace
    prepare(cfg)
    rd = train(cfg)
    for f in ("best.pt", "last.pt", "thresholds.json", "val_metrics.json", "history.csv", "config.yaml"):
        assert (rd / f).exists(), f
    hist = pd.read_csv(rd / "history.csv")
    assert list(hist["phase"])[:1] == ["head"] and len(hist) == 3

    # resume of a finished run is a no-op that still yields outputs
    train(cfg)
    assert len(pd.read_csv(rd / "history.csv")) == 3

    res = evaluate_run(cfg, rd, "test")
    assert 0 <= res["macro"]["auroc"] <= 1 and "ci" in res
    with pytest.raises(RuntimeError):  # test set may only be touched once
        evaluate_run(cfg, rd, "test")

    loc = run_localization(cfg, rd)
    assert loc["n_eval_pairs"] > 0 and (rd / "gradcam_examples" / "examples.png").exists()
    assert "rand_head_iou" in pd.read_csv(rd / "localization_pairs.csv").columns

    ext = evaluate_external(cfg, rd, "chexpert")
    assert "auroc_drop_internal_minus_external" in ext

    path = build_report(cfg)
    assert "Grad-CAM localization" in path.read_text() and "External validation" in path.read_text()

    img = pd.read_csv(cfg.splits_dir / "test.csv")["path"].iloc[0]
    out = predict_image(cfg, rd, img, cfg.work / "pred")
    assert "Atelectasis" in out and out["_disclaimer"]


def test_resume_midway(workspace):
    cfg = copy.deepcopy(workspace)
    prepare(cfg)
    cfg.train.finetune_epochs = 1
    cfg.train.head_epochs = 1
    cfg.train.seed = 7
    rd = train(cfg, name="resume_case")
    # simulate a session that died after epoch 1: truncate state by training with more epochs and resuming
    cfg.train.finetune_epochs = 2
    train(cfg, name="resume_case")
    assert len(pd.read_csv(rd / "history.csv")) == 3


def test_other_backbones_and_losses(workspace):
    cfg = copy.deepcopy(workspace)
    prepare(cfg)
    cfg.train.head_epochs, cfg.train.finetune_epochs = 1, 1
    for bb, loss in (("efficientnet_b0", "focal"), ("convnext_tiny", "bce")):
        cfg.model.backbone, cfg.train.loss = bb, loss
        rd = train(cfg)
        assert json.load(open(rd / "summary.json"))["best_epoch"] >= 1


def test_memmap_cache_and_cli(workspace, tmp_path):
    from cxr.cli import main
    cfg = copy.deepcopy(workspace)
    cfg.data.cache.enabled, cfg.data.cache.size = True, 96
    cfg.paths.work_dir = str(tmp_path / "w2")
    cfg.train.head_epochs, cfg.train.finetune_epochs = 1, 1
    prepare(cfg)
    from cxr.data.prepare import build_cache
    build_cache(cfg, workers=2)
    from cxr.data.dataset import ImageCache
    c = ImageCache(cfg.work / "cache", 96)
    assert c.exists()
    df = pd.read_csv(cfg.splits_dir / "train.csv")
    assert c.get(df["image"].iloc[0]).shape == (96, 96)
    rd = train(cfg)
    assert (rd / "best.pt").exists()
    # CLI smoke: bad override must fail loudly, valid command must run
    with pytest.raises(KeyError):
        main(["prepare", "--set", "data.nonexistent=1"])
    rc = main(["evaluate", "--run", str(rd), "--split", "val", "--set", f"paths.work_dir={cfg.work}",
               f"paths.nih_root={cfg.paths.nih_root}", "data.num_workers=0", "eval.n_bootstrap=10"])
    assert rc == 0
