import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from cxr.explain.localization import gt_mask, iou, map_to_boxes, normalize_map, pointing_hit
from cxr.losses import FocalLoss, MaskedBCE, compute_pos_weight
from cxr.metrics import (_patient_groups, auroc, bootstrap_metrics, choose_threshold, confusion_stats,
                         per_class_metrics)
from cxr.data.labels import apply_uncertain_policy, encode_nih_labels
import pandas as pd


def test_encode_labels():
    y = encode_nih_labels(["No Finding", "Effusion|Nodule", "Cardiomegaly|Edema"],
                          ["Cardiomegaly", "Effusion", "Edema"])
    assert y.tolist() == [[0, 0, 0], [0, 1, 0], [1, 0, 1]]


def test_uncertain_policies():
    df = pd.DataFrame({"a": [1.0, -1.0, np.nan, 0.0]})
    assert apply_uncertain_policy(df, "zeros")[:, 0].tolist() == [1, 0, 0, 0]
    assert apply_uncertain_policy(df, "ones")[:, 0].tolist() == [1, 1, 0, 0]
    z = apply_uncertain_policy(df, "ignore")[:, 0]
    assert np.isnan(z[1]) and z[2] == 0


def test_losses_match_reference():
    logits = torch.randn(32, 7)
    y = (torch.rand(32, 7) > 0.8).float()
    ref = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert torch.allclose(MaskedBCE()(logits, y), ref, atol=1e-6)
    assert torch.allclose(FocalLoss(alpha=None, gamma=0.0)(logits, y), ref, atol=1e-6)
    pw = compute_pos_weight(y.numpy())
    ref_w = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
    assert torch.allclose(MaskedBCE(pw)(logits, y), ref_w, atol=1e-6)
    assert FocalLoss(0.25, 2.0)(logits, y) < ref  # down-weights easy examples


def test_loss_masks_nan():
    logits = torch.randn(8, 3)
    y = torch.zeros(8, 3)
    y[0, 0] = float("nan")
    assert torch.isfinite(MaskedBCE()(logits, y)) and torch.isfinite(FocalLoss()(logits, y))


def test_pos_weight_is_neg_over_pos():
    y = np.array([[1, 0], [0, 0], [0, 0], [0, 1], [0, 0]], dtype=np.float32)
    assert compute_pos_weight(y).tolist() == [4.0, 4.0]


def test_metrics_vs_sklearn_and_nan_mask():
    rng = np.random.RandomState(0)
    y = (rng.rand(500) > 0.7).astype(float)
    p = np.clip(y * 0.3 + rng.rand(500) * 0.7, 0, 1)
    assert auroc(y, p) == pytest.approx(roc_auc_score(y, p))
    y2 = y.copy()
    y2[:50] = np.nan
    assert auroc(y2, p) == pytest.approx(roc_auc_score(y[50:], p[50:]))
    assert np.isnan(auroc(np.zeros(10), rng.rand(10)))


def test_threshold_and_confusion():
    y = np.array([0, 0, 0, 1, 1, 1.0])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    t = choose_threshold(y, p, "youden")
    s = confusion_stats(y, p, t)
    assert s["sensitivity"] == 1.0 and s["specificity"] == 1.0


def test_patient_bootstrap_resamples_patients():
    ids = np.array(["a", "a", "b", "c", "c", "c"])
    groups = _patient_groups(ids)
    assert sorted(len(g) for g in groups) == [1, 2, 3]
    rng = np.random.RandomState(0)
    Y = (rng.rand(300, 2) > 0.6).astype(np.float32)
    P = np.clip(Y * 0.4 + rng.rand(300, 2) * 0.6, 0, 1)
    pid = np.repeat(np.arange(100), 3)
    ci = bootstrap_metrics(Y, P, pid, n_boot=50)
    pt = per_class_metrics(Y, P)["auroc"]
    assert np.all(ci["auroc"]["lo"] <= pt + 0.05) and np.all(ci["auroc"]["hi"] >= pt - 0.05)


def test_geometry():
    g = gt_mask(np.array([[100, 100, 200, 200]]), 1000, 1000, 100)
    assert g.sum() == 20 * 20 and g[10:30, 10:30].all()
    assert iou(g, g) == 1.0 and iou(g, ~g) == 0.0
    cam = np.zeros((8, 8), np.float32)
    cam[2:4, 2:4] = 1.0
    nm = normalize_map(cam, 64)
    boxes, mask = map_to_boxes(nm, 0.5)
    assert len(boxes) == 1 and mask.any()
    assert pointing_hit(nm, np.pad(np.ones((20, 20), bool), ((10, 34), (10, 34))))
    flat = normalize_map(np.ones((8, 8), np.float32), 64)
    assert flat.max() == 0  # constant map must not crash
    assert map_to_boxes(flat, 0.5)[0] == []
