"""Classification metrics, threshold selection and patient-level (cluster) bootstrap.

Labels may contain NaN (ignored); every metric is computed per class on the non-NaN subset.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _valid(y, p):
    m = ~np.isnan(y)
    return y[m], p[m]


def auroc(y, p) -> float:
    y, p = _valid(y, p)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p))


def auprc(y, p) -> float:
    y, p = _valid(y, p)
    if len(y) == 0 or y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, p))


def confusion_stats(y, p, thr: float) -> Dict[str, float]:
    y, p = _valid(y, p)
    pred = p >= thr
    tp = float(np.sum(pred & (y == 1)))
    fn = float(np.sum(~pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    tn = float(np.sum(~pred & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return {"sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1}


def choose_threshold(y, p, strategy: str = "youden") -> float:
    """Pick an operating point on VALIDATION data only."""
    y, p = _valid(y, p)
    if len(y) == 0 or y.min() == y.max():
        return 0.5
    cand = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 1001)))
    best, best_t = -np.inf, 0.5
    for t in cand:
        s = confusion_stats(y, p, t)
        if strategy == "youden":
            v = s["sensitivity"] + s["specificity"] - 1
        else:
            v = s["f1"]
        if np.isfinite(v) and v > best:
            best, best_t = v, float(t)
    return best_t


def choose_thresholds(Y: np.ndarray, P: np.ndarray, strategy: str) -> np.ndarray:
    return np.array([choose_threshold(Y[:, c], P[:, c], strategy) for c in range(Y.shape[1])])


def per_class_metrics(Y: np.ndarray, P: np.ndarray, thresholds: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    C = Y.shape[1]
    out = {"auroc": np.array([auroc(Y[:, c], P[:, c]) for c in range(C)]),
           "auprc": np.array([auprc(Y[:, c], P[:, c]) for c in range(C)])}
    if thresholds is not None:
        stats = [confusion_stats(Y[:, c], P[:, c], thresholds[c]) for c in range(C)]
        for k in ("sensitivity", "specificity", "precision", "f1"):
            out[k] = np.array([s[k] for s in stats])
    return out


def macro(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if np.any(~np.isnan(x)) else float("nan")


warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")


def summarize(Y, P, classes: List[str], thresholds=None) -> dict:
    pc = per_class_metrics(Y, P, thresholds)
    res = {"per_class": {k: {c: float(v[i]) for i, c in enumerate(classes)} for k, v in pc.items()},
           "macro": {k: macro(v) for k, v in pc.items()},
           "prevalence": {c: float(np.nanmean(Y[:, i])) for i, c in enumerate(classes)},
           "n": int(len(Y))}
    if thresholds is not None:
        res["thresholds"] = {c: float(thresholds[i]) for i, c in enumerate(classes)}
    return res


# ---------------------------------------------------------------------------------------------------
# Patient-level bootstrap
# ---------------------------------------------------------------------------------------------------
def _patient_groups(patient_ids) -> List[np.ndarray]:
    ids = np.asarray(patient_ids).astype(str)
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    _, start = np.unique(sorted_ids, return_index=True)
    return np.split(order, start[1:])


def bootstrap_indices(groups: List[np.ndarray], rng: np.random.RandomState) -> np.ndarray:
    pick = rng.randint(0, len(groups), size=len(groups))
    return np.concatenate([groups[i] for i in pick])


def bootstrap_metrics(Y, P, patient_ids, thresholds=None, n_boot: int = 1000, ci: float = 0.95,
                      seed: int = 0, return_samples: bool = False) -> dict:
    """Resample PATIENTS (not images) with replacement. Returns percentile CIs for every metric."""
    groups = _patient_groups(patient_ids)
    rng = np.random.RandomState(seed)
    reps: Dict[str, List[np.ndarray]] = {}
    for _ in range(n_boot):
        idx = bootstrap_indices(groups, rng)
        pc = per_class_metrics(Y[idx], P[idx], thresholds)
        for k, v in pc.items():
            reps.setdefault(k, []).append(v)
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out, samples = {}, {}
    for k, lst in reps.items():
        arr = np.stack(lst)  # (B, C)
        macro_arr = np.nanmean(np.where(np.isnan(arr), np.nan, arr), axis=1)
        samples[k] = arr
        out[k] = {"lo": np.nanpercentile(arr, lo_q, axis=0), "hi": np.nanpercentile(arr, hi_q, axis=0),
                  "macro_lo": float(np.nanpercentile(macro_arr, lo_q)),
                  "macro_hi": float(np.nanpercentile(macro_arr, hi_q))}
    return (out, samples) if return_samples else out


def paired_macro_auroc_diff(Y, P_a, P_b, patient_ids, n_boot: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """Paired patient bootstrap of macro-AUROC(A) - macro-AUROC(B) on identical resamples."""
    groups = _patient_groups(patient_ids)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        idx = bootstrap_indices(groups, rng)
        a = macro(per_class_metrics(Y[idx], P_a[idx])["auroc"])
        b = macro(per_class_metrics(Y[idx], P_b[idx])["auroc"])
        diffs.append(a - b)
    diffs = np.array(diffs)
    lo, hi = np.nanpercentile(diffs, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    point = macro(per_class_metrics(Y, P_a)["auroc"]) - macro(per_class_metrics(Y, P_b)["auroc"])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "significant": bool(lo > 0 or hi < 0)}


def auroc_drop(Y_int, P_int, pid_int, Y_ext, P_ext, pid_ext, n_boot=1000, ci=0.95, seed=0) -> dict:
    """internal - external AUROC per class with CI from independent patient bootstraps on both sets."""
    gi, ge = _patient_groups(pid_int), _patient_groups(pid_ext)
    ri, re = np.random.RandomState(seed), np.random.RandomState(seed + 1)
    C = Y_int.shape[1]
    base = per_class_metrics(Y_int, P_int)["auroc"] - per_class_metrics(Y_ext, P_ext)["auroc"]
    diffs = []
    for _ in range(n_boot):
        ii, ee = bootstrap_indices(gi, ri), bootstrap_indices(ge, re)
        diffs.append(per_class_metrics(Y_int[ii], P_int[ii])["auroc"] - per_class_metrics(Y_ext[ee], P_ext[ee])["auroc"])
    diffs = np.stack(diffs)
    lo, hi = np.nanpercentile(diffs, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100], axis=0)
    mac = np.nanmean(diffs, axis=1)
    mlo, mhi = np.nanpercentile(mac, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"drop": base, "lo": lo, "hi": hi, "macro_drop": macro(base), "macro_lo": float(mlo),
            "macro_hi": float(mhi), "n_classes": C}
