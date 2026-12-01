"""Heatmap -> boxes, IoU / pointing-game scoring vs NIH boxes, threshold tuning, randomisation sanity check."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from cxr import plots  # noqa: F401  (matplotlib backend)
from cxr.checkpoint import load_run_model
from cxr.config import Config
from cxr.data.dataset import build_dataset, make_loader
from cxr.data.imageio import read_gray_u8
from cxr.data.labels import NIH_BOX_CLASSES
from cxr.evaluate import run_cfg_for_here
from cxr.explain.gradcam import GradCAM, randomized_copy
from cxr.metrics import _patient_groups, bootstrap_indices
from cxr.utils import get_device, get_logger, load_json, save_json

log = get_logger()


# ------------------------------------------------------------------------------------------------
# geometry
# ------------------------------------------------------------------------------------------------
def normalize_map(cam: np.ndarray, grid: int) -> np.ndarray:
    up = cv2.resize(cam.astype(np.float32), (grid, grid), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(up.min()), float(up.max())
    return np.zeros_like(up) if hi - lo < 1e-12 else (up - lo) / (hi - lo)


def map_to_boxes(norm_map: np.ndarray, thr: float, mode: str = "all", min_frac: float = 0.002):
    """Threshold a [0,1] map, take connected components, return (boxes [x0,y0,x1,y1] in grid px, union mask)."""
    G = norm_map.shape[0]
    binary = (norm_map >= thr).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = [(stats[i, cv2.CC_STAT_AREA], stats[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_frac * G * G]
    if mode == "largest" and comps:
        comps = [max(comps, key=lambda t: t[0])]
    boxes, mask = [], np.zeros((G, G), dtype=bool)
    for _, s in comps:
        x, y, w, h = (int(s[cv2.CC_STAT_LEFT]), int(s[cv2.CC_STAT_TOP]), int(s[cv2.CC_STAT_WIDTH]),
                      int(s[cv2.CC_STAT_HEIGHT]))
        boxes.append([x, y, x + w, y + h])
        mask[y:y + h, x:x + w] = True
    return boxes, mask


def gt_mask(boxes_xywh: np.ndarray, orig_w: int, orig_h: int, grid: int) -> np.ndarray:
    m = np.zeros((grid, grid), dtype=bool)
    sx, sy = grid / orig_w, grid / orig_h
    for x, y, w, h in boxes_xywh:
        x0, y0 = int(np.floor(x * sx)), int(np.floor(y * sy))
        x1, y1 = int(np.ceil((x + w) * sx)), int(np.ceil((y + h) * sy))
        m[max(y0, 0):min(y1, grid), max(x0, 0):min(x1, grid)] = True
    return m


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def pointing_hit(norm_map: np.ndarray, gt: np.ndarray, tol: int = 0) -> bool:
    if tol > 0:
        gt = cv2.dilate(gt.astype(np.uint8), np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
    y, x = np.unravel_index(int(np.argmax(norm_map)), norm_map.shape)
    return bool(gt[y, x])


def energy_in_box(norm_map: np.ndarray, gt: np.ndarray) -> float:
    tot = float(norm_map.sum())
    return float(norm_map[gt].sum() / tot) if tot > 0 else 0.0


def score_pair(cam_or_norm: np.ndarray, gt: np.ndarray, thr: float, lcfg, already_norm: bool = False) -> dict:
    nm = cam_or_norm if already_norm else normalize_map(cam_or_norm, lcfg.grid)
    boxes, pm = map_to_boxes(nm, thr, lcfg.box_mode, lcfg.min_component_frac)
    return {"iou": iou(pm, gt), "pointing": pointing_hit(nm, gt, lcfg.pointing_tolerance_px),
            "energy": energy_in_box(nm, gt), "n_boxes": len(boxes), "boxes": boxes}


def choose_loc_threshold(dev_items: List[Tuple[np.ndarray, np.ndarray]], lcfg) -> Tuple[float, Dict[float, float]]:
    """dev_items: list of (cam, gt_mask). Pick the threshold with the best mean IoU on the DEV boxes."""
    curve = {}
    for t in lcfg.thresholds:
        curve[t] = float(np.mean([score_pair(c, g, t, lcfg)["iou"] for c, g in dev_items])) if dev_items else 0.0
    return max(curve, key=curve.get), curve


# ------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------
def cluster_mean_ci(values: np.ndarray, patients: np.ndarray, n_boot: int, ci: float, seed: int = 0) -> dict:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    groups = _patient_groups(patients)
    rng = np.random.RandomState(seed)
    means = [np.mean(values[bootstrap_indices(groups, rng)]) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(values))}


def _summ(df: pd.DataFrame, cols: List[str], n_boot: int, ci: float) -> dict:
    return {c: cluster_mean_ci(df[c].to_numpy(dtype=float), df["patient_id"].to_numpy(), n_boot, ci) for c in cols
            if c in df.columns}


# ------------------------------------------------------------------------------------------------
# main driver
# ------------------------------------------------------------------------------------------------
def _split_boxes(here: Config, boxes: pd.DataFrame):
    lcfg = here.gradcam
    val = boxes[boxes["split"] == "val"]
    test = boxes[boxes["split"] == "test"]
    if val["image"].nunique() >= lcfg.min_dev_images:
        return val, test, "val"
    log.warning("Only %d validation box images (< %d): falling back to a patient-level dev/eval split of the "
                "test boxes. Say so in the report.", val["image"].nunique(), lcfg.min_dev_images)
    pats = np.array(sorted(test["patient_id"].unique()))
    rng = np.random.RandomState(here.data.split_seed)
    rng.shuffle(pats)
    n_dev = max(1, int(round(len(pats) * lcfg.dev_fraction_fallback)))
    dev_p = set(pats[:n_dev])
    return test[test["patient_id"].isin(dev_p)], test[~test["patient_id"].isin(dev_p)], "test_fraction"


def _compute_maps(model, rcfg, df_img: pd.DataFrame, device, n_classes: int, batch: int = 16):
    """df_img: unique images (columns image,path,patient_id + class cols). -> {image: (probs[C], cams[C,h,w])}"""
    ds = build_dataset(rcfg, df_img, train=False, use_cache=False)
    loader = make_loader(ds, batch, False, 0)
    gc = GradCAM(model)
    out = {}
    for x, _, idx in loader:
        probs, cams = gc(x.to(device), list(range(n_classes)))
        for b, i in enumerate(idx.tolist()):
            out[ds.names[i]] = (probs[b], cams[b])
    return out


def run_localization(here: Config, run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    lcfg = here.gradcam
    box_path = here.splits_dir / "boxes.csv"
    if not box_path.exists():
        raise FileNotFoundError("boxes.csv missing (BBox_List_2017.csv was not found during `cxr prepare`).")
    boxes = pd.read_csv(box_path)
    boxes = boxes[boxes["class"].isin(NIH_BOX_CLASSES)]
    device = get_device()
    model, rcfg, _ = load_run_model(run_dir, device)
    rcfg = run_cfg_for_here(rcfg, here)
    classes = rcfg.data.classes
    cidx = {c: i for i, c in enumerate(classes)}
    thr_cls = np.array([load_json(run_dir / "thresholds.json")["thresholds"][c] for c in classes])

    dev_b, eval_b, dev_source = _split_boxes(here, boxes)
    all_b = pd.concat([dev_b, eval_b])
    imgs = all_b.drop_duplicates("image")[["image", "path", "patient_id"]].copy()
    for c in classes:
        imgs[c] = 0.0
    log.info("Grad-CAM on %d dev + %d eval box images (dev source: %s)", dev_b["image"].nunique(),
             eval_b["image"].nunique(), dev_source)

    maps = _compute_maps(model, rcfg, imgs, device, len(classes))
    sizes = {r.image: Image.open(r.path).size for r in imgs.itertuples()}  # (w, h) of original png

    def pair_items(bdf):
        items = []
        for (im, cl), g in bdf.groupby(["image", "class"]):
            w, h = sizes[im]
            items.append((im, cl, g["patient_id"].iloc[0],
                          gt_mask(g[["x", "y", "w", "h"]].to_numpy(dtype=float), w, h, lcfg.grid)))
        return items

    dev_items, eval_items = pair_items(dev_b), pair_items(eval_b)

    # ---- 1. pick heatmap threshold on dev boxes only; then freeze it ---------------------------------
    thr, curve = choose_loc_threshold([(maps[im][1][cidx[cl]], g) for im, cl, _, g in dev_items], lcfg)
    save_json({"threshold": thr, "dev_source": dev_source, "dev_mean_iou_by_threshold": curve,
               "n_dev_pairs": len(dev_items)}, run_dir / "loc_threshold.json")
    log.info("Heatmap threshold fixed at %.2f (dev mean IoU by thr: %s)", thr,
             {k: round(v, 3) for k, v in curve.items()})

    # ---- 2. class-wise spatial prior baseline from dev boxes (what a position-only 'model' scores) ---
    prior = {}
    for cl in NIH_BOX_CLASSES:
        ms = [g.astype(np.float32) for _, c, _, g in dev_items if c == cl]
        if ms:
            prior[cl] = np.mean(ms, axis=0)

    # ---- 3. randomised-weight models ---------------------------------------------------------------
    rand_maps = {}
    for level in lcfg.randomization:
        rm = randomized_copy(model, level, seed=here.train.seed).to(device)
        rand_maps[level] = _compute_maps(rm, rcfg, imgs[imgs["image"].isin({i for i, *_ in eval_items})], device,
                                         len(classes))
        del rm

    # ---- 4. score eval pairs -------------------------------------------------------------------------
    rows = []
    for im, cl, pid, g in eval_items:
        probs, cams = maps[im]
        c = cidx[cl]
        s = score_pair(cams[c], g, thr, lcfg)
        row = {"image": im, "patient_id": pid, "class": cl, "prob": float(probs[c]),
               "pred_pos": bool(probs[c] >= thr_cls[c]), "iou": s["iou"], "pointing": float(s["pointing"]),
               "energy": s["energy"], "n_boxes": s["n_boxes"]}
        for h in lcfg.iou_hit_thresholds:
            row[f"iou>={h}"] = float(s["iou"] >= h)
        if cl in prior:
            sp = score_pair(prior[cl], g, thr, lcfg, already_norm=False)
            row.update(prior_iou=sp["iou"], prior_pointing=float(sp["pointing"]))
        for level, rmaps in rand_maps.items():
            rc = rmaps[im][1][c]
            sr = score_pair(rc, g, thr, lcfg)
            row[f"rand_{level}_iou"] = sr["iou"]
            row[f"rand_{level}_pointing"] = float(sr["pointing"])
            rho = spearmanr(cams[c].ravel(), rc.ravel())[0] if cams[c].std() > 0 and rc.std() > 0 else np.nan
            row[f"rand_{level}_spearman"] = float(rho)
        rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs.to_csv(run_dir / "localization_pairs.csv", index=False)

    metric_cols = ["iou", "pointing", "energy"] + [f"iou>={h}" for h in lcfg.iou_hit_thresholds]
    ctrl_cols = [c for c in pairs.columns if c.startswith(("prior_", "rand_"))]
    nb, ci = here.eval.n_bootstrap, here.eval.ci
    subsets = {"all_gt_boxes": pairs, "predicted_positive_only": pairs[pairs["pred_pos"]]}
    result = {"dev_source": dev_source, "threshold": thr, "n_eval_pairs": int(len(pairs)),
              "n_eval_images": int(pairs["image"].nunique()), "box_classes": NIH_BOX_CLASSES,
              "classes_without_boxes": [c for c in classes if c not in NIH_BOX_CLASSES], "subsets": {}}
    for name, sub in subsets.items():
        entry = {"overall": _summ(sub, metric_cols + ctrl_cols, nb, ci), "per_class": {}}
        for cl, g in sub.groupby("class"):
            entry["per_class"][cl] = _summ(g, metric_cols + ctrl_cols, min(nb, 500), ci)
        result["subsets"][name] = entry
    result["randomization_note"] = ("rand_*_spearman near 0 and rand_*_iou/pointing clearly below the real model = "
                                    "maps depend on learned weights. High similarity = unreliable explanation.")
    save_json(result, run_dir / "localization_metrics.json")

    _example_figure(run_dir, here, eval_items, maps, pairs, cidx, thr, lcfg, sizes, imgs.set_index("image")["path"])
    log.info("Localization: mean IoU %.3f | pointing %.3f | prior-baseline pointing %.3f",
             pairs["iou"].mean(), pairs["pointing"].mean(), pairs.get("prior_pointing", pd.Series([np.nan])).mean())
    return result


def _example_figure(run_dir, here, eval_items, maps, pairs, cidx, thr, lcfg, sizes, paths) -> None:
    import matplotlib.pyplot as plt
    if not eval_items:
        return
    out = run_dir / "gradcam_examples"
    out.mkdir(exist_ok=True)
    rng = np.random.RandomState(here.data.split_seed)
    pick = rng.permutation(len(eval_items))[:lcfg.n_examples]
    n = len(pick)
    cols = min(4, n)
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 3.4 * rows_n), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, k in zip(axes.ravel(), pick):
        im, cl, _, g = eval_items[k]
        probs, cams = maps[im]
        nm = normalize_map(cams[cidx[cl]], lcfg.grid)
        boxes, _ = map_to_boxes(nm, thr, lcfg.box_mode, lcfg.min_component_frac)
        base = read_gray_u8(paths[im], lcfg.grid)
        ax.imshow(base, cmap="gray")
        ax.imshow(nm, cmap="jet", alpha=0.35)
        ys, xs = np.where(g)
        ax.add_patch(plt.Rectangle((xs.min(), ys.min()), xs.max() - xs.min(), ys.max() - ys.min(), fill=False,
                                   ec="lime", lw=2))
        for x0, y0, x1, y1 in boxes:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1.5, ls="--"))
        r = pairs[(pairs["image"] == im) & (pairs["class"] == cl)].iloc[0]
        ax.set_title(f"{cl} p={r['prob']:.2f} IoU={r['iou']:.2f}", fontsize=8)
    fig.suptitle("Grad-CAM (red = predicted box, green = NIH box)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=150)
    plt.close(fig)
