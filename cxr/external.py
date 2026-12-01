"""External validation on CheXpert (and optionally MIMIC-CXR-JPG): no retraining, thresholds from NIH val."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cxr.config import Config
from cxr.data.labels import CHEXPERT_COLUMN, apply_uncertain_policy
from cxr.evaluate import predict_dataframe
from cxr.metrics import auroc_drop, bootstrap_metrics, summarize
from cxr.utils import get_logger, load_json, save_json

log = get_logger()


def _subsample_patients(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n is None or len(df) <= n:
        return df
    rng = np.random.RandomState(seed)
    pats = df["patient_id"].unique()
    rng.shuffle(pats)
    counts = df.groupby("patient_id").size()
    keep, tot = [], 0
    for p in pats:
        keep.append(p)
        tot += counts[p]
        if tot >= n:
            break
    return df[df["patient_id"].isin(keep)]


def _resolve_chexpert_path(root: Path, rel: str) -> str:
    for base in (root.parent, root, root.parent.parent):
        p = base / rel
        if p.exists():
            return str(p)
    parts = Path(rel).parts
    p = root / Path(*parts[1:]) if len(parts) > 1 else root / rel
    return str(p)


def load_chexpert(cfg: Config) -> pd.DataFrame:
    root = Path(cfg.paths.chexpert_root or "")
    if not cfg.paths.chexpert_root or not root.exists():
        raise FileNotFoundError("paths.chexpert_root is not set / does not exist. CheXpert needs a research-use "
                                "agreement from Stanford - download CheXpert-v1.0-small and set the path.")
    ecfg = cfg.external
    frames = []
    for name in ecfg.chexpert_csvs:
        d = pd.read_csv(root / name)
        d["source_csv"] = name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    if ecfg.frontal_only and "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"]
    df = df.reset_index(drop=True)
    cols = [CHEXPERT_COLUMN[c] for c in cfg.data.classes]
    targets = apply_uncertain_policy(df[cols], ecfg.uncertain_policy)
    out = pd.DataFrame(targets, columns=cfg.data.classes)
    out.insert(0, "image", df["Path"].str.replace("/", "_", regex=False))
    out.insert(1, "path", [_resolve_chexpert_path(root, p) for p in df["Path"]])
    out.insert(2, "patient_id", df["Path"].str.extract(r"(patient\d+)", expand=False).fillna("unknown"))
    out["sex"] = df.get("Sex", pd.Series(["NA"] * len(df)))
    out["view"] = df.get("AP/PA", pd.Series(["NA"] * len(df)))
    n_unc = int((df[cols].to_numpy(dtype=float) == -1).sum())
    log.info("CheXpert: %d frontal images, %d patients, %d uncertain labels handled as '%s'", len(out),
             out["patient_id"].nunique(), n_unc, ecfg.uncertain_policy)
    return _subsample_patients(out, ecfg.max_images, cfg.data.split_seed).reset_index(drop=True)


def load_mimic(cfg: Config) -> pd.DataFrame:
    root = Path(cfg.paths.mimic_root or "")
    if not cfg.paths.mimic_root or not root.exists():
        raise FileNotFoundError("paths.mimic_root not set. MIMIC-CXR-JPG needs PhysioNet credentialing.")
    lab = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv.gz")
    meta = pd.read_csv(root / "mimic-cxr-2.0.0-metadata.csv.gz")
    split = pd.read_csv(root / "mimic-cxr-2.0.0-split.csv.gz")
    df = meta.merge(lab, on=["subject_id", "study_id"]).merge(split[["dicom_id", "split"]], on="dicom_id")
    df = df[df["split"] == cfg.external.mimic_split]
    df = df[df["ViewPosition"].isin(["PA", "AP"])].reset_index(drop=True)
    cols = [CHEXPERT_COLUMN[c] for c in cfg.data.classes]
    out = pd.DataFrame(apply_uncertain_policy(df[cols], cfg.external.uncertain_policy), columns=cfg.data.classes)
    out.insert(0, "image", df["dicom_id"])
    out.insert(1, "path", [str(root / f"files/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg")
                           for s, st, d in zip(df["subject_id"], df["study_id"], df["dicom_id"])])
    out.insert(2, "patient_id", df["subject_id"].astype(str))
    out["view"] = df["ViewPosition"]
    return _subsample_patients(out, cfg.external.max_images, cfg.data.split_seed).reset_index(drop=True)


def evaluate_external(here: Config, run_dir: str | Path, dataset: str = "chexpert", df: pd.DataFrame | None = None) -> dict:
    run_dir = Path(run_dir)
    classes = here.data.classes
    if df is None:
        df = load_chexpert(here) if dataset == "chexpert" else load_mimic(here)
    thr = np.array([load_json(run_dir / "thresholds.json")["thresholds"][c] for c in classes])
    internal_csv = run_dir / "test_predictions.csv"
    if not internal_csv.exists():
        raise FileNotFoundError("Run `cxr evaluate --split test` first: the drop is internal-test minus external.")

    P, _ = predict_dataframe(run_dir, here, df, desc=dataset)
    Y = df[classes].to_numpy(dtype=np.float32)
    res = summarize(Y, P, classes, thr)  # thresholds come from NIH VAL - deliberately not re-tuned
    ci = bootstrap_metrics(Y, P, df["patient_id"].to_numpy(), thr, here.eval.n_bootstrap, here.eval.ci)
    res["ci"] = {k: {"lo": {c: float(v["lo"][i]) for i, c in enumerate(classes)},
                     "hi": {c: float(v["hi"][i]) for i, c in enumerate(classes)},
                     "macro_lo": v["macro_lo"], "macro_hi": v["macro_hi"]} for k, v in ci.items()}
    res["uncertain_policy"] = here.external.uncertain_policy
    res["dataset"] = dataset

    ti = pd.read_csv(internal_csv)
    test_df = pd.read_csv(here.splits_dir / "test.csv")
    Pi = ti[[f"p_{c}" for c in classes]].to_numpy()
    Yi = test_df.set_index("image").loc[ti["image"], classes].to_numpy(dtype=np.float32)
    d = auroc_drop(Yi, Pi, ti["patient_id"].to_numpy(), Y, P, df["patient_id"].to_numpy(),
                   here.eval.n_bootstrap, here.eval.ci)
    res["auroc_drop_internal_minus_external"] = {
        "per_class": {c: float(d["drop"][i]) for i, c in enumerate(classes)},
        "ci_lo": {c: float(d["lo"][i]) for i, c in enumerate(classes)},
        "ci_hi": {c: float(d["hi"][i]) for i, c in enumerate(classes)},
        "macro": d["macro_drop"], "macro_lo": d["macro_lo"], "macro_hi": d["macro_hi"]}
    save_json(res, run_dir / f"external_{dataset}_metrics.json")
    out = df[["image", "patient_id"]].copy()
    for i, c in enumerate(classes):
        out[f"p_{c}"] = P[:, i]
    out.to_csv(run_dir / f"external_{dataset}_predictions.csv", index=False)
    log.info("%s macro-AUROC %.4f | drop vs NIH test %.4f [%.4f, %.4f]", dataset, res["macro"]["auroc"],
             d["macro_drop"], d["macro_lo"], d["macro_hi"])
    return res
