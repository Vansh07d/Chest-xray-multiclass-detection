"""Aggregate every run into markdown/CSV tables + figures (results/ in the work dir)."""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import yaml

from cxr import plots
from cxr.config import Config
from cxr.metrics import paired_macro_auroc_diff
from cxr.utils import get_logger, load_json, save_json

log = get_logger()


def _fmt(m, lo=None, hi=None, d=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "n/a"
    s = f"{m:.{d}f}"
    return s + (f" [{lo:.{d}f}, {hi:.{d}f}]" if lo is not None and hi is not None else "")


def _runs(cfg: Config) -> List[Path]:
    return sorted(p for p in cfg.runs_dir.glob("*") if (p / "summary.json").exists())


def build_report(cfg: Config, reference: str | None = None) -> Path:
    out = cfg.work / "results"
    out.mkdir(parents=True, exist_ok=True)
    classes = cfg.data.classes
    rows, md = [], ["# Results\n", "*Research prototype - not a diagnostic device.*\n"]
    runs = _runs(cfg)
    if not runs:
        raise RuntimeError(f"No finished runs under {cfg.runs_dir}")

    for rd in runs:
        rc = yaml.safe_load((rd / "config.yaml").read_text())
        s = load_json(rd / "summary.json")
        tm = load_json(rd / "test_metrics.json") if (rd / "test_metrics.json").exists() else None
        row = {"run": rd.name, "backbone": rc["model"]["backbone"], "loss": rc["train"]["loss"],
               "pretrained": rc["model"]["pretrained"], "seed": rc["train"]["seed"],
               "val_macro_auroc": s["best_val_macro_auroc"], "best_epoch": s["best_epoch"],
               "epochs_run": s["epochs_run"], "train_minutes": s["total_seconds"] / 60}
        if tm:
            ci = tm["ci"]["auroc"]
            row.update(test_macro_auroc=tm["macro"]["auroc"], test_lo=ci["macro_lo"], test_hi=ci["macro_hi"],
                       test_macro_auprc=tm["macro"]["auprc"], test_macro_f1=tm["macro"].get("f1"))
            for c in classes:
                row[f"auroc_{c}"] = tm["per_class"]["auroc"][c]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "all_runs.csv", index=False)

    # ---- model / loss comparison (mean +- sd across seeds) ---------------------------------------------
    md.append("## Runs (validation always; test only where evaluated)\n")
    cols = ["run", "val_macro_auroc", "best_epoch", "epochs_run", "train_minutes"]
    if "test_macro_auroc" in df:
        cols += ["test_macro_auroc", "test_lo", "test_hi", "test_macro_auprc"]
    md.append(df[cols].round(4).to_markdown(index=False) + "\n")

    if "test_macro_auroc" in df:
        g = df.dropna(subset=["test_macro_auroc"]).groupby(["backbone", "loss", "pretrained"])
        agg = g["test_macro_auroc"].agg(["mean", "std", "count"]).reset_index().round(4)
        agg.to_csv(out / "model_comparison.csv", index=False)
        md.append("## Test macro-AUROC by configuration (mean/sd over seeds)\n")
        md.append(agg.to_markdown(index=False) + "\n")

        pc = df.dropna(subset=["test_macro_auroc"]).set_index("run")[[f"auroc_{c}" for c in classes]]
        pc.columns = classes
        md.append("## Per-class test AUROC\n")
        md.append(pc.round(3).to_markdown() + "\n")

        # paired bootstrap vs reference run (default: first densenet121 run)
        ref = reference or next((r for r in df["run"] if r.startswith("densenet121")), df["run"].iloc[0])
        if (cfg.runs_dir / ref / "test_predictions.csv").exists():
            tdf = pd.read_csv(cfg.splits_dir / "test.csv")
            Yt = tdf.set_index("image")[classes]
            pr = pd.read_csv(cfg.runs_dir / ref / "test_predictions.csv")
            Y = Yt.loc[pr["image"]].to_numpy(dtype=np.float32)
            Pr = pr[[f"p_{c}" for c in classes]].to_numpy()
            comp = []
            for r in df["run"]:
                if r == ref or not (cfg.runs_dir / r / "test_predictions.csv").exists():
                    continue
                po = pd.read_csv(cfg.runs_dir / r / "test_predictions.csv").set_index("image").loc[pr["image"]]
                d = paired_macro_auroc_diff(Y, po[[f"p_{c}" for c in classes]].to_numpy(), Pr,
                                            pr["patient_id"].to_numpy(), cfg.eval.n_bootstrap, cfg.eval.ci)
                comp.append({"run": r, "vs": ref, "macro_auroc_diff": d["diff"], "ci_lo": d["lo"], "ci_hi": d["hi"],
                             "ci_excludes_0": d["significant"]})
            if comp:
                cdf = pd.DataFrame(comp)
                cdf.to_csv(out / "paired_comparison.csv", index=False)
                md.append(f"## Paired patient-bootstrap difference in macro-AUROC vs `{ref}`\n")
                md.append(cdf.round(4).to_markdown(index=False) + "\n")

    # ---- convergence --------------------------------------------------------------------------------------
    plots.learning_curves({rd.name: rd / "history.csv" for rd in runs if (rd / "history.csv").exists()},
                          out / "convergence.png")
    md.append("## Convergence\n![](convergence.png)\n")

    # ---- localization & external (per run, when present) ---------------------------------------------------
    for rd in runs:
        sec = []
        lp = rd / "localization_metrics.json"
        if lp.exists():
            L = load_json(lp)
            sec.append(f"### Grad-CAM localization - `{rd.name}` (thr={L['threshold']:.2f}, dev={L['dev_source']}, "
                       f"{L['n_eval_pairs']} pairs on {L['n_eval_images']} images)\n")
            for sname, sub in L["subsets"].items():
                o = sub["overall"]
                t = [{"metric": k, **{kk: v for kk, v in o[k].items() if kk in ("mean", "lo", "hi", "n")}} for k in o]
                sec.append(f"*{sname}*\n\n" + pd.DataFrame(t).round(3).to_markdown(index=False) + "\n")
            sec.append("Classes without NIH boxes (not scored): " + ", ".join(L["classes_without_boxes"]) + "\n")
        for dsn in ("chexpert", "mimic"):
            ep = rd / f"external_{dsn}_metrics.json"
            if ep.exists():
                E = load_json(ep)
                dr = E["auroc_drop_internal_minus_external"]
                t = pd.DataFrame({"class": classes,
                                  "ext AUROC": [E["per_class"]["auroc"][c] for c in classes],
                                  "drop (int-ext)": [dr["per_class"][c] for c in classes],
                                  "drop CI lo": [dr["ci_lo"][c] for c in classes],
                                  "drop CI hi": [dr["ci_hi"][c] for c in classes]}).round(3)
                sec.append(f"### External validation ({dsn}) - `{rd.name}` (uncertain: {E['uncertain_policy']})\n")
                sec.append(t.to_markdown(index=False) + f"\n\nMacro drop {_fmt(dr['macro'], dr['macro_lo'], dr['macro_hi'])}\n")
        if sec:
            md.extend(sec)

    path = out / "results.md"
    path.write_text("\n".join(md))
    save_json({"n_runs": len(runs)}, out / "report_meta.json")
    log.info("Report written to %s", path)
    return path
