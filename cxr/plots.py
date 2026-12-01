"""Matplotlib figures (headless)."""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402


def curves(Y, P, classes: List[str], out_dir: Path, prefix: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for i, c in enumerate(classes):
            m = ~np.isnan(Y[:, i])
            y, p = Y[m, i], P[m, i]
            if len(y) == 0 or y.min() == y.max():
                continue
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, label=c)
            else:
                pr, rc, _ = precision_recall_curve(y, p)
                ax.plot(rc, pr, label=c)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k:", lw=0.8)
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
        else:
            ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}{kind}.png", dpi=150)
        plt.close(fig)


def auroc_bars(per_class: dict, lo: dict, hi: dict, out: Path, title: str = "AUROC (95% CI)") -> None:
    names = list(per_class)
    v = np.array([per_class[n] for n in names])
    err = np.array([[v[i] - lo[n] for i, n in enumerate(names)], [hi[n] - v[i] for i, n in enumerate(names)]])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(names, v, yerr=err, capsize=3)
    ax.set(ylim=(0.5, 1.0), ylabel="AUROC", title=title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def learning_curves(history_csvs: dict, out: Path) -> None:
    import pandas as pd
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, p in history_csvs.items():
        h = pd.read_csv(p)
        ax.plot(h["epoch"], h["val_macro_auroc"], marker="o", ms=3, label=name)
    ax.set(xlabel="epoch", ylabel="val macro-AUROC", title="Convergence")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
