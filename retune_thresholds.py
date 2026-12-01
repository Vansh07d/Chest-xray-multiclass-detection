"""Re-choose per-disease decision thresholds on the VALIDATION set only (no retraining, test set untouched).
Default strategy f1 = balance precision and recall -> far fewer false alarms than 'youden'.
Run from the project folder:   python retune_thresholds.py --run dn121_v2 [--strategy f1]"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from cxr.config import load_config
from cxr.metrics import choose_thresholds, per_class_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="dn121_v2")
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--strategy", default="f1", choices=["f1", "youden"])
a = ap.parse_args()

cfg = load_config(a.config, [])
run_dir = Path(a.run) if Path(a.run).exists() else cfg.runs_dir / a.run
classes = cfg.data.classes
pred = pd.read_csv(run_dir / "val_predictions.csv")
lab = pd.read_csv(cfg.splits_dir / "val.csv").set_index("image").loc[pred["image"], classes]
Y = lab.to_numpy(dtype=np.float32)
P = pred[[f"p_{c}" for c in classes]].to_numpy()

tf = run_dir / "thresholds.json"
old = json.loads(tf.read_text())
old_thr = np.array([old["thresholds"][c] for c in classes])
new_thr = choose_thresholds(Y, P, a.strategy)
if not (run_dir / "thresholds_original.json").exists():
    shutil.copy(tf, run_dir / "thresholds_original.json")        # backup of what training chose
tf.write_text(json.dumps({"strategy": a.strategy, "classes": classes,
                          "thresholds": {c: float(t) for c, t in zip(classes, new_thr)}}, indent=2))

print(f"Validation set: {len(Y)} images. Thresholds re-chosen with '{a.strategy}' (validation data only).\n")
print(f"{'class':<14}{'thr old->new':<16}{'precision':<14}{'recall':<14}{'flagged/100 imgs'}")
mo, mn = per_class_metrics(Y, P, old_thr), per_class_metrics(Y, P, new_thr)
for i, c in enumerate(classes):
    fo, fn = (P[:, i] >= old_thr[i]).mean() * 100, (P[:, i] >= new_thr[i]).mean() * 100
    print(f"{c:<14}{old_thr[i]:.2f}->{new_thr[i]:.2f}   "
          f"{mo['precision'][i]:.2f}->{mn['precision'][i]:.2f}   {mo['sensitivity'][i]:.2f}->{mn['sensitivity'][i]:.2f}   "
          f"{fo:.0f}->{fn:.0f}")
print("\nSaved to", tf, "(backup: thresholds_original.json). Restart app.py to use them.")
