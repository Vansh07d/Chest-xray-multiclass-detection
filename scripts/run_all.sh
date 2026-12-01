#!/usr/bin/env bash
# Full study, in the order the protocol requires. Safe to re-run: training resumes from last.pt.
set -euo pipefail
CFG=${1:-configs/default.yaml}

cxr prepare --config "$CFG"                       # patient-level splits, boxes, data_report.json
# cxr cache --config "$CFG" --set data.cache.enabled=true   # optional: 3-5x faster epochs on Colab/Kaggle
cxr grid --config "$CFG" --stage all              # loss ablation -> backbones (loss picked on VAL) -> scratch baseline

# Test set is touched once per run, at the very end:
python - "$CFG" <<'PY'
import sys, subprocess
from cxr.config import load_config
cfg = load_config(sys.argv[1])
for rd in sorted(cfg.runs_dir.glob("*")):
    if (rd / "summary.json").exists() and not (rd / "test_eval.lock").exists():
        subprocess.run(["cxr", "evaluate", "--config", sys.argv[1], "--run", str(rd), "--split", "test"], check=True)
PY
# Explanations + external validation for the chosen model (edit the run name):
#   cxr gradcam  --config "$CFG" --run densenet121_weighted_bce_s0
#   cxr external --config "$CFG" --run densenet121_weighted_bce_s0 --dataset chexpert
cxr report --config "$CFG"
