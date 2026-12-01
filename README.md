# Chest X-Ray Disease Detection - multi-label classification, Grad-CAM scoring, external validation

Implements the Milestone-2 methodology end to end (PyTorch). **Research prototype - not a diagnostic device.**

| Milestone step | Command | Where it lives |
|---|---|---|
| 1-2 Data, labels, patient-level split | `cxr prepare` | `cxr/data/prepare.py` |
| 3 Preprocess / mild augmentation (no flips) | automatic | `cxr/data/transforms.py` |
| 4 Train: frozen head -> fine-tune, Adam, early stop on val macro-AUROC | `cxr train` | `cxr/train.py` |
| 5 BCE vs weighted BCE vs focal | `train.loss=...` / `cxr grid` | `cxr/losses.py` |
| 6 AUROC/AUPRC/sens/spec/F1 + patient bootstrap CIs | `cxr evaluate` | `cxr/metrics.py`, `cxr/evaluate.py` |
| 7 Grad-CAM -> boxes, IoU, pointing game, weight-randomisation check | `cxr gradcam` | `cxr/explain/` |
| 8 External validation (CheXpert, optional MIMIC-CXR) + AUROC drop | `cxr external` | `cxr/external.py` |
| Backbone/loss study, tables, figures | `cxr grid`, `cxr report` | `cxr/experiments.py`, `cxr/report.py` |

## Install
```bash
pip install -e ".[dev]"        # Colab/Kaggle: torch is preinstalled, so this just adds the rest
pytest                         # 19 tests, fully offline (synthetic data)
```

## Data
* **NIH ChestX-ray14** (Kaggle `nih-chest-xrays/data` works as is): set `paths.nih_root`. Needs `Data_Entry_2017.csv`,
  `train_val_list.txt`, `test_list.txt`, `BBox_List_2017.csv`, images anywhere below the root.
* **CheXpert-v1.0-small** (Stanford research-use terms): set `paths.chexpert_root` to the folder holding `valid.csv`/`train.csv`.
* **MIMIC-CXR-JPG** (optional, PhysioNet credentialing): set `paths.mimic_root`. The project works without it.

## Run
```bash
cxr prepare  --config configs/default.yaml
cxr train    --config configs/default.yaml --set model.backbone=densenet121 train.loss=weighted_bce
cxr evaluate --config configs/default.yaml --run densenet121_weighted_bce_s0 --split test
cxr gradcam  --config configs/default.yaml --run densenet121_weighted_bce_s0
cxr external --config configs/default.yaml --run densenet121_weighted_bce_s0 --dataset chexpert
cxr report   --config configs/default.yaml
cxr predict  --config configs/default.yaml --run densenet121_weighted_bce_s0 --image some.png
# or everything: bash scripts/run_all.sh
```
**Colab/Kaggle:** put `paths.work_dir` on persistent storage (Drive / `/kaggle/working`). Training saves `last.pt` every
epoch atomically and resumes automatically after a session dies. For 3-5x faster epochs: `cxr cache --set data.cache.enabled=true data.cache.size=256`.

## Protocol safeguards (built in, not just documented)
* **Patient leakage:** splits are by patient; `prepare` asserts zero overlap between train/val/test (hard failure) and checks the official test list against train_val (`data.on_patient_overlap`). Patient lists are saved (`work/splits/patients_*.txt`) with checksums in `data_report.json`; every model reads the same files.
* **Test set touched once per run:** `evaluate --split test` writes a lock and refuses a second pass. Thresholds, early stopping, LR schedule, loss choice (`cxr grid`) use validation only.
* **Rare classes:** `pos_weight = #neg/#pos` from the **training split only**; focal loss `alpha/gamma` configurable (tune on val).
* **Uncertainty:** one stated rule for CheXpert `-1` labels (`external.uncertain_policy`: zeros/ones/ignore; ignore is masked in loss and metrics); blank = negative.
* **CIs everywhere:** patient-level cluster bootstrap for per-class and macro metrics; paired bootstrap for model-vs-model macro-AUROC differences; bootstrap CI for the external drop.
* **Honest Grad-CAM:** heatmap threshold tuned on **dev boxes from validation patients** and frozen before scoring test boxes (fallback to a patient-level dev/eval split of test boxes if validation has too few boxes - it is logged and recorded in `loc_threshold.json`). Reported for all boxed pairs and for model-predicted-positive pairs. Controls: a class-wise **spatial prior baseline** (what a position-only "model" scores), and **head / full weight randomisation** (Spearman similarity + IoU/pointing under randomised weights). Only Atelectasis, Cardiomegaly, Effusion, Pneumonia, Pneumothorax have NIH boxes; Consolidation and Edema are not scored.
* **Subgroups:** test macro-AUROC by sex and PA/AP view in `test_metrics.json`.

## Outputs (`work/runs/<backbone>_<loss>[_scratch]_s<seed>/`)
`best.pt`, `last.pt`, `config.yaml`, `run_info.json` (git commit, params, split checksums), `history.csv`, `thresholds.json`,
`val_metrics.json`, `test_metrics.json`, `*_predictions.csv`, `plots/`, `localization_metrics.json`, `localization_pairs.csv`,
`gradcam_examples/examples.png`, `external_chexpert_metrics.json`. `cxr report` -> `work/results/results.md` + CSVs.

## Notes and known limits
* Model sizes/time: DenseNet121 @224 fits a free Kaggle/Colab GPU (batch 32, AMP). ConvNeXt-Tiny is the heaviest; reduce `train.batch_size` if OOM.
* ViT (`model.backbone=vit_b_16`, 224 only) is optional; its Grad-CAM uses the tokens entering the last encoder block (the head only reads the class token, so last-layer patch gradients would be zero).
* Resizing is area-interpolation via OpenCV with or without the cache; keep `data.cache.*` identical between training and evaluation of a study.
* Not validated on real NIH/CheXpert data in this environment (no dataset or GPU access): the test-suite exercises every stage on synthetic data. Expect to tune LR/epochs; the code paths are the part that is verified.
* Labels are report-mined and noisy (Oakden-Rayner); treat absolute AUROC accordingly.

Video URL:-https://drive.google.com/file/d/1YZtxY3u2psjw69cunPiWu0d9Q4Chn0Rf/view?usp=sharing
