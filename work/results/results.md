# Results

*Research prototype - not a diagnostic device.*

## Runs (validation always; test only where evaluated)

| run                         |   val_macro_auroc |   best_epoch |   epochs_run |   train_minutes |   test_macro_auroc |   test_lo |   test_hi |   test_macro_auprc |
|:----------------------------|------------------:|-------------:|-------------:|----------------:|-------------------:|----------:|----------:|-------------------:|
| densenet121_weighted_bce_s0 |            0.74   |            5 |            6 |          9.3978 |             0.7352 |    0.7103 |    0.7589 |             0.1992 |
| dn121_v2                    |            0.7728 |            4 |            8 |         17.0504 |             0.7403 |    0.7137 |    0.7644 |             0.2021 |

## Test macro-AUROC by configuration (mean/sd over seeds)

| backbone    | loss         | pretrained   |   mean |    std |   count |
|:------------|:-------------|:-------------|-------:|-------:|--------:|
| densenet121 | weighted_bce | True         | 0.7377 | 0.0036 |       2 |

## Per-class test AUROC

| run                         |   Atelectasis |   Cardiomegaly |   Effusion |   Pneumonia |   Pneumothorax |   Consolidation |   Edema |
|:----------------------------|--------------:|---------------:|-----------:|------------:|---------------:|----------------:|--------:|
| densenet121_weighted_bce_s0 |         0.703 |          0.844 |      0.787 |       0.598 |          0.788 |           0.643 |   0.784 |
| dn121_v2                    |         0.718 |          0.835 |      0.765 |       0.572 |          0.802 |           0.657 |   0.834 |

## Paired patient-bootstrap difference in macro-AUROC vs `densenet121_weighted_bce_s0`

| run      | vs                          |   macro_auroc_diff |   ci_lo |   ci_hi | ci_excludes_0   |
|:---------|:----------------------------|-------------------:|--------:|--------:|:----------------|
| dn121_v2 | densenet121_weighted_bce_s0 |             0.0051 | -0.0161 |  0.0257 | False           |

## Convergence
![](convergence.png)

### Grad-CAM localization - `densenet121_weighted_bce_s0` (thr=0.20, dev=test_fraction, 46 pairs on 44 images)

*all_gt_boxes*

| metric             |    mean |      lo |      hi |   n |
|:-------------------|--------:|--------:|--------:|----:|
| iou                |   0.201 |   0.138 |   0.262 |  46 |
| pointing           |   0.478 |   0.316 |   0.625 |  46 |
| energy             |   0.257 |   0.174 |   0.337 |  46 |
| iou>=0.1           |   0.587 |   0.412 |   0.745 |  46 |
| iou>=0.3           |   0.304 |   0.146 |   0.453 |  46 |
| iou>=0.5           |   0.043 |   0     |   0.105 |  46 |
| prior_iou          |   0.237 |   0.178 |   0.291 |  46 |
| prior_pointing     |   0.478 |   0.325 |   0.596 |  46 |
| rand_head_iou      |   0.071 |   0.049 |   0.098 |  46 |
| rand_head_pointing |   0.152 |   0.059 |   0.282 |  46 |
| rand_head_spearman | nan     | nan     | nan     |  46 |
| rand_full_iou      |   0.039 |   0.021 |   0.066 |  46 |
| rand_full_pointing |   0     |   0     |   0     |  46 |
| rand_full_spearman | nan     | nan     | nan     |  46 |

*predicted_positive_only*

| metric             |    mean |      lo |      hi |   n |
|:-------------------|--------:|--------:|--------:|----:|
| iou                |   0.217 |   0.142 |   0.291 |  41 |
| pointing           |   0.537 |   0.343 |   0.717 |  41 |
| energy             |   0.28  |   0.181 |   0.375 |  41 |
| iou>=0.1           |   0.61  |   0.428 |   0.773 |  41 |
| iou>=0.3           |   0.341 |   0.158 |   0.524 |  41 |
| iou>=0.5           |   0.049 |   0     |   0.114 |  41 |
| prior_iou          |   0.248 |   0.179 |   0.311 |  41 |
| prior_pointing     |   0.512 |   0.345 |   0.647 |  41 |
| rand_head_iou      |   0.075 |   0.049 |   0.104 |  41 |
| rand_head_pointing |   0.171 |   0.065 |   0.306 |  41 |
| rand_head_spearman |   0.008 |  -0.072 |   0.109 |  41 |
| rand_full_iou      |   0.029 |   0.014 |   0.049 |  41 |
| rand_full_pointing |   0     |   0     |   0     |  41 |
| rand_full_spearman | nan     | nan     | nan     |  41 |

Classes without NIH boxes (not scored): Consolidation, Edema

### Grad-CAM localization - `dn121_v2` (thr=0.70, dev=test_fraction, 46 pairs on 44 images)

*all_gt_boxes*

| metric             |    mean |      lo |      hi |   n |
|:-------------------|--------:|--------:|--------:|----:|
| iou                |   0.248 |   0.166 |   0.325 |  46 |
| pointing           |   0.478 |   0.309 |   0.628 |  46 |
| energy             |   0.248 |   0.17  |   0.323 |  46 |
| iou>=0.1           |   0.609 |   0.482 |   0.727 |  46 |
| iou>=0.3           |   0.413 |   0.224 |   0.586 |  46 |
| iou>=0.5           |   0.174 |   0.059 |   0.286 |  46 |
| prior_iou          |   0.238 |   0.166 |   0.299 |  46 |
| prior_pointing     |   0.478 |   0.325 |   0.596 |  46 |
| rand_head_iou      |   0.021 |   0.01  |   0.036 |  46 |
| rand_head_pointing |   0.022 |   0     |   0.079 |  46 |
| rand_head_spearman | nan     | nan     | nan     |  46 |
| rand_full_iou      |   0.01  |   0.003 |   0.019 |  46 |
| rand_full_pointing |   0     |   0     |   0     |  46 |
| rand_full_spearman | nan     | nan     | nan     |  46 |

*predicted_positive_only*

| metric             |    mean |      lo |      hi |   n |
|:-------------------|--------:|--------:|--------:|----:|
| iou                |   0.296 |   0.187 |   0.394 |  36 |
| pointing           |   0.583 |   0.371 |   0.772 |  36 |
| energy             |   0.287 |   0.19  |   0.385 |  36 |
| iou>=0.1           |   0.694 |   0.515 |   0.844 |  36 |
| iou>=0.3           |   0.5   |   0.25  |   0.718 |  36 |
| iou>=0.5           |   0.222 |   0.081 |   0.351 |  36 |
| prior_iou          |   0.272 |   0.183 |   0.349 |  36 |
| prior_pointing     |   0.556 |   0.379 |   0.707 |  36 |
| rand_head_iou      |   0.02  |   0.007 |   0.036 |  36 |
| rand_head_pointing |   0.028 |   0     |   0.094 |  36 |
| rand_head_spearman | nan     | nan     | nan     |  36 |
| rand_full_iou      |   0.006 |   0     |   0.016 |  36 |
| rand_full_pointing |   0     |   0     |   0     |  36 |
| rand_full_spearman | nan     | nan     | nan     |  36 |

Classes without NIH boxes (not scored): Consolidation, Edema
