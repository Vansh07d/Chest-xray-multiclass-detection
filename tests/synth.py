"""Synthetic NIH-like and CheXpert-like datasets for fast, offline tests."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASSES = ["Atelectasis", "Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax", "Consolidation", "Edema"]
EXTRA = ["Nodule", "Mass"]
SZ = 128


def _img(rng, labels):
    im = (rng.rand(SZ, SZ) * 60 + 40).astype(np.uint8)
    for i, c in enumerate(labels):
        x, y = 10 + 14 * (i % 7), 20 + 10 * (i % 5)
        cv2.circle(im, (x + 10, y + 10), 9, 200, -1)
    return im


def make_nih(root: Path, n_patients=160, seed=0) -> Path:
    rng = np.random.RandomState(seed)
    (root / "images_001" / "images").mkdir(parents=True, exist_ok=True)
    rows, boxes = [], []
    for p in range(1, n_patients + 1):
        for k in range(rng.randint(1, 4)):
            labs = [c for c in CLASSES + EXTRA if rng.rand() < 0.18]
            name = f"{p:08d}_{k:03d}.png"
            cv2.imwrite(str(root / "images_001" / "images" / name), _img(rng, labs))
            rows.append({"Image Index": name, "Finding Labels": "|".join(labs) if labs else "No Finding",
                         "Follow-up #": k, "Patient ID": p, "Patient Age": int(rng.randint(20, 80)),
                         "Patient Gender": rng.choice(["M", "F"]), "View Position": rng.choice(["PA", "AP"]),
                         "OriginalImage[Width": 2500, "Height]": 2048, "OriginalImagePixelSpacing[x": 0.14,
                         "y]": 0.14, "Unnamed: 11": np.nan})
            for c in labs:
                if c in ("Atelectasis", "Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax") and rng.rand() < 0.8:
                    boxes.append([name, c, 20 + 10 * rng.rand(), 30 + 10 * rng.rand(), 50 + 10 * rng.rand(),
                                  40 + 10 * rng.rand(), "", "", ""])
    df = pd.DataFrame(rows)
    df.to_csv(root / "Data_Entry_2017.csv", index=False)
    pats = df["Patient ID"].unique()
    test_p = set(pats[: n_patients // 4])
    te = df[df["Patient ID"].isin(test_p)]["Image Index"]
    tv = df[~df["Patient ID"].isin(test_p)]["Image Index"]
    (root / "test_list.txt").write_text("\n".join(te))
    (root / "train_val_list.txt").write_text("\n".join(tv))
    with open(root / "BBox_List_2017.csv", "w") as f:
        f.write("Image Index,Finding Label,Bbox [x,y,w,h],,,\n")
        for b in boxes:
            f.write(",".join(str(v) for v in b) + "\n")
    return root


def make_chexpert(root: Path, n_patients=60, seed=1) -> Path:
    rng = np.random.RandomState(seed)
    root.mkdir(parents=True, exist_ok=True)
    cols = ["Atelectasis", "Cardiomegaly", "Pleural Effusion", "Pneumonia", "Pneumothorax", "Consolidation", "Edema"]
    rows = []
    for p in range(1, n_patients + 1):
        for s in (1, 2):
            rel = f"{root.name}/valid/patient{p:05d}/study{s}/view1_frontal.jpg"
            path = root.parent / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), _img(rng, []))
            r = {"Path": rel, "Sex": "Male", "Age": 50, "Frontal/Lateral": "Frontal", "AP/PA": "AP"}
            for c in cols:
                r[c] = rng.choice([np.nan, 0.0, 1.0, -1.0], p=[0.5, 0.25, 0.2, 0.05])
            rows.append(r)
    pd.DataFrame(rows).to_csv(root / "valid.csv", index=False)
    return root
