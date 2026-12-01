import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from synth import make_chexpert, make_nih  # noqa: E402

from cxr.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    base = tmp_path_factory.mktemp("ws")
    nih = make_nih(base / "nih")
    chx = make_chexpert(base / "CheXpert-v1.0-small")
    cfg = load_config(None, [
        f"paths.nih_root={nih}", f"paths.chexpert_root={chx}", f"paths.work_dir={base / 'work'}",
        "data.image_size=64", "model.pretrained=false", "data.num_workers=0", "data.val_fraction=0.2",
        "train.batch_size=16", "train.head_epochs=1", "train.finetune_epochs=2", "train.amp=false",
        "eval.n_bootstrap=20", "eval.batch_size=32", "gradcam.min_dev_images=5", "gradcam.n_examples=4",
        "external.chexpert_csvs=[valid.csv]",
    ])
    return cfg
