import numpy as np
import pytest
import torch

from cxr.explain.gradcam import GradCAM, randomized_copy
from cxr.models.factory import CXRNet, set_backbone_trainable, set_train_mode


@pytest.mark.parametrize("bb,size", [("densenet121", 64), ("efficientnet_b0", 64), ("convnext_tiny", 64),
                                     ("vit_b_16", 224)])
def test_forward_gradcam_and_randomization(bb, size):
    torch.manual_seed(0)
    m = CXRNet(bb, 7, pretrained=False).eval()
    x = torch.randn(2, 3, size, size)
    assert m(x).shape == (2, 7)
    probs, cams = GradCAM(m)(x, [0, 3])
    assert probs.shape == (2, 7) and cams.shape[:2] == (2, 2) and cams.ndim == 4
    assert np.isfinite(cams).all() and cams.max() > 0
    for level in ("head", "full"):
        r = randomized_copy(m, level)
        assert not torch.allclose(r(x), m(x))
    # original untouched by randomisation
    assert torch.allclose(m(x), m.forward_head(m.forward_features(x)))


def test_freeze_semantics():
    m = CXRNet("densenet121", 7, pretrained=False)
    set_backbone_trainable(m, False)
    assert all(p.requires_grad for p in m.fc.parameters())
    assert not any(p.requires_grad for p in m.features.parameters())
    set_train_mode(m, backbone_frozen=True)
    assert m.fc.training and not m.features.training  # BN stats frozen with the backbone
    set_backbone_trainable(m, True)
    assert all(p.requires_grad for p in m.parameters())
