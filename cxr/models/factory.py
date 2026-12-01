"""Backbones with a uniform split: forward_features -> feature map, forward_head -> logits.

That split makes Grad-CAM architecture-agnostic (no hooks): we differentiate logits w.r.t. the feature map.
For ViT the split is placed *before* the last encoder block, because the head only reads the class
token of the last block (patch-token gradients there would be exactly zero).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

BACKBONES = ("densenet121", "efficientnet_b0", "convnext_tiny", "vit_b_16")


class CXRNet(nn.Module):
    def __init__(self, backbone: str, num_classes: int, pretrained: bool = True, dropout: float = 0.0):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone {backbone}")
        self.backbone_name = backbone
        self.num_classes = num_classes
        drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if backbone == "densenet121":
            m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = m.features
            self.pool_head = nn.Sequential(nn.ReLU(inplace=False), nn.AdaptiveAvgPool2d(1), nn.Flatten(1), drop)
            self.fc = nn.Linear(m.classifier.in_features, num_classes)
        elif backbone == "efficientnet_b0":
            m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = m.features
            self.pool_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), drop)
            self.fc = nn.Linear(m.classifier[1].in_features, num_classes)
        elif backbone == "convnext_tiny":
            m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = m.features
            # keep torchvision's LayerNorm2d + Flatten, replace only the final Linear
            self.pool_head = nn.Sequential(m.avgpool, m.classifier[0], m.classifier[1], drop)
            self.fc = nn.Linear(m.classifier[2].in_features, num_classes)
        else:  # vit_b_16
            m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
            self.vit = m
            self.drop = drop
            self.fc = nn.Linear(m.heads.head.in_features, num_classes)
            m.heads = nn.Identity()
        self._init_fc()

    def _init_fc(self):
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    # ---- API ---------------------------------------------------------------------------------------
    @property
    def backbone_modules(self) -> nn.ModuleList:
        """Everything except the final linear layer (frozen in stage 1)."""
        mods = [m for n, m in self.named_children() if n != "fc"]
        return nn.ModuleList(mods)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name != "vit_b_16":
            return self.features(x)
        v = self.vit
        x = v._process_input(x)
        n = x.shape[0]
        x = torch.cat([v.class_token.expand(n, -1, -1), x], dim=1)
        x = v.encoder.dropout(x + v.encoder.pos_embedding)
        for layer in v.encoder.layers[:-1]:
            x = layer(x)
        return x  # tokens (B, 1+N, D) entering the last block

    def forward_head(self, f: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "vit_b_16":
            v = self.vit
            x = v.encoder.ln(v.encoder.layers[-1](f))[:, 0]
            return self.fc(self.drop(x))
        return self.fc(self.pool_head(f))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


def build_model(cfg) -> CXRNet:
    return CXRNet(cfg.model.backbone, cfg.num_classes, cfg.model.pretrained, cfg.model.dropout)


def set_backbone_trainable(model: CXRNet, trainable: bool) -> None:
    for m in model.backbone_modules:
        for p in m.parameters():
            p.requires_grad = trainable
    if model.backbone_name == "vit_b_16":  # raw parameters on the ViT root
        for n, p in model.vit.named_parameters(recurse=False):
            p.requires_grad = trainable
    for p in model.fc.parameters():
        p.requires_grad = True


def set_train_mode(model: CXRNet, backbone_frozen: bool) -> None:
    """Frozen backbone stays in eval mode so BatchNorm running statistics are not updated."""
    model.train()
    if backbone_frozen:
        for m in model.backbone_modules:
            m.eval()


def count_parameters(model: nn.Module) -> dict:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": tot, "trainable": tr}
