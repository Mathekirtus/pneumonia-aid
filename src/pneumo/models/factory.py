"""Unified model factory, Grad-CAM target layer lookup, param counts, and differential LR groups."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchvision import models

from pneumo.models.simple_cnn import SimpleCNN

SUPPORTED_MODELS = ("simple_cnn", "resnet18", "mobilenet_v2")


def build_model(
    name: str,
    num_classes: int = 2,
    pretrained: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Build one of the supported models with a unified [B, 3, 224, 224] -> [B, num_classes] head."""
    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout)

    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported model name: {name!r}. Choose from {SUPPORTED_MODELS}")


def get_gradcam_layer_name(name: str) -> str:
    """Return canonical Grad-CAM target layer identifier stored in Checkpoint meta."""
    mapping = {
        "simple_cnn": "block4_relu",
        "resnet18": "layer4",
        "mobilenet_v2": "features[-1]",
    }
    if name not in mapping:
        raise ValueError(f"Unsupported model name for Grad-CAM: {name!r}")
    return mapping[name]


def get_gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    """Return the target nn.Module for Grad-CAM feature/gradient hooking (plan v1.1 §4.5)."""
    if name == "simple_cnn":
        return model.block4_relu
    if name == "resnet18":
        return model.layer4
    if name == "mobilenet_v2":
        return model.features[-1]
    raise ValueError(f"Unsupported model name for Grad-CAM: {name!r}")


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Return total (or trainable-only) parameter count."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_param_groups(
    model: nn.Module,
    name: str,
    lr: float,
    backbone_lr_mult: float = 0.1,
    pretrained: bool = False,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups with differential LR for pretrained backbones (D-11)."""
    if not pretrained or name == "simple_cnn":
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]

    if name == "resnet18":
        head_params = list(model.fc.parameters())
    elif name == "mobilenet_v2":
        head_params = list(model.classifier.parameters())
    else:
        raise ValueError(f"Unsupported pretrained model: {name!r}")

    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return [
        {"params": backbone_params, "lr": lr * backbone_lr_mult},
        {"params": [p for p in head_params if p.requires_grad], "lr": lr},
    ]
