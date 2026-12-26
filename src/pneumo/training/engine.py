"""Training & validation epoch engine, scheduler builder, and weights_only-safe checkpointing."""

from __future__ import annotations

import warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from pneumo.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from pneumo.models.factory import get_gradcam_layer_name, get_param_groups

warnings.filterwarnings(
    "ignore",
    message=".*adaptive_avg_pool2d_backward_cuda.*",
    category=UserWarning,
)


def sanitize_native(obj: Any) -> Any:
    """Recursively convert numpy/Path objects into pure Python primitives for weights_only=True.

    Note: np.float64 is a subclass of Python float, so check numpy types BEFORE built-in types!
    """
    if obj is None:
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if type(obj) in (bool, int, float, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_native(v) for v in obj]
    return str(obj)


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> AdamW:
    optim_cfg = cfg["optim"]
    model_cfg = cfg["model"]
    param_groups = get_param_groups(
        model=model,
        name=str(model_cfg["name"]),
        lr=float(optim_cfg["lr"]),
        backbone_lr_mult=float(optim_cfg.get("backbone_lr_mult", 0.1)),
        pretrained=bool(model_cfg.get("pretrained", False)),
    )
    return AdamW(param_groups, weight_decay=float(optim_cfg.get("weight_decay", 1e-4)))


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    max_epochs: int,
    warmup_epochs: int = 1,
    warmup_start_factor: float = 0.1,
    eta_min: float = 0.0,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build warmup + cosine schedule with cosine T_max = max_epochs - warmup_epochs (v1.1 §4.2)."""
    if warmup_epochs <= 0 or max_epochs <= warmup_epochs:
        return CosineAnnealingLR(optimizer, T_max=max(max_epochs, 1), eta_min=eta_min)

    warmup = LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(max_epochs - warmup_epochs, 1),
        eta_min=eta_min,
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def _batch_loss_weight(criterion: nn.Module, labels: torch.Tensor) -> float:
    """Return exact denominator used by weighted CrossEntropyLoss(reduction='mean') (P2-06)."""
    weight = getattr(criterion, "weight", None)
    if isinstance(weight, torch.Tensor):
        return float(weight[labels].sum().item())
    return float(labels.size(0))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_bf16: bool = True,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    model.train()
    total_loss_num = 0.0
    total_loss_den = 0.0
    correct = 0
    total = 0

    amp_enabled = use_bf16 and device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=False)
        labels = labels.to(device, non_blocking=False)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        bs = labels.size(0)
        w_den = _batch_loss_weight(criterion, labels)
        total_loss_num += float(loss.item()) * w_den
        total_loss_den += w_den
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += bs

    return {
        "train_loss": total_loss_num / max(total_loss_den, 1e-12),
        "train_acc": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_bf16: bool = True,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run validation forward pass and return (metrics_dict, y_true, probs_pneumonia)."""
    model.eval()
    total_loss_num = 0.0
    total_loss_den = 0.0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    amp_enabled = use_bf16 and device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=False)
        labels_dev = labels.to(device, non_blocking=False)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels_dev)

        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        w_den = _batch_loss_weight(criterion, labels_dev)
        total_loss_num += float(loss.item()) * w_den
        total_loss_den += w_den
        all_labels.append(labels.numpy())
        all_probs.append(probs)

    y_true = np.concatenate(all_labels, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = float((y_pred == y_true).mean())
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
        rec_05 = float(recall_score(y_true, y_pred, zero_division=0))
    else:
        roc_auc = 0.5
        pr_auc = float(y_true.mean())
        rec_05 = 0.0

    metrics = {
        "val_loss": total_loss_num / max(total_loss_den, 1e-12),
        "val_acc": acc,
        "val_roc_auc": roc_auc,
        "val_pr_auc": pr_auc,
        "val_recall_at_0.5": rec_05,
    }
    return metrics, y_true, y_prob


def build_checkpoint_dict(
    model: nn.Module,
    cfg: dict[str, Any],
    best_val: dict[str, Any],
    seed: int,
    split_file_sha1: str,
    git_commit: str,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble checkpoint conforming strictly to docs/interfaces.md §3 (weights_only=True safe)."""
    model_name = str(cfg["model"]["name"])
    input_size = int(cfg["data"].get("input_size", 224))
    dropout = float(cfg["model"].get("dropout", 0.3))
    tz_cn = timezone(timedelta(hours=8))

    default_thresholds = {
        "balanced": 0.5,
        "high_sensitivity": 0.25,
        "high_specificity": 0.75,
        "constraint_met": {"high_sensitivity": False, "high_specificity": False},
    }

    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    meta = sanitize_native(
        {
            "format_version": "1.0",
            "model_name": model_name,
            "arch_kwargs": {"num_classes": 2, "dropout": dropout},
            "class_names": ["NORMAL", "PNEUMONIA"],
            "positive_index": 1,
            "input_size": [input_size, input_size],
            "in_channels": 3,
            "normalize": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "preprocess": (
                "load_and_standardize(exif, 16bit->minmax uint8, L, resize256) "
                "-> eval: resize224 -> 3ch -> normalize"
            ),
            "gradcam_layer": get_gradcam_layer_name(model_name),
            "thresholds": thresholds if thresholds is not None else default_thresholds,
            "best_val": best_val,
            "train_config": cfg,
            "seed": int(seed),
            "split_file_sha1": str(split_file_sha1),
            "git_commit": str(git_commit),
            "torch_version": str(torch.__version__),
            "created_at": datetime.now(tz_cn).isoformat(timespec="seconds"),
        }
    )
    meta["state_dict"] = cpu_state
    return meta
