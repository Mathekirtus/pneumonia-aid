"""CLI training entry point: `python -m pneumo.training.train --config <yaml> --seed <int>`."""

from __future__ import annotations

import os
import warnings

# Set deterministic cuBLAS workspace before CUDA initialization (plan v1.1 §4.2)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings(
    "ignore",
    message=".*adaptive_avg_pool2d_backward_cuda.*",
    category=UserWarning,
)

import argparse
import csv
import logging
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from pneumo.config import REPO_ROOT, load_paths_config, load_yaml_config
from pneumo.data.dataset import ChestXrayCache, ChestXrayDataset
from pneumo.data.transforms import build_transforms
from pneumo.evaluation.metrics import compute_metrics
from pneumo.evaluation.thresholds import select_thresholds
from pneumo.models.factory import build_model, count_params
from pneumo.training.early_stop import EarlyStopping
from pneumo.training.engine import (
    build_checkpoint_dict,
    build_optimizer,
    build_scheduler,
    evaluate_loader,
    sanitize_native,
    train_one_epoch,
)
from pneumo.utils import get_git_commit, seed_everything

HISTORY_FIELDS = [
    "epoch",
    "lr",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "val_roc_auc",
    "val_pr_auc",
    "val_recall_at_0.5",
    "epoch_time_s",
    "gpu_mem_peak_mb",
]


def _atomic_torch_save(obj: Any, dst: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_history(rows: list[dict[str, Any]], dst: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _setup_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger(f"pneumo.train.{log_file.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def run_training(
    config_path: str | Path,
    seed: int | None = None,
    smoke: bool = False,
) -> Path:
    cfg = load_yaml_config(config_path)
    run_seed = int(seed if seed is not None else cfg.get("seed", 42))
    cfg["seed"] = run_seed

    if smoke:
        cfg["train"]["max_epochs"] = 2

    deterministic = bool(cfg["train"].get("deterministic", True))
    seed_everything(run_seed, deterministic=deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_id = str(cfg.get("exp_id", "exp"))
    model_name = str(cfg["model"]["name"])
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    prefix = "smoke_" if smoke else ""
    run_id = f"{prefix}{exp_id}_{model_name}_s{run_seed}_{ts}"

    out_root = REPO_ROOT / str(cfg["log"].get("out_dir", "outputs/runs"))
    out_root.mkdir(parents=True, exist_ok=True)
    # Create exclusive run_dir so concurrent same-second launches never collide (P3-04)
    run_dir = out_root / run_id
    try:
        run_dir.mkdir(parents=False, exist_ok=False)
    except FileExistsError:
        run_dir = Path(tempfile.mkdtemp(prefix=f"{run_id}_", dir=str(out_root)))
        run_id = run_dir.name

    logger = _setup_logger(run_dir / "train.log")
    git_commit = get_git_commit(REPO_ROOT)

    # Save resolved config
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(sanitize_native(cfg), f, sort_keys=False, allow_unicode=True)

    # Load shared cache once & apply configured TORCH_HOME before pretrained weight download (P3-02)
    paths = load_paths_config()
    if "torch_home" in paths:
        os.environ.setdefault("TORCH_HOME", str(paths["torch_home"]))
        torch.hub.set_dir(str(paths["torch_home"]))
    cache_path = paths["cache_root"] / str(cfg["data"]["cache"])
    splits_csv = REPO_ROOT / str(cfg["data"]["splits"])
    input_size = int(cfg["data"].get("input_size", 224))
    augment = bool(cfg.get("augment", False))
    max_samples = 64 if smoke else None

    cache = ChestXrayCache(cache_path)
    train_tf = build_transforms(train=True, augment=augment, input_size=input_size)
    eval_tf = build_transforms(train=False, augment=False, input_size=input_size)

    train_ds = ChestXrayDataset(
        "train", transform=train_tf, cache=cache, splits_csv=splits_csv, max_samples=max_samples
    )
    val_ds = ChestXrayDataset(
        "val", transform=eval_tf, cache=cache, splits_csv=splits_csv, max_samples=max_samples
    )

    batch_size = int(cfg["data"].get("batch_size", 32))
    num_workers = int(cfg["data"].get("num_workers", 0))
    g = torch.Generator()
    g.manual_seed(run_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Loss (D-08: class weights strictly from train split)
    class_weight_mode = cfg["loss"].get("class_weight", None)
    if class_weight_mode == "balanced":
        weights = train_ds.compute_balanced_class_weights().to(device)
        logger.info("Using balanced class weights (NORMAL, PNEUMONIA): %s", weights.tolist())
        criterion = nn.CrossEntropyLoss(weight=weights)
    elif class_weight_mode is None:
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported class_weight mode: {class_weight_mode!r}")

    # Model, optimizer, scheduler
    model = build_model(
        name=model_name,
        num_classes=2,
        pretrained=bool(cfg["model"].get("pretrained", False)),
        dropout=float(cfg["model"].get("dropout", 0.3)),
    ).to(device)
    n_params = count_params(model)
    logger.info(
        "Run %s | model=%s (%.2fM params) | device=%s | train=%d | val=%d | smoke=%s",
        run_id,
        model_name,
        n_params / 1e6,
        device,
        len(train_ds),
        len(val_ds),
        smoke,
    )

    optimizer = build_optimizer(model, cfg)
    max_epochs = int(cfg["train"]["max_epochs"])
    sched_cfg = cfg["sched"]
    scheduler = build_scheduler(
        optimizer=optimizer,
        max_epochs=max_epochs,
        warmup_epochs=int(sched_cfg.get("warmup_epochs", 1)),
        warmup_start_factor=float(sched_cfg.get("warmup_start_factor", 0.1)),
        eta_min=float(sched_cfg.get("eta_min", 0.0)),
    )

    es_cfg = cfg["train"]["early_stop"]
    early_stop = EarlyStopping(
        patience=int(es_cfg.get("patience", 6)),
        min_delta=float(es_cfg.get("min_delta", 1e-4)),
        mode=str(es_cfg.get("mode", "max")),
    )
    monitor_key = str(es_cfg.get("monitor", "val_roc_auc"))
    use_bf16 = str(cfg["train"].get("amp", "bf16")).lower() == "bf16"
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))

    history_rows: list[dict[str, Any]] = []
    best_val_info: dict[str, Any] = {}
    best_val_probs = None
    best_val_labels = None

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        cur_lr = float(optimizer.param_groups[-1]["lr"])
        tr_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, use_bf16=use_bf16, grad_clip=grad_clip
        )
        va_metrics, y_val, p_val = evaluate_loader(
            model, val_loader, criterion, device, use_bf16=use_bf16
        )
        scheduler.step()

        elapsed_s = time.perf_counter() - t0
        peak_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else 0.0
        )

        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 8),
            "train_loss": round(tr_metrics["train_loss"], 6),
            "train_acc": round(tr_metrics["train_acc"], 6),
            "val_loss": round(va_metrics["val_loss"], 6),
            "val_acc": round(va_metrics["val_acc"], 6),
            "val_roc_auc": round(va_metrics["val_roc_auc"], 6),
            "val_pr_auc": round(va_metrics["val_pr_auc"], 6),
            "val_recall_at_0.5": round(va_metrics["val_recall_at_0.5"], 6),
            "epoch_time_s": round(elapsed_s, 2),
            "gpu_mem_peak_mb": round(peak_mb, 1),
        }
        history_rows.append(row)

        logger.info(
            "Epoch %02d/%02d | lr=%.2e | tr_loss=%.4f tr_acc=%.4f | "
            "val_loss=%.4f val_auc=%.4f val_pr=%.4f | %.2fs | %.0fMB",
            epoch,
            max_epochs,
            cur_lr,
            tr_metrics["train_loss"],
            tr_metrics["train_acc"],
            va_metrics["val_loss"],
            va_metrics["val_roc_auc"],
            va_metrics["val_pr_auc"],
            elapsed_s,
            peak_mb,
        )

        is_best, should_stop = early_stop.step(va_metrics[monitor_key], epoch)
        if is_best:
            best_val_info = {
                "epoch": epoch,
                "roc_auc": float(va_metrics["val_roc_auc"]),
                "pr_auc": float(va_metrics["val_pr_auc"]),
                "loss": float(va_metrics["val_loss"]),
            }
            best_val_probs = p_val
            best_val_labels = y_val
            ckpt = build_checkpoint_dict(
                model=model,
                cfg=cfg,
                best_val=best_val_info,
                seed=run_seed,
                split_file_sha1=train_ds.splits_sha1,
                git_commit=git_commit,
            )
            _atomic_torch_save(ckpt, run_dir / "best.pt")

        # Always persist history atomically after each epoch (P3-04)
        _atomic_write_history(history_rows, run_dir / "history.csv")

        if should_stop:
            logger.info(
                "Early stopping at epoch %d (best %s=%.4f at epoch %d)",
                epoch,
                monitor_key,
                early_stop.best_value,
                early_stop.best_epoch,
            )
            break

    # Save last.pt atomically and best val predictions
    last_ckpt = build_checkpoint_dict(
        model=model,
        cfg=cfg,
        best_val=best_val_info,
        seed=run_seed,
        split_file_sha1=train_ds.splits_sha1,
        git_commit=git_commit,
    )
    _atomic_torch_save(last_ckpt, run_dir / "last.pt")

    if best_val_probs is not None and best_val_labels is not None:
        pd.DataFrame(
            {
                "image_id": val_ds.image_ids,
                "label_idx": best_val_labels.astype(int),
                "prob_pneumonia": best_val_probs.astype(float),
            }
        ).to_csv(run_dir / "val_predictions.csv", index=False, encoding="utf-8", lineterminator="\n")

        # Select 3 operating thresholds strictly on Val (D-09) and write into best.pt & metrics_val.json
        import json

        val_thresholds = select_thresholds(best_val_labels, best_val_probs)
        best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        best_ckpt["thresholds"] = sanitize_native(val_thresholds)
        _atomic_torch_save(best_ckpt, run_dir / "best.pt")

        metrics_val = sanitize_native(
            {
                "run_id": run_dir.name,
                "split": "val",
                "thresholds": val_thresholds,
                "at_balanced": compute_metrics(best_val_labels, best_val_probs, val_thresholds["balanced"]),
                "at_high_sensitivity": compute_metrics(
                    best_val_labels, best_val_probs, val_thresholds["high_sensitivity"]
                ),
                "at_high_specificity": compute_metrics(
                    best_val_labels, best_val_probs, val_thresholds["high_specificity"]
                ),
                "at_0.5": compute_metrics(best_val_labels, best_val_probs, 0.5),
            }
        )
        (run_dir / "metrics_val.json").write_text(
            json.dumps(metrics_val, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Val thresholds saved to best.pt: %s", val_thresholds)

    logger.info("Training finished. Best val_roc_auc=%.4f at epoch %d -> %s", best_val_info["roc_auc"], best_val_info["epoch"], run_dir)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Pneumonia-Aid model from YAML config.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--smoke", action="store_true", help="2-epoch 64-sample smoke run.")
    args = parser.parse_args()

    run_training(config_path=args.config, seed=args.seed, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
