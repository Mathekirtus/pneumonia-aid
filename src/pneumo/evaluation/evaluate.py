"""Validation evaluation & checkpoint threshold write-back (strictly Val-only during dev, §4.6)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pneumo.config import REPO_ROOT, load_paths_config
from pneumo.data.dataset import ChestXrayCache, ChestXrayDataset
from pneumo.data.transforms import build_transforms
from pneumo.evaluation.metrics import compute_metrics
from pneumo.evaluation.thresholds import select_thresholds
from pneumo.models.factory import build_model
from pneumo.training.engine import sanitize_native


@torch.no_grad()
def predict_split(
    ckpt_path: str | Path,
    split: str,
    device: str = "auto",
    cache: ChestXrayCache | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run inference over a dataset split using a saved best.pt checkpoint."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)

    model = build_model(ckpt["model_name"], **ckpt["arch_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    cfg = ckpt["train_config"]
    input_size = int(ckpt["input_size"][0])
    splits_csv = REPO_ROOT / str(cfg["data"]["splits"])
    if cache is None:
        paths = load_paths_config()
        cache = ChestXrayCache(paths["cache_root"] / str(cfg["data"]["cache"]))

    eval_tf = build_transforms(train=False, augment=False, input_size=input_size)
    ds = ChestXrayDataset(split=split, transform=eval_tf, cache=cache, splits_csv=splits_csv)

    ckpt_split_sha1 = str(ckpt.get("split_file_sha1") or "").strip()
    if not ckpt_split_sha1:
        raise ValueError(
            "Checkpoint is missing required `split_file_sha1`; refusing to evaluate unverified checkpoint (P1-05/B3)."
        )
    if ckpt_split_sha1 != ds.splits_sha1:
        raise ValueError(
            f"Checkpoint/split SHA1 mismatch: ckpt={ckpt_split_sha1}, splits_csv={ds.splits_sha1}. "
            "Refusing to evaluate checkpoint against a different data split (P1-05)."
        )

    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=(dev.type == "cuda"))

    all_probs: list[np.ndarray] = []
    amp_enabled = dev.type == "cuda"
    for images, _ in loader:
        images = images.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        all_probs.append(probs)

    probs_arr = np.concatenate(all_probs, axis=0)
    pred_df = pd.DataFrame(
        {
            "image_id": ds.image_ids,
            "patient_key": ds.df["patient_key"].astype(str).tolist(),
            "subtype": ds.df["subtype"].astype(str).tolist(),
            "label_idx": ds.labels,
            "prob_pneumonia": probs_arr.astype(float),
        }
    )
    return pred_df, ckpt


def evaluate_val_run(
    run_dir: str | Path,
    update_checkpoint: bool = False,
    cache: ChestXrayCache | None = None,
) -> dict[str, Any]:
    """Evaluate best.pt on Val split, select 3 Val thresholds, save metrics_val.json.

    Defaults to read-only checkpoint (`update_checkpoint=False`) so re-evaluating a frozen
    checkpoint never silently mutates `best.pt` thresholds (P2-02).
    """
    rdir = Path(run_dir)
    ckpt_path = rdir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Fail fast BEFORE writing predictions_val.csv / metrics_val.json if update is forbidden (B2/P2-02)
    if update_checkpoint and (rdir / "metrics_test.json").exists():
        raise RuntimeError(
            f"Refusing to mutate checkpoint thresholds for already Test-evaluated run: {rdir.name} (P2-02)."
        )

    pred_df, ckpt = predict_split(ckpt_path, split="val", cache=cache)
    pred_df.to_csv(rdir / "predictions_val.csv", index=False, encoding="utf-8", lineterminator="\n")

    y_val = pred_df["label_idx"].to_numpy()
    p_val = pred_df["prob_pneumonia"].to_numpy()
    thresholds = select_thresholds(y_val, p_val)

    metrics_bal = compute_metrics(y_val, p_val, threshold=thresholds["balanced"])
    metrics_hs = compute_metrics(y_val, p_val, threshold=thresholds["high_sensitivity"])
    metrics_hsp = compute_metrics(y_val, p_val, threshold=thresholds["high_specificity"])
    metrics_05 = compute_metrics(y_val, p_val, threshold=0.5)

    result = sanitize_native(
        {
            "run_id": rdir.name,
            "split": "val",
            "thresholds": thresholds,
            "at_balanced": metrics_bal,
            "at_high_sensitivity": metrics_hs,
            "at_high_specificity": metrics_hsp,
            "at_0.5": metrics_05,
        }
    )
    (rdir / "metrics_val.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    if update_checkpoint:
        ckpt_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ckpt_cpu["thresholds"] = sanitize_native(thresholds)
        tmp_ckpt = ckpt_path.with_name(f".{ckpt_path.name}.{id(ckpt_cpu)}.tmp")
        torch.save(ckpt_cpu, tmp_ckpt)
        tmp_ckpt.replace(ckpt_path)

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a run's best.pt on Val (read-only checkpoint by default).")
    parser.add_argument("--run-dir", required=True, help="Path to run directory under outputs/runs/.")
    parser.add_argument(
        "--update-ckpt",
        action="store_true",
        help="Explicitly write recomputed Val thresholds back to best.pt (blocked if metrics_test.json exists).",
    )
    args = parser.parse_args()

    res = evaluate_val_run(args.run_dir, update_checkpoint=args.update_ckpt)
    print(f"=== VAL EVAL: {res['run_id']} ===")
    print("Thresholds (Val):", res["thresholds"])
    bal = res["at_balanced"]
    hs = res["at_high_sensitivity"]
    print(
        f"  @balanced ({bal['threshold']:.4f}): AUC={bal['roc_auc']:.4f} PR-AUC={bal['pr_auc']:.4f} "
        f"Recall={bal['recall']:.4f} Spec={bal['specificity']:.4f} F1={bal['f1']:.4f} Acc={bal['accuracy']:.4f}"
    )
    print(
        f"  @high_sens ({hs['threshold']:.4f}): Recall={hs['recall']:.4f} Spec={hs['specificity']:.4f} "
        f"FN={hs['fn']} FP={hs['fp']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
