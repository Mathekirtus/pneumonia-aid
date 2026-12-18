"""Unified inference contract between trained PyTorch checkpoints and Streamlit frontend (§1.3.3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image

from pneumo.data.transforms import InvalidImageError, build_transforms
from pneumo.inference.validate import validate_and_standardize_input
from pneumo.models.factory import build_model, get_gradcam_layer
from pneumo.utils import Timer


@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module
    meta: dict[str, Any]
    device: torch.device
    gradcam_layer: torch.nn.Module


def load_bundle(ckpt_path: str | Path, device: str = "auto") -> ModelBundle:
    """Load a weights_only=True checkpoint into an eval-mode ModelBundle."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    ckpt = torch.load(path, map_location=dev, weights_only=True)
    model_name = str(ckpt["model_name"])
    arch_kwargs = dict(ckpt["arch_kwargs"])
    model = build_model(model_name, **arch_kwargs)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    gradcam_layer = get_gradcam_layer(model, model_name)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return ModelBundle(model=model, meta=meta, device=dev, gradcam_layer=gradcam_layer)


def decide(prob_pneumonia: float, threshold: float, meta: dict[str, Any]) -> dict[str, Any]:
    """Compute binary verdict and operating mode from probability & threshold without re-running model."""
    thr = float(threshold)
    prob = float(prob_pneumonia)
    pred_label = "PNEUMONIA" if prob >= thr else "NORMAL"

    thresholds_meta = meta.get("thresholds", {})
    thr_bal = float(thresholds_meta.get("balanced", 0.50))
    thr_hs = float(thresholds_meta.get("high_sensitivity", 0.25))
    thr_hsp = float(thresholds_meta.get("high_specificity", 0.75))

    # When a strong model's balanced point already satisfies both constraints (thr_hs == thr_bal == thr_hsp),
    # keep the balanced point labeled "balanced" and use a ±0.05 band around it for slider mode feedback.
    eff_hs = thr_hs if thr_hs < thr_bal - 0.02 else max(0.05, thr_bal - 0.05)
    eff_hsp = thr_hsp if thr_hsp > thr_bal + 0.02 else min(0.95, thr_bal + 0.05)

    if abs(thr - thr_bal) < 1e-6:
        mode = "balanced"
    elif thr <= eff_hs + 0.02:
        mode = "high_sensitivity"
    elif thr >= eff_hsp - 0.02:
        mode = "high_specificity"
    else:
        mode = "balanced"

    return {
        "threshold": thr,
        "pred_label": pred_label,
        "mode": mode,
    }


def preprocess_for_inference(
    src: str | Path | bytes | Image.Image,
    input_size: int = 224,
    cache_size: int = 256,
) -> tuple[torch.Tensor, Image.Image, dict[str, Any], list[str]]:
    """Run exact D-16 validation + load_and_standardize(256) + eval_transform(224) pipeline."""
    orig_display_rgb, img_256_l, input_info, warnings_list = validate_and_standardize_input(
        src, cache_size=cache_size
    )
    eval_tf = build_transforms(train=False, augment=False, input_size=input_size)
    tensor = eval_tf(img_256_l)  # [3, 224, 224] float32
    return tensor, orig_display_rgb, input_info, warnings_list


def predict(
    image: Image.Image | bytes | str | Path,
    bundle: ModelBundle,
    threshold: float | None = None,
    with_cam: bool = True,
    cam_target: Literal["pneumonia", "pred"] = "pneumonia",
) -> dict[str, Any]:
    """Run validated preprocessing, real PyTorch inference, optional Grad-CAM, and threshold decision."""
    input_size = int(bundle.meta.get("input_size", [224, 224])[0])
    cuda_sync = bundle.device.type == "cuda"

    with Timer(cuda_sync=False) as t_pre:
        tensor, _orig_rgb, input_info, warnings_list = preprocess_for_inference(
            image, input_size=input_size, cache_size=256
        )
        batch = tensor.unsqueeze(0).to(bundle.device)

    actual_device = bundle.device.type
    with Timer(cuda_sync=cuda_sync) as t_inf:
        try:
            with torch.inference_mode():
                logits = bundle.model(batch)
        except RuntimeError:
            # Plan §5.3: fallback to CPU once on CUDA runtime error / OOM
            if bundle.device.type == "cuda":
                warnings_list.append("GPU 推理发生运行时异常，已自动回退至 CPU 完成推理。")
                cpu_model = bundle.model.to("cpu")
                with torch.inference_mode():
                    logits = cpu_model(batch.to("cpu"))
                actual_device = "cpu"
            else:
                raise
        probs_t = torch.softmax(logits.float(), dim=1)[0].cpu()

    p_norm = float(probs_t[0].item())
    p_pneu = float(probs_t[1].item())
    # Ensure exact sum to 1.0 within float precision
    total_p = p_norm + p_pneu
    if total_p > 0:
        p_norm /= total_p
        p_pneu /= total_p

    if threshold is None:
        threshold = float(bundle.meta.get("thresholds", {}).get("balanced", 0.5))
    decision = decide(p_pneu, threshold, bundle.meta)

    # Grad-CAM hook point (wired in task 2.5 when pneumo.explain.gradcam is added)
    cam = None
    overlay = None
    cam_roi_ratio = None
    gradcam_ms = 0.0
    if with_cam:
        try:
            from pneumo.explain.gradcam import compute_gradcam_for_bundle  # type: ignore[import-not-found]

            with Timer(cuda_sync=(actual_device == "cuda")) as t_cam:
                cam, overlay, cam_roi_ratio = compute_gradcam_for_bundle(
                    bundle=bundle,
                    batch=batch,
                    orig_rgb=_orig_rgb,
                    cam_target=cam_target,
                    pred_idx=1 if decision["pred_label"] == "PNEUMONIA" else 0,
                )
            gradcam_ms = t_cam.elapsed_ms
        except ImportError:
            gradcam_ms = 0.0

    total_ms = t_pre.elapsed_ms + t_inf.elapsed_ms + gradcam_ms
    return {
        "model_name": str(bundle.meta["model_name"]),
        "prob_pneumonia": p_pneu,
        "probs": {"NORMAL": p_norm, "PNEUMONIA": p_pneu},
        "threshold": decision["threshold"],
        "pred_label": decision["pred_label"],
        "mode": decision["mode"],
        "cam": cam,
        "overlay": overlay,
        "cam_roi_ratio": cam_roi_ratio,
        "latency_ms": {
            "preprocess": round(t_pre.elapsed_ms, 2),
            "inference": round(t_inf.elapsed_ms, 2),
            "gradcam": round(gradcam_ms, 2),
            "total": round(total_ms, 2),
        },
        "device": actual_device,
        "input_info": input_info,
        "warnings": warnings_list,
    }


__all__ = [
    "InvalidImageError",
    "ModelBundle",
    "decide",
    "load_bundle",
    "predict",
    "preprocess_for_inference",
]
