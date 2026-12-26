"""Unified inference contract between trained PyTorch checkpoints and Streamlit frontend (§1.3.3, v1.0.1)."""

from __future__ import annotations

import hashlib
import io
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image

from pneumo.data.transforms import InvalidImageError, build_transforms
from pneumo.inference.validate import validate_and_standardize_input
from pneumo.models.factory import build_model, get_gradcam_layer
from pneumo.utils import Timer


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _is_recoverable_cuda_error(exc: RuntimeError) -> bool:
    """Only fall back to CPU on CUDA OOM / runtime device errors, never mask logic bugs (P1-01)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    cuda_tokens = ("cuda", "cudnn", "cublas", "out of memory", "device-side assert")
    return any(tok in msg for tok in cuda_tokens)


@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module
    meta: dict[str, Any]
    device: torch.device
    gradcam_layer: torch.nn.Module
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    ckpt_path: Path | None = None
    ckpt_sha256: str = ""


def _safe_cuda_empty_cache() -> None:
    """Clear CUDA cache defensively so a broken CUDA context cannot abort CPU fallback (B6)."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _build_cpu_fallback_bundle(bundle: ModelBundle) -> ModelBundle:
    """Create an isolated CPU ModelBundle copy without mutating the shared cached GPU bundle (P1-01/B6).

    Falls back to reloading from `bundle.ckpt_path` on CPU if the GPU CUDA context is broken,
    verifying SHA256 against `bundle.ckpt_sha256` before accepting reloaded weights.
    """
    model_name = str(bundle.meta["model_name"])
    arch_kwargs = dict(bundle.meta["arch_kwargs"])
    cpu_dev = torch.device("cpu")
    cpu_model = build_model(model_name, **arch_kwargs)
    try:
        cpu_state = {k: v.detach().cpu() for k, v in bundle.model.state_dict().items()}
    except RuntimeError:
        if bundle.ckpt_path is not None and bundle.ckpt_path.exists():
            raw_bytes = bundle.ckpt_path.read_bytes()
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if bundle.ckpt_sha256 and actual_sha != bundle.ckpt_sha256:
                raise RuntimeError(
                    f"CPU fallback reload aborted: checkpoint SHA256 changed on disk "
                    f"({actual_sha[:12]} != {bundle.ckpt_sha256[:12]})."
                )
            ckpt = torch.load(io.BytesIO(raw_bytes), map_location=cpu_dev, weights_only=True)
            cpu_state = ckpt["state_dict"]
        else:
            raise
    cpu_model.load_state_dict(cpu_state)
    cpu_model.to(cpu_dev).eval()
    return ModelBundle(
        model=cpu_model,
        meta=bundle.meta,
        device=cpu_dev,
        gradcam_layer=get_gradcam_layer(cpu_model, model_name),
        ckpt_path=bundle.ckpt_path,
        ckpt_sha256=bundle.ckpt_sha256,
    )


def load_bundle(ckpt_path: str | Path, device: str = "auto") -> ModelBundle:
    """Load a weights_only=True checkpoint from a single atomic file read (no SHA256/load TOCTOU)."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    raw_bytes = path.read_bytes()
    ckpt_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    ckpt = torch.load(io.BytesIO(raw_bytes), map_location=dev, weights_only=True)
    model_name = str(ckpt["model_name"])
    arch_kwargs = dict(ckpt["arch_kwargs"])
    model = build_model(model_name, **arch_kwargs)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    gradcam_layer = get_gradcam_layer(model, model_name)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return ModelBundle(
        model=model,
        meta=meta,
        device=dev,
        gradcam_layer=gradcam_layer,
        ckpt_path=path.resolve(),
        ckpt_sha256=ckpt_sha256,
    )


def decide(prob_pneumonia: float, threshold: float, meta: dict[str, Any]) -> dict[str, Any]:
    """Compute binary verdict and operating mode from probability & threshold without re-running model."""
    thr = float(threshold)
    prob = float(prob_pneumonia)
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(f"Invalid non-finite or out-of-range probability: {prob!r}")
    if not math.isfinite(thr) or not (0.0 <= thr <= 1.0):
        raise ValueError(f"Invalid non-finite or out-of-range threshold: {thr!r}")

    pred_label = "PNEUMONIA" if prob >= thr else "NORMAL"

    thresholds_meta = meta.get("thresholds", {})
    thr_bal = float(thresholds_meta.get("balanced", 0.50))
    thr_hs = float(thresholds_meta.get("high_sensitivity", 0.25))
    thr_hsp = float(thresholds_meta.get("high_specificity", 0.75))

    eff_hs = thr_hs if thr_hs < thr_bal - 0.02 else max(0.01, thr_bal - 0.05)
    eff_hsp = thr_hsp if thr_hsp > thr_bal + 0.02 else min(0.99, thr_bal + 0.05)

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
    src: str | Path | bytes | bytearray | Image.Image,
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


def _forward_with_fallback(
    tensor: torch.Tensor,
    bundle: ModelBundle,
    warnings_list: list[str],
) -> tuple[torch.Tensor, ModelBundle, torch.Tensor]:
    """Run locked forward pass; on recoverable CUDA error, fall back to an isolated CPU bundle."""
    with bundle.lock:
        try:
            batch = tensor.unsqueeze(0).to(bundle.device)
            with torch.inference_mode():
                logits = bundle.model(batch)
            return logits, bundle, batch
        except RuntimeError as exc:
            if bundle.device.type == "cuda" and _is_recoverable_cuda_error(exc):
                warnings_list.append("GPU 推理发生设备/显存异常，已使用独立 CPU 副本安全完成推理。")
                _safe_cuda_empty_cache()
                cpu_bundle = _build_cpu_fallback_bundle(bundle)
                cpu_batch = tensor.unsqueeze(0).to(cpu_bundle.device)
                with torch.inference_mode():
                    logits = cpu_bundle.model(cpu_batch)
                return logits, cpu_bundle, cpu_batch
            raise


def compute_cam(
    image: Image.Image | bytes | bytearray | str | Path,
    bundle: ModelBundle,
    class_idx: int = 1,
    alpha: float = 0.4,
) -> dict[str, Any]:
    """Compute Grad-CAM for an explicit target class_idx (0=NORMAL, 1=PNEUMONIA) safely (P1-02/03)."""
    if int(class_idx) not in (0, 1):
        raise ValueError(f"class_idx must be 0 or 1, got {class_idx!r}")

    input_size = int(bundle.meta.get("input_size", [224, 224])[0])
    tensor, orig_rgb, _input_info, warnings_list = preprocess_for_inference(
        image, input_size=input_size, cache_size=256
    )

    from pneumo.explain.gradcam import compute_gradcam_for_bundle

    active_bundle = bundle
    cam = None
    overlay = None
    cam_roi = None
    gradcam_ms = 0.0

    with bundle.lock:
        try:
            active_batch = tensor.unsqueeze(0).to(bundle.device)
            with Timer(cuda_sync=(bundle.device.type == "cuda")) as t_cam:
                cam, overlay, cam_roi = compute_gradcam_for_bundle(
                    bundle=bundle,
                    batch=active_batch,
                    orig_rgb=orig_rgb,
                    explicit_class_idx=int(class_idx),
                    alpha=alpha,
                )
            gradcam_ms = t_cam.elapsed_ms
        except RuntimeError as exc:
            if bundle.device.type == "cuda" and _is_recoverable_cuda_error(exc):
                warnings_list.append("GPU 计算 Grad-CAM 发生显存/设备异常，已尝试使用独立 CPU 副本降级完成。")
                _safe_cuda_empty_cache()
                try:
                    active_bundle = _build_cpu_fallback_bundle(bundle)
                    cpu_batch = tensor.unsqueeze(0).to(active_bundle.device)
                    with Timer(cuda_sync=False) as t_cam:
                        cam, overlay, cam_roi = compute_gradcam_for_bundle(
                            bundle=active_bundle,
                            batch=cpu_batch,
                            orig_rgb=orig_rgb,
                            explicit_class_idx=int(class_idx),
                            alpha=alpha,
                        )
                    gradcam_ms = t_cam.elapsed_ms
                except Exception as fb_exc:
                    cam, overlay, cam_roi = None, None, None
                    warnings_list.append(
                        f"Grad-CAM CPU 降级计算亦失败，已降级仅显示原图（{type(fb_exc).__name__}）。"
                    )
            else:
                warnings_list.append(f"Grad-CAM 计算失败，已降级仅显示原图（{type(exc).__name__}）。")
        except Exception as exc:
            warnings_list.append(f"Grad-CAM 计算失败，已降级仅显示原图（{type(exc).__name__}）。")

    return {
        "class_idx": int(class_idx),
        "cam": cam,
        "overlay": overlay,
        "cam_roi_ratio": cam_roi,
        "display_rgb": orig_rgb,
        "gradcam_ms": round(gradcam_ms, 2),
        "device": active_bundle.device.type,
        "warnings": warnings_list,
    }


def predict(
    image: Image.Image | bytes | bytearray | str | Path,
    bundle: ModelBundle,
    threshold: float | None = None,
    with_cam: bool = True,
    cam_target: Literal["pneumonia", "pred"] = "pneumonia",
) -> dict[str, Any]:
    """Run validated preprocessing, locked PyTorch inference, optional Grad-CAM, and threshold decision."""
    input_size = int(bundle.meta.get("input_size", [224, 224])[0])

    with Timer(cuda_sync=False) as t_pre:
        tensor, orig_rgb, input_info, warnings_list = preprocess_for_inference(
            image, input_size=input_size, cache_size=256
        )

    with Timer(cuda_sync=(bundle.device.type == "cuda")) as t_inf:
        logits, active_bundle, active_batch = _forward_with_fallback(tensor, bundle, warnings_list)
        if logits.ndim != 2 or tuple(logits.shape) != (1, 2):
            raise RuntimeError(f"Unexpected model output logits shape: {tuple(logits.shape)} (expected (1, 2))")
        logits_fp32 = logits.float()
        if not torch.isfinite(logits_fp32).all():
            raise RuntimeError("模型前向输出包含无效数值（NaN/Inf），已中止判定。")
        probs_t = torch.softmax(logits_fp32, dim=1)[0].cpu()

    p_norm = float(probs_t[0].item())
    p_pneu = float(probs_t[1].item())
    if not (math.isfinite(p_norm) and math.isfinite(p_pneu)):
        raise RuntimeError("Softmax 概率计算异常（NaN/Inf），已中止判定。")
    total_p = p_norm + p_pneu
    if total_p <= 0.0:
        raise RuntimeError("Softmax 概率和异常（<=0），已中止判定。")
    p_norm /= total_p
    p_pneu /= total_p

    if threshold is None:
        threshold = float(bundle.meta.get("thresholds", {}).get("balanced", 0.5))
    decision = decide(p_pneu, threshold, bundle.meta)

    cam = None
    overlay = None
    cam_roi_ratio = None
    gradcam_ms = 0.0
    if with_cam:
        try:
            from pneumo.explain.gradcam import compute_gradcam_for_bundle

            # Lock the active bundle so concurrent sessions never interleave hooks (P1-02)
            with active_bundle.lock:
                with Timer(cuda_sync=(active_bundle.device.type == "cuda")) as t_cam:
                    cam, overlay, cam_roi_ratio = compute_gradcam_for_bundle(
                        bundle=active_bundle,
                        batch=active_batch,
                        orig_rgb=orig_rgb,
                        cam_target=cam_target,
                        pred_idx=1 if decision["pred_label"] == "PNEUMONIA" else 0,
                    )
                gradcam_ms = t_cam.elapsed_ms
        except ImportError:
            gradcam_ms = 0.0
        except RuntimeError as exc:
            if active_bundle.device.type == "cuda" and _is_recoverable_cuda_error(exc):
                warnings_list.append("GPU 计算 Grad-CAM 发生显存/设备异常，已尝试使用独立 CPU 副本降级完成。")
                _safe_cuda_empty_cache()
                try:
                    cpu_bundle = _build_cpu_fallback_bundle(active_bundle)
                    cpu_batch = tensor.unsqueeze(0).to(cpu_bundle.device)
                    from pneumo.explain.gradcam import compute_gradcam_for_bundle

                    with Timer(cuda_sync=False) as t_cam:
                        cam, overlay, cam_roi_ratio = compute_gradcam_for_bundle(
                            bundle=cpu_bundle,
                            batch=cpu_batch,
                            orig_rgb=orig_rgb,
                            cam_target=cam_target,
                            pred_idx=1 if decision["pred_label"] == "PNEUMONIA" else 0,
                        )
                    gradcam_ms = t_cam.elapsed_ms
                    active_bundle = cpu_bundle
                except Exception as fb_exc:
                    cam, overlay, cam_roi_ratio = None, None, None
                    warnings_list.append(
                        f"Grad-CAM CPU 降级计算亦失败，已保留分类结果（{type(fb_exc).__name__}）。"
                    )
            else:
                warnings_list.append(f"Grad-CAM 计算失败，已降级为仅输出分类结果（{type(exc).__name__}）。")
        except Exception as exc:
            warnings_list.append(f"Grad-CAM 计算失败，已降级为仅输出分类结果（{type(exc).__name__}）。")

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
        "display_rgb": orig_rgb,
        "cam_roi_ratio": cam_roi_ratio,
        "latency_ms": {
            "preprocess": round(t_pre.elapsed_ms, 2),
            "inference": round(t_inf.elapsed_ms, 2),
            "gradcam": round(gradcam_ms, 2),
            "total": round(total_ms, 2),
        },
        "device": active_bundle.device.type,
        "input_info": input_info,
        "warnings": warnings_list,
    }


__all__ = [
    "InvalidImageError",
    "ModelBundle",
    "compute_cam",
    "decide",
    "load_bundle",
    "predict",
    "preprocess_for_inference",
]
