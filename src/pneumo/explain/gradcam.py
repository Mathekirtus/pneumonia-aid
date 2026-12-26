"""Self-implemented Grad-CAM (Selvaraju et al., ICCV 2017) in fp32 using autograd.grad (P1-02)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from pneumo.explain.overlay import cam_roi_ratio, overlay_cam


class GradCAM:
    """Hook-safe fp32 Grad-CAM using torch.autograd.grad (no model parameter .grad mutation)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer

    def __call__(
        self,
        x: torch.Tensor,
        class_idx: int = 1,
        out_size: tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """Compute normalized float32 Grad-CAM map in [0, 1] of shape out_size.

        Safe against inference_mode callers, zero gradients, NaN/Inf, and hook leaks.
        Uses torch.autograd.grad w.r.t. the target activation so model.parameters() grads
        are never touched. Callers sharing a model across threads should hold bundle.lock.
        """
        activations: list[torch.Tensor] = []

        def _fwd_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            activations.append(output)

        was_training = self.model.training
        self.model.eval()
        fwd_handle = self.target_layer.register_forward_hook(_fwd_hook)

        grad_tensor: torch.Tensor | None = None
        try:
            with torch.inference_mode(False):
                with torch.enable_grad():
                    x_in = x.detach().clone().float().requires_grad_(True)
                    device_type = x_in.device.type
                    with torch.autocast(device_type=device_type, enabled=False):
                        logits = self.model(x_in)
                        if logits.ndim != 2 or logits.shape[0] < 1 or not (0 <= int(class_idx) < logits.shape[1]):
                            return np.zeros(out_size, dtype=np.float32)
                        score = logits[0, int(class_idx)]
                        if not torch.isfinite(score):
                            return np.zeros(out_size, dtype=np.float32)
                        if activations and activations[0].requires_grad:
                            grads = torch.autograd.grad(
                                outputs=score,
                                inputs=activations[0],
                                retain_graph=False,
                                create_graph=False,
                                allow_unused=True,
                            )
                            grad_tensor = grads[0]
        finally:
            fwd_handle.remove()
            if was_training:
                self.model.train()

        if not activations or grad_tensor is None:
            return np.zeros(out_size, dtype=np.float32)

        act = activations[0].detach().float()   # [1, C, h, w]
        grad = grad_tensor.detach().float()     # [1, C, h, w]
        if not torch.isfinite(act).all() or not torch.isfinite(grad).all():
            return np.zeros(out_size, dtype=np.float32)

        weights = grad.mean(dim=(2, 3), keepdim=True)           # [1, C, 1, 1]
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # [1, 1, h, w]
        cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)
        cam_2d = cam[0, 0]

        max_val = float(cam_2d.max().item())
        if not np.isfinite(max_val) or max_val <= 1e-12:
            return np.zeros(out_size, dtype=np.float32)

        cam_norm = (cam_2d / (max_val + 1e-8)).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(cam_norm)):
            return np.zeros(out_size, dtype=np.float32)
        return cam_norm


def compute_gradcam_for_bundle(
    bundle: Any,
    batch: torch.Tensor,
    orig_rgb: Image.Image | np.ndarray,
    cam_target: Literal["pneumonia", "pred"] = "pneumonia",
    pred_idx: int = 1,
    alpha: float = 0.4,
    explicit_class_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute (cam [224,224], overlay [H,W,3], cam_roi_ratio) for pneumo.inference."""
    if explicit_class_idx is not None:
        target_idx = int(explicit_class_idx)
    else:
        target_idx = 1 if cam_target == "pneumonia" else int(pred_idx)
    input_size = tuple(int(v) for v in bundle.meta.get("input_size", [224, 224]))
    cam_engine = GradCAM(bundle.model, bundle.gradcam_layer)
    cam = cam_engine(batch, class_idx=target_idx, out_size=input_size)
    overlay = overlay_cam(orig_rgb, cam, alpha=alpha)
    roi = cam_roi_ratio(cam)
    return cam, overlay, roi
