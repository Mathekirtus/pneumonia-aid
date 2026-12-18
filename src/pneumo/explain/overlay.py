"""Grad-CAM overlay rendering and quantitative lung-ROI / corner energy ratios (plan v1.1 §4.5)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def overlay_cam(
    orig_rgb: Image.Image | np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.4,
    cmap_name: str = "jet",
) -> np.ndarray:
    """Overlay a [224, 224] float32 CAM in [0, 1] onto original-resolution RGB image.

    Returns:
      uint8 ndarray of shape [H, W, 3] matching orig_rgb resolution.
    """
    if isinstance(orig_rgb, Image.Image):
        base = np.asarray(orig_rgb.convert("RGB"), dtype=np.float32)
    else:
        base = np.asarray(orig_rgb, dtype=np.float32)
        if base.ndim == 2:
            base = np.stack([base, base, base], axis=-1)

    h, w = base.shape[:2]
    cam_clipped = np.clip(np.asarray(cam, dtype=np.float32), 0.0, 1.0)
    cam_pil = Image.fromarray(np.round(cam_clipped * 255.0).astype(np.uint8), mode="L")
    cam_resized = np.asarray(
        cam_pil.resize((w, h), resample=Image.Resampling.BILINEAR), dtype=np.float32
    ) / 255.0

    cmap = plt.get_cmap(cmap_name)
    heat = cmap(cam_resized)[..., :3].astype(np.float32) * 255.0

    a = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - a) * base + a * heat
    return np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)


def cam_roi_ratio(
    cam: np.ndarray,
    x_bounds: tuple[float, float] = (0.12, 0.88),
    y_bounds: tuple[float, float] = (0.08, 0.92),
) -> float:
    """Fraction of CAM energy inside central lung-field reference box (§4.5)."""
    arr = np.clip(np.asarray(cam, dtype=np.float64), 0.0, None)
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    h, w = arr.shape[:2]
    x0, x1 = int(round(w * x_bounds[0])), int(round(w * x_bounds[1]))
    y0, y1 = int(round(h * y_bounds[0])), int(round(h * y_bounds[1]))
    inside = float(arr[y0:y1, x0:x1].sum())
    return float(np.clip(inside / total, 0.0, 1.0))


def cam_corner_ratio(cam: np.ndarray, frac: float = 0.15) -> float:
    """Fraction of CAM energy falling in the four corner frac x frac artifact regions (§4.5)."""
    arr = np.clip(np.asarray(cam, dtype=np.float64), 0.0, None)
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    h, w = arr.shape[:2]
    ch, cw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    corners = (
        arr[:ch, :cw].sum()
        + arr[:ch, w - cw :].sum()
        + arr[h - ch :, :cw].sum()
        + arr[h - ch :, w - cw :].sum()
    )
    return float(np.clip(float(corners) / total, 0.0, 1.0))
