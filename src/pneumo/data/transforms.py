"""Shared image standardization (D-14, D-16) and torchvision transform pipelines (D-05, D-07)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_HIGH_BIT_MODES = {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}


class InvalidImageError(ValueError):
    """Input is not a valid image or fails blocking validation; message is user-facing Chinese."""


def _open_pil_image(src: str | Path | bytes | Image.Image) -> Image.Image:
    if isinstance(src, Image.Image):
        im = src.copy()
        im.load()
        return im
    if isinstance(src, (str, Path)):
        try:
            with Image.open(src) as f:
                f.load()
                return f.copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("无法识别为有效图像文件，文件可能已损坏或格式不受支持。") from exc
    if isinstance(src, (bytes, bytearray)):
        try:
            with Image.open(io.BytesIO(src)) as f:
                f.verify()
            with Image.open(io.BytesIO(src)) as f:
                f.load()
                return f.copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("文件已损坏或不完整，请上传有效的 JPG/PNG 胸片图像。") from exc
    raise InvalidImageError(f"不支持的图像输入类型：{type(src).__name__}")


def _to_uint8_grayscale(im: Image.Image) -> tuple[Image.Image, float | None]:
    """Convert any PIL image mode cleanly to 8-bit grayscale ('L') without 16-bit clipping."""
    mode = im.mode
    rgb_max_diff_mean: float | None = None

    if mode in _HIGH_BIT_MODES:
        arr = np.asarray(im, dtype=np.float32)
        vmin = float(arr.min())
        vmax = float(arr.max())
        if vmax == vmin:
            raise InvalidImageError("图像无有效灰度信息（所有像素值完全相等）。")
        scaled = np.clip(np.round((arr - vmin) / (vmax - vmin) * 255.0), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(scaled, mode="L"), None

    if mode in {"RGBA", "LA"}:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        comp = Image.alpha_composite(bg, rgba).convert("RGB")
        rgb_arr = np.asarray(comp, dtype=np.float32)
        rgb_max_diff_mean = float(np.mean(rgb_arr.max(axis=2) - rgb_arr.min(axis=2)))
        return comp.convert("L"), rgb_max_diff_mean

    if mode == "P":
        rgb = im.convert("RGB")
        rgb_arr = np.asarray(rgb, dtype=np.float32)
        rgb_max_diff_mean = float(np.mean(rgb_arr.max(axis=2) - rgb_arr.min(axis=2)))
        return rgb.convert("L"), rgb_max_diff_mean

    if mode == "RGB":
        rgb_arr = np.asarray(im, dtype=np.float32)
        rgb_max_diff_mean = float(np.mean(rgb_arr.max(axis=2) - rgb_arr.min(axis=2)))
        return im.convert("L"), rgb_max_diff_mean

    if mode == "L":
        return im, None

    # Fallback for CMYK, 1, YCbCr, etc.
    return im.convert("L"), None


def load_and_standardize(
    src: str | Path | bytes | Image.Image,
    cache_size: int = 256,
) -> tuple[Image.Image, dict[str, Any]]:
    """Canonical image loader shared by cache generation AND online inference (D-14, D-16).

    Steps:
      1. Open image and apply EXIF orientation transpose.
      2. Convert bit depth / color mode safely to 8-bit grayscale ('L') without 16-bit clipping.
      3. Bilinear resize directly to (cache_size, cache_size) (no CenterCrop).

    Returns:
      (img_256_L, info_dict)
    """
    im = _open_pil_image(src)
    im = ImageOps.exif_transpose(im)
    orig_w, orig_h = im.size
    orig_mode = im.mode

    gray, rgb_max_diff_mean = _to_uint8_grayscale(im)
    resized = gray.resize((cache_size, cache_size), resample=Image.Resampling.BILINEAR)

    info: dict[str, Any] = {
        "orig_size": (int(orig_w), int(orig_h)),
        "orig_mode": str(orig_mode),
        "aspect_ratio": round(float(orig_w) / float(max(orig_h, 1)), 4),
        "mode_converted": orig_mode != "L",
        "rgb_max_diff_mean": round(rgb_max_diff_mean, 3) if rgb_max_diff_mean is not None else None,
    }
    return resized, info


def build_transforms(
    train: bool,
    augment: bool = False,
    input_size: int = 224,
) -> T.Compose:
    """Build deterministic eval/inference or medically valid training transform (D-05, D-07).

    Expects a 256x256 PIL 'L' grayscale image from cache or load_and_standardize.
    """
    ops: list[Any] = []
    if train and augment:
        ops.extend(
            [
                T.RandomResizedCrop(
                    size=(input_size, input_size),
                    scale=(0.85, 1.0),
                    ratio=(0.9, 1.1),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                T.RandomAffine(
                    degrees=10,
                    translate=(0.05, 0.05),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                T.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        )
    else:
        ops.append(
            T.Resize(
                size=(input_size, input_size),
                interpolation=InterpolationMode.BILINEAR,
            )
        )

    ops.extend(
        [
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return T.Compose(ops)
