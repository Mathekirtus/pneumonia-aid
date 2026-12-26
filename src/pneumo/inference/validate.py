"""Input validation for online inference (plan v1.1 §5.3, hardened for v1.0.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from pneumo.data.transforms import (
    InvalidImageError,
    load_and_standardize,
    normalize_high_bit_to_uint8,
    open_pil_image_safe,
)

MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB blocking cap (§5.3)
MIN_SHORT_SIDE = 128               # short side < 128 px blocked (§5.3)
MAX_DISPLAY_SIDE = 1280            # cap display/overlay RGB side to bound memory (P1-07)
ASPECT_RATIO_RANGE = (0.5, 2.0)
COLOR_DIFF_WARN_THRESHOLD = 10.0
BRIGHTNESS_WARN_RANGE = (15.0, 240.0)

PEDIATRIC_DOMAIN_WARNING = (
    "模型基于 1–5 岁儿童正位胸片训练，对成人或其他设备来源图像可能存在域偏移，结果仅作教学演示参考。"
)


def _cap_display_size(im: Image.Image, max_side: int = MAX_DISPLAY_SIDE) -> Image.Image:
    w, h = im.size
    longest = max(w, h)
    if longest <= max_side:
        return im
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return im.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)


def build_display_rgb(raw_transposed: Image.Image, max_side: int = MAX_DISPLAY_SIDE) -> Image.Image:
    """Build a single canonical EXIF-aligned, 16-bit-safe, memory-bounded RGB display image (P1-07/08)."""
    mode = raw_transposed.mode
    if mode in {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}:
        # Normalize directly at native resolution (then cap) instead of upscaling blurry 256x256
        gray_u8 = normalize_high_bit_to_uint8(raw_transposed)
        return _cap_display_size(gray_u8, max_side=max_side).convert("RGB")
    if mode in {"RGBA", "LA"}:
        rgba = raw_transposed.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        comp = Image.alpha_composite(bg, rgba).convert("RGB")
        return _cap_display_size(comp, max_side=max_side)
    return _cap_display_size(raw_transposed.convert("RGB"), max_side=max_side)


def validate_and_standardize_input(
    src: str | Path | bytes | bytearray | Image.Image,
    cache_size: int = 256,
) -> tuple[Image.Image, Image.Image, dict[str, Any], list[str]]:
    """Validate uploaded/input image per §5.3 and standardize via shared load_and_standardize (D-16).

    Returns:
      (orig_display_rgb, img_256_L, input_info, warnings_list)

    Raises:
      InvalidImageError: on non-image, corrupt file, >20MB, decompression bomb, short side <128px,
        or constant/non-finite high-bit image.
    """
    if isinstance(src, (bytes, bytearray)):
        if len(src) == 0:
            raise InvalidImageError("上传文件为空，请选择有效的 JPG/PNG 胸片图像。")
        if len(src) > MAX_FILE_BYTES:
            size_mb = len(src) / (1024**2)
            raise InvalidImageError(f"文件过大（{size_mb:.1f} MB），超过 20 MB 上限，请压缩后重试。")
    elif isinstance(src, (str, Path)):
        p = Path(src)
        if not p.exists():
            raise InvalidImageError(f"找不到图像文件：{p}")
        if p.stat().st_size > MAX_FILE_BYTES:
            raise InvalidImageError("图像文件超过 20 MB 上限，无法处理。")
    elif not isinstance(src, Image.Image):
        raise InvalidImageError(f"不支持的输入类型：{type(src).__name__}")

    # Pixel-budget guardruns BEFORE full pixel allocation (P1-07)
    raw_im = open_pil_image_safe(src)
    raw_im = ImageOps.exif_transpose(raw_im)
    orig_w, orig_h = raw_im.size
    if min(orig_w, orig_h) < MIN_SHORT_SIDE:
        raise InvalidImageError(
            f"图像分辨率过低（{orig_w}×{orig_h}，短边 < {MIN_SHORT_SIDE} px），无法可靠分析。"
        )

    # Delegate bit-depth handling & 256x256 bilinear resize to the single canonical function (D-14, D-16)
    img_256_l, info = load_and_standardize(raw_im, cache_size=cache_size)
    orig_display_rgb = build_display_rgb(raw_im, max_side=MAX_DISPLAY_SIDE)

    warnings_list: list[str] = []
    ar = info["aspect_ratio"]
    if ar < ASPECT_RATIO_RANGE[0] or ar > ASPECT_RATIO_RANGE[1]:
        warnings_list.append(
            f"图像宽高比异常（{ar:.2f}，正常正位胸片通常在 0.5–2.0 之间），可能不是标准正位胸片。"
        )

    rgb_diff = info.get("rgb_max_diff_mean")
    if rgb_diff is not None and rgb_diff > COLOR_DIFF_WARN_THRESHOLD:
        warnings_list.append(
            f"检测到明显彩色内容（通道均差 {rgb_diff:.1f} > 10），标准胸片应为灰度图，预测结果可能不可靠。"
        )

    gray_arr = np.asarray(img_256_l, dtype=np.float32)
    mean_lum = float(gray_arr.mean())
    if float(gray_arr.std()) < 1.0:
        warnings_list.append("图像灰度几乎完全均一（对比度极低），可能为空白图或异常曝光影像。")
    elif mean_lum < BRIGHTNESS_WARN_RANGE[0] or mean_lum > BRIGHTNESS_WARN_RANGE[1]:
        warnings_list.append(
            f"图像整体亮度异常（均值 {mean_lum:.1f}/255，疑似过暗或过曝），预测结果可能不可靠。"
        )

    if info["orig_mode"] in {"RGBA", "LA", "P", "I;16", "I;16B", "I;16L", "I;16N", "I", "F"}:
        warnings_list.append(f"输入图像原始模式为 {info['orig_mode']}，已自动安全转换为 8 位灰度（L）处理。")

    warnings_list.append(PEDIATRIC_DOMAIN_WARNING)

    input_info = {
        "orig_size": info["orig_size"],
        "display_size": orig_display_rgb.size,
        "orig_mode": info["orig_mode"],
        "aspect_ratio": info["aspect_ratio"],
    }
    return orig_display_rgb, img_256_l, input_info, warnings_list
