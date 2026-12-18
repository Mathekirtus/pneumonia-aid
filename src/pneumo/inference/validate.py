"""Input validation for online inference (plan v1.1 §5.3)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from pneumo.data.transforms import InvalidImageError, load_and_standardize

MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB blocking cap (§5.3)
MIN_SHORT_SIDE = 128               # short side < 128 px blocked (§5.3)
ASPECT_RATIO_RANGE = (0.5, 2.0)
COLOR_DIFF_WARN_THRESHOLD = 10.0

PEDIATRIC_DOMAIN_WARNING = (
    "模型基于 1–5 岁儿童正位胸片训练，对成人或其他设备来源图像可能存在域偏移，结果仅作教学演示参考。"
)


def validate_and_standardize_input(
    src: str | Path | bytes | Image.Image,
    cache_size: int = 256,
) -> tuple[Image.Image, Image.Image, dict[str, Any], list[str]]:
    """Validate uploaded/input image per §5.3 and standardize via shared load_and_standardize (D-16).

    Returns:
      (orig_display_rgb, img_256_L, input_info, warnings_list)

    Raises:
      InvalidImageError: on non-image, corrupt file, >20MB, short side <128px, or constant 16-bit image.
    """
    if isinstance(src, (bytes, bytearray)):
        if len(src) == 0:
            raise InvalidImageError("上传文件为空，请选择有效的 JPG/PNG 胸片图像。")
        if len(src) > MAX_FILE_BYTES:
            size_mb = len(src) / (1024**2)
            raise InvalidImageError(f"文件过大（{size_mb:.1f} MB），超过 20 MB 上限，请压缩后重试。")
        try:
            with Image.open(io.BytesIO(src)) as f:
                f.verify()
            with Image.open(io.BytesIO(src)) as f:
                f.load()
                raw_im = f.copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("无法识别为有效图像文件或文件已损坏，请上传 JPG/PNG 格式的胸片。") from exc
    elif isinstance(src, (str, Path)):
        p = Path(src)
        if not p.exists():
            raise InvalidImageError(f"找不到图像文件：{p}")
        if p.stat().st_size > MAX_FILE_BYTES:
            raise InvalidImageError("图像文件超过 20 MB 上限，无法处理。")
        try:
            with Image.open(p) as f:
                f.verify()
            with Image.open(p) as f:
                f.load()
                raw_im = f.copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("无法识别为有效图像文件或文件已损坏，请上传 JPG/PNG 格式的胸片。") from exc
    elif isinstance(src, Image.Image):
        raw_im = src.copy()
        raw_im.load()
    else:
        raise InvalidImageError(f"不支持的输入类型：{type(src).__name__}")

    raw_im = ImageOps.exif_transpose(raw_im)
    orig_w, orig_h = raw_im.size
    if min(orig_w, orig_h) < MIN_SHORT_SIDE:
        raise InvalidImageError(
            f"图像分辨率过低（{orig_w}×{orig_h}，短边 < {MIN_SHORT_SIDE} px），无法可靠分析。"
        )

    # Delegate bit-depth handling & 256x256 bilinear resize to the single canonical function (D-14, D-16)
    img_256_l, info = load_and_standardize(raw_im, cache_size=cache_size)

    # Build clean RGB display copy at original resolution (re-using min-max if 16-bit)
    if info["orig_mode"] in {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}:
        # Use standardized 8-bit luminance scaled back to orig size for safe display
        orig_display_rgb = img_256_l.resize((orig_w, orig_h), resample=Image.Resampling.BILINEAR).convert("RGB")
    elif raw_im.mode in {"RGBA", "LA"}:
        rgba = raw_im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        orig_display_rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        orig_display_rgb = raw_im.convert("RGB")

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

    if info["orig_mode"] in {"RGBA", "LA", "P", "I;16", "I;16B", "I;16L", "I;16N", "I", "F"}:
        warnings_list.append(f"输入图像原始模式为 {info['orig_mode']}，已自动安全转换为 8 位灰度（L）处理。")

    warnings_list.append(PEDIATRIC_DOMAIN_WARNING)

    input_info = {
        "orig_size": info["orig_size"],
        "orig_mode": info["orig_mode"],
        "aspect_ratio": info["aspect_ratio"],
    }
    return orig_display_rgb, img_256_l, input_info, warnings_list
