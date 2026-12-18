"""Model architecture, Grad-CAM layer, param group, and weights_only checkpoint tests (G2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pneumo.models.factory import (
    build_model,
    count_params,
    get_gradcam_layer,
    get_param_groups,
)
from pneumo.training.engine import build_checkpoint_dict

_NATIVE_TYPES = (type(None), bool, int, float, str)


def _assert_all_native(obj: Any, path: str = "root") -> None:
    if type(obj) in _NATIVE_TYPES:
        return
    if type(obj) is dict:
        for k, v in obj.items():
            assert type(k) is str, f"Non-str dict key at {path}: {type(k)}"
            _assert_all_native(v, f"{path}.{k}")
        return
    if type(obj) is list:
        for i, v in enumerate(obj):
            _assert_all_native(v, f"{path}[{i}]")
        return
    raise AssertionError(f"Non-native Python object at {path}: {type(obj)}")


@pytest.mark.parametrize(
    ("name", "expected_m", "expected_cam_hw"),
    [
        ("simple_cnn", 0.39, (28, 28)),
        ("resnet18", 11.18, (7, 7)),
        ("mobilenet_v2", 2.23, (7, 7)),
    ],
)
def test_models_forward_params_and_gradcam_layer(
    name: str,
    expected_m: float,
    expected_cam_hw: tuple[int, int],
) -> None:
    model = build_model(name, num_classes=2, pretrained=False, dropout=0.2)
    model.eval()

    params_m = count_params(model) / 1e6
    assert expected_m * 0.9 <= params_m <= expected_m * 1.1, (
        f"{name} params {params_m:.3f}M outside ±10% of {expected_m}M"
    )

    layer = get_gradcam_layer(model, name)
    assert isinstance(layer, torch.nn.Module)

    captured: list[tuple[int, ...]] = []
    handle = layer.register_forward_hook(lambda _m, _inp, out: captured.append(tuple(out.shape)))
    try:
        with torch.no_grad():
            logits = model(torch.randn(2, 3, 224, 224))
    finally:
        handle.remove()

    assert tuple(logits.shape) == (2, 2)
    assert len(captured) == 1
    assert captured[0][2:] == expected_cam_hw


def test_differential_lr_param_groups() -> None:
    for name in ("resnet18", "mobilenet_v2"):
        model = build_model(name, num_classes=2, pretrained=False, dropout=0.2)
        groups = get_param_groups(model, name=name, lr=1e-3, backbone_lr_mult=0.1, pretrained=True)
        assert len(groups) == 2
        assert abs(groups[0]["lr"] - 1e-4) < 1e-12
        assert abs(groups[1]["lr"] - 1e-3) < 1e-12
        total_grouped = sum(p.numel() for g in groups for p in g["params"])
        assert total_grouped == count_params(model)


def test_checkpoint_save_reload_weights_only_and_native_meta(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_model("simple_cnn", num_classes=2, pretrained=False, dropout=0.3)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref_out = model(x)

    # Deliberately pass numpy scalars to ensure sanitize_native converts them cleanly
    ckpt = build_checkpoint_dict(
        model=model,
        cfg={"model": {"name": "simple_cnn", "dropout": np.float32(0.3)}, "data": {"input_size": 224}},
        best_val={"epoch": np.int64(5), "roc_auc": np.float32(0.95), "pr_auc": np.float64(0.97), "loss": 0.2},
        seed=42,
        split_file_sha1="abc123",
        git_commit="deadbee",
    )

    meta_only = {k: v for k, v in ckpt.items() if k != "state_dict"}
    _assert_all_native(meta_only)

    required_keys = {
        "format_version",
        "model_name",
        "arch_kwargs",
        "state_dict",
        "class_names",
        "positive_index",
        "input_size",
        "in_channels",
        "normalize",
        "preprocess",
        "gradcam_layer",
        "thresholds",
        "best_val",
        "train_config",
        "seed",
        "split_file_sha1",
        "git_commit",
        "torch_version",
        "created_at",
    }
    assert required_keys <= set(ckpt.keys())

    ckpt_path = tmp_path / "best.pt"
    torch.save(ckpt, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    rebuilt = build_model(loaded["model_name"], **loaded["arch_kwargs"])
    rebuilt.load_state_dict(loaded["state_dict"])
    rebuilt.eval()
    with torch.no_grad():
        reloaded_out = rebuilt(x)

    assert torch.allclose(ref_out, reloaded_out, atol=1e-5)
