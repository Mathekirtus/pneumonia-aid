"""Inference API, validation, decide() monotonicity, D-16 pixel equality, and GPU latency tests (G3)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pneumo.data.dataset import ChestXrayCache, ChestXrayDataset
from pneumo.data.transforms import build_transforms
from pneumo.inference import (
    InvalidImageError,
    ModelBundle,
    decide,
    load_bundle,
    predict,
    preprocess_for_inference,
)
from pneumo.models.factory import build_model
from pneumo.training.engine import build_checkpoint_dict


@pytest.fixture(scope="module")
def dummy_ckpt_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("ckpt")
    torch.manual_seed(7)
    model = build_model("simple_cnn", num_classes=2, pretrained=False, dropout=0.3)
    ckpt = build_checkpoint_dict(
        model=model,
        cfg={"model": {"name": "simple_cnn", "dropout": 0.3}, "data": {"input_size": 224}},
        best_val={"epoch": 1, "roc_auc": 0.9, "pr_auc": 0.92, "loss": 0.3},
        seed=7,
        split_file_sha1="dummy",
        git_commit="test",
        thresholds={
            "balanced": 0.50,
            "high_sensitivity": 0.25,
            "high_specificity": 0.80,
            "constraint_met": {"high_sensitivity": True, "high_specificity": True},
        },
    )
    p = d / "best.pt"
    torch.save(ckpt, p)
    return p


def test_decide_monotonicity_and_modes() -> None:
    meta = {
        "thresholds": {
            "balanced": 0.50,
            "high_sensitivity": 0.25,
            "high_specificity": 0.80,
        }
    }
    prob = 0.60
    # Lowering threshold can only change NORMAL -> PNEUMONIA, never PNEUMONIA -> NORMAL
    thrs = [0.10, 0.25, 0.50, 0.60, 0.65, 0.85, 0.95]
    verdicts = [1 if decide(prob, t, meta)["pred_label"] == "PNEUMONIA" else 0 for t in thrs]
    assert verdicts == sorted(verdicts, reverse=True)

    assert decide(0.60, 0.20, meta)["mode"] == "high_sensitivity"
    assert decide(0.60, 0.50, meta)["mode"] == "balanced"
    assert decide(0.60, 0.82, meta)["mode"] == "high_specificity"


def test_invalid_inputs_raise_blocking_error(dummy_ckpt_path: Path) -> None:
    bundle = load_bundle(dummy_ckpt_path, device="cpu")

    # Non-image bytes (txt)
    with pytest.raises(InvalidImageError):
        predict(b"hello this is not an image", bundle, with_cam=False)

    # Corrupted JPEG bytes
    with pytest.raises(InvalidImageError):
        predict(b"\xff\xd8\xff\xe0corrupted_bytes", bundle, with_cam=False)

    # Too low resolution (< 128 px short side)
    tiny = Image.new("L", (64, 64), color=128)
    with pytest.raises(InvalidImageError):
        predict(tiny, bundle, with_cam=False)


def test_predict_contract_keys_probs_and_warnings(dummy_ckpt_path: Path) -> None:
    bundle = load_bundle(dummy_ckpt_path, device="cpu")
    assert isinstance(bundle, ModelBundle)

    # Synthetic RGB colored image (triggers color warning)
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :, 0] = 200
    arr[:, :, 2] = 40
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")

    res = predict(buf.getvalue(), bundle, with_cam=True)
    expected_keys = {
        "model_name",
        "prob_pneumonia",
        "probs",
        "threshold",
        "pred_label",
        "mode",
        "cam",
        "overlay",
        "cam_roi_ratio",
        "latency_ms",
        "device",
        "input_info",
        "warnings",
    }
    assert expected_keys <= set(res.keys())
    assert res["model_name"] == "simple_cnn"
    assert 0.0 <= res["prob_pneumonia"] <= 1.0
    assert abs(res["probs"]["NORMAL"] + res["probs"]["PNEUMONIA"] - 1.0) < 1e-6
    assert res["pred_label"] in {"NORMAL", "PNEUMONIA"}
    assert res["cam"] is not None and res["cam"].shape == (224, 224)
    assert res["overlay"] is not None and res["overlay"].shape == (256, 256, 3)
    assert res["cam_roi_ratio"] is not None and 0.0 <= res["cam_roi_ratio"] <= 1.0
    assert any("彩色" in w for w in res["warnings"])


@pytest.mark.data
def test_inference_preprocess_matches_dataset_pixel_for_pixel(data_paths: dict[str, Path]) -> None:
    """D-16 lock: online inference tensor must equal cached Dataset eval tensor pixel-for-pixel."""
    cache_path = data_paths["cache_root"] / "cache_256_v1.npz"
    if not cache_path.exists():
        pytest.skip("cache_256_v1.npz not built yet")

    eval_tf = build_transforms(train=False, augment=False, input_size=224)
    cache = ChestXrayCache(cache_path)
    ds_val = ChestXrayDataset("val", transform=eval_tf, cache=cache)

    ds_tensor, _ = ds_val[0]
    raw_path = data_paths["raw_root"] / ds_val.df.iloc[0]["rel_path"]
    inf_tensor, _, _, _ = preprocess_for_inference(raw_path, input_size=224, cache_size=256)

    assert torch.equal(ds_tensor, inf_tensor)


@pytest.mark.gpu
def test_gpu_single_image_latency_under_500ms(dummy_ckpt_path: Path) -> None:
    bundle = load_bundle(dummy_ckpt_path, device="cuda")
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8), mode="L")
    # Warmup once
    _ = predict(im, bundle, with_cam=True)
    res = predict(im, bundle, with_cam=True)
    assert res["device"] == "cuda"
    assert res["cam"] is not None and res["overlay"].shape == (300, 300, 3)
    assert res["latency_ms"]["total"] < 500.0
