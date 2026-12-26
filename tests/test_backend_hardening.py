"""Zero-data regression tests covering v1.0.1 backend hardening (Codex + Antigravity audit)."""

from __future__ import annotations

import concurrent.futures
import io
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from pneumo.config import load_yaml_config
from pneumo.data.dataset import ChestXrayCache, ChestXrayDataset
from pneumo.data.transforms import InvalidImageError, check_image_pixel_budget, load_and_standardize
from pneumo.evaluation.evaluate import predict_split
from pneumo.explain.gradcam import GradCAM
from pneumo.inference import ModelBundle, compute_cam, decide, load_bundle, predict
from pneumo.models.factory import build_model, get_gradcam_layer
from pneumo.training.early_stop import EarlyStopping
from pneumo.training.engine import build_checkpoint_dict, evaluate_loader
from pneumo.utils import sha1_of_file


@pytest.fixture(scope="module")
def small_ckpt_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("hardening_ckpt")
    torch.manual_seed(123)
    model = build_model("simple_cnn", num_classes=2, pretrained=False, dropout=0.2)
    ckpt = build_checkpoint_dict(
        model=model,
        cfg={"model": {"name": "simple_cnn", "dropout": 0.2}, "data": {"input_size": 224, "splits": "data/splits/splits_v1.csv", "cache": "cache_256_v1.npz"}},
        best_val={"epoch": 1, "roc_auc": 0.95, "pr_auc": 0.96, "loss": 0.2},
        seed=123,
        split_file_sha1="expected_sha1_abc",
        git_commit="test",
        thresholds={
            "balanced": 0.4836,
            "high_sensitivity": 0.0347,
            "high_specificity": 0.9123,
            "constraint_met": {"high_sensitivity": True, "high_specificity": True},
        },
    )
    p = d / "best.pt"
    torch.save(ckpt, p)
    return p


def _make_grad_image(seed: int, size: tuple[int, int] = (256, 256)) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(10, 245, size=(size[1], size[0]), dtype=np.uint8)
    return Image.fromarray(arr, mode="L")


def test_p0_01_final_test_eval_guard_blocks_existing_audit(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import final_test_eval  # type: ignore[import-not-found]

    fake_audit = tmp_path / "test_eval_audit.json"
    fake_audit.write_text('{"executed_at": "2026-12-19"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Single-shot Test guard triggered"):
        final_test_eval.verify_freeze_guard(force=False, audit_path=fake_audit)


def test_p1_01_cuda_fallback_does_not_mutate_shared_bundle(small_ckpt_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated CUDA OOM must fall back via an isolated CPU bundle without mutating the cached bundle."""
    base_bundle = load_bundle(small_ckpt_path, device="cpu")

    class _CudaOomModel(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def state_dict(self, *args, **kwargs):  # type: ignore[override]
            return self.inner.state_dict(*args, **kwargs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("CUDA out of memory while running forward")

    # Fake a GPU-typed bundle whose model raises CUDA OOM
    fake_gpu_model = _CudaOomModel(base_bundle.model)
    fake_gpu_bundle = ModelBundle(
        model=fake_gpu_model,
        meta=base_bundle.meta,
        device=torch.device("cuda"),
        gradcam_layer=base_bundle.gradcam_layer,
        ckpt_path=base_bundle.ckpt_path,
        ckpt_sha256=base_bundle.ckpt_sha256,
    )

    # Intercept tensor.to(cuda) so test runs cleanly even on CPU-only hosts
    orig_to = torch.Tensor.to

    def _safe_to(self: torch.Tensor, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            return self
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _safe_to)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    im = _make_grad_image(1)
    res = predict(im, fake_gpu_bundle, with_cam=True)

    # Fallback succeeded on CPU with valid CAM & warning
    assert res["device"] == "cpu"
    assert res["cam"] is not None and res["cam"].shape == (224, 224)
    assert any("CPU" in w for w in res["warnings"])
    # Original shared bundle was NEVER mutated!
    assert fake_gpu_bundle.device.type == "cuda"
    assert fake_gpu_bundle.model is fake_gpu_model


def test_p1_02_gradcam_thread_safety_and_zero_param_grads(small_ckpt_path: Path) -> None:
    """Concurrent predict(..., with_cam=True) on shared bundle must match serial results bit-for-bit."""
    bundle = load_bundle(small_ckpt_path, device="cpu")
    img_a = _make_grad_image(10)
    img_b = _make_grad_image(20)

    ref_a = predict(img_a, bundle, with_cam=True, cam_target="pneumonia")
    ref_b = predict(img_b, bundle, with_cam=True, cam_target="pneumonia")

    # Verify autograd.grad left zero parameter .grad buffers on the model
    assert all(p.grad is None for p in bundle.model.parameters())

    def _worker(im: Image.Image) -> np.ndarray:
        return predict(im, bundle, with_cam=True, cam_target="pneumonia")["cam"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker, img_a if i % 2 == 0 else img_b) for i in range(6)]
        outs = [f.result() for f in futs]

    for i, cam_out in enumerate(outs):
        expected = ref_a["cam"] if i % 2 == 0 else ref_b["cam"]
        assert np.allclose(cam_out, expected, atol=1e-6), f"Concurrent CAM mismatch at worker {i}"
    assert all(p.grad is None for p in bundle.model.parameters())


def test_p1_03_compute_cam_switches_target_class(small_ckpt_path: Path) -> None:
    """Explicit class_idx=0 vs class_idx=1 must match predict() and reflect flipped predicted classes."""
    bundle = load_bundle(small_ckpt_path, device="cpu")
    im = _make_grad_image(33)

    cam0 = compute_cam(im, bundle, class_idx=0)
    cam1 = compute_cam(im, bundle, class_idx=1)
    assert cam0["class_idx"] == 0 and cam1["class_idx"] == 1
    assert cam0["cam"].shape == (224, 224) and cam1["cam"].shape == (224, 224)
    # Normal vs Pneumonia class activations must not be identical on random weights
    assert not np.allclose(cam0["cam"], cam1["cam"])

    # Verify match against predict(..., cam_target="pneumonia")
    pred_pneu = predict(im, bundle, with_cam=True, cam_target="pneumonia")
    assert np.allclose(cam1["cam"], pred_pneu["cam"], atol=1e-6)


def test_p1_04_four_decimal_and_extreme_thresholds_preserved() -> None:
    meta = {
        "thresholds": {
            "balanced": 0.4836,
            "high_sensitivity": 0.0347,
            "high_specificity": 0.9625,
        }
    }
    assert decide(0.0346, 0.0347, meta)["pred_label"] == "NORMAL"
    assert decide(0.0347, 0.0347, meta)["pred_label"] == "PNEUMONIA"
    assert decide(0.4836, 0.4836, meta)["mode"] == "balanced"
    assert decide(0.9625, 0.9625, meta)["pred_label"] == "PNEUMONIA"


def test_p1_05_mismatched_cache_split_and_ckpt_sha1_rejected(tmp_path: Path, small_ckpt_path: Path) -> None:
    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame(
        [
            {"image_id": "IMG_1", "patient_key": "P:1", "subtype": "normal", "label_idx": 0, "split": "val"},
            {"image_id": "IMG_2", "patient_key": "P:2", "subtype": "bacteria", "label_idx": 1, "split": "val"},
        ]
    ).to_csv(splits_csv, index=False)
    real_sha1 = sha1_of_file(splits_csv)

    # 1. Shared cache with wrong splits_sha1 must raise even when passed explicitly!
    bad_cache_path = tmp_path / "bad_cache.npz"
    np.savez(
        bad_cache_path,
        images=np.zeros((2, 256, 256), dtype=np.uint8),
        image_ids=np.array(["IMG_1", "IMG_2"], dtype=str),
        splits_sha1=np.array("wrong_sha1_000"),
    )
    bad_cache = ChestXrayCache(bad_cache_path)
    with pytest.raises(ValueError, match="Shared cache SHA1 mismatch"):
        ChestXrayDataset("val", cache=bad_cache, splits_csv=splits_csv)

    # 2. Matching cache SHA1 but missing an image_id must raise KeyError
    missing_cache_path = tmp_path / "missing_cache.npz"
    np.savez(
        missing_cache_path,
        images=np.zeros((1, 256, 256), dtype=np.uint8),
        image_ids=np.array(["IMG_1"], dtype=str),
        splits_sha1=np.array(real_sha1),
    )
    missing_cache = ChestXrayCache(missing_cache_path)
    with pytest.raises(KeyError, match="missing 1 image_id"):
        ChestXrayDataset("val", cache=missing_cache, splits_csv=splits_csv)

    # 3. Checkpoint with mismatched split_file_sha1 must raise in predict_split
    good_cache_path = tmp_path / "good_cache.npz"
    np.savez(
        good_cache_path,
        images=np.zeros((2, 256, 256), dtype=np.uint8),
        image_ids=np.array(["IMG_1", "IMG_2"], dtype=str),
        splits_sha1=np.array(real_sha1),
    )
    good_cache = ChestXrayCache(good_cache_path)
    ckpt = torch.load(small_ckpt_path, map_location="cpu", weights_only=True)
    ckpt["train_config"]["data"]["splits"] = str(splits_csv)
    ckpt["split_file_sha1"] = "different_ckpt_sha1"
    tmp_ckpt = tmp_path / "mismatch.pt"
    torch.save(ckpt, tmp_ckpt)

    with pytest.raises(ValueError, match="Checkpoint/split SHA1 mismatch"):
        predict_split(tmp_ckpt, split="val", device="cpu", cache=good_cache)


def test_p1_07_pixel_budget_and_nonfinite_float_image_blocked() -> None:
    with pytest.raises(InvalidImageError, match="分辨率过高"):
        check_image_pixel_budget(9000, 9000)

    # Float32 ('F') image containing NaN must raise InvalidImageError
    arr = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128)
    arr[0, 0] = np.nan
    im_nan = Image.fromarray(arr, mode="F")
    with pytest.raises(InvalidImageError, match="NaN"):
        load_and_standardize(im_nan)


def test_p1_08_exif_16bit_rgba_display_matches_cam_orientation(small_ckpt_path: Path) -> None:
    bundle = load_bundle(small_ckpt_path, device="cpu")

    # 1. EXIF Orientation=6 (90° CW): raw 300x200 -> transposed 200x300
    im_raw = _make_grad_image(42, size=(300, 200))
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag = Rotate 90 CW
    buf = io.BytesIO()
    im_raw.save(buf, format="JPEG", exif=exif.tobytes())

    res_exif = predict(buf.getvalue(), bundle, with_cam=True)
    assert res_exif["input_info"]["orig_size"] == (200, 300)
    assert res_exif["display_rgb"].size == (200, 300)
    assert res_exif["overlay"].shape == (300, 200, 3)

    # 2. 16-bit PNG preserves native resolution (capped <= 1280) without blurry 256 upscale
    grad16 = np.linspace(0, 4095, 400 * 300, dtype=np.uint16).reshape(300, 400)
    buf16 = io.BytesIO()
    Image.fromarray(grad16).save(buf16, format="PNG")
    res16 = predict(buf16.getvalue(), bundle, with_cam=True)
    assert res16["display_rgb"].size == (400, 300)
    assert res16["overlay"].shape == (300, 400, 3)

    # 3. RGBA PNG
    rgba = Image.new("RGBA", (220, 180), (100, 120, 140, 200))
    res_rgba = predict(rgba, bundle, with_cam=True)
    assert res_rgba["display_rgb"].size == (220, 180)
    assert res_rgba["overlay"].shape == (180, 220, 3)


def test_p2_09_manual_review_csv_preserves_existing_human_grades(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import failure_gallery  # type: ignore[import-not-found]

    csv_path = tmp_path / "manual_review_20.csv"
    existing = pd.DataFrame(
        [
            {"idx": "#01", "image_id": "IMG_A", "grade_A_B_C_D": "A", "reviewer_note": "聚焦左上肺野"},
            {"idx": "#02", "image_id": "IMG_B", "grade_A_B_C_D": "C", "reviewer_note": "四角黑边伪影"},
        ]
    )
    existing.to_csv(csv_path, index=False, encoding="utf-8")

    fresh_blank = pd.DataFrame(
        [
            {"idx": "#01", "image_id": "IMG_A", "grade_A_B_C_D": "", "reviewer_note": ""},
            {"idx": "#02", "image_id": "IMG_B", "grade_A_B_C_D": "", "reviewer_note": ""},
        ]
    )
    tpl_path = failure_gallery.save_manual_review_csv_preserving_grades(
        fresh_blank, csv_path, overwrite_manual_review=False
    )
    assert tpl_path.name == "manual_review_20_template.csv" and tpl_path.exists()

    reloaded = pd.read_csv(csv_path)
    assert reloaded["grade_A_B_C_D"].tolist() == ["A", "C"]
    assert reloaded["reviewer_note"].tolist() == ["聚焦左上肺野", "四角黑边伪影"]


def test_p2_10_nan_threshold_or_logits_raises_and_cam_degrades(small_ckpt_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        decide(float("nan"), 0.5, {})
    with pytest.raises(ValueError, match="non-finite"):
        decide(0.5, float("nan"), {})

    base_bundle = load_bundle(small_ckpt_path, device="cpu")

    class _NanModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tensor([[float("nan"), 0.5]], dtype=torch.float32)

    nan_bundle = ModelBundle(
        model=_NanModel(),
        meta=base_bundle.meta,
        device=torch.device("cpu"),
        gradcam_layer=base_bundle.gradcam_layer,
    )
    with pytest.raises(RuntimeError, match="NaN/Inf"):
        predict(_make_grad_image(5), nan_bundle, with_cam=False)

    # Non-fatal Grad-CAM error should degrade gracefully without breaking classification
    def _boom(*args, **kwargs):
        raise ValueError("synthetic cam failure")

    monkeypatch.setattr("pneumo.explain.gradcam.compute_gradcam_for_bundle", _boom)
    res = predict(_make_grad_image(6), base_bundle, with_cam=True)
    assert res["pred_label"] in {"NORMAL", "PNEUMONIA"}
    assert res["cam"] is None and res["overlay"] is None
    assert any("Grad-CAM" in w for w in res["warnings"])


def test_p3_02_circular_yaml_inheritance_raises(tmp_path: Path) -> None:
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("_base_: b.yaml\nk: 1\n", encoding="utf-8")
    b.write_text("_base_: a.yaml\nk: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular"):
        load_yaml_config(a)


def test_p2_06_weighted_loss_denominator_batch_invariant() -> None:
    torch.manual_seed(0)
    x = torch.randn(10, 3, 224, 224)
    y = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    ds = TensorDataset(x, y)

    model = build_model("simple_cnn", num_classes=2, pretrained=False).eval()
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.84, 0.69], dtype=torch.float32))

    m_bs2, _, _ = evaluate_loader(model, DataLoader(ds, batch_size=2, shuffle=False), crit, torch.device("cpu"), use_bf16=False)
    m_bs7, _, _ = evaluate_loader(model, DataLoader(ds, batch_size=7, shuffle=False), crit, torch.device("cpu"), use_bf16=False)
    assert math.isclose(m_bs2["val_loss"], m_bs7["val_loss"], rel_tol=1e-5, abs_tol=1e-6)


def test_early_stopping_ignores_nan_metric() -> None:
    es = EarlyStopping(patience=2, mode="max")
    assert es.step(0.90, 1) == (True, False)
    assert es.step(float("nan"), 2) == (False, False)
    assert es.step(float("inf"), 3) == (False, True)
    assert es.best_value == 0.90 and es.best_epoch == 1
