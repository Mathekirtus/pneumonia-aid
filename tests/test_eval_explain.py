"""Evaluation metrics, Val threshold selection, and LR scheduler unit tests (G2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

from pneumo.evaluation.metrics import compute_metrics
from pneumo.evaluation.thresholds import select_thresholds
from pneumo.explain.gradcam import GradCAM
from pneumo.explain.overlay import cam_corner_ratio, cam_roi_ratio, overlay_cam
from pneumo.models.factory import build_model, get_gradcam_layer
from pneumo.training.engine import build_scheduler


def test_compute_metrics_matches_sklearn() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.4, 0.7, 0.3, 0.6, 0.75, 0.8, 0.9, 0.95])
    m = compute_metrics(y, p, threshold=0.5)

    pred = (p >= 0.5).astype(int)
    assert math.isclose(m["accuracy"], accuracy_score(y, pred), abs_tol=1e-9)
    assert math.isclose(m["f1"], f1_score(y, pred), abs_tol=1e-9)
    assert math.isclose(m["roc_auc"], roc_auc_score(y, p), abs_tol=1e-9)
    assert math.isclose(m["pr_auc"], average_precision_score(y, p), abs_tol=1e-9)
    # tn=3, fp=1, fn=1, tp=5
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (3, 1, 1, 5)
    assert math.isclose(m["specificity"], 3 / 4, abs_tol=1e-9)
    assert math.isclose(m["recall"], 5 / 6, abs_tol=1e-9)


def test_compute_metrics_single_class_no_crash() -> None:
    y = np.array([1, 1, 1, 1])
    p = np.array([0.2, 0.6, 0.8, 0.9])
    m = compute_metrics(y, p, threshold=0.5)
    assert math.isnan(m["roc_auc"])
    assert math.isclose(m["recall"], 0.75, abs_tol=1e-9)
    assert m["specificity"] == 0.0


def test_select_thresholds_satisfies_constraints() -> None:
    rng = np.random.default_rng(42)
    y_neg = np.zeros(200, dtype=int)
    y_pos = np.ones(400, dtype=int)
    p_neg = np.clip(rng.normal(0.22, 0.16, size=200), 0.001, 0.999)
    p_pos = np.clip(rng.normal(0.78, 0.16, size=400), 0.001, 0.999)
    y = np.concatenate([y_neg, y_pos])
    p = np.concatenate([p_neg, p_pos])

    thr = select_thresholds(y, p, min_recall_high_sens=0.95, min_spec_high_spec=0.90)
    assert thr["constraint_met"]["high_sensitivity"] is True
    assert thr["constraint_met"]["high_specificity"] is True
    assert thr["high_sensitivity"] <= thr["balanced"] <= thr["high_specificity"]

    m_hs = compute_metrics(y, p, threshold=thr["high_sensitivity"])
    m_hsp = compute_metrics(y, p, threshold=thr["high_specificity"])
    assert m_hs["recall"] >= 0.95
    assert m_hsp["specificity"] >= 0.90


def test_warmup_cosine_scheduler_reaches_zero() -> None:
    """Verify SequentialLR cosine T_max = max_epochs - warmup_epochs drops LR to 0 (v1.1 §6.4)."""
    model = build_model("simple_cnn", num_classes=2, pretrained=False)
    init_lr = 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=init_lr)
    max_epochs = 30
    warmup_epochs = 1
    sched = build_scheduler(opt, max_epochs=max_epochs, warmup_epochs=warmup_epochs, warmup_start_factor=0.1, eta_min=0.0)

    epoch_lrs = []
    for _ in range(max_epochs):
        epoch_lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    final_lr = opt.param_groups[0]["lr"]

    assert math.isclose(epoch_lrs[0], 1e-4, rel_tol=1e-6)
    assert math.isclose(epoch_lrs[1], init_lr, rel_tol=1e-6)
    assert epoch_lrs[-1] < 0.01 * init_lr
    assert abs(final_lr) < 1e-9


@pytest.mark.parametrize("model_name", ["simple_cnn", "resnet18", "mobilenet_v2"])
def test_gradcam_shape_range_and_hook_cleanup(model_name: str) -> None:
    torch.manual_seed(0)
    model = build_model(model_name, num_classes=2, pretrained=False, dropout=0.2).eval()
    layer = get_gradcam_layer(model, model_name)
    gcam = GradCAM(model, layer)

    x = torch.randn(1, 3, 224, 224)
    cam = gcam(x, class_idx=1, out_size=(224, 224))

    assert cam.dtype == np.float32
    assert cam.shape == (224, 224)
    assert np.all(np.isfinite(cam))
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0
    # Verify hooks were cleanly removed after call
    assert len(layer._forward_hooks) == 0

    # Verify overlay & ROI metrics
    orig = Image.new("RGB", (320, 240), color=(100, 100, 100))
    ov = overlay_cam(orig, cam, alpha=0.4)
    assert ov.dtype == np.uint8
    assert ov.shape == (240, 320, 3)
    assert 0.0 <= cam_roi_ratio(cam) <= 1.0
    assert 0.0 <= cam_corner_ratio(cam) <= 1.0


def test_gradcam_zero_gradient_no_nan() -> None:
    model = build_model("simple_cnn", num_classes=2, pretrained=False)
    # Zero out final classifier weights so gradient w.r.t. activations is identically zero
    with torch.no_grad():
        for p in model.classifier.parameters():
            p.zero_()
    layer = get_gradcam_layer(model, "simple_cnn")
    cam = GradCAM(model.eval(), layer)(torch.randn(1, 3, 224, 224), class_idx=1)
    assert cam.shape == (224, 224)
    assert np.all(np.isfinite(cam))
    assert float(cam.max()) == 0.0
    assert cam_roi_ratio(cam) == 0.0
    assert cam_corner_ratio(cam) == 0.0

