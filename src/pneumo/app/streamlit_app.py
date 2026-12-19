"""Full 3-Tab Streamlit application for Pneumonia-Aid (W3 Task 3.3, plan v1.1 §5.1–§5.3)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from pneumo.app.texts import (
    APP_SUBTITLE,
    APP_TITLE,
    DEMO_CATEGORY_CN,
    MODE_INFO,
    SIDEBAR_LICENSE_NOTE,
    TOP_DISCLAIMER,
    VERDICT_TEXT,
    format_prob,
    interpret_cam_roi,
)
from pneumo.app.ui_components import (
    infer_exp_id,
    render_about_and_compliance,
    render_experiment_dashboard,
    render_prob_bar_chart,
)
from pneumo.config import REPO_ROOT
from pneumo.explain.overlay import overlay_cam
from pneumo.inference import InvalidImageError, ModelBundle, decide, load_bundle, predict
from pneumo.utils import sha1_of_bytes

st.set_page_config(page_title="Pneumonia-Aid 胸部 X 光肺炎辅助筛查", page_icon="🫁", layout="wide")


def discover_checkpoints() -> dict[str, Path]:
    """Find available checkpoints, prioritizing Exp-4 Release model first, then other Release & runs."""
    found: dict[str, Path] = {}
    release_dir = REPO_ROOT / "outputs" / "release_weights"
    preferred_release = [
        ("exp4_mobilenet_v2.pt", "[Release·推荐] Exp-4 MobileNetV2"),
        ("exp3_resnet18.pt", "[Release] Exp-3 ResNet18"),
        ("exp2_cnn_aug_wce.pt", "[Release] Exp-2 SimpleCNN (增强+加权)"),
        ("exp1_simple_cnn.pt", "[Release] Exp-1 SimpleCNN (基线)"),
    ]
    if release_dir.exists():
        seen_names: set[str] = set()
        for fname, label in preferred_release:
            pt = release_dir / fname
            if pt.exists():
                found[label] = pt
                seen_names.add(fname)
        for pt in sorted(release_dir.glob("*.pt")):
            if pt.name not in seen_names:
                found[f"[Release] {pt.stem}"] = pt

    runs_dir = REPO_ROOT / "outputs" / "runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir(), reverse=True):
            if not rdir.is_dir() or rdir.name.startswith("smoke_"):
                continue
            pt = rdir / "best.pt"
            if pt.exists():
                found[f"[Run] {rdir.name}"] = pt
    return found


@st.cache_resource
def get_bundle(ckpt_path_str: str) -> ModelBundle:
    return load_bundle(ckpt_path_str, device="auto")


@st.cache_data
def load_release_manifest() -> dict[str, Any]:
    path = REPO_ROOT / "outputs" / "summary" / "release_weights_manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get("models", {})
    return {}


@st.cache_data
def load_demo_manifest() -> pd.DataFrame:
    path = REPO_ROOT / "demo_samples" / "manifest.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def run_cached_predict(
    img_bytes: bytes,
    ckpt_key: str,
    bundle: ModelBundle,
    with_cam: bool,
    cam_target: str,
) -> dict[str, Any]:
    """Cache raw forward + CAM output by (img_sha1, ckpt_key, with_cam, cam_target).

    Dragging the threshold slider or CAM opacity slider never re-runs the GPU!
    """
    img_sha1 = sha1_of_bytes(img_bytes)
    cache_key = (img_sha1, ckpt_key, bool(with_cam), cam_target)
    if "pred_cache" not in st.session_state:
        st.session_state["pred_cache"] = {}
    cache = st.session_state["pred_cache"]
    if cache_key not in cache:
        # Keep cache bounded so memory stays tidy over long demo sessions
        if len(cache) >= 24:
            cache.clear()
        res = predict(img_bytes, bundle, threshold=None, with_cam=with_cam, cam_target=cam_target)  # type: ignore[arg-type]
        cache[cache_key] = res
    return cache[cache_key]


def render_screening_tab(
    selected_label: str,
    bundle: ModelBundle,
    threshold: float,
    show_cam: bool,
    cam_target: str,
    cam_alpha: float,
) -> None:
    """Render Tab 1: Single-image assisted screening with upload + 8 anonymized Test demo samples."""
    demo_df = load_demo_manifest()
    has_demos = len(demo_df) > 0

    src_options = ["使用内置脱敏测试样例（Test 集 8 例）", "上传本地胸片（JPG / PNG）"] if has_demos else ["上传本地胸片（JPG / PNG）"]
    input_mode = st.radio("选择输入来源", src_options, horizontal=True, key="input_source_mode")

    img_bytes: bytes | None = None
    img_name = ""
    demo_row: pd.Series | None = None

    if input_mode.startswith("使用内置"):
        c_sel, c_tog = st.columns([2.2, 1.0], vertical_alignment="bottom")
        labels = [
            f"{r['file']} — {DEMO_CATEGORY_CN.get(str(r['category']), str(r['category']))}"
            for _, r in demo_df.iterrows()
        ]
        chosen_idx = c_sel.selectbox("选择内置匿名 Test 演示样例", range(len(labels)), format_func=lambda i: labels[i], key="demo_sample_idx")
        reveal_gt = c_tog.checkbox("显示真实标签与亚型", value=False, key="reveal_demo_gt", help="默认隐藏真实标签，便于教学演示时先盲测再揭晓。")
        demo_row = demo_df.iloc[chosen_idx]
        sample_path = REPO_ROOT / "demo_samples" / str(demo_row["file"])
        if sample_path.exists():
            img_bytes = sample_path.read_bytes()
            img_name = str(demo_row["file"])
        else:
            st.error(f"演示样例文件缺失：{sample_path}")
            return
    else:
        reveal_gt = False
        uploaded = st.file_uploader("上传胸部 X 光片（JPG / PNG）", type=["jpg", "jpeg", "png"])
        if uploaded is None:
            st.info("请在上方上传一张胸部 X 光片（JPG / PNG），或切换至「使用内置脱敏测试样例」即时体验模型推理与 Grad-CAM 病灶热力图。")
            return
        img_bytes = uploaded.getvalue()
        img_name = uploaded.name

    try:
        base_res = run_cached_predict(img_bytes, selected_label, bundle, with_cam=show_cam, cam_target=cam_target)
    except InvalidImageError as exc:
        st.error(f"输入校验未通过：{exc}")
        return

    # Pure CPU decision re-evaluation on cached probability (zero GPU re-run)
    meta = bundle.meta
    decision = decide(base_res["prob_pneumonia"], threshold, meta)
    prob_pneu = float(base_res["prob_pneumonia"])
    prob_norm = float(base_res["probs"]["NORMAL"])

    # Display optional ground truth banner for built-in demo sample
    if demo_row is not None and reveal_gt:
        gt_lbl = str(demo_row["true_label"])
        gt_sub = str(demo_row["subtype"])
        matched = "✅ 与真实标签一致" if decision["pred_label"] == gt_lbl else "⚠ 与真实标签不一致（可用于误差/阈值分析）"
        st.info(f"**样本真实标签**：`{gt_lbl}`（亚型：`{gt_sub}`） · 类别：`{DEMO_CATEGORY_CN.get(str(demo_row['category']), demo_row['category'])}` · {matched}")

    # Side-by-side Original vs Grad-CAM overlay (re-blends cached CAM with live alpha without GPU re-run!)
    orig_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    orig_w, orig_h = base_res["input_info"]["orig_size"]
    cam_arr = base_res.get("cam")
    cam_empty = cam_arr is None or float(np.sum(cam_arr)) <= 1e-8

    if show_cam:
        col_orig, col_cam = st.columns(2, gap="medium")
        with col_orig:
            st.image(orig_pil, caption=f"原始胸片：{img_name}（{orig_w}×{orig_h}）", width="stretch")
        with col_cam:
            if cam_arr is not None:
                live_overlay = overlay_cam(orig_pil, cam_arr, alpha=cam_alpha)
                target_cn = "肺炎正向证据 (PNEUMONIA)" if cam_target == "pneumonia" else f"当前预测类 ({decision['pred_label']})"
                st.image(
                    live_overlay,
                    caption=f"Grad-CAM 叠加图 | 目标：{target_cn} | 透明度 α={cam_alpha:.2f}",
                    width="stretch",
                )
            else:
                st.warning("当前模型未能生成 Grad-CAM 热力图。")
    else:
        st.image(orig_pil, caption=f"原始胸片：{img_name}（{orig_w}×{orig_h}）", width=460)

    # Verdict, Metrics & Matplotlib Probability Bar Chart
    st.markdown(f"### {VERDICT_TEXT[decision['pred_label']]}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "肺炎概率",
        format_prob(prob_pneu),
        help="Softmax 原始概率接近 1 或 0 时截断显示为 >99.9% / <0.1%，避免误导为 100% 临床确定性。",
    )
    m2.metric("判定阈值", f"{decision['threshold']:.2f}")
    roi_val = base_res.get("cam_roi_ratio")
    roi_disp = f"{roi_val * 100:.1f}%" if (show_cam and not cam_empty and roi_val is not None) else "—"
    m3.metric("肺野聚焦度 (ROI)", roi_disp, help="中央肺野参考框内 Grad-CAM 能量占比，越高说明越聚焦肺野而非边框/文字。")
    m4.metric("单图总耗时", f"{base_res['latency_ms']['total']:.1f} ms")

    c_chart, c_detail = st.columns([1.25, 1.0], gap="large")
    with c_chart:
        fig = render_prob_bar_chart(prob_norm, prob_pneu, decision["threshold"])
        st.pyplot(fig, width="stretch")
        import matplotlib.pyplot as plt
        plt.close(fig)

    with c_detail:
        lat = base_res["latency_ms"]
        st.markdown("**推理耗时拆分**")
        st.caption(
            f"预处理 `{lat['preprocess']:.1f} ms` · 模型前向 `{lat['inference']:.1f} ms` · "
            f"Grad-CAM `{lat['gradcam']:.1f} ms` · 总计 `{lat['total']:.1f} ms` · 设备 `{base_res['device']}`"
        )
        st.markdown(f"**当前工作模式**：{MODE_INFO[decision['mode']]['badge']}")
        if show_cam:
            st.markdown("**Grad-CAM 空间聚焦度解读**")
            st.caption(interpret_cam_roi(roi_val, cam_empty=cam_empty))

    if base_res["warnings"]:
        with st.expander(f"输入校验与适用边界提示（{len(base_res['warnings'])} 条）", expanded=True):
            for w in base_res["warnings"]:
                st.write(f"- {w}")


def main() -> None:
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)
    st.warning(TOP_DISCLAIMER)

    ckpts = discover_checkpoints()
    if not ckpts:
        st.error(
            "未检测到已训练的模型权重（`outputs/release_weights/*.pt` 或 `outputs/runs/*/best.pt`）。"
            "请先从 GitHub Release 下载权重至 `outputs/release_weights/` 或运行训练脚本。"
        )
        return

    release_manifest = load_release_manifest()

    with st.sidebar:
        st.header("控制面板")
        selected_label = st.selectbox("选择已训练模型", list(ckpts.keys()))
        ckpt_path = ckpts[selected_label]
        bundle = get_bundle(str(ckpt_path))
        meta = bundle.meta
        thr_meta = meta.get("thresholds", {})
        active_exp_id = infer_exp_id(selected_label, meta)

        best_val = meta.get("best_val", {})
        rel_info = release_manifest.get(active_exp_id, {})
        test_auc_str = f" | Test AUC: `{rel_info['test_roc_auc']:.4f}`" if "test_roc_auc" in rel_info and selected_label.startswith("[Release") else ""
        size_mb = ckpt_path.stat().st_size / (1024 * 1024)
        st.caption(
            f"架构：`{meta.get('model_name')}` | 体积：`{size_mb:.1f} MB` | 设备：`{bundle.device.type}`\n\n"
            f"Val AUC：`{best_val.get('roc_auc', 0.0):.4f}`{test_auc_str}"
        )

        def _clamp_thr(val: Any, default: float) -> float:
            return round(min(0.95, max(0.05, float(val if val is not None else default))), 2)

        # Reset slider to model's balanced Val threshold when switching model
        if st.session_state.get("active_model_key") != selected_label:
            st.session_state["active_model_key"] = selected_label
            st.session_state["thr_slider"] = _clamp_thr(thr_meta.get("balanced"), 0.50)

        st.subheader("判定阈值（Val 校准）")
        c1, c2, c3 = st.columns(3)
        if c1.button("高敏感", width="stretch"):
            st.session_state["thr_slider"] = _clamp_thr(thr_meta.get("high_sensitivity"), 0.25)
        if c2.button("平衡", width="stretch"):
            st.session_state["thr_slider"] = _clamp_thr(thr_meta.get("balanced"), 0.50)
        if c3.button("高特异", width="stretch"):
            st.session_state["thr_slider"] = _clamp_thr(thr_meta.get("high_specificity"), 0.75)

        threshold = st.slider(
            "肺炎判定阈值",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="thr_slider",
        )
        mode_preview = decide(0.5, threshold, meta)["mode"]
        st.info(f"**{MODE_INFO[mode_preview]['badge']}**\n\n{MODE_INFO[mode_preview]['desc']}")

        st.divider()
        st.subheader("Grad-CAM 可解释性")
        show_cam = st.checkbox("显示 Grad-CAM 病灶热力图", value=True, key="show_cam_toggle")
        cam_target_choice = st.radio(
            "热力图解释目标",
            ["肺炎证据 (PNEUMONIA)", "模型当前预测类"],
            index=0,
            key="cam_target_radio",
            disabled=not show_cam,
        )
        cam_target = "pneumonia" if cam_target_choice.startswith("肺炎") else "pred"
        cam_alpha = st.slider(
            "热力图叠加透明度 (α)",
            min_value=0.0,
            max_value=0.8,
            value=0.4,
            step=0.05,
            key="cam_alpha_slider",
            disabled=not show_cam,
        )

        st.divider()
        st.caption(SIDEBAR_LICENSE_NOTE)

    tab1, tab2, tab3 = st.tabs(["🩺 单图辅助筛查", "📊 实验对比看板", "ℹ️ 关于与合规"])
    with tab1:
        render_screening_tab(
            selected_label=selected_label,
            bundle=bundle,
            threshold=threshold,
            show_cam=show_cam,
            cam_target=cam_target,
            cam_alpha=cam_alpha,
        )
    with tab2:
        render_experiment_dashboard(active_exp_id=active_exp_id)
    with tab3:
        render_about_and_compliance()


if __name__ == "__main__":
    main()
