"""Full 3-Tab Obsidian Streamlit application for Pneumonia-Aid (v1.0.1 hardened)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from pneumo.app.styles import (
    inject_kpi_colors,
    inject_obsidian_theme,
    render_hero_header,
    render_info_card,
    render_mode_card,
    render_sidebar_spec_card,
    render_slim_disclaimer,
    render_verdict_banner,
)
from pneumo.app.texts import (
    APP_SUBTITLE,
    APP_TITLE,
    DEMO_CATEGORY_CN,
    MODE_INFO,
    SIDEBAR_LICENSE_NOTE,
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
from pneumo.inference import InvalidImageError, ModelBundle, compute_cam, decide, load_bundle, predict
from pneumo.utils import sha1_of_bytes

st.set_page_config(page_title="Pneumonia-Aid 胸部 X 光肺炎辅助筛查", page_icon="🫁", layout="wide")

MAX_SESSION_CACHE_ENTRIES = 12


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
def get_bundle(ckpt_path_str: str, file_mtime_ns: int, file_size: int) -> ModelBundle:
    """Cache loaded ModelBundle keyed by (path, mtime_ns, size) so replaced weights reload cleanly (P2-08)."""
    _ = (file_mtime_ns, file_size)
    return load_bundle(ckpt_path_str, device="auto")


@st.cache_data
def load_release_manifest(mtime_ns: int = 0) -> dict[str, Any]:
    _ = mtime_ns
    path = REPO_ROOT / "outputs" / "summary" / "release_weights_manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get("models", {})
    return {}


@st.cache_data
def load_demo_manifest(mtime_ns: int = 0) -> pd.DataFrame:
    _ = mtime_ns
    path = REPO_ROOT / "demo_samples" / "manifest.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _put_bounded(cache: dict[Any, Any], key: Any, value: Any, limit: int = MAX_SESSION_CACHE_ENTRIES) -> None:
    """FIFO-evict oldest entry when cache hits memory budget (P1-07)."""
    if key in cache:
        cache[key] = value
        return
    while len(cache) >= limit:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)
    cache[key] = value


def match_release_manifest_entry(
    ckpt_filename: str,
    release_manifest: dict[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    """Match a Release checkpoint strictly by exact filename in manifest (never fallback-guess, B4)."""
    for exp_key, entry in release_manifest.items():
        if isinstance(entry, dict) and str(entry.get("filename", "")) == ckpt_filename:
            return str(exp_key), entry
    return None, {}


def run_cached_forward(img_bytes: bytes, bundle: ModelBundle) -> tuple[dict[str, Any], bool]:
    """Cache pure forward probabilities + standardized display_rgb by (img_sha1, ckpt_sha256) (P1-03/P2-08)."""
    img_sha1 = sha1_of_bytes(img_bytes)
    ckpt_id = bundle.ckpt_sha256 or str(bundle.ckpt_path or bundle.meta.get("model_name", ""))
    cache_key = (img_sha1, ckpt_id)
    if "pred_cache" not in st.session_state:
        st.session_state["pred_cache"] = {}
    cache = st.session_state["pred_cache"]
    cache_hit = cache_key in cache
    if not cache_hit:
        res = predict(img_bytes, bundle, threshold=None, with_cam=False)
        _put_bounded(cache, cache_key, res)
    return cache[cache_key], cache_hit


def run_cached_cam(img_bytes: bytes, bundle: ModelBundle, class_idx: int) -> tuple[dict[str, Any], bool]:
    """Cache [224,224] Grad-CAM separately by (img_sha1, ckpt_sha256, target_class_idx) (P1-03)."""
    img_sha1 = sha1_of_bytes(img_bytes)
    ckpt_id = bundle.ckpt_sha256 or str(bundle.ckpt_path or bundle.meta.get("model_name", ""))
    cache_key = (img_sha1, ckpt_id, int(class_idx))
    if "cam_cache" not in st.session_state:
        st.session_state["cam_cache"] = {}
    cache = st.session_state["cam_cache"]
    cache_hit = cache_key in cache
    if not cache_hit:
        raw_cam_res = compute_cam(img_bytes, bundle, class_idx=int(class_idx), alpha=0.4)
        compact = {
            "class_idx": raw_cam_res["class_idx"],
            "cam": raw_cam_res["cam"],
            "cam_roi_ratio": raw_cam_res["cam_roi_ratio"],
            "gradcam_ms": raw_cam_res["gradcam_ms"],
            "device": raw_cam_res["device"],
            "warnings": raw_cam_res["warnings"],
        }
        _put_bounded(cache, cache_key, compact)
    return cache[cache_key], cache_hit


def render_screening_tab(
    bundle: ModelBundle,
    threshold: float,
    show_cam: bool,
    cam_target: str,
    cam_alpha: float,
) -> None:
    """Render Tab 1: Single-image assisted screening with floating radiology cards."""
    demo_path = REPO_ROOT / "demo_samples" / "manifest.csv"
    demo_mtime = demo_path.stat().st_mtime_ns if demo_path.exists() else 0
    demo_df = load_demo_manifest(demo_mtime)
    has_demos = len(demo_df) > 0

    with st.container(border=True):
        src_options = (
            ["使用内置脱敏测试样例（Test 集 8 例）", "上传本地胸片（JPG / PNG）"]
            if has_demos
            else ["上传本地胸片（JPG / PNG）"]
        )
        input_mode = st.radio("选择输入来源", src_options, horizontal=True, key="input_source_mode")

        img_bytes: bytes | None = None
        img_name = ""
        demo_row: pd.Series | None = None

        if input_mode.startswith("使用内置"):
            c_sel, c_tog = st.columns([2.4, 1.0], vertical_alignment="bottom")
            labels = [
                f"{r['file']} — {DEMO_CATEGORY_CN.get(str(r['category']), str(r['category']))}"
                for _, r in demo_df.iterrows()
            ]
            chosen_idx = c_sel.selectbox(
                "选择内置匿名 Test 演示样例",
                range(len(labels)),
                format_func=lambda i: labels[i],
                key="demo_sample_idx",
            )
            reveal_gt = c_tog.checkbox(
                "显示真实标签与亚型",
                value=False,
                key="reveal_demo_gt",
                help="默认隐藏真实标签，便于教学演示时先盲测再揭晓。",
            )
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
        base_res, fwd_cache_hit = run_cached_forward(img_bytes, bundle)
    except InvalidImageError as exc:
        st.error(f"输入校验未通过：{exc}")
        return
    except Exception as exc:
        st.error(f"推理执行异常（已中止判定）：{type(exc).__name__}: {exc}")
        return

    meta = bundle.meta
    try:
        decision = decide(base_res["prob_pneumonia"], threshold, meta)
    except ValueError as exc:
        st.error(f"判定参数异常：{exc}")
        return

    prob_pneu = float(base_res["prob_pneumonia"])
    prob_norm = float(base_res["probs"]["NORMAL"])

    # Compute/fetch Grad-CAM strictly for the resolved target class AFTER threshold decision (P1-03)
    resolved_cam_class = 1 if cam_target == "pneumonia" else (1 if decision["pred_label"] == "PNEUMONIA" else 0)
    cam_res: dict[str, Any] | None = None
    cam_cache_hit = False
    if show_cam:
        try:
            cam_res, cam_cache_hit = run_cached_cam(img_bytes, bundle, class_idx=resolved_cam_class)
        except Exception as exc:
            st.warning(f"Grad-CAM 热力图生成失败，已降级仅显示分类结果：{type(exc).__name__}")

    if demo_row is not None and reveal_gt:
        gt_lbl = str(demo_row["true_label"])
        gt_sub = str(demo_row["subtype"])
        matched = "✅ 与真实标签一致" if decision["pred_label"] == gt_lbl else "⚠ 与真实标签不一致（可用于误差/阈值分析）"
        st.info(
            f"**样本真实标签**：`{gt_lbl}`（亚型：`{gt_sub}`） · 类别：`{DEMO_CATEGORY_CN.get(str(demo_row['category']), demo_row['category'])}` · {matched}"
        )

    # Verdict Hero Banner
    render_verdict_banner(
        pred_label=decision["pred_label"],
        verdict_text=VERDICT_TEXT[decision["pred_label"]],
        mode_badge=MODE_INFO[decision["mode"]]["badge"],
        prob_text=format_prob(prob_pneu),
        threshold=decision["threshold"],
    )

    # 4 KPI Cards with semantic value colors
    cam_arr = cam_res.get("cam") if cam_res is not None else None
    roi_val = cam_res.get("cam_roi_ratio") if cam_res is not None else None
    gradcam_ms = float(cam_res.get("gradcam_ms", 0.0)) if cam_res is not None else 0.0
    cam_empty = cam_arr is None or float(np.sum(cam_arr)) <= 1e-8
    roi_disp = f"{roi_val * 100:.1f}%" if (show_cam and not cam_empty and roi_val is not None) else "—"

    lat = base_res["latency_ms"]
    total_ms = round(float(lat["preprocess"]) + float(lat["inference"]) + gradcam_ms, 2)

    prob_color = "#fda4af" if decision["pred_label"] == "PNEUMONIA" else "#5eead4"
    if not show_cam or cam_empty or roi_val is None:
        roi_color = "#8294b0"
    elif roi_val >= 0.65:
        roi_color = "#5eead4"
    elif roi_val >= 0.45:
        roi_color = "#fcd34d"
    else:
        roi_color = "#fda4af"
    inject_kpi_colors(prob_color=prob_color, roi_color=roi_color)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "肺炎概率",
        format_prob(prob_pneu),
        help="Softmax 原始概率接近 1 或 0 时截断显示为 >99.9% / <0.1%，避免误导为 100% 临床确定性。",
    )
    m2.metric("判定阈值", f"{decision['threshold']:.4f}")
    m3.metric("肺野聚焦度 (ROI)", roi_disp, help="中央肺野参考框内 Grad-CAM 能量占比，越高说明越聚焦肺野而非边框/文字。")
    is_full_cache_hit = fwd_cache_hit and (not show_cam or cam_cache_hit)
    is_cam_only = fwd_cache_hit and show_cam and (not cam_cache_hit)
    if is_full_cache_hit:
        latency_disp = "0 ms (缓存)"
    elif is_cam_only:
        latency_disp = f"{gradcam_ms:.1f} ms (仅 CAM)"
    else:
        latency_disp = f"{total_ms:.1f} ms"
    m4.metric(
        "本次计算耗时",
        latency_disp,
        help=f"该图首次前向+Grad-CAM 合计 {total_ms:.1f} ms；前向缓存命中仅新算目标类热图时仅计 CAM 耗时；全缓存命中时为 0 ms。",
    )

    st.write("")
    # Unified EXIF/16-bit/RGBA aligned display image from backend (P1-08) + escaped filename (P3-05)
    display_rgb = base_res["display_rgb"]
    orig_w, orig_h = base_res["input_info"]["orig_size"]
    ar_val = orig_w / max(1, orig_h)
    safe_img_name = html.escape(img_name)

    if show_cam:
        col_orig, col_cam = st.columns(2, gap="medium")
        with col_orig:
            with st.container(border=True):
                st.markdown(
                    f'<div class="pa-img-label"><span>原始胸片 · {safe_img_name}</span>'
                    f'<span class="pa-img-meta">{orig_w}×{orig_h} · AR {ar_val:.2f}</span></div>',
                    unsafe_allow_html=True,
                )
                st.image(display_rgb, width="stretch")
        with col_cam:
            with st.container(border=True):
                target_cn = (
                    "肺炎正向证据 (PNEUMONIA)"
                    if resolved_cam_class == 1
                    else "正常正向证据 (NORMAL)"
                )
                st.markdown(
                    f'<div class="pa-img-label pa-img-label-cam"><span>Grad-CAM 病灶热力图</span>'
                    f'<span class="pa-img-meta">{html.escape(target_cn)} · α={cam_alpha:.2f}</span></div>',
                    unsafe_allow_html=True,
                )
                if cam_arr is not None:
                    live_overlay = overlay_cam(display_rgb, cam_arr, alpha=cam_alpha)
                    st.image(live_overlay, width="stretch")
                else:
                    st.warning("当前样本未能生成 Grad-CAM 热力图，已降级仅显示分类结论。")
    else:
        with st.container(border=True):
            st.markdown(
                f'<div class="pa-img-label"><span>原始胸片 · {safe_img_name}</span>'
                f'<span class="pa-img-meta">{orig_w}×{orig_h} · AR {ar_val:.2f}</span></div>',
                unsafe_allow_html=True,
            )
            st.image(display_rgb, width=480)

    # Bottom Analysis Row: Dark-Native Probability Chart + Latency & ROI Interpretation Cards
    c_chart, c_detail = st.columns([1.25, 1.0], gap="medium")
    with c_chart:
        with st.container(border=True):
            st.markdown('<div class="pa-card-title pa-accent-indigo">类别概率分布与阈值操作点</div>', unsafe_allow_html=True)
            fig = render_prob_bar_chart(prob_norm, prob_pneu, decision["threshold"])
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with c_detail:
        active_dev = cam_res["device"] if (cam_res is not None and cam_res.get("device") == "cpu") else base_res["device"]
        cache_tag = (
            "缓存命中（零重算）"
            if (fwd_cache_hit and (not show_cam or cam_cache_hit))
            else ("前向缓存命中 · CAM 新算" if fwd_cache_hit else "首次计算")
        )
        render_info_card(
            f"推理耗时拆分（{cache_tag}）",
            f"预处理 <code>{lat['preprocess']:.1f} ms</code> · "
            f"模型前向 <code>{lat['inference']:.1f} ms</code> · "
            f"Grad-CAM <code>{gradcam_ms:.1f} ms</code><br/>"
            f"首次总耗时 <strong><code>{total_ms:.1f} ms</code></strong> · 运行设备 <code>{html.escape(str(active_dev).upper())}</code>",
            accent="sky",
        )
        if show_cam:
            roi_html = interpret_cam_roi(roi_val, cam_empty=cam_empty).replace("**", "")
            roi_accent = (
                "teal"
                if (roi_val is not None and not cam_empty and roi_val >= 0.65)
                else ("amber" if (roi_val is not None and not cam_empty and roi_val >= 0.45) else "rose")
            )
            render_info_card("Grad-CAM 空间聚焦度解读", roi_html, accent=roi_accent)

    # Merge unique warnings from forward + CAM
    all_warnings = list(dict.fromkeys(base_res["warnings"] + (cam_res["warnings"] if cam_res else [])))
    if all_warnings:
        with st.expander(f"输入校验与适用边界提示（{len(all_warnings)} 条）", expanded=True):
            for w in all_warnings:
                st.write(f"- {w}")


def main() -> None:
    inject_obsidian_theme()

    ckpts = discover_checkpoints()
    if not ckpts:
        st.title(APP_TITLE)
        st.error(
            "未检测到已训练的模型权重（`outputs/release_weights/*.pt` 或 `outputs/runs/*/best.pt`）。"
            "请先从 GitHub Release 下载权重至 `outputs/release_weights/` 或运行训练脚本。"
        )
        return

    manifest_path = REPO_ROOT / "outputs" / "summary" / "release_weights_manifest.json"
    manifest_mtime = manifest_path.stat().st_mtime_ns if manifest_path.exists() else 0
    release_manifest = load_release_manifest(manifest_mtime)

    with st.sidebar:
        st.markdown("### 🎛️ 模型与推理控制")
        selected_label = st.selectbox("选择已训练模型", list(ckpts.keys()))
        ckpt_path = ckpts[selected_label]
        try:
            st_stat = ckpt_path.stat()
            bundle = get_bundle(str(ckpt_path), st_stat.st_mtime_ns, st_stat.st_size)
        except Exception as exc:
            st.error(f"加载模型权重失败：`{ckpt_path.name}`（{type(exc).__name__}: {exc}）")
            return

        meta = bundle.meta
        thr_meta = meta.get("thresholds", {})
        active_exp_id = infer_exp_id(selected_label, meta)

        best_val = meta.get("best_val", {})
        rel_exp_key, rel_info = (
            match_release_manifest_entry(ckpt_path.name, release_manifest)
            if selected_label.startswith("[Release")
            else (None, {})
        )
        if rel_exp_key is not None:
            active_exp_id = rel_exp_key

        sha_mismatch = False
        test_auc_val: float | None = None
        if selected_label.startswith("[Release") and rel_info:
            expected_sha = str(rel_info.get("sha256") or "").strip()
            if not expected_sha or not bundle.ckpt_sha256 or bundle.ckpt_sha256 != expected_sha:
                sha_mismatch = True
            elif "test_roc_auc" in rel_info:
                test_auc_val = float(rel_info["test_roc_auc"])

        size_mb = st_stat.st_size / (1024 * 1024)
        render_sidebar_spec_card(
            arch=str(meta.get("model_name")),
            size_mb=size_mb,
            device=bundle.device.type,
            val_auc=float(best_val.get("roc_auc", 0.0)),
            test_auc=test_auc_val,
        )
        if sha_mismatch:
            st.warning(
                f"检测到 `{ckpt_path.name}` 文件 SHA256 与冻结 manifest 不一致，已隐藏 Release Test AUC 标注。"
            )

        def _exact_thr(val: Any, default: float) -> float:
            # Preserve exact 4-decimal frozen Val threshold without 2-decimal truncation (P1-04)
            return round(min(0.999, max(0.001, float(val if val is not None else default))), 4)

        active_key = f"{selected_label}::{bundle.ckpt_sha256[:12]}"
        if st.session_state.get("active_model_key") != active_key:
            st.session_state["active_model_key"] = active_key
            st.session_state["thr_slider"] = _exact_thr(thr_meta.get("balanced"), 0.50)

        st.markdown("#### 判定阈值（Val 校准）")
        c1, c2, c3 = st.columns(3)
        if c1.button("高敏感", width="stretch"):
            st.session_state["thr_slider"] = _exact_thr(thr_meta.get("high_sensitivity"), 0.25)
        if c2.button("平衡", width="stretch"):
            st.session_state["thr_slider"] = _exact_thr(thr_meta.get("balanced"), 0.50)
        if c3.button("高特异", width="stretch"):
            st.session_state["thr_slider"] = _exact_thr(thr_meta.get("high_specificity"), 0.75)

        threshold = st.slider(
            "肺炎判定阈值",
            min_value=0.001,
            max_value=0.999,
            step=0.0001,
            format="%.4f",
            key="thr_slider",
        )
        mode_preview = decide(0.5, threshold, meta)["mode"]
        render_mode_card(mode_preview, MODE_INFO[mode_preview]["badge"], MODE_INFO[mode_preview]["desc"])

        c_met = thr_meta.get("constraint_met", {})
        if isinstance(c_met, dict):
            if mode_preview == "high_sensitivity" and c_met.get("high_sensitivity") is False:
                st.caption("注：该模型验证集未完全达到高敏感约束（Recall≥95%），已退回最大召回点。")
            elif mode_preview == "high_specificity" and c_met.get("high_specificity") is False:
                st.caption("注：该模型验证集未完全达到高特异约束（Spec≥90%），已退回最大特异度点。")

        st.divider()
        st.markdown("#### Grad-CAM 可解释性")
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

    short_model_pill = selected_label.replace("[Release·推荐] ", "").replace("[Release] ", "")
    render_hero_header(
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
        model_label=short_model_pill,
        device=bundle.device.type,
    )
    render_slim_disclaimer(
        "本系统基于公开匿名儿科胸片数据集（Kermany et al., Cell 2018, CC BY 4.0）构建，"
        "仅用于《人工智能导论》课程教学演示，不构成任何临床医疗诊断依据，请勿上传含个人隐私的真实医院病历。"
    )

    tab1, tab2, tab3 = st.tabs(["🩺 单图辅助筛查", "📊 实验对比看板", "ℹ️ 关于与合规"])
    with tab1:
        render_screening_tab(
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
