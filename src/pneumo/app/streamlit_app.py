"""Streamlit MVP web application for Pneumonia-Aid (W2 MVP -> W3 full upgrade, §5.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from pneumo.app.texts import APP_TITLE, MODE_INFO, TOP_DISCLAIMER, VERDICT_TEXT
from pneumo.config import REPO_ROOT
from pneumo.inference import InvalidImageError, ModelBundle, decide, load_bundle, predict
from pneumo.utils import sha1_of_bytes

st.set_page_config(page_title="Pneumonia-Aid 辅助筛查", page_icon="🫁", layout="wide")


def discover_checkpoints() -> dict[str, Path]:
    """Find available trained checkpoints (release_weights first, then non-smoke runs)."""
    found: dict[str, Path] = {}
    release_dir = REPO_ROOT / "outputs" / "release_weights"
    if release_dir.exists():
        for pt in sorted(release_dir.glob("*.pt")):
            found[f"[Release] {pt.stem}"] = pt

    runs_dir = REPO_ROOT / "outputs" / "runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir(), reverse=True):
            if not rdir.is_dir() or rdir.name.startswith("smoke_"):
                continue
            pt = rdir / "best.pt"
            if pt.exists():
                found[rdir.name] = pt
    return found


@st.cache_resource
def get_bundle(ckpt_path_str: str) -> ModelBundle:
    return load_bundle(ckpt_path_str, device="auto")


def run_cached_predict(img_bytes: bytes, ckpt_key: str, bundle: ModelBundle) -> dict[str, Any]:
    """Cache raw model forward result by (img_sha1, ckpt_key) so threshold slider never re-runs GPU."""
    img_sha1 = sha1_of_bytes(img_bytes)
    cache_key = (img_sha1, ckpt_key)
    if "pred_cache" not in st.session_state:
        st.session_state["pred_cache"] = {}
    if cache_key not in st.session_state["pred_cache"]:
        res = predict(img_bytes, bundle, threshold=None, with_cam=False)
        st.session_state["pred_cache"][cache_key] = res
    return st.session_state["pred_cache"][cache_key]


def main() -> None:
    st.title(APP_TITLE)
    st.warning(TOP_DISCLAIMER)

    ckpts = discover_checkpoints()
    if not ckpts:
        st.error(
            "未检测到已训练的模型权重（`outputs/release_weights/*.pt` 或 `outputs/runs/*/best.pt`）。"
            "请先运行训练命令 `python -m pneumo.training.train --config configs/exp1_cnn_baseline.yaml --seed 42`。"
        )
        return

    # Sidebar: model selection & threshold control
    with st.sidebar:
        st.header("控制面板（MVP 版）")
        selected_label = st.selectbox("选择已训练模型", list(ckpts.keys()))
        ckpt_path = ckpts[selected_label]
        bundle = get_bundle(str(ckpt_path))
        meta = bundle.meta
        thr_meta = meta.get("thresholds", {})

        best_val = meta.get("best_val", {})
        st.caption(
            f"模型：`{meta.get('model_name')}` | 种子：`{meta.get('seed')}` | "
            f"Val AUC：`{best_val.get('roc_auc', 0.0):.4f}` | 设备：`{bundle.device.type}`"
        )

        # Reset slider to model's balanced Val threshold when switching model
        if st.session_state.get("active_model_key") != selected_label:
            st.session_state["active_model_key"] = selected_label
            st.session_state["thr_slider"] = float(thr_meta.get("balanced", 0.50))

        st.subheader("判定阈值调节（Val 校准）")
        c1, c2, c3 = st.columns(3)
        if c1.button("高敏感", use_container_width=True):
            st.session_state["thr_slider"] = float(thr_meta.get("high_sensitivity", 0.25))
        if c2.button("平衡", use_container_width=True):
            st.session_state["thr_slider"] = float(thr_meta.get("balanced", 0.50))
        if c3.button("高特异", use_container_width=True):
            st.session_state["thr_slider"] = float(thr_meta.get("high_specificity", 0.75))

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
        st.caption("降低阈值 → 更少漏诊、更多误报；提高阈值 → 更少误报、漏诊风险上升。")

    # Main MVP panel: upload -> real model inference -> threshold decision
    st.subheader("单图辅助筛查（MVP 端到端闭环）")
    uploaded = st.file_uploader("上传胸部 X 光片（JPG / PNG）", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        st.info("请在上方上传一张验证集或测试胸片（JPG/PNG）以触发真实模型推理。完整版（W3）将新增内置独立测试集样例与 Grad-CAM 病灶热力图。")
        return

    img_bytes = uploaded.getvalue()
    try:
        base_res = run_cached_predict(img_bytes, selected_label, bundle)
    except InvalidImageError as exc:
        st.error(f"输入校验未通过：{exc}")
        return

    # Recompute decision purely from cached probability (zero GPU re-run when dragging slider)
    decision = decide(base_res["prob_pneumonia"], threshold, meta)
    prob_pneu = base_res["prob_pneumonia"]
    prob_norm = base_res["probs"]["NORMAL"]

    col_img, col_out = st.columns([1, 1.2], gap="large")
    with col_img:
        st.image(img_bytes, caption=f"上传图像：{uploaded.name} ({base_res['input_info']['orig_size'][0]}×{base_res['input_info']['orig_size'][1]})", use_container_width=True)

    with col_out:
        st.markdown(f"### {VERDICT_TEXT[decision['pred_label']]}")
        m1, m2, m3 = st.columns(3)
        m1.metric("肺炎概率 P(PNEUMONIA)", f"{prob_pneu * 100:.1f}%")
        m2.metric("当前阈值", f"{decision['threshold']:.2f}")
        m3.metric("单图总耗时", f"{base_res['latency_ms']['total']:.1f} ms")

        prob_df = pd.DataFrame(
            {"类别": ["NORMAL (正常)", "PNEUMONIA (肺炎)"], "概率": [prob_norm, prob_pneu]}
        ).set_index("类别")
        st.bar_chart(prob_df)

        st.caption(
            f"耗时拆分：预处理 {base_res['latency_ms']['preprocess']:.1f} ms | "
            f"模型前向 {base_res['latency_ms']['inference']:.1f} ms | "
            f"设备 `{base_res['device']}` | 当前模式：{MODE_INFO[decision['mode']]['badge']}"
        )

        if base_res["warnings"]:
            with st.expander(f"输入校验与局限提示（{len(base_res['warnings'])} 条）", expanded=True):
                for w in base_res["warnings"]:
                    st.write(f"- {w}")


if __name__ == "__main__":
    main()
