"""Reusable visualization & layout helpers for the 3-Tab Obsidian Streamlit app."""

from __future__ import annotations

import html
import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from pneumo.app.styles import render_info_card, render_section_header
from pneumo.app.texts import format_prob
from pneumo.config import REPO_ROOT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_prob_bar_chart(prob_norm: float, prob_pneu: float, threshold: float) -> plt.Figure:
    """Render a dark-native Obsidian Matplotlib horizontal bar chart with threshold marker."""
    fig, ax = plt.subplots(figsize=(6.0, 2.2), dpi=170)
    bg = "#141824"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    labels = ["NORMAL\n正常", "PNEUMONIA\n肺炎"]
    values = [float(prob_norm), float(prob_pneu)]
    colors = ["#2dd4bf", "#fb7185" if prob_pneu >= threshold else "#f59e0b"]

    bars = ax.barh(labels, values, height=0.50, color=colors, edgecolor="none", alpha=0.92)
    ax.axvline(threshold, color="#818cf8", linestyle="--", linewidth=1.7, label=f"判定阈值 ({threshold:.4f})")

    for bar, val in zip(bars, values):
        txt = format_prob(val)
        if val > 0.78:
            ax.text(
                val - 0.03,
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                ha="right",
                color="#0d1017",
                fontsize=9.5,
                fontweight="bold",
            )
        else:
            ax.text(
                val + 0.025,
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                ha="left",
                color="#e8ecf4",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("模型输出概率（Softmax）", fontsize=8.5, color="#98a2b3")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#2a3245")
    ax.grid(axis="x", linestyle=":", alpha=0.35, color="#64748b")
    leg = ax.legend(frameon=False, loc="lower right", fontsize=8.0)
    for text in leg.get_texts():
        text.set_color("#c7d2fe")
    fig.tight_layout(pad=0.75)
    return fig


def infer_exp_id(label: str, meta: dict[str, Any]) -> str:
    """Map selected model label / meta to canonical exp_id ('exp1'..'exp4') accurately (B4)."""
    train_cfg = meta.get("train_config")
    cfg_exp = train_cfg.get("exp_id") if isinstance(train_cfg, dict) else None
    meta_exp = meta.get("exp_id") or cfg_exp
    if meta_exp:
        norm_meta = str(meta_exp).lower().replace("-", "").replace("_", "")
        for eid in ("exp4", "exp3", "exp2", "exp1"):
            if eid in norm_meta:
                return eid

    norm_label = str(label).lower().replace("-", "").replace("_", "")
    for eid in ("exp4", "exp3", "exp2", "exp1"):
        if eid in norm_label:
            return eid

    mname = str(meta.get("model_name", "")).lower()
    if "mobilenet" in mname:
        return "exp4"
    if "resnet" in mname:
        return "exp3"
    return "exp1"


def render_experiment_dashboard(active_exp_id: str) -> None:
    """Render Tab 2: Live Test/Val metrics table, synchronized figures, failure gallery, and split card."""
    summary_dir = REPO_ROOT / "outputs" / "summary"
    fig_dir = REPO_ROOT / "outputs" / "figures"

    render_section_header("BENCHMARK · TEST N=832", "四组受控实验独立测试集汇总对比")
    agg_path = summary_dir / "experiments_summary_agg.csv"
    if agg_path.exists():
        agg_df = pd.read_csv(agg_path)
        exp_order = ["exp1", "exp2", "exp3", "exp4", "opt_a1", "opt_a2"]
        agg_df["_ord"] = agg_df["exp_id"].map({k: i for i, k in enumerate(exp_order)}).fillna(99)
        agg_df = agg_df.sort_values("_ord").drop(columns=["_ord"])

        name_map = {
            "exp1": "Exp-1 SimpleCNN (基线)",
            "exp2": "Exp-2 SimpleCNN (增强+加权)",
            "exp3": "Exp-3 ResNet18 (迁移微调)",
            "exp4": "Exp-4 MobileNetV2 (迁移微调·推荐)",
            "opt_a1": "Opt-A1 仅数据增强 (消融)",
            "opt_a2": "Opt-A2 仅类别加权 (消融)",
        }

        def _fmt_ms(mean_col: str, std_col: str, pct: bool = False) -> list[str]:
            out = []
            for _, r in agg_df.iterrows():
                m = float(r[mean_col])
                s = float(r[std_col]) if pd.notna(r[std_col]) else 0.0
                if pct:
                    out.append(f"{m*100:.2f} ± {s*100:.2f}%" if int(r["n_seeds"]) > 1 else f"{m*100:.2f}%")
                else:
                    out.append(f"{m:.4f} ± {s:.4f}" if int(r["n_seeds"]) > 1 else f"{m:.4f}")
            return out

        disp = pd.DataFrame(
            {
                "实验组": agg_df["exp_id"].map(lambda x: name_map.get(x, x)),
                "种子数": agg_df["n_seeds"].astype(int),
                "Test ROC-AUC": _fmt_ms("test_roc_auc_mean", "test_roc_auc_std", pct=False),
                "Test PR-AUC": _fmt_ms("test_pr_auc_mean", "test_pr_auc_std", pct=False),
                "Test Recall": _fmt_ms("test_recall_mean", "test_recall_std", pct=True),
                "Test Spec": _fmt_ms("test_specificity_mean", "test_specificity_std", pct=True),
                "Test F1": _fmt_ms("test_f1_mean", "test_f1_std", pct=True),
                "参数量 (M)": agg_df["params_m"].map(lambda v: f"{float(v):.2f}"),
                "GPU 延迟 (ms)": agg_df["latency_gpu_ms_median_mean"].map(lambda v: f"{float(v):.2f}"),
                "CPU 延迟 (ms)": agg_df["latency_cpu_ms_median_mean"].map(lambda v: f"{float(v):.2f}"),
            }
        )
        with st.container(border=True):
            st.dataframe(disp, width="stretch", hide_index=True)
            st.caption(
                "所有阈值均在验证集（Val）按 Youden J 冻结后一次性评估独立测试集（Test）。"
                "Exp-4 MobileNetV2 在 Test ROC-AUC（0.9951）与 PR-AUC（0.9982）双领先，体积仅为 ResNet18 的 1/5（8.7 MB vs 42.7 MB），CPU 推理快 1.47×。"
            )
    else:
        st.warning("未找到 `outputs/summary/experiments_summary_agg.csv`，请先运行实验汇总与评估脚本。")

    st.write("")
    render_section_header("VISUAL ANALYTICS", "核心评估与部署权衡图表")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        p = fig_dir / "fig_compare_bar.png"
        if p.exists():
            with st.container(border=True):
                st.image(str(p), caption="图 1：4 组主实验 Test 集核心指标横向对比（3 随机种子 mean ± std）", width="stretch")
    with c2:
        p = fig_dir / "fig_roc_pr.png"
        if p.exists():
            with st.container(border=True):
                st.image(str(p), caption="图 2：Test 集 ROC 曲线（含 1,000 次 bootstrap 95% CI）与 PR 曲线", width="stretch")

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        p = fig_dir / "fig_confusion_grid.png"
        if p.exists():
            with st.container(border=True):
                st.image(str(p), caption="图 3：4 组代表性模型 Test 集混淆矩阵（Val 冻结平衡阈值）", width="stretch")
    with c4:
        sweep_path = fig_dir / f"fig_threshold_sweep_{active_exp_id}.png"
        if not sweep_path.exists():
            sweep_path = fig_dir / "fig_threshold_sweep_exp4.png"
        if sweep_path.exists():
            with st.container(border=True):
                st.image(
                    str(sweep_path),
                    caption=f"图 4：当前选中模型组（{active_exp_id.upper()}）Test 集阈值敏感度扫描曲线（随侧边栏联动）",
                    width="stretch",
                )

    c5, c6 = st.columns(2, gap="medium")
    with c5:
        p = fig_dir / "fig_speed_vs_auc.png"
        if p.exists():
            with st.container(border=True):
                st.image(str(p), caption="图 5：精度-速度-参数量部署权衡（GPU 与 CPU 8 线程）", width="stretch")
    with c6:
        p = fig_dir / "fig_subtype_recall.png"
        if p.exists():
            with st.container(border=True):
                st.image(str(p), caption="图 6：细菌性 vs 病毒性肺炎亚型召回率对比", width="stretch")

    with st.expander("展开查看训练收敛曲线与 Grad-CAM 捷径定量分析图", expanded=False):
        for fname, cap in [
            ("fig_curves_all.png", "4 组代表性模型 Train/Val Loss 与 Val AUC 收敛曲线"),
            ("fig_cam_roi_box.png", "全量 Test 集（N=832 × 3 架构）中央肺野与四角伪影区 Grad-CAM 能量分布"),
            ("fig_gradcam_gallery.png", "Test 集 TP / TN / FP / FN × 3 架构 Grad-CAM 视觉对比画廊"),
        ]:
            fp = fig_dir / fname
            if fp.exists():
                st.image(str(fp), caption=cap, width="stretch")

    st.write("")
    render_section_header("ERROR ANALYSIS", "失败案例交互画廊（Exp-4 MobileNetV2 · Test 集全部 FP & FN）")
    fail_csv = summary_dir / "failure_cases.csv"
    if fail_csv.exists():
        fdf = pd.read_csv(fail_csv)
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
            err_filter = f1.selectbox(
                "按错误类型筛选",
                ["全部错误", "FP（正常误报肺炎）", "FN（肺炎漏诊正常）"],
                key="fail_err_filter",
            )
            sub_filter = f2.selectbox(
                "按真实亚型筛选",
                ["全部亚型", "normal", "bacteria", "virus"],
                key="fail_sub_filter",
            )
            max_show = f3.slider("最多展示条数", min_value=2, max_value=30, value=6, step=2, key="fail_max_show")

            view = fdf.copy()
            if err_filter.startswith("FP"):
                view = view[view["error_type"] == "FP"]
            elif err_filter.startswith("FN"):
                view = view[view["error_type"] == "FN"]
            if sub_filter != "全部亚型":
                view = view[view["subtype"] == sub_filter]

            st.caption(f"当前命中 **{len(view)}** 例（展示前 {min(len(view), max_show)} 例；左为原图、右为 Grad-CAM 叠加）。")

        shown = view.head(max_show).reset_index(drop=True)
        for i in range(0, len(shown), 2):
            cols = st.columns(2, gap="medium")
            for j in range(2):
                if i + j >= len(shown):
                    continue
                row = shown.iloc[i + j]
                img_path = REPO_ROOT / str(row["overlay_rel_path"])
                with cols[j]:
                    with st.container(border=True):
                        badge_cls = "pa-badge-fp" if row["error_type"] == "FP" else "pa-badge-fn"
                        badge_txt = "FP 误报" if row["error_type"] == "FP" else "FN 漏诊"
                        case_id_esc = html.escape(str(row["case_id"]))
                        true_lbl_esc = html.escape(str(row["true_label"]))
                        subtype_esc = html.escape(str(row["subtype"]))
                        prob_esc = html.escape(format_prob(row["prob_pneumonia"]))
                        st.markdown(
                            f'<div class="pa-fail-header">'
                            f'<span><strong>{case_id_esc}</strong> · 真实 <code>{true_lbl_esc} ({subtype_esc})</code></span>'
                            f'<span class="{badge_cls}">{badge_txt} · P={prob_esc}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        if img_path.exists():
                            st.image(str(img_path), width="stretch")
                        st.caption(
                            f"尺寸 {int(row['width'])}×{int(row['height'])} (AR={row['aspect_ratio']:.2f}) · "
                            f"ROI {row['cam_roi_ratio']*100:.0f}% · 四角伪影 {row['cam_corner_ratio']*100:.0f}% · "
                            f"{row['auto_note']}"
                        )
    else:
        st.info("尚未生成失败案例画廊，请运行 `python scripts/failure_gallery.py`。")

    st.write("")
    render_section_header("DATA INTEGRITY", "数据集防泄漏划分卡片（data-v1 冻结快照）")
    stats_path = REPO_ROOT / "data" / "splits" / "split_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("去重后有效胸片", f"{stats.get('total_images_after_dedup', 5824):,}")
        k2.metric("独立患者数", f"{stats.get('total_patients_after_dedup', 3117):,}")
        k3.metric("跨集合患者重叠", "0 位")
        k4.metric("剔除精确重复图", f"{stats.get('duplicates_removed_count', 32)} 张")
        p_split = fig_dir / "eda_split_stats.png"
        if p_split.exists():
            with st.container(border=True):
                st.image(str(p_split), caption="Train / Val / Test 三集合规模与阳性率均衡性验证", width="stretch")
        st.caption(f"划分清单 SHA1：`{stats.get('splits_csv_sha1', '7b0a35eb7add8408f3db039bb98750a9631010c4')}` · 随机种子：`{stats.get('chosen_seed', 2026)}`")


def render_about_and_compliance() -> None:
    """Render Tab 3: Obsidian 2-column floating info cards for architecture, license, limits & privacy."""
    render_section_header("PROJECT & GOVERNANCE", "项目概况、数据许可与技术边界")
    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        render_info_card(
            "工程特性与实验纪律",
            """
            <ul style="margin:0;padding-left:1.15rem;">
                <li><strong>患者级防泄漏划分</strong>：合并原始目录后按 SHA1 全局去重并执行 <code>StratifiedGroupKFold</code>，彻底根除原 Kaggle 划分中 <strong>170 位跨集患者泄漏</strong>。</li>
                <li><strong>受控多架构对比</strong>：固定划分与 <code>bf16</code> 内存缓存流水线，完成 4 组主实验 × 3 种子 + 2 组消融（共 14 次受控训练），严格在验证集冻结阈值、测试集一次性评估。</li>
                <li><strong>自实现 Grad-CAM 捷径审计</strong>：手写 fp32 Grad-CAM 并对全量 832 张测试图定量评估肺野 ROI 与四角伪影占比，结合 20 张人工复核印证迁移学习对捷径的抑制作用。</li>
                <li><strong>零 GPU 重算交互</strong>：概率推理与 <code>decide()</code> 阈值判定、热力图透明度重混合完全解耦。</li>
            </ul>
            """,
            accent="indigo",
        )
        render_info_card(
            "数据来源与开源许可",
            """
            <ul style="margin:0;padding-left:1.15rem;">
                <li><strong>原始论文</strong>：Kermany, D. S., et al. (2018). <em>Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning</em>. Cell, 172(5), 1122–1131.</li>
                <li><strong>数据来源</strong>：广州妇女儿童医疗中心 1–5 岁儿科常规前后位（AP）胸部 X 光片（已彻底匿名化）。</li>
                <li><strong>许可协议</strong>：<strong>Creative Commons Attribution 4.0 (CC BY 4.0)</strong>，通过 Kaggle 镜像 <code>paultimothymooney/chest-xray-pneumonia</code> 获取。</li>
            </ul>
            """,
            accent="teal",
        )

    with col_r:
        render_info_card(
            "已知技术局限与风险边界（诚实披露）",
            """
            <ul style="margin:0;padding-left:1.15rem;">
                <li><strong>儿科域偏移</strong>：训练集仅涵盖 1–5 岁儿童正位胸片，对成人胸片、侧位片或异构医院设备存在分布偏移，<strong>不可用于成人筛查</strong>。</li>
                <li><strong>无开放集 OOD 拒识</strong>：虽会对彩色图、极端宽高比、亮度异常告警，但二分类 Softmax 仍会对非胸片输出概率，不具备非胸片拒识能力。</li>
                <li><strong>采集标记捷径残余</strong>：原始数据存在正常/肺炎宽高比差异（1.23 vs 1.49）与 R/L 铅字、电极片标记；极少数困难漏诊例仍可能出现边缘误激活。</li>
                <li><strong>极端概率截断</strong>：界面已将 <code>≥99.95%</code> / <code>≤0.05%</code> 格式化为 <code>&gt;99.9%</code> / <code>&lt;0.1%</code>，避免误导为 100% 临床确定性。</li>
            </ul>
            """,
            accent="amber",
        )
        render_info_card(
            "隐私保护与复现指引",
            """
            <ul style="margin:0;padding-left:1.15rem;">
                <li><strong>完全离线推理</strong>：预处理、模型前向与 Grad-CAM 均在本地内存完成，上传图像不写盘、不外传；严禁上传含个人隐私的真实医院病历。</li>
                <li><strong>开源仓库</strong>：<a href="https://github.com/Mathekirtus/pneumonia-aid" target="_blank" style="color:#a5b4fc;">https://github.com/Mathekirtus/pneumonia-aid</a>（4 个代表性模型权重随 Release <code>v1.0</code> 发布）。</li>
                <li><strong>一键验证</strong>：<code>pytest -q</code>（31 项全量门禁） · <code>streamlit run src/pneumo/app/streamlit_app.py</code></li>
            </ul>
            """,
            accent="sky",
        )
