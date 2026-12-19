"""Reusable visualization & layout helpers for the 3-Tab Streamlit app (W3 Task 3.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from pneumo.app.texts import format_prob
from pneumo.config import REPO_ROOT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_prob_bar_chart(prob_norm: float, prob_pneu: float, threshold: float) -> plt.Figure:
    """Render a crisp Matplotlib horizontal bar chart with threshold line (replaces blank st.bar_chart)."""
    fig, ax = plt.subplots(figsize=(5.8, 2.05), dpi=160)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    labels = ["NORMAL\n(正常)", "PNEUMONIA\n(肺炎)"]
    values = [float(prob_norm), float(prob_pneu)]
    colors = ["#2a9d8f", "#e76f51" if prob_pneu >= threshold else "#f4a261"]

    bars = ax.barh(labels, values, height=0.52, color=colors, edgecolor="#1e293b", linewidth=0.6, alpha=0.92)
    ax.axvline(threshold, color="#1d3557", linestyle="--", linewidth=1.6, label=f"判定阈值 ({threshold:.2f})")

    for bar, val in zip(bars, values):
        txt = format_prob(val)
        if val > 0.80:
            ax.text(val - 0.03, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="right", color="white", fontsize=9.5, fontweight="bold")
        else:
            ax.text(val + 0.025, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", color="#0f172a", fontsize=9.5, fontweight="bold")

    ax.set_xlim(0.0, 1.06)
    ax.set_xlabel("模型输出概率（Softmax）", fontsize=8.5, color="#334155")
    ax.tick_params(colors="#1e293b", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#94a3b8")
    ax.legend(frameon=False, loc="lower right", fontsize=8.0)
    fig.tight_layout(pad=0.6)
    return fig


def infer_exp_id(label: str, meta: dict[str, Any]) -> str:
    """Map selected model label / meta to canonical exp_id ('exp1'..'exp4') for synchronized charts."""
    low = f"{label} {meta.get('exp_id', '')}".lower()
    for eid in ("exp4", "exp3", "exp2", "exp1"):
        if eid in low:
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

    st.subheader("1. 四组受控实验独立测试集（Test, N=832）汇总对比")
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
        st.dataframe(disp, width="stretch", hide_index=True)
        st.caption(
            "说明：所有实验阈值均在验证集（Val）上按 Youden J 冻结后一次性评估独立测试集（Test），严格杜绝测试集调参。"
            "Exp-4 MobileNetV2 在 Test ROC-AUC（0.9951）与 PR-AUC（0.9982）上双双领先，且体积仅为 ResNet18 的 1/5（8.7 MB vs 42.7 MB）、CPU 推理快 1.47×。"
        )
    else:
        st.warning("未找到 `outputs/summary/experiments_summary_agg.csv`，请先运行实验汇总与评估脚本。")

    st.divider()
    st.subheader("2. 核心评估与部署权衡图表")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        p = fig_dir / "fig_compare_bar.png"
        if p.exists():
            st.image(str(p), caption="图 1：4 组主实验 Test 集核心指标横向对比（3 随机种子 mean ± std）", width="stretch")
    with c2:
        p = fig_dir / "fig_roc_pr.png"
        if p.exists():
            st.image(str(p), caption="图 2：Test 集 ROC 曲线（含 1,000 次 bootstrap 95% CI）与 PR 曲线", width="stretch")

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        p = fig_dir / "fig_confusion_grid.png"
        if p.exists():
            st.image(str(p), caption="图 3：4 组代表性模型 Test 集混淆矩阵（Val 冻结平衡阈值）", width="stretch")
    with c4:
        sweep_path = fig_dir / f"fig_threshold_sweep_{active_exp_id}.png"
        if not sweep_path.exists():
            sweep_path = fig_dir / "fig_threshold_sweep_exp4.png"
        if sweep_path.exists():
            st.image(
                str(sweep_path),
                caption=f"图 4：当前选中模型组（{active_exp_id.upper()}）Test 集阈值敏感度扫描曲线（随侧边栏模型联动）",
                width="stretch",
            )

    c5, c6 = st.columns(2, gap="medium")
    with c5:
        p = fig_dir / "fig_speed_vs_auc.png"
        if p.exists():
            st.image(str(p), caption="图 5：精度-速度-参数量部署权衡（GPU 与 CPU 8 线程）", width="stretch")
    with c6:
        p = fig_dir / "fig_subtype_recall.png"
        if p.exists():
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

    st.divider()
    st.subheader("3. 失败案例交互画廊（Exp-4 MobileNetV2 · Test 集全部 FP & FN）")
    fail_csv = summary_dir / "failure_cases.csv"
    if fail_csv.exists():
        fdf = pd.read_csv(fail_csv)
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

        st.caption(f"当前命中 **{len(view)}** 例（展示前 {min(len(view), max_show)} 例；每张图左侧为原图、右侧为 Grad-CAM 叠加）。")
        shown = view.head(max_show).reset_index(drop=True)
        for i in range(0, len(shown), 2):
            cols = st.columns(2, gap="medium")
            for j in range(2):
                if i + j >= len(shown):
                    continue
                row = shown.iloc[i + j]
                img_path = REPO_ROOT / str(row["overlay_rel_path"])
                with cols[j]:
                    badge = "🟠 FP 误报" if row["error_type"] == "FP" else "🔴 FN 漏诊"
                    st.markdown(f"**{row['case_id']} · {badge}** | 真实 `{row['true_label']} ({row['subtype']})` | P={format_prob(row['prob_pneumonia'])}")
                    if img_path.exists():
                        st.image(str(img_path), width="stretch")
                    st.caption(
                        f"尺寸 {int(row['width'])}×{int(row['height'])} (AR={row['aspect_ratio']:.2f}) | "
                        f"肺野 ROI={row['cam_roi_ratio']*100:.0f}% | 四角伪影={row['cam_corner_ratio']*100:.0f}% | "
                        f"特征：{row['auto_note']}"
                    )
    else:
        st.info("尚未生成失败案例画廊，请运行 `python scripts/failure_gallery.py`。")

    st.divider()
    st.subheader("4. 数据集防泄漏划分卡片（`data-v1` 冻结快照）")
    stats_path = REPO_ROOT / "data" / "splits" / "split_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("去重后有效胸片", f"{stats.get('total_images_after_dedup', 5824):,}")
        k2.metric("独立患者数", f"{stats.get('total_patients', 3117):,}")
        k3.metric("跨集合患者重叠", "0 位（严格隔离）")
        k4.metric("剔除精确重复图", f"{stats.get('duplicates_removed', 32)} 张")
        p_split = fig_dir / "eda_split_stats.png"
        if p_split.exists():
            st.image(str(p_split), caption="Train / Val / Test 三集合规模与阳性率均衡性验证", width="stretch")
        st.caption(f"划分清单 SHA1：`{stats.get('splits_sha1', '7b0a35eb7add8408f3db039bb98750a9631010c4')}` | 随机种子：`{stats.get('chosen_seed', 2026)}`")


def render_about_and_compliance() -> None:
    """Render Tab 3: Project background, CC BY 4.0 license, limitations, privacy & links."""
    st.subheader("项目简介与工程特性")
    st.markdown(
        """
**Pneumonia-Aid** 是《人工智能导论（理工）》课程单人独立完成的端到端医学影像辅助筛查与可解释可视化系统：
- **防数据泄漏划分**：合并原始目录后按 SHA1 全局去重并按 `patient_key` 执行 `StratifiedGroupKFold` 划分，根除原 Kaggle 测试集与训练集间的 **170 位跨集患者泄漏**；
- **受控多架构实验**：固定同一份划分与 `bf16` 内存缓存训练流水线，完成 **4 组主实验 × 3 随机种子 + 2 组消融（共 14 次受控训练）**，严格遵守验证集定阈值、封存测试集一次性评估原则；
- **自实现 Grad-CAM 与捷径审计**：手写 fp32 Grad-CAM 并对全量 832 张独立测试胸片计算中央肺野聚焦度（ROI）与四角边缘伪影能量占比，定量验证迁移学习（MobileNetV2 / ResNet18）较从零训练 SimpleCNN 显著降低边缘伪影依赖；
- **人机协同阈值调控**：推理概率与阈值判定完全解耦（`decide()`），拖动阈值滑块或 Grad-CAM 透明度滑块均**零 GPU 重算、即时响应**。
"""
    )

    st.subheader("数据来源与开源许可")
    st.markdown(
        """
- **原始论文与数据集**：Kermany, D. S., et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*. Cell, 172(5), 1122–1131.
- **数据采集源**：广州妇女儿童医疗中心（Guangzhou Women and Children's Medical Center）1–5 岁儿科常规前后位（AP）胸部 X 光片（已彻底匿名化）。
- **许可协议**：**Creative Commons Attribution 4.0 International (CC BY 4.0)**；本项目通过 Kaggle 镜像 `paultimothymooney/chest-xray-pneumonia` 获取。
"""
    )

    st.subheader("已知技术局限与风险边界（诚实披露）")
    st.warning(
        """
1. **儿科域偏移（Domain Shift）**：训练集仅涵盖 1–5 岁儿童正位胸片；对成人胸片、侧位片或不同医院/X 光机设备成像存在明显分布偏移，**不可泛化用于成人筛查**。
2. **缺乏非胸片 OOD 拒识**：系统虽会对非灰度彩色图、极端宽高比和过暗/过亮图发出校验告警，但二分类 Softmax 仍会对自然风景/物体照片输出概率值，**无开放集拒识能力**。
3. **数据集采集捷径残余**：EDA 发现原数据中正常片与肺炎片存在宽高比分布差异（中位数 1.23 vs 1.49）及 R/L 铅字、电极片等采集标记；即便 MobileNetV2 将四角伪影占比压至约 3%，极少数困难样本仍会出现边缘误激活。
4. **概率校准与极端置信度**：交叉熵训练模型存在概率两极化倾向，本系统在界面层将 `≥99.95%` / `≤0.05%` 截断显示为 `>99.9%` / `<0.1%`，明确提示非 100% 临床确定性。
"""
    )

    st.subheader("隐私与复现信息")
    st.markdown(
        """
- **隐私保护**：所有预处理、模型推理与 Grad-CAM 均在本地设备内存完成，上传图像不写盘、不上传至任何第三方云端；仍请切勿上传包含个人身份信息的真实医院病历。
- **开源代码与权重**：[https://github.com/Mathekirtus/pneumonia-aid](https://github.com/Mathekirtus/pneumonia-aid)（4 个代表性模型权重随 GitHub Release `v1.0` 提供）。
- **快速自检命令**：`pytest -q`（31 项单元与集成门禁测试） | `streamlit run src/pneumo/app/streamlit_app.py`
"""
    )
