"""Generate all 9 publication-quality report & dashboard figures + docs/report_assets.md (§4.4.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

from pneumo.config import REPO_ROOT, load_paths_config
from pneumo.data.dataset import ChestXrayCache, ChestXrayDataset
from pneumo.data.transforms import build_transforms
from pneumo.evaluation.metrics import compute_metrics
from pneumo.explain.gradcam import GradCAM
from pneumo.explain.overlay import cam_corner_ratio, cam_roi_ratio
from pneumo.inference import load_bundle, predict

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

EXP_META = {
    "exp1": {"label": "Exp-1 SimpleCNN (基线)", "short": "Exp-1\nSimpleCNN", "color": "#6c757d"},
    "exp2": {"label": "Exp-2 SimpleCNN (增强+加权)", "short": "Exp-2\nCNN+Aug+WCE", "color": "#f4a261"},
    "exp3": {"label": "Exp-3 ResNet18 (微调)", "short": "Exp-3\nResNet18", "color": "#2a9d8f"},
    "exp4": {"label": "Exp-4 MobileNetV2 (微调)", "short": "Exp-4\nMobileNetV2", "color": "#e76f51"},
}
MAIN_EXPS = ["exp1", "exp2", "exp3", "exp4"]


def _load_rep_runs(summary_dir: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads((summary_dir / "release_weights_manifest.json").read_text(encoding="utf-8"))
    return manifest["models"]


def fig_curves_all(rep_runs: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8))
    for col, eid in enumerate(MAIN_EXPS):
        rdir = REPO_ROOT / "outputs" / "runs" / rep_runs[eid]["run_id"]
        hist = pd.read_csv(rdir / "history.csv")
        best_ep = int(hist.loc[hist["val_roc_auc"].idxmax(), "epoch"])

        ax_loss = axes[0, col]
        ax_loss.plot(hist["epoch"], hist["train_loss"], label="Train Loss", color="#264653", linewidth=1.8)
        ax_loss.plot(hist["epoch"], hist["val_loss"], label="Val Loss", color="#e76f51", linewidth=1.8)
        ax_loss.axvline(best_ep, color="#2a9d8f", linestyle="--", linewidth=1.1, label=f"Best Ep {best_ep}")
        ax_loss.set_title(EXP_META[eid]["label"], fontsize=10, fontweight="bold")
        ax_loss.set_ylabel("Loss" if col == 0 else "")
        ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_loss.grid(linestyle="--", alpha=0.3)
        ax_loss.legend(frameon=False, fontsize=8)

        ax_auc = axes[1, col]
        ax_auc.plot(hist["epoch"], hist["val_roc_auc"], label="Val ROC-AUC", color="#2a9d8f", linewidth=2.0)
        ax_auc.plot(hist["epoch"], hist["val_pr_auc"], label="Val PR-AUC", color="#e9c46a", linewidth=1.8)
        ax_auc.axvline(best_ep, color="#264653", linestyle="--", linewidth=1.1)
        ax_auc.set_xlabel("Epoch")
        ax_auc.set_ylabel("AUC" if col == 0 else "")
        ax_auc.set_ylim(0.88, 1.005)
        ax_auc.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_auc.grid(linestyle="--", alpha=0.3)
        ax_auc.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle("4 组代表性实验训练/验证 Loss 与 Val AUC 收敛曲线", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "fig_curves_all.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_compare_bar(agg_df: pd.DataFrame, out_dir: Path) -> Path:
    sub = agg_df.set_index("exp_id").reindex(MAIN_EXPS)
    metrics = [
        ("test_roc_auc", "ROC-AUC", "#264653"),
        ("test_recall", "Recall (防漏诊)", "#e76f51"),
        ("test_specificity", "Specificity", "#2a9d8f"),
        ("test_f1", "F1-Score", "#f4a261"),
    ]
    x = np.arange(len(MAIN_EXPS))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    for i, (mcol, mlabel, color) in enumerate(metrics):
        means = sub[f"{mcol}_mean"].to_numpy(dtype=float) * 100
        stds = sub[f"{mcol}_std"].to_numpy(dtype=float) * 100
        bars = ax.bar(x + (i - 1.5) * w, means, width=w, yerr=stds, capsize=3, label=mlabel, color=color, alpha=0.92)
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.35, f"{m:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels([EXP_META[e]["short"] for e in MAIN_EXPS], fontsize=9.5)
    ax.set_ylabel("Test 指标（%，3 种子 mean ± std）")
    ax.set_ylim(82, 104.0)
    ax.set_title("4 组主实验独立测试集（Test, N=832）核心指标横向对比（3 随机种子）", fontsize=11.5, fontweight="bold", pad=26)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.09))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out = out_dir / "fig_compare_bar.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_confusion_grid(rep_runs: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
    for ax, eid in zip(axes.flat, MAIN_EXPS):
        rdir = REPO_ROOT / "outputs" / "runs" / rep_runs[eid]["run_id"]
        mt = json.loads((rdir / "metrics_test.json").read_text(encoding="utf-8"))
        tb = mt["at_balanced"]
        cm = np.array([[tb["tn"], tb["fp"]], [tb["fn"], tb["tp"]]], dtype=int)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(620, cm.max()))
        labels_txt = [["TN", "FP (误报)"], ["FN (漏诊)", "TP"]]
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                color = "white" if val > cm.max() * 0.55 else "black"
                ax.text(c, r, f"{val}\n{labels_txt[r][c]}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["预测 NORMAL", "预测 PNEUMONIA"])
        ax.set_yticklabels(["真实 NORMAL", "真实 PNEUMONIA"])
        ax.set_title(
            f"{EXP_META[eid]['label']}\nVal 平衡阈值={tb['threshold']:.3f} | Rec={tb['recall']*100:.1f}% Spec={tb['specificity']*100:.1f}%",
            fontsize=9.5,
        )
    fig.suptitle("4 组代表性模型 Test 集混淆矩阵（使用 Val 冻结平衡阈值）", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "fig_confusion_grid.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_roc_pr(rep_runs: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    for eid in MAIN_EXPS:
        rdir = REPO_ROOT / "outputs" / "runs" / rep_runs[eid]["run_id"]
        pred = pd.read_csv(rdir / "predictions_test.csv")
        mt = json.loads((rdir / "metrics_test.json").read_text(encoding="utf-8"))
        yt = pred["label_idx"].to_numpy()
        yp = pred["prob_pneumonia"].to_numpy()
        ci = mt["bootstrap_auc_ci95"]

        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        auc_val = mt["at_balanced"]["roc_auc"]
        ap_val = mt["at_balanced"]["pr_auc"]

        axes[0].plot(
            fpr, tpr, linewidth=2.0, color=EXP_META[eid]["color"],
            label=f"{EXP_META[eid]['label']} (AUC={auc_val:.4f}, 95%CI [{ci['auc_ci95_low']:.3f},{ci['auc_ci95_high']:.3f}])"
        )
        axes[1].plot(
            rec, prec, linewidth=2.0, color=EXP_META[eid]["color"],
            label=f"{EXP_META[eid]['label']} (AP={ap_val:.4f})"
        )

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6)
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("Test 集 ROC 曲线对比")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].grid(linestyle="--", alpha=0.35)

    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].set_title("Test 集 Precision-Recall 曲线对比")
    axes[1].set_ylim(0.7, 1.01)
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    out = out_dir / "fig_roc_pr.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_threshold_sweeps(rep_runs: dict[str, dict[str, Any]], out_dir: Path) -> list[Path]:
    created = []
    thrs = np.linspace(0.05, 0.95, 91)
    for eid in MAIN_EXPS:
        rdir = REPO_ROOT / "outputs" / "runs" / rep_runs[eid]["run_id"]
        pred = pd.read_csv(rdir / "predictions_test.csv")
        mt = json.loads((rdir / "metrics_test.json").read_text(encoding="utf-8"))
        yt = pred["label_idx"].to_numpy()
        yp = pred["prob_pneumonia"].to_numpy()
        val_thrs = mt["thresholds_from_val"]

        recs, precs, specs, f1s = [], [], [], []
        for t in thrs:
            m = compute_metrics(yt, yp, threshold=float(t))
            recs.append(m["recall"])
            precs.append(m["precision"])
            specs.append(m["specificity"])
            f1s.append(m["f1"])

        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        ax.plot(thrs, recs, label="Recall (防漏诊)", color="#e76f51", linewidth=2.2)
        ax.plot(thrs, specs, label="Specificity (防误报)", color="#2a9d8f", linewidth=2.2)
        ax.plot(thrs, precs, label="Precision", color="#457b9d", linewidth=1.6, linestyle="--")
        ax.plot(thrs, f1s, label="F1-Score", color="#264653", linewidth=1.8)

        ax.axvline(val_thrs["balanced"], color="#1d3557", linestyle=":", linewidth=1.8, label=f"Val 平衡阈值 ({val_thrs['balanced']:.3f})")
        if abs(val_thrs["high_sensitivity"] - val_thrs["balanced"]) > 0.01:
            ax.axvline(val_thrs["high_sensitivity"], color="#e76f51", linestyle="-.", linewidth=1.3, label=f"Val 高敏感 ({val_thrs['high_sensitivity']:.3f})")
        if abs(val_thrs["high_specificity"] - val_thrs["balanced"]) > 0.01:
            ax.axvline(val_thrs["high_specificity"], color="#2a9d8f", linestyle="-.", linewidth=1.3, label=f"Val 高特异 ({val_thrs['high_specificity']:.3f})")

        ax.set_xlabel("判定阈值 Threshold")
        ax.set_ylabel("指标值")
        ax.set_ylim(0.70, 1.02)
        ax.set_title(f"{EXP_META[eid]['label']} — Test 集阈值敏感度扫描曲线（0.05 → 0.95）", fontsize=11, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
        ax.grid(linestyle="--", alpha=0.35)
        fig.tight_layout()
        out = out_dir / f"fig_threshold_sweep_{eid}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        created.append(out)
    return created


def fig_speed_vs_auc(agg_df: pd.DataFrame, out_dir: Path) -> Path:
    sub = agg_df.set_index("exp_id").reindex(MAIN_EXPS)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))

    for panel_idx, (ax, (col_x, title_x)) in enumerate(
        zip(
            axes,
            [("latency_gpu_ms_median_mean", "RTX 5070 GPU 单图延迟 (ms)"), ("latency_cpu_ms_median_mean", "CPU (8 线程) 单图延迟 (ms)")],
        )
    ):
        for eid in MAIN_EXPS:
            row = sub.loc[eid]
            lx = float(row[col_x])
            ly = float(row["test_roc_auc_mean"])
            params = float(row["params_m"])
            ax.scatter(lx, ly, s=max(90, params * 55), color=EXP_META[eid]["color"], alpha=0.85, edgecolors="#222", linewidth=1.0)
            if panel_idx == 1 and eid == "exp4":
                offset, ha = (-10, 6), "right"
            elif eid == "exp3":
                offset, ha = (10, 10), "left"
            else:
                offset, ha = (8, -14), "left"
            ax.annotate(
                f"{EXP_META[eid]['label'].split(' ')[0]} ({params:.2f}M)\n{lx:.2f}ms | {ly:.4f}",
                (lx, ly),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                fontsize=8.5,
            )
        ax.set_xlabel(title_x)
        ax.set_ylabel("Test ROC-AUC (3 种子均值)")
        ax.set_title(f"部署权衡：{title_x.split(' ')[0]} 延迟 vs Test AUC（气泡=参数量）", fontsize=10, fontweight="bold")
        ax.set_ylim(sub["test_roc_auc_mean"].min() - 0.005, min(1.0, sub["test_roc_auc_mean"].max() + 0.004))
        ax.set_xlim(0, sub[col_x].max() * 1.38)
        ax.grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    out = out_dir / "fig_speed_vs_auc.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_subtype_recall(summary_df: pd.DataFrame, out_dir: Path) -> Path:
    records = []
    for _, row in summary_df[summary_df["exp_id"].isin(MAIN_EXPS)].iterrows():
        mt = json.loads((REPO_ROOT / "outputs" / "runs" / str(row["run_id"]) / "metrics_test.json").read_text(encoding="utf-8"))
        sr = mt["subtype_recall_at_balanced"]
        records.append({"exp_id": row["exp_id"], "bacteria": sr["bacteria_recall"] * 100, "virus": sr["virus_recall"] * 100})
    sdf = pd.DataFrame(records)

    x = np.arange(len(MAIN_EXPS))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b_means = [sdf[sdf["exp_id"] == e]["bacteria"].mean() for e in MAIN_EXPS]
    b_stds = [sdf[sdf["exp_id"] == e]["bacteria"].std(ddof=1) for e in MAIN_EXPS]
    v_means = [sdf[sdf["exp_id"] == e]["virus"].mean() for e in MAIN_EXPS]
    v_stds = [sdf[sdf["exp_id"] == e]["virus"].std(ddof=1) for e in MAIN_EXPS]

    bars1 = ax.bar(x - w / 2, b_means, width=w, yerr=b_stds, capsize=3, label="细菌性肺炎 (bacteria)", color="#e76f51")
    bars2 = ax.bar(x + w / 2, v_means, width=w, yerr=v_stds, capsize=3, label="病毒性肺炎 (virus)", color="#f4a261")
    for bars, stds in ((bars1, b_stds), (bars2, v_stds)):
        for b, s in zip(bars, stds):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + s + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([EXP_META[e]["short"] for e in MAIN_EXPS])
    ax.set_ylabel("Test Recall（%，3 种子 mean ± std）")
    ax.set_ylim(84, 103.5)
    ax.set_title("Test 集按肺炎亚型（细菌 vs 病毒）召回率对比（病毒性浸润更弥散，普遍更易漏诊）", fontsize=10.5, fontweight="bold", pad=26)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.09))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out = out_dir / "fig_subtype_recall.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_gradcam_gallery_and_roi(
    rep_runs: dict[str, dict[str, Any]],
    out_dir: Path,
    summary_dir: Path,
) -> tuple[Path, Path]:
    """Generate fig_gradcam_gallery.png (TP/TN/FP/FN x 3 archs) & full-Test fig_cam_roi_box.png."""
    arch_exps = ["exp1", "exp3", "exp4"]
    arch_titles = ["Exp-1 SimpleCNN", "Exp-3 ResNet18", "Exp-4 MobileNetV2"]
    bundles = {
        e: load_bundle(REPO_ROOT / "outputs" / "runs" / rep_runs[e]["run_id"] / "best.pt", device="auto")
        for e in arch_exps
    }

    # 1. Pick 1 TP, 1 TN, 1 FP, 1 FN from Test using Exp-4 predictions
    exp4_rdir = REPO_ROOT / "outputs" / "runs" / rep_runs["exp4"]["run_id"]
    pred4 = pd.read_csv(exp4_rdir / "predictions_test.csv")
    splits = pd.read_csv(REPO_ROOT / "data" / "splits" / "splits_v1.csv")
    df4 = pred4.merge(splits[["image_id", "rel_path", "width", "height"]], on="image_id")
    thr4 = float(bundles["exp4"].meta["thresholds"]["balanced"])

    tp_row = df4[(df4["label_idx"] == 1) & (df4["prob_pneumonia"] > 0.95)].sort_values("prob_pneumonia", ascending=False).iloc[0]
    tn_row = df4[(df4["label_idx"] == 0) & (df4["prob_pneumonia"] < 0.05)].sort_values("prob_pneumonia").iloc[0]
    fp_cands = df4[(df4["label_idx"] == 0) & (df4["prob_pneumonia"] >= thr4)].sort_values("prob_pneumonia", ascending=False)
    fp_row = fp_cands.iloc[0] if len(fp_cands) else df4[df4["label_idx"] == 0].sort_values("prob_pneumonia", ascending=False).iloc[0]
    fn_cands = df4[(df4["label_idx"] == 1) & (df4["prob_pneumonia"] < thr4)].sort_values("prob_pneumonia", ascending=False)
    fn_row = fn_cands.iloc[0] if len(fn_cands) else df4[df4["label_idx"] == 1].sort_values("prob_pneumonia").iloc[0]

    raw_root = load_paths_config()["raw_root"]
    gallery_cases = [
        ("TP 典型肺炎", tp_row),
        ("TN 典型正常", tn_row),
        ("FP 典型误报", fp_row),
        ("FN 典型漏诊", fn_row),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(11.5, 13.8))
    for r, (clbl, row) in enumerate(gallery_cases):
        img_path = raw_root / row["rel_path"]
        for c, (e, title) in enumerate(zip(arch_exps, arch_titles)):
            res = predict(img_path, bundles[e], with_cam=True, cam_target="pneumonia")
            ax = axes[r, c]
            ax.imshow(res["overlay"])
            ax.set_title(
                f"{title}\nP={res['prob_pneumonia']:.3f} ({res['pred_label']}) | ROI={res['cam_roi_ratio']*100:.0f}%",
                fontsize=9,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{clbl}\n({row['subtype']}, {int(row['width'])}×{int(row['height'])})", fontsize=9, fontweight="bold")
    fig.suptitle("独立测试集（Test）TP / TN / FP / FN × 3 架构 Grad-CAM 对比画廊", fontsize=12.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.968])
    out_gallery = out_dir / "fig_gradcam_gallery.png"
    fig.savefig(out_gallery, bbox_inches="tight")
    plt.close(fig)

    # 2. Full-Test CAM ROI & corner energy statistics across all 832 Test images x 3 architectures
    paths = load_paths_config()
    cache = ChestXrayCache(paths["cache_root"] / "cache_256_v1.npz")
    eval_tf = build_transforms(train=False, augment=False, input_size=224)
    test_ds = ChestXrayDataset("test", transform=eval_tf, cache=cache)

    roi_rows = []
    for e, title in zip(arch_exps, arch_titles):
        b = bundles[e]
        rdir = REPO_ROOT / "outputs" / "runs" / rep_runs[e]["run_id"]
        pred_e = pd.read_csv(rdir / "predictions_test.csv").set_index("image_id")
        thr_e = float(b.meta["thresholds"]["balanced"])
        gcam = GradCAM(b.model, b.gradcam_layer)

        for idx in range(len(test_ds)):
            x, y = test_ds[idx]
            iid = test_ds.image_ids[idx]
            prob = float(pred_e.loc[iid, "prob_pneumonia"])
            pred_lbl = 1 if prob >= thr_e else 0
            correct = pred_lbl == int(y)
            cam = gcam(x.unsqueeze(0).to(b.device), class_idx=1, out_size=(224, 224))
            roi_rows.append(
                {
                    "exp_id": e,
                    "model_label": title,
                    "image_id": iid,
                    "label_idx": int(y),
                    "prob_pneumonia": prob,
                    "correct": correct,
                    "cam_roi_ratio": round(cam_roi_ratio(cam), 4),
                    "cam_corner_ratio": round(cam_corner_ratio(cam), 4),
                }
            )

    roi_df = pd.DataFrame(roi_rows)
    roi_df.to_csv(summary_dir / "cam_roi_stats.csv", index=False, encoding="utf-8", lineterminator="\n")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    positions_c = np.arange(len(arch_exps)) * 2.4
    positions_e = positions_c + 0.85

    for ax, (col_metric, y_title, panel_title) in zip(
        axes,
        [
            ("cam_roi_ratio", "中央肺野参考框能量占比", "中央肺野能量占比（越高越聚焦肺野）"),
            ("cam_corner_ratio", "四角 15%×15% 边缘能量占比", "四角伪影区能量占比（越低越少依赖边缘标记）"),
        ],
    ):
        data_c = [roi_df[(roi_df["exp_id"] == e) & (roi_df["correct"])][col_metric].to_numpy() * 100 for e in arch_exps]
        data_e = [roi_df[(roi_df["exp_id"] == e) & (~roi_df["correct"])][col_metric].to_numpy() * 100 for e in arch_exps]
        bp1 = ax.boxplot(data_c, positions=positions_c, widths=0.65, patch_artist=True, showfliers=False)
        bp2 = ax.boxplot(data_e, positions=positions_e, widths=0.65, patch_artist=True, showfliers=False)
        for p in bp1["boxes"]:
            p.set_facecolor("#2a9d8f")
            p.set_alpha(0.75)
        for p in bp2["boxes"]:
            p.set_facecolor("#e76f51")
            p.set_alpha(0.75)
        ax.set_xticks(positions_c + 0.425)
        ax.set_xticklabels(arch_titles, fontsize=9)
        ax.set_ylabel(f"{y_title} (%)")
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["预测正确 (Correct)", "预测错误 (Error)"], frameon=False, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("独立测试集（全量 N=832）Grad-CAM 空间能量分布与捷径学习定量分析", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_roi = out_dir / "fig_cam_roi_box.png"
    fig.savefig(out_roi, bbox_inches="tight")
    plt.close(fig)
    return out_gallery, out_roi


def write_report_assets_doc(out_dir: Path) -> None:
    content = """# 报告与看板图表资产对照表（Report Assets Map）

> 本表确保课程报告与 Streamlit 看板中的每一张图表均可由单条命令从 `outputs/` 自动复现，杜绝手工拼图（plan v1.1 §0.2 & §4.4.3）。

| 图表文件 | 生成命令 | 报告章节 | 看板位置 |
| :--- | :--- | :---: | :---: |
| `outputs/figures/eda_class_distribution.png` | `python scripts/eda.py` | §3 数据集 | — |
| `outputs/figures/eda_resolution.png` | `python scripts/eda.py` | §3 / §6 捷径分析 | — |
| `outputs/figures/eda_images_per_patient.png` | `python scripts/eda.py` | §3 防泄漏依据 | — |
| `outputs/figures/eda_samples_grid.png` | `python scripts/eda.py` | §3 数据样例 | — |
| `outputs/figures/eda_split_stats.png` | `python scripts/eda.py` | §3 划分均衡性 | Tab2 数据卡片 |
| `outputs/figures/fig_curves_all.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 收敛曲线 | Tab2 看板 |
| `outputs/figures/fig_compare_bar.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 主对比图 | Tab2 看板 |
| `outputs/figures/fig_confusion_grid.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 混淆矩阵 | Tab2 看板 |
| `outputs/figures/fig_roc_pr.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 ROC / PR | Tab2 看板 |
| `outputs/figures/fig_threshold_sweep_{exp1..exp4}.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 阈值扫描 | Tab2 看板（随模型联动） |
| `outputs/figures/fig_speed_vs_auc.png` | `python scripts/make_figures.py --summary outputs/summary` | §5 部署权衡 | Tab2 看板 |
| `outputs/figures/fig_subtype_recall.png` | `python scripts/make_figures.py --summary outputs/summary` | §6 亚型分析 | Tab2 看板 |
| `outputs/figures/fig_gradcam_gallery.png` | `python scripts/make_figures.py --summary outputs/summary` | §6 可解释性 | Tab2 看板 |
| `outputs/figures/fig_cam_roi_box.png` | `python scripts/make_figures.py --summary outputs/summary` | §6 捷径定量 | Tab2 看板 |
| `outputs/figures/manual_review_20_gradcam.png` | `python scripts/failure_gallery.py` | §6 人工复核 | Tab2 失败画廊 |
"""
    (REPO_ROOT / "docs" / "report_assets.md").write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 9 report & dashboard figures.")
    parser.add_argument("--summary", default="outputs/summary", help="Summary CSV directory.")
    parser.add_argument("--out-dir", default="outputs/figures", help="Output PNG directory.")
    args = parser.parse_args()

    summary_dir = REPO_ROOT / args.summary
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(summary_dir / "experiments_summary.csv")
    agg_df = pd.read_csv(summary_dir / "experiments_summary_agg.csv")
    rep_runs = _load_rep_runs(summary_dir)

    created: list[Path] = []
    created.append(fig_curves_all(rep_runs, out_dir))
    created.append(fig_compare_bar(agg_df, out_dir))
    created.append(fig_confusion_grid(rep_runs, out_dir))
    created.append(fig_roc_pr(rep_runs, out_dir))
    created.extend(fig_threshold_sweeps(rep_runs, out_dir))
    created.append(fig_speed_vs_auc(agg_df, out_dir))
    created.append(fig_subtype_recall(summary_df, out_dir))
    g_path, r_path = fig_gradcam_gallery_and_roi(rep_runs, out_dir, summary_dir)
    created.extend([g_path, r_path])
    write_report_assets_doc(out_dir)

    print(f"Generated {len(created)} figures in {out_dir} and updated docs/report_assets.md:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
