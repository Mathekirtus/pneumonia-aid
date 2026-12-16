"""Generate all 5 EDA & split summary figures (plan v1.1 §3.2)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from pneumo.config import REPO_ROOT, load_paths_config
from pneumo.data.parse import scan_canonical_raw

# Configure clean Chinese/English fonts on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def plot_class_distribution(raw_df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    splits_order = ["train", "val", "test"]

    # Left: orig_split x binary label
    ct_bin = (
        raw_df.groupby(["orig_split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(splits_order)
    )
    x = np.arange(len(splits_order))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, ct_bin["NORMAL"], width=w, label="NORMAL（正常）", color="#2a9d8f")
    b2 = axes[0].bar(x + w / 2, ct_bin["PNEUMONIA"], width=w, label="PNEUMONIA（肺炎）", color="#e76f51")
    for bars in (b1, b2):
        for bar in bars:
            h = int(bar.get_height())
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 45, f"{h}", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["原始 train\n(5,216)", "原始 val\n(仅 16!)", "原始 test\n(624)"])
    axes[0].set_ylabel("图像数量（张）")
    axes[0].set_title("原始 Kaggle 划分与类别不平衡（约 2.7:1）")
    axes[0].set_ylim(0, max(ct_bin.values.max() * 1.15, 100))
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: stacked subtypes
    sub_order = ["normal", "bacteria", "virus"]
    ct_sub = (
        raw_df.groupby(["orig_split", "subtype"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=splits_order, columns=sub_order, fill_value=0)
    )
    colors = {"normal": "#2a9d8f", "bacteria": "#e76f51", "virus": "#f4a261"}
    labels_cn = {"normal": "正常 (normal)", "bacteria": "细菌性肺炎 (bacteria)", "virus": "病毒性肺炎 (virus)"}
    bottom = np.zeros(len(splits_order))
    for st in sub_order:
        vals = ct_sub[st].to_numpy()
        axes[1].bar(x, vals, bottom=bottom, width=0.5, label=labels_cn[st], color=colors[st])
        bottom += vals
    for idx, tot in enumerate(bottom):
        axes[1].text(idx, tot + 65, f"{int(tot)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["原始 train", "原始 val", "原始 test"])
    axes[1].set_ylabel("图像数量（张）")
    axes[1].set_title("按亚型（normal / bacteria / virus）堆叠分布")
    axes[1].set_ylim(0, bottom.max() * 1.15)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out = out_dir / "eda_class_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_resolution(raw_df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for lbl, col in [("NORMAL", "#2a9d8f"), ("PNEUMONIA", "#e76f51")]:
        sub = raw_df[raw_df["label"] == lbl]
        axes[0].scatter(sub["width"], sub["height"], s=8, alpha=0.35, label=lbl, color=col)
    axes[0].axvline(224, color="#264653", linestyle="--", linewidth=1.1, label="目标输入 224 px")
    axes[0].axhline(224, color="#264653", linestyle="--", linewidth=1.1)
    axes[0].set_xlabel("原始宽度 width (px)")
    axes[0].set_ylabel("原始高度 height (px)")
    axes[0].set_title("原始图像分辨率分布（按类别着色）")
    axes[0].legend(frameon=False, markerscale=2)
    axes[0].grid(linestyle="--", alpha=0.3)

    aspect = raw_df["width"] / raw_df["height"]
    for lbl, col in [("NORMAL", "#2a9d8f"), ("PNEUMONIA", "#e76f51")]:
        sub_ar = aspect[raw_df["label"] == lbl]
        axes[1].hist(sub_ar, bins=40, range=(0.7, 2.5), alpha=0.55, density=True, label=f"{lbl} (中位数 {sub_ar.median():.2f})", color=col)
    axes[1].axvline(2.0, color="#d62828", linestyle=":", linewidth=1.2, label="前端宽高比警告线 (2.0)")
    axes[1].set_xlabel("宽高比 width / height")
    axes[1].set_ylabel("概率密度")
    axes[1].set_title("原始图像宽高比分布（检查类别分辨率差异）")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    out = out_dir / "eda_resolution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_images_per_patient(raw_df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for ax, (lbl, col) in zip(axes, [("NORMAL", "#2a9d8f"), ("PNEUMONIA", "#e76f51")]):
        sub = raw_df[raw_df["label"] == lbl]
        per_pt = sub.groupby("patient_key").size()
        clipped = per_pt.clip(upper=10)
        counts = clipped.value_counts().sort_index()
        x_labels = [str(k) if k < 10 else "10+" for k in counts.index]
        bars = ax.bar(range(len(counts)), counts.values, color=col, alpha=0.88)
        for bar in bars:
            h = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(counts.values) * 0.015, f"{h}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(x_labels)
        multi_ratio = (per_pt > 1).mean() * 100
        ax.set_xlabel("单个 patient_key 对应图像数")
        ax.set_ylabel("病人数（patient_key 数）")
        ax.set_title(f"{lbl}：共 {len(per_pt)} 组，多图占比 {multi_ratio:.1f}%（最多 {int(per_pt.max())} 张）")
        ax.set_ylim(0, counts.values.max() * 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("同一病人存在多张胸片（必须执行病人级分组防泄漏）", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "eda_images_per_patient.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_samples_grid(raw_df: pd.DataFrame, raw_root: Path, out_dir: Path, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 8, figsize=(14.5, 4.2))
    for row_idx, lbl in enumerate(["NORMAL", "PNEUMONIA"]):
        sub = raw_df[raw_df["label"] == lbl]
        chosen = sub.iloc[rng.choice(len(sub), size=8, replace=False)]
        for col_idx, (_, rec) in enumerate(chosen.iterrows()):
            ax = axes[row_idx, col_idx]
            with Image.open(raw_root / rec["rel_path"]) as im:
                ax.imshow(im.convert("L"), cmap="gray")
            ax.set_title(f"{rec['subtype']}\n{rec['width']}×{rec['height']}", fontsize=8)
            ax.axis("off")
        axes[row_idx, 0].set_ylabel(lbl, fontsize=10, fontweight="bold")

    fig.suptitle("Kaggle 儿科胸部 X 光随机样例（上行：NORMAL，下行：PNEUMONIA）", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "eda_samples_grid.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_split_stats(stats_json: Path, out_dir: Path) -> Path:
    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    splits_order = ["train", "val", "test"]
    labels_cn = ["Train\n(~71.4%)", "Val\n(~14.3%)", "Test\n(~14.3%)"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    x = np.arange(3)

    # Panel 1: Image counts
    imgs = [stats["splits"][k]["num_images"] for k in splits_order]
    b1 = axes[0].bar(x, imgs, color=["#264653", "#2a9d8f", "#e76f51"], width=0.52)
    for bar, v in zip(b1, imgs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 60, f"{v}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_cn)
    axes[0].set_ylabel("图像数量（张）")
    axes[0].set_title(f"去重后新划分图像数（总计 {stats['total_images_after_dedup']}）")
    axes[0].set_ylim(0, max(imgs) * 1.15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Patient counts
    pts = [stats["splits"][k]["num_patients"] for k in splits_order]
    b2 = axes[1].bar(x, pts, color=["#264653", "#2a9d8f", "#e76f51"], width=0.52)
    for bar, v in zip(b2, pts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels_cn)
    axes[1].set_ylabel("独立病人数（patient_key）")
    axes[1].set_title(f"各集合独立病人数（总计 {stats['total_patients_after_dedup']}，零重叠）")
    axes[1].set_ylim(0, max(pts) * 1.15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Positive & subtype rates vs overall
    w = 0.25
    st_list = [("normal", "#2a9d8f", "normal"), ("bacteria", "#e76f51", "bacteria"), ("virus", "#f4a261", "virus")]
    for i, (st, col, name) in enumerate(st_list):
        vals = [stats["splits"][k]["subtype_ratios"][st] * 100 for k in splits_order]
        bars = axes[2].bar(x + (i - 1) * w, vals, width=w, color=col, label=name)
        for bar, v in zip(bars, vals):
            axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels_cn)
    axes[2].set_ylabel("占比 (%)")
    axes[2].set_title("各集合亚型比例均衡性校验（偏差均 ≤ 3pp）")
    axes[2].set_ylim(0, 62)
    axes[2].legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out = out_dir / "eda_split_stats.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    paths = load_paths_config()
    raw_root = paths["raw_root"]
    out_dir = REPO_ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Scanning raw data for EDA figures...")
    records, _ = scan_canonical_raw(raw_root, compute_sha1=False)
    raw_df = pd.DataFrame(records)

    created = [
        plot_class_distribution(raw_df, out_dir),
        plot_resolution(raw_df, out_dir),
        plot_images_per_patient(raw_df, out_dir),
        plot_samples_grid(raw_df, raw_root, out_dir),
    ]

    stats_json = REPO_ROOT / "data" / "splits" / "split_stats.json"
    if stats_json.exists():
        created.append(plot_split_stats(stats_json, out_dir))

    print("Generated EDA figures:")
    for p in created:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
