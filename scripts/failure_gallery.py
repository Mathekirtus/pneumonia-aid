"""Generate Tab2 FN/FP failure gallery and 20-image Grad-CAM manual review sheet (v1.0.1 hardened)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from pneumo.config import REPO_ROOT, load_paths_config
from pneumo.explain.overlay import cam_corner_ratio, cam_roi_ratio
from pneumo.inference import load_bundle, predict

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def _describe_case(row: pd.Series, prob: float, thr: float, roi: float, corner: float) -> str:
    """Build strictly objective metadata tags without unverified radiological diagnosis claims (P2-09)."""
    tags: list[str] = []
    ar = float(row["width"]) / max(1.0, float(row["height"]))
    if ar >= 1.75:
        tags.append(f"宽扁裁剪(AR={ar:.2f})")
    elif ar <= 1.05:
        tags.append(f"偏方构图(AR={ar:.2f})")
    if row["subtype"] in {"virus", "bacteria", "normal"}:
        tags.append(f"标注亚型:{row['subtype']}")
    if abs(prob - thr) < 0.15:
        tags.append("近阈值边界")
    if roi < 0.55 and roi > 0:
        tags.append(f"低肺野聚焦(ROI={roi*100:.0f}%)")
    if corner > 0.10:
        tags.append(f"四角伪影偏高({corner*100:.0f}%)")
    if not tags:
        tags.append("未触发几何/边缘告警")
    return "；".join(tags)


def _save_side_by_side(orig_rgb: Image.Image, overlay_arr: np.ndarray, out_path: Path, target_h: int = 280) -> None:
    """Save EXIF/16-bit aligned display_rgb alongside Grad-CAM overlay (P1-08)."""
    orig = orig_rgb.convert("RGB")
    ov = Image.fromarray(overlay_arr).convert("RGB")
    w, h = orig.size
    new_w = max(64, int(round(w * (target_h / max(1, h)))))
    orig_r = orig.resize((new_w, target_h), Image.Resampling.BILINEAR)
    ov_r = ov.resize((new_w, target_h), Image.Resampling.BILINEAR)

    gap = 8
    canvas = Image.new("RGB", (new_w * 2 + gap, target_h), (24, 28, 34))
    canvas.paste(orig_r, (0, 0))
    canvas.paste(ov_r, (new_w + gap, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88)


def save_manual_review_csv_preserving_grades(
    rev_df: pd.DataFrame,
    csv_path: Path,
    overwrite_manual_review: bool = False,
) -> Path:
    """Never wipe completed human grades/notes in manual_review_20.csv on re-run (P2-09).

    If `csv_path` already exists with any non-empty `grade_A_B_C_D` and `overwrite_manual_review=False`,
    merge preserved human grades/notes by `image_id` into `rev_df` (and also save a fresh blank template
    to `manual_review_20_template.csv`).
    """
    if csv_path.exists() and not overwrite_manual_review:
        existing = pd.read_csv(csv_path, dtype={"grade_A_B_C_D": str, "reviewer_note": str})
        has_grades = (
            "grade_A_B_C_D" in existing.columns
            and existing["grade_A_B_C_D"].fillna("").str.strip().ne("").any()
        )
        if has_grades:
            tpl_path = csv_path.with_name(f"{csv_path.stem}_template.csv")
            rev_df.to_csv(tpl_path, index=False, encoding="utf-8", lineterminator="\n")

            grade_map = {
                str(r["image_id"]): (
                    "" if pd.isna(r.get("grade_A_B_C_D")) else str(r.get("grade_A_B_C_D")).strip(),
                    "" if pd.isna(r.get("reviewer_note")) else str(r.get("reviewer_note")).strip(),
                )
                for _, r in existing.iterrows()
            }
            merged = rev_df.copy()
            merged["grade_A_B_C_D"] = merged["image_id"].map(lambda iid: grade_map.get(str(iid), ("", ""))[0])
            merged["reviewer_note"] = merged["image_id"].map(lambda iid: grade_map.get(str(iid), ("", ""))[1])
            merged.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")
            return tpl_path

    rev_df.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")
    return csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Tab2 failure gallery & 20-image Grad-CAM review sheet.")
    parser.add_argument(
        "--overwrite-manual-review",
        action="store_true",
        help="Explicitly wipe existing grades in outputs/summary/manual_review_20.csv (disabled by default).",
    )
    args = parser.parse_args()

    summary_dir = REPO_ROOT / "outputs" / "summary"
    manifest = json.loads((summary_dir / "release_weights_manifest.json").read_text(encoding="utf-8"))
    exp4_info = manifest["models"]["exp4"]
    exp4_run_id = exp4_info["run_id"]
    exp4_rdir = REPO_ROOT / "outputs" / "runs" / exp4_run_id

    bundle = load_bundle(exp4_rdir / "best.pt", device="auto")
    thr = float(bundle.meta["thresholds"]["balanced"])

    pred = pd.read_csv(exp4_rdir / "predictions_test.csv")
    splits = pd.read_csv(REPO_ROOT / "data" / "splits" / "splits_v1.csv")
    df = pred.merge(splits[["image_id", "rel_path", "width", "height"]], on="image_id")
    df["aspect_ratio"] = df["width"] / df["height"].clip(lower=1)
    df["pred_idx"] = (df["prob_pneumonia"] >= thr).astype(int)

    raw_root = load_paths_config()["raw_root"]
    fail_img_dir = REPO_ROOT / "outputs" / "figures" / "failures"
    fail_img_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export ALL FP & FN failure cases for Tab 2 interactive gallery
    fp_df = df[(df["label_idx"] == 0) & (df["pred_idx"] == 1)].sort_values("prob_pneumonia", ascending=False)
    fn_df = df[(df["label_idx"] == 1) & (df["pred_idx"] == 0)].sort_values("prob_pneumonia", ascending=True)

    fail_records: list[dict[str, Any]] = []
    raw_fp32_by_id: dict[str, float] = {}
    for err_type, sub_df in [("FP", fp_df), ("FN", fn_df)]:
        for rank, (_, row) in enumerate(sub_df.iterrows(), start=1):
            img_path = raw_root / row["rel_path"]
            res = predict(img_path, bundle, threshold=thr, with_cam=True, cam_target="pneumonia")
            cam_arr = res["cam"]
            target_used = "pneumonia"
            if cam_arr is None or float(np.sum(cam_arr)) <= 1e-8:
                res = predict(img_path, bundle, threshold=thr, with_cam=True, cam_target="pred")
                cam_arr = res["cam"]
                target_used = "pred"

            raw_fp32 = float(res["prob_pneumonia"])
            raw_fp32_by_id[str(row["image_id"])] = raw_fp32
            roi = cam_roi_ratio(cam_arr)
            corner = cam_corner_ratio(cam_arr)
            out_rel = Path("outputs") / "figures" / "failures" / f"{err_type}_{rank:02d}.jpg"
            _save_side_by_side(res["display_rgb"], res["overlay"], REPO_ROOT / out_rel)

            fail_records.append(
                {
                    "case_id": f"{err_type}-{rank:02d}",
                    "error_type": err_type,
                    "image_id": row["image_id"],
                    "true_label": "PNEUMONIA" if int(row["label_idx"]) == 1 else "NORMAL",
                    "subtype": row["subtype"],
                    "pred_label": "PNEUMONIA" if int(row["pred_idx"]) == 1 else "NORMAL",
                    "prob_pneumonia": round(float(row["prob_pneumonia"]), 4),
                    "prob_fp32": round(raw_fp32, 4),
                    "threshold": round(thr, 4),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "aspect_ratio": round(float(row["aspect_ratio"]), 2),
                    "cam_target_used": target_used,
                    "cam_roi_ratio": round(roi, 4),
                    "cam_corner_ratio": round(corner, 4),
                    "overlay_rel_path": out_rel.as_posix(),
                    "auto_note": _describe_case(row, float(row["prob_pneumonia"]), thr, roi, corner),
                }
            )

    fail_out = pd.DataFrame(fail_records)
    fail_out.to_csv(summary_dir / "failure_cases.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"Saved {len(fail_out)} failure cases ({len(fp_df)} FP + {len(fn_df)} FN) to outputs/summary/failure_cases.csv")

    # 2. Build 20-image Grad-CAM manual review grid (5 TP, 5 TN, 5 FP, 5 FN, seed=2026)
    # Compare raw unrounded FP32 probability against full-precision thr (P2-09)
    fp_consistent_ids = {
        str(iid) for iid in fp_df["image_id"].tolist() if raw_fp32_by_id.get(str(iid), -1.0) >= thr
    }
    fn_consistent_ids = {
        str(iid) for iid in fn_df["image_id"].tolist() if raw_fp32_by_id.get(str(iid), 2.0) < thr
    }

    rng = np.random.default_rng(2026)
    tp_pool = df[(df["label_idx"] == 1) & (df["pred_idx"] == 1)].reset_index(drop=True)
    tn_pool = df[(df["label_idx"] == 0) & (df["pred_idx"] == 0)].reset_index(drop=True)
    fp_pool = fp_df[fp_df["image_id"].isin(fp_consistent_ids)].reset_index(drop=True)
    fn_pool = fn_df[fn_df["image_id"].isin(fn_consistent_ids)].reset_index(drop=True)

    def _sample_5(pool: pd.DataFrame) -> pd.DataFrame:
        n = min(5, len(pool))
        idxs = sorted(rng.choice(len(pool), size=n, replace=False).tolist())
        return pool.iloc[idxs].reset_index(drop=True)

    groups = [
        ("TP", "TP 正确检出肺炎", _sample_5(tp_pool)),
        ("TN", "TN 正确排除正常", _sample_5(tn_pool)),
        ("FP", "FP 正常误报肺炎", _sample_5(fp_pool)),
        ("FN", "FN 肺炎漏诊正常", _sample_5(fn_pool)),
    ]

    fig, axes = plt.subplots(4, 5, figsize=(17.5, 14.5))
    review_rows: list[dict[str, Any]] = []
    idx_counter = 0

    for r_i, (gcode, gtitle, gdf) in enumerate(groups):
        for c_i in range(5):
            ax = axes[r_i, c_i]
            if c_i >= len(gdf):
                ax.axis("off")
                continue
            idx_counter += 1
            row = gdf.iloc[c_i]
            img_path = raw_root / row["rel_path"]

            preferred_target = "pred" if gcode == "TN" else "pneumonia"
            res = predict(img_path, bundle, threshold=thr, with_cam=True, cam_target=preferred_target)
            cam_arr = res["cam"]
            target_label = "NORMAL" if preferred_target == "pred" and res["pred_label"] == "NORMAL" else "PNEUMONIA"
            if cam_arr is None or float(np.sum(cam_arr)) <= 1e-8:
                fallback = "pred" if preferred_target == "pneumonia" else "pneumonia"
                res = predict(img_path, bundle, threshold=thr, with_cam=True, cam_target=fallback)
                cam_arr = res["cam"]
                target_label = res["pred_label"] if fallback == "pred" else "PNEUMONIA"

            roi = cam_roi_ratio(cam_arr)
            corner = cam_corner_ratio(cam_arr)

            ax.imshow(res["overlay"])
            ax.set_title(
                f"#{idx_counter:02d} [{gcode}] {row['subtype']} | AR={row['aspect_ratio']:.2f}\n"
                f"P(pneu)={res['prob_pneumonia']:.3f} | CAM:{target_label} | ROI={roi*100:.0f}%",
                fontsize=8.5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if c_i == 0:
                ax.set_ylabel(gtitle, fontsize=10, fontweight="bold")

            review_rows.append(
                {
                    "idx": f"#{idx_counter:02d}",
                    "group": gcode,
                    "image_id": row["image_id"],
                    "true_label": "PNEUMONIA" if int(row["label_idx"]) == 1 else "NORMAL",
                    "subtype": row["subtype"],
                    "pred_label": res["pred_label"],
                    "prob_pneumonia": round(float(res["prob_pneumonia"]), 4),
                    "cam_target_used": target_label,
                    "aspect_ratio": round(float(row["aspect_ratio"]), 2),
                    "cam_roi_ratio": round(roi, 4),
                    "cam_corner_ratio": round(corner, 4),
                    "grade_A_B_C_D": "",
                    "reviewer_note": "",
                }
            )

    fig.suptitle(
        "Exp-4 MobileNetV2 独立测试集 20 张 Grad-CAM 人工复核底稿（5 TP / 5 TN / 5 FP / 5 FN，seed=2026）",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.008,
        "人工评级标准：A = 聚焦肺野病灶或清晰肺野区域 | B = 部分聚焦肺野、部分偏至纵隔/膈肌 | "
        "C = 明显依赖四角/文字/电极片/边框等捷径伪影 | D = 热力图分散或难以判定（请填入 outputs/summary/manual_review_20.csv）",
        ha="center",
        fontsize=9.5,
        bbox={"facecolor": "#f8f9fa", "edgecolor": "#adb5bd", "boxstyle": "round,pad=0.4"},
    )
    fig.tight_layout(rect=[0, 0.032, 1, 0.972])
    out_grid = REPO_ROOT / "outputs" / "figures" / "manual_review_20_gradcam.png"
    fig.savefig(out_grid, bbox_inches="tight")
    plt.close(fig)

    rev_df = pd.DataFrame(review_rows)
    csv_target = summary_dir / "manual_review_20.csv"
    written_path = save_manual_review_csv_preserving_grades(
        rev_df, csv_target, overwrite_manual_review=args.overwrite_manual_review
    )
    print(f"Saved 20-image manual review grid to {out_grid} ({out_grid.stat().st_size / 1024:.0f} KB)")
    if written_path != csv_target:
        print(f"Preserved existing human grades in {csv_target}; wrote blank template to {written_path}")
    else:
        print(f"Saved grading CSV to {csv_target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
