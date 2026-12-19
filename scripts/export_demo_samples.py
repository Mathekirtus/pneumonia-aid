"""Export 8 anonymized Test demo samples & manifest.csv for Streamlit frontend (plan v1.1 §3.5)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pneumo.config import REPO_ROOT, load_paths_config


def main() -> int:
    manifest_path = REPO_ROOT / "outputs" / "summary" / "release_weights_manifest.json"
    rel_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Primary demo model: Exp-4 MobileNetV2 (best balance of AUC, F1, size, CPU speed)
    primary = rel_manifest["models"]["exp4"]
    run_id = primary["run_id"]
    rdir = REPO_ROOT / "outputs" / "runs" / run_id

    ckpt = torch.load(rdir / "best.pt", map_location="cpu", weights_only=True)
    thr_bal = float(ckpt["thresholds"]["balanced"])

    preds = pd.read_csv(rdir / "predictions_test.csv")
    splits = pd.read_csv(REPO_ROOT / "data" / "splits" / "splits_v1.csv")
    df = preds.merge(splits[["image_id", "rel_path", "width", "height"]], on="image_id")
    df["ar"] = df["width"] / df["height"]
    df["dist_thr"] = (df["prob_pneumonia"] - thr_bal).abs()

    used: set[str] = set()
    picked: list[tuple[pd.Series, str, str]] = []

    def _pick(cand: pd.DataFrame, n: int, category: str, note_fn) -> None:
        avail = cand[~cand["image_id"].isin(used)]
        for _, row in avail.head(n).iterrows():
            used.add(str(row["image_id"]))
            picked.append((row, category, note_fn(row)))

    # 01-02: Typical NORMAL (TN, prob < 0.1, normal aspect ratio)
    tn_typ = df[(df["label_idx"] == 0) & (df["prob_pneumonia"] < 0.1) & (df["ar"] <= 1.6)].sort_values("prob_pneumonia")
    _pick(tn_typ, 2, "typical_normal", lambda r: f"典型正常胸片（真阴性，宽高比 {r['ar']:.2f}）")

    # 03: Typical BACTERIA PNEUMONIA (TP, prob > 0.9)
    tp_bact = df[(df["subtype"] == "bacteria") & (df["prob_pneumonia"] > 0.9)].sort_values("prob_pneumonia", ascending=False)
    _pick(tp_bact, 1, "typical_pneumonia_bacteria", lambda r: "典型细菌性肺炎（真阳性，高置信度）")

    # 04: Typical VIRUS PNEUMONIA (TP, prob > 0.9)
    tp_vir = df[(df["subtype"] == "virus") & (df["prob_pneumonia"] > 0.9)].sort_values("prob_pneumonia", ascending=False)
    _pick(tp_vir, 1, "typical_pneumonia_virus", lambda r: "典型病毒性肺炎（真阳性，高置信度）")

    # 05-06: Borderline samples (prob closest to balanced threshold, prefer inside ±0.15)
    border = df.sort_values("dist_thr")
    _pick(border, 2, "borderline", lambda r: f"边界样本（概率 {r['prob_pneumonia']:.3f}，接近阈值 {thr_bal:.2f}，拖动滑块可翻转结论）")

    # 07: False Negative (missed pneumonia at balanced threshold)
    fn_df = df[(df["label_idx"] == 1) & (df["prob_pneumonia"] < thr_bal)].sort_values("prob_pneumonia", ascending=False)
    if len(fn_df) == 0:
        fn_df = df[df["label_idx"] == 1].sort_values("prob_pneumonia")
    _pick(fn_df, 1, "false_negative", lambda r: f"典型漏诊案例（FN，{r['subtype']} 亚型，可用于演示高敏感阈值能否救回）")

    # 08: False Positive (normal misclassified as pneumonia)
    fp_df = df[(df["label_idx"] == 0) & (df["prob_pneumonia"] >= thr_bal)].sort_values("prob_pneumonia", ascending=False)
    if len(fp_df) == 0:
        fp_df = df[df["label_idx"] == 0].sort_values("prob_pneumonia", ascending=False)
    _pick(fp_df, 1, "false_positive", lambda r: f"典型误报案例（FP，宽高比 {r['ar']:.2f}，用于展示 Grad-CAM 关注区异常）")

    demo_dir = REPO_ROOT / "demo_samples"
    demo_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old sample_*.jpeg before writing fresh set
    for old in demo_dir.glob("sample_*.jpeg"):
        old.unlink()

    raw_root = load_paths_config()["raw_root"]
    manifest_rows = []
    for i, (row, cat, note) in enumerate(picked, start=1):
        fname = f"sample_{i:02d}.jpeg"
        shutil.copy2(raw_root / row["rel_path"], demo_dir / fname)
        manifest_rows.append(
            {
                "file": fname,
                "image_id": str(row["image_id"]),
                "true_label": "PNEUMONIA" if int(row["label_idx"]) == 1 else "NORMAL",
                "subtype": str(row["subtype"]),
                "prob_pneumonia_exp4": round(float(row["prob_pneumonia"]), 4),
                "category": cat,
                "note": note,
                "source": "Kermany et al. 2018, CC BY 4.0",
            }
        )

    out_csv = demo_dir / "manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n")
    print(f"Exported {len(manifest_rows)} anonymized Test demo samples to {demo_dir}:")
    print(pd.DataFrame(manifest_rows)[["file", "true_label", "subtype", "prob_pneumonia_exp4", "category"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
