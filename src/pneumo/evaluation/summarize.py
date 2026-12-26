"""Aggregate all non-smoke runs into experiments_summary.csv and experiments_summary_agg.csv (§4.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from pneumo.config import REPO_ROOT
from pneumo.models.factory import build_model, count_params

SUMMARY_COLUMNS = [
    "exp_id",
    "model_name",
    "pretrained",
    "augment",
    "class_weight",
    "seed",
    "run_id",
    "best_epoch",
    "epochs_ran",
    "train_time_min",
    "params_m",
    "weight_mb",
    "val_roc_auc",
    "val_pr_auc",
    "val_recall_at_balanced",
    "val_specificity_at_balanced",
    "val_f1_at_balanced",
    "thr_balanced",
    "thr_high_sens",
    "thr_high_spec",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_specificity",
    "test_f1",
    "test_roc_auc",
    "test_pr_auc",
    "test_tn",
    "test_fp",
    "test_fn",
    "test_tp",
    "test_recall_at_high_sens",
    "test_specificity_at_high_sens",
    "latency_gpu_ms_median",
    "latency_gpu_ms_p95",
    "latency_cpu_ms_median",
    "latency_cpu_ms_p95",
    "git_commit",
    "split_sha1",
]


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def summarize_runs(
    runs_dir: str | Path = "outputs/runs",
    out_dir: str | Path = "outputs/summary",
    test_metrics_dir: str | Path | None = None,
    allow_overwrite_frozen: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs_root = Path(runs_dir)
    if not runs_root.is_absolute():
        runs_root = REPO_ROOT / runs_root
    summary_root = Path(out_dir)
    if not summary_root.is_absolute():
        summary_root = REPO_ROOT / summary_root

    # B2: Never silently overwrite frozen Test summary directory (contains test_eval_audit.json)
    if (summary_root / "test_eval_audit.json").exists() and not allow_overwrite_frozen:
        raise RuntimeError(
            f"Refusing to overwrite frozen Test summary directory: {summary_root} (test_eval_audit.json exists). "
            "Pass a separate --out-dir (e.g. outputs/summary_dev) or --allow-overwrite-frozen."
        )
    summary_root.mkdir(parents=True, exist_ok=True)

    test_override_root: Path | None = None
    if test_metrics_dir is not None:
        test_override_root = Path(test_metrics_dir)
        if not test_override_root.is_absolute():
            test_override_root = REPO_ROOT / test_override_root

    rows: list[dict[str, Any]] = []
    if runs_root.exists():
        for rdir in sorted(runs_root.iterdir()):
            if not rdir.is_dir() or rdir.name.startswith("smoke_"):
                continue
            ckpt_path = rdir / "best.pt"
            hist_path = rdir / "history.csv"
            if not ckpt_path.exists() or not hist_path.exists():
                continue

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            cfg = ckpt["train_config"]
            hist = pd.read_csv(hist_path)
            val_json = _load_json_if_exists(rdir / "metrics_val.json")
            # B1: When test_metrics_dir is supplied (e.g. forced rerun), read ONLY that run's isolated metrics
            if test_override_root is not None:
                test_json = _load_json_if_exists(test_override_root / f"{rdir.name}_metrics_test.json")
            else:
                test_json = _load_json_if_exists(rdir / "metrics_test.json")
            lat_json = _load_json_if_exists(rdir / "latency.json")

            model = build_model(ckpt["model_name"], **ckpt["arch_kwargs"])
            params_m = round(count_params(model) / 1e6, 3)
            weight_mb = round(ckpt_path.stat().st_size / (1024**2), 2)
            thr = ckpt.get("thresholds", {})

            row: dict[str, Any] = {col: np.nan for col in SUMMARY_COLUMNS}
            row.update(
                {
                    "exp_id": str(cfg.get("exp_id", "unknown")),
                    "model_name": str(ckpt["model_name"]),
                    "pretrained": bool(cfg["model"].get("pretrained", False)),
                    "augment": bool(cfg.get("augment", False)),
                    "class_weight": str(cfg["loss"].get("class_weight") or "none"),
                    "seed": int(ckpt["seed"]),
                    "run_id": rdir.name,
                    "best_epoch": int(ckpt["best_val"]["epoch"]),
                    "epochs_ran": int(len(hist)),
                    "train_time_min": round(float(hist["epoch_time_s"].sum()) / 60.0, 2),
                    "params_m": params_m,
                    "weight_mb": weight_mb,
                    "val_roc_auc": round(float(ckpt["best_val"]["roc_auc"]), 4),
                    "val_pr_auc": round(float(ckpt["best_val"]["pr_auc"]), 4),
                    "thr_balanced": thr.get("balanced", np.nan),
                    "thr_high_sens": thr.get("high_sensitivity", np.nan),
                    "thr_high_spec": thr.get("high_specificity", np.nan),
                    "git_commit": str(ckpt.get("git_commit") or "unknown"),
                    "split_sha1": str(ckpt.get("split_file_sha1") or "").strip(),
                }
            )

            if val_json:
                vb = val_json["at_balanced"]
                row["val_recall_at_balanced"] = round(float(vb["recall"]), 4)
                row["val_specificity_at_balanced"] = round(float(vb["specificity"]), 4)
                row["val_f1_at_balanced"] = round(float(vb["f1"]), 4)

            if test_json:
                tb = test_json["at_balanced"]
                ths = test_json["at_high_sensitivity"]
                row.update(
                    {
                        "test_accuracy": round(float(tb["accuracy"]), 4),
                        "test_precision": round(float(tb["precision"]), 4),
                        "test_recall": round(float(tb["recall"]), 4),
                        "test_specificity": round(float(tb["specificity"]), 4),
                        "test_f1": round(float(tb["f1"]), 4),
                        "test_roc_auc": round(float(tb["roc_auc"]), 4),
                        "test_pr_auc": round(float(tb["pr_auc"]), 4),
                        "test_tn": int(tb["tn"]),
                        "test_fp": int(tb["fp"]),
                        "test_fn": int(tb["fn"]),
                        "test_tp": int(tb["tp"]),
                        "test_recall_at_high_sens": round(float(ths["recall"]), 4),
                        "test_specificity_at_high_sens": round(float(ths["specificity"]), 4),
                    }
                )

            if lat_json:
                row["latency_gpu_ms_median"] = lat_json.get("gpu_ms_median", np.nan)
                row["latency_gpu_ms_p95"] = lat_json.get("gpu_ms_p95", np.nan)
                row["latency_cpu_ms_median"] = lat_json.get("cpu_ms_median", np.nan)
                row["latency_cpu_ms_p95"] = lat_json.get("cpu_ms_p95", np.nan)

            rows.append(row)

    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if len(df) > 0:
        # B3: Reject missing/empty split_sha1 as well as mixed splits
        raw_splits = df["split_sha1"].fillna("").astype(str).str.strip()
        if (raw_splits == "").any():
            bad_runs = df.loc[raw_splits == "", "run_id"].tolist()
            raise ValueError(f"Missing/empty split_sha1 in summarized runs: {bad_runs}")
        unique_splits = raw_splits.unique().tolist()
        if len(unique_splits) > 1:
            raise ValueError(f"Mixed split_sha1 detected across summarized runs: {unique_splits}")

        # B2: Prioritize Test-evaluated runs over Val-only retrains when deduplicating (exp_id, seed)
        df = df.assign(_has_test=df["test_roc_auc"].notna().astype(int))
        df = df.sort_values(["exp_id", "seed", "_has_test", "run_id"]).reset_index(drop=True)
        dup_mask = df.duplicated(subset=["exp_id", "seed"], keep="last")
        if dup_mask.any():
            dropped = df.loc[dup_mask, "run_id"].tolist()
            print(f"WARNING: Duplicate (exp_id, seed) runs deduplicated (preferring Test-evaluated, latest): {dropped}")
            df = df.loc[~dup_mask].reset_index(drop=True)
        df = df.drop(columns=["_has_test"])
    df.to_csv(summary_root / "experiments_summary.csv", index=False, encoding="utf-8", lineterminator="\n")

    # Aggregate mean +/- std per exp_id
    agg_rows: list[dict[str, Any]] = []
    metric_cols = [
        "train_time_min",
        "val_roc_auc",
        "val_pr_auc",
        "val_recall_at_balanced",
        "val_specificity_at_balanced",
        "val_f1_at_balanced",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_specificity",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "test_recall_at_high_sens",
        "test_specificity_at_high_sens",
        "latency_gpu_ms_median",
        "latency_cpu_ms_median",
    ]
    if len(df) > 0:
        for exp_id, grp in df.groupby("exp_id", sort=True):
            rec: dict[str, Any] = {
                "exp_id": exp_id,
                "model_name": grp["model_name"].iloc[0],
                "pretrained": bool(grp["pretrained"].iloc[0]),
                "augment": bool(grp["augment"].iloc[0]),
                "class_weight": grp["class_weight"].iloc[0],
                "n_seeds": int(len(grp)),
                "params_m": float(grp["params_m"].iloc[0]),
                "weight_mb": float(grp["weight_mb"].iloc[0]),
            }
            for col in metric_cols:
                vals = grp[col].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    rec[f"{col}_mean"] = np.nan
                    rec[f"{col}_std"] = np.nan
                else:
                    rec[f"{col}_mean"] = round(float(np.mean(vals)), 4)
                    rec[f"{col}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
            agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(summary_root / "experiments_summary_agg.csv", index=False, encoding="utf-8", lineterminator="\n")
    return df, agg_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize all non-smoke experiment runs.")
    parser.add_argument("--runs-dir", default="outputs/runs")
    parser.add_argument("--out-dir", default="outputs/summary")
    parser.add_argument(
        "--allow-overwrite-frozen",
        action="store_true",
        help="Explicitly allow overwriting a summary directory containing test_eval_audit.json.",
    )
    args = parser.parse_args()

    df, agg_df = summarize_runs(
        args.runs_dir,
        args.out_dir,
        allow_overwrite_frozen=args.allow_overwrite_frozen,
    )
    print(f"Summarized {len(df)} runs across {len(agg_df)} experiments -> {args.out_dir}")
    if len(agg_df) > 0:
        cols = ["exp_id", "model_name", "n_seeds", "val_roc_auc_mean", "val_pr_auc_mean", "val_recall_at_balanced_mean", "val_specificity_at_balanced_mean"]
        print(agg_df[[c for c in cols if c in agg_df.columns]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
