"""Single-shot Test Set evaluation strictly gated by `v0.9-exp-freeze` tag (plan v1.1 §4.6)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from pneumo.config import REPO_ROOT, load_paths_config
from pneumo.data.dataset import ChestXrayCache
from pneumo.evaluation.evaluate import predict_split
from pneumo.evaluation.metrics import compute_metrics
from pneumo.evaluation.summarize import summarize_runs
from pneumo.training.engine import sanitize_native

FREEZE_TAG = "v0.9-exp-freeze"
PROTECTED_CODE_PATHS = [
    "src/pneumo/data",
    "src/pneumo/models",
    "src/pneumo/training",
    "src/pneumo/evaluation",
    "scripts/final_test_eval.py",
    "configs",
    "data/splits/splits_v1.csv",
]
DEFAULT_AUDIT_PATH = REPO_ROOT / "outputs" / "summary" / "test_eval_audit.json"


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=str(REPO_ROOT),
        stderr=subprocess.STDOUT,
        text=True,
    ).strip()


def verify_freeze_guard(
    force: bool = False,
    audit_path: Path = DEFAULT_AUDIT_PATH,
) -> dict[str, str]:
    """Ensure `v0.9-exp-freeze` exists, no prior single-shot Test audit exists, and protected code is unchanged (P0-01)."""
    if audit_path.exists() and not force:
        raise RuntimeError(
            f"Single-shot Test guard triggered: frozen audit already exists at {audit_path}! "
            "Refusing to re-run Test evaluation and overwrite frozen v1.0 artifacts. "
            "Pass --force only for an explicitly documented re-evaluation (writes to a separate audit directory)."
        )

    try:
        freeze_commit = _git("rev-parse", "--short", f"{FREEZE_TAG}^{{commit}}")
        head_commit = _git("rev-parse", "--short", "HEAD")
    except subprocess.CalledProcessError as exc:
        if not force:
            raise RuntimeError(
                f"Freeze guard failed: tag `{FREEZE_TAG}` not found! "
                "Freeze experiments and tag `v0.9-exp-freeze` before running Test evaluation."
            ) from exc
        print(f"WARNING: --force used without `{FREEZE_TAG}` tag!")
        return {"freeze_commit": "missing", "head_commit": "unknown"}

    changed = _git("diff", "--name-only", FREEZE_TAG, "--", *PROTECTED_CODE_PATHS)
    if changed and not force:
        raise RuntimeError(
            f"Freeze guard failed: protected training/model/data/eval files modified since `{FREEZE_TAG}`:\n{changed}\n"
            "Pass --force only if intentionally re-running and document both results in the report."
        )
    if changed and force:
        print(f"WARNING: --force bypassing modified protected files since {FREEZE_TAG}:\n{changed}")

    return {"freeze_commit": freeze_commit, "head_commit": head_commit}


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, y_prob[idx])))
    arr = np.asarray(aucs, dtype=np.float64)
    return {
        "auc_ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "auc_ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        "n_boot": len(aucs),
    }


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def export_representative_weights(
    summary_df: pd.DataFrame,
    freeze_info: dict[str, str],
    out_summary_dir: Path | None = None,
    rel_dir: Path | None = None,
) -> dict[str, Any]:
    """Select 1 representative checkpoint per main exp_id strictly by highest Val ROC-AUC (zero Test peeking)."""
    target_rel_dir = rel_dir if rel_dir is not None else (REPO_ROOT / "outputs" / "release_weights")
    target_rel_dir.mkdir(parents=True, exist_ok=True)
    target_summary_dir = out_summary_dir if out_summary_dir is not None else (REPO_ROOT / "outputs" / "summary")
    target_summary_dir.mkdir(parents=True, exist_ok=True)

    target_names = {
        "exp1": "exp1_simple_cnn.pt",
        "exp2": "exp2_cnn_aug_wce.pt",
        "exp3": "exp3_resnet18.pt",
        "exp4": "exp4_mobilenet_v2.pt",
    }
    manifest: dict[str, Any] = {
        "selection_rule": "Highest Val ROC-AUC seed per experiment group (strictly Val-selected, zero Test peeking)",
        "freeze_tag": FREEZE_TAG,
        "freeze_commit": freeze_info["freeze_commit"],
        "models": {},
    }

    for exp_id, out_name in target_names.items():
        sub = summary_df[summary_df["exp_id"] == exp_id]
        if sub.empty:
            continue
        best_row = sub.sort_values(["val_roc_auc", "val_pr_auc", "seed"], ascending=[False, False, True]).iloc[0]
        src_ckpt = REPO_ROOT / "outputs" / "runs" / str(best_row["run_id"]) / "best.pt"
        dst_ckpt = target_rel_dir / out_name
        shutil.copy2(src_ckpt, dst_ckpt)

        manifest["models"][exp_id] = {
            "filename": out_name,
            "run_id": str(best_row["run_id"]),
            "model_name": str(best_row["model_name"]),
            "seed": int(best_row["seed"]),
            "val_roc_auc": float(best_row["val_roc_auc"]),
            "test_roc_auc": float(best_row["test_roc_auc"]),
            "size_mb": round(dst_ckpt.stat().st_size / (1024**2), 2),
            "sha256": sha256_of_file(dst_ckpt),
        }

    out_json = target_summary_dir / "release_weights_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run single-shot Test evaluation after v0.9-exp-freeze.")
    parser.add_argument("--all-runs", action="store_true", help="Evaluate all non-smoke runs under outputs/runs.")
    parser.add_argument("--runs-dir", default="outputs/runs")
    parser.add_argument("--force", action="store_true", help="Bypass single-shot freeze guard (writes to timestamped summary dir).")
    parser.add_argument(
        "--overwrite-release-weights",
        action="store_true",
        help="Explicitly allow re-exporting outputs/release_weights/ (disabled by default when audit already exists).",
    )
    args = parser.parse_args()

    if not args.all_runs:
        raise ValueError("Pass --all-runs to explicitly trigger the single-shot Test evaluation.")

    audit_already_exists = DEFAULT_AUDIT_PATH.exists()
    freeze_info = verify_freeze_guard(force=args.force, audit_path=DEFAULT_AUDIT_PATH)
    print(f"Freeze guard OK: tag `{FREEZE_TAG}` @ {freeze_info['freeze_commit']} | HEAD={freeze_info['head_commit']}")

    tz_cn = timezone(timedelta(hours=8))
    if audit_already_exists:
        ts_tag = datetime.now(tz_cn).strftime("%Y%m%d-%H%M%S")
        (REPO_ROOT / "outputs").mkdir(parents=True, exist_ok=True)
        # B2: Exclusively create a unique rerun directory (prevents same-second concurrent collision)
        summary_out_dir = Path(tempfile.mkdtemp(prefix=f"summary_rerun_{ts_tag}_", dir=str(REPO_ROOT / "outputs")))
        print(f"Protected frozen outputs/summary: forced re-eval outputs isolated in {summary_out_dir}")
    else:
        summary_out_dir = REPO_ROOT / "outputs" / "summary"

    paths = load_paths_config()
    cache = ChestXrayCache(paths["cache_root"] / "cache_256_v1.npz")
    runs_root = REPO_ROOT / args.runs_dir

    evaluated_runs: list[str] = []
    for rdir in sorted(runs_root.iterdir()):
        if not rdir.is_dir() or rdir.name.startswith("smoke_") or not (rdir / "best.pt").exists():
            continue

        ckpt_path = rdir / "best.pt"
        pred_df, ckpt = predict_split(ckpt_path, split="test", device="auto", cache=cache)
        if not audit_already_exists:
            pred_df.to_csv(rdir / "predictions_test.csv", index=False, encoding="utf-8", lineterminator="\n")
        else:
            pred_df.to_csv(
                summary_out_dir / f"{rdir.name}_predictions_test.csv",
                index=False,
                encoding="utf-8",
                lineterminator="\n",
            )

        y_test = pred_df["label_idx"].to_numpy()
        p_test = pred_df["prob_pneumonia"].to_numpy()
        thr = ckpt["thresholds"]

        at_bal = compute_metrics(y_test, p_test, threshold=thr["balanced"])
        at_hs = compute_metrics(y_test, p_test, threshold=thr["high_sensitivity"])
        at_hsp = compute_metrics(y_test, p_test, threshold=thr["high_specificity"])
        at_05 = compute_metrics(y_test, p_test, threshold=0.5)
        ci = bootstrap_auc_ci(y_test, p_test, n_boot=1000, seed=2026)

        bact_mask = pred_df["subtype"] == "bacteria"
        vir_mask = pred_df["subtype"] == "virus"
        subtype_recall = {
            "bacteria_recall": round(float((p_test[bact_mask] >= thr["balanced"]).mean()), 4),
            "virus_recall": round(float((p_test[vir_mask] >= thr["balanced"]).mean()), 4),
            "bacteria_count": int(bact_mask.sum()),
            "virus_count": int(vir_mask.sum()),
        }

        res = sanitize_native(
            {
                "run_id": rdir.name,
                "split": "test",
                "freeze_tag": FREEZE_TAG,
                "freeze_commit": freeze_info["freeze_commit"],
                "thresholds_from_val": thr,
                "at_balanced": at_bal,
                "at_high_sensitivity": at_hs,
                "at_high_specificity": at_hsp,
                "at_0.5": at_05,
                "bootstrap_auc_ci95": ci,
                "subtype_recall_at_balanced": subtype_recall,
            }
        )
        if not audit_already_exists:
            (rdir / "metrics_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            (summary_out_dir / f"{rdir.name}_metrics_test.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        evaluated_runs.append(rdir.name)
        print(
            f"  [TEST] {rdir.name:36s} | AUC={at_bal['roc_auc']:.4f} [{ci['auc_ci95_low']:.4f},{ci['auc_ci95_high']:.4f}] | "
            f"PR={at_bal['pr_auc']:.4f} | Rec={at_bal['recall']:.4f} | Spec={at_bal['specificity']:.4f} | "
            f"F1={at_bal['f1']:.4f} | bact={subtype_recall['bacteria_recall']:.3f} vir={subtype_recall['virus_recall']:.3f}"
        )

    # B1: Summarize using THIS rerun's isolated metrics when audit_already_exists=True (never stale metrics!)
    summary_df, agg_df = summarize_runs(
        runs_dir=args.runs_dir,
        out_dir=summary_out_dir,
        test_metrics_dir=summary_out_dir if audit_already_exists else None,
        allow_overwrite_frozen=False,
    )

    manifest = None
    if not audit_already_exists:
        manifest = export_representative_weights(summary_df, freeze_info, out_summary_dir=summary_out_dir)
    elif args.overwrite_release_weights:
        manifest = export_representative_weights(summary_df, freeze_info, out_summary_dir=summary_out_dir)
    else:
        print("Skipped exporting outputs/release_weights/ (pass --overwrite-release-weights to explicitly replace).")

    audit = {
        "executed_at": datetime.now(tz_cn).isoformat(timespec="seconds"),
        "freeze_tag": FREEZE_TAG,
        "freeze_commit": freeze_info["freeze_commit"],
        "head_commit": freeze_info["head_commit"],
        "num_runs_evaluated": len(evaluated_runs),
        "runs": evaluated_runs,
    }
    audit_target = summary_out_dir / "test_eval_audit.json"
    audit_target.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== AGGREGATED TEST RESULTS (mean ± std) ===")
    cols = [
        "exp_id", "model_name", "n_seeds",
        "test_roc_auc_mean", "test_roc_auc_std",
        "test_pr_auc_mean", "test_recall_mean", "test_specificity_mean", "test_f1_mean",
    ]
    print(agg_df[[c for c in cols if c in agg_df.columns]].to_string(index=False))

    if manifest is not None:
        print("\n=== REPRESENTATIVE WEIGHTS EXPORTED ===")
        for k, v in manifest["models"].items():
            print(f"  {k}: {v['filename']} <- {v['run_id']} (Val AUC={v['val_roc_auc']:.4f}, Test AUC={v['test_roc_auc']:.4f}, {v['size_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
