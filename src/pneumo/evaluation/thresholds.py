"""Validation-only operating threshold selection (R1 / D-09, plan v1.1 §4.4.2)."""

from __future__ import annotations

from typing import Any

import numpy as np


def select_thresholds(
    y_val: np.ndarray | list[int],
    p_val: np.ndarray | list[float],
    min_recall_high_sens: float = 0.95,
    min_spec_high_spec: float = 0.90,
) -> dict[str, Any]:
    """Select balanced, high_sensitivity, and high_specificity thresholds strictly on Val.

    Rules (§4.4.2):
      - balanced:         maximize Youden's J = Sensitivity + Specificity - 1 (tie-break near 0.5)
      - high_sensitivity: among Val Recall >= 0.95, maximize Specificity (fallback: max Recall)
      - high_specificity: among Val Specificity >= 0.90, maximize Recall (fallback: max Specificity)
    """
    yt = np.asarray(y_val, dtype=np.int64)
    yp = np.asarray(p_val, dtype=np.float64)

    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return {
            "balanced": 0.5,
            "high_sensitivity": 0.25,
            "high_specificity": 0.75,
            "constraint_met": {"high_sensitivity": False, "high_specificity": False},
        }

    # Combine fine uniform grid with empirical midpoints for clean operating thresholds
    grid = np.linspace(0.01, 0.99, 197)
    emp = np.unique(np.clip(yp, 0.001, 0.999))
    candidates = np.unique(np.concatenate([grid, emp]))

    pos_mask = yt == 1
    neg_mask = yt == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    # Vectorized Sensitivity & Specificity across all candidate thresholds
    preds = yp[:, None] >= candidates[None, :]  # [N, T]
    tp = preds[pos_mask].sum(axis=0)
    tn = (~preds[neg_mask]).sum(axis=0)
    sens = tp / max(n_pos, 1)
    spec = tn / max(n_neg, 1)

    # 1. Balanced: max Youden J, tie-break closest to 0.5
    youden = sens + spec - 1.0
    max_j = float(youden.max())
    best_j_idx = np.where(np.isclose(youden, max_j, atol=1e-9))[0]
    bal_i = int(best_j_idx[np.argmin(np.abs(candidates[best_j_idx] - 0.5))])
    thr_balanced = round(float(candidates[bal_i]), 4)

    # 2. High sensitivity: Val Recall >= 0.95 & thr <= balanced -> max Specificity (tie-break highest thr)
    hs_mask = (sens >= min_recall_high_sens) & (candidates <= candidates[bal_i] + 1e-12)
    hs_met = bool(np.any(hs_mask))
    if hs_met:
        valid_idx = np.where(hs_mask)[0]
        max_spec = float(spec[valid_idx].max())
        best_hs = valid_idx[np.isclose(spec[valid_idx], max_spec, atol=1e-9)]
        hs_i = int(best_hs[-1])  # highest threshold <= balanced achieving same max specificity
    else:
        le_idx = np.where(candidates <= candidates[bal_i] + 1e-12)[0]
        max_rec = float(sens[le_idx].max())
        best_hs = le_idx[np.isclose(sens[le_idx], max_rec, atol=1e-9)]
        hs_i = int(best_hs[np.argmax(spec[best_hs])])
    thr_high_sens = round(float(candidates[hs_i]), 4)

    # 3. High specificity: Val Specificity >= 0.90 & thr >= balanced -> max Recall (tie-break lowest thr)
    hsp_mask = (spec >= min_spec_high_spec) & (candidates >= candidates[bal_i] - 1e-12)
    hsp_met = bool(np.any(hsp_mask))
    if hsp_met:
        valid_idx = np.where(hsp_mask)[0]
        max_rec = float(sens[valid_idx].max())
        best_hsp = valid_idx[np.isclose(sens[valid_idx], max_rec, atol=1e-9)]
        hsp_i = int(best_hsp[0])  # lowest threshold >= balanced achieving same max recall
    else:
        ge_idx = np.where(candidates >= candidates[bal_i] - 1e-12)[0]
        max_spec = float(spec[ge_idx].max())
        best_hsp = ge_idx[np.isclose(spec[ge_idx], max_spec, atol=1e-9)]
        hsp_i = int(best_hsp[np.argmax(sens[best_hsp])])
    thr_high_spec = round(float(candidates[hsp_i]), 4)

    return {
        "balanced": thr_balanced,
        "high_sensitivity": thr_high_sens,
        "high_specificity": thr_high_spec,
        "constraint_met": {
            "high_sensitivity": hs_met,
            "high_specificity": hsp_met,
        },
    }
