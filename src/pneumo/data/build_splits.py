"""SHA1 exact deduplication and patient-level StratifiedGroupKFold splitting (plan v1.1 §3.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from pneumo.config import REPO_ROOT, load_paths_config, load_yaml_config
from pneumo.data.parse import scan_canonical_raw
from pneumo.utils import sha1_of_file

SPLIT_COLUMNS = [
    "image_id",
    "rel_path",
    "patient_key",
    "key_parsed",
    "label",
    "label_idx",
    "subtype",
    "orig_split",
    "split",
    "width",
    "height",
    "mode",
    "sha1",
]

DUPLICATE_COLUMNS = ["rel_path", "kept_rel_path", "sha1", "reason"]


def deduplicate_by_sha1(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Globally deduplicate rows by file-byte SHA1 before splitting (D-15).

    Rules:
      - If a SHA1 group has conflicting labels (>1 unique label), drop the ENTIRE group
        with reason='label_conflict' and kept_rel_path=''.
      - Otherwise keep 1 canonical row preferring orig_split=='train', then lexicographical rel_path;
        drop extras with reason='exact_duplicate'.
    """
    keep_indices: list[Any] = []
    removed_rows: list[dict[str, str]] = []

    for digest, grp in df.groupby("sha1", sort=True):
        if len(grp) == 1:
            keep_indices.append(grp.index[0])
            continue

        unique_labels = grp["label"].nunique()
        if unique_labels > 1:
            for _, row in grp.sort_values("rel_path").iterrows():
                removed_rows.append(
                    {
                        "rel_path": str(row["rel_path"]),
                        "kept_rel_path": "",
                        "sha1": str(digest),
                        "reason": "label_conflict",
                    }
                )
            continue

        # Sort so train comes first, then lexicographical rel_path
        ordered = grp.assign(_prio=(grp["orig_split"] != "train").astype(int)).sort_values(
            ["_prio", "rel_path"]
        )
        kept = ordered.iloc[0]
        keep_indices.append(kept.name)
        kept_path = str(kept["rel_path"])

        for _, row in ordered.iloc[1:].iterrows():
            removed_rows.append(
                {
                    "rel_path": str(row["rel_path"]),
                    "kept_rel_path": kept_path,
                    "sha1": str(digest),
                    "reason": "exact_duplicate",
                }
            )

    dedup_df = df.loc[sorted(keep_indices)].reset_index(drop=True)
    removed_df = pd.DataFrame(removed_rows, columns=DUPLICATE_COLUMNS)
    return dedup_df, removed_df


def assign_image_ids(df: pd.DataFrame) -> pd.Series:
    """Create globally unique image_id: {NORMAL|PNEU}_{stem}, disambiguated if needed."""
    prefix = df["label"].map({"NORMAL": "NORMAL", "PNEUMONIA": "PNEU"})
    stems = df["rel_path"].map(lambda p: Path(p).stem)
    base_ids = prefix + "_" + stems

    counts = base_ids.value_counts()
    result = []
    seen: set[str] = set()
    for base, orig_sp, digest in zip(base_ids, df["orig_split"], df["sha1"]):
        cand = base if counts[base] == 1 else f"{base}_{orig_sp}"
        if cand in seen:
            cand = f"{cand}_{str(digest)[:6]}"
        seen.add(cand)
        result.append(cand)
    return pd.Series(result, index=df.index, name="image_id")


def split_patient_stratified(
    df: pd.DataFrame,
    n_splits_test: int = 7,
    n_splits_val: int = 6,
    seed: int = 2026,
    max_retries: int = 20,
    max_rate_diff: float = 0.03,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Perform two-stage StratifiedGroupKFold (test ~1/7, val ~1/7, train ~5/7)."""
    work = df.copy().reset_index(drop=True)

    # Stratification label: normal / bacteria / virus (fallback if unknown)
    strat_y = work["subtype"].where(
        work["subtype"].isin(["normal", "bacteria", "virus"]),
        other=work["label_idx"].map({0: "normal", 1: "bacteria"}),
    )
    groups = work["patient_key"]

    overall_pos = float(work["label_idx"].mean())
    overall_subtypes = {
        st: float((strat_y == st).mean()) for st in ("normal", "bacteria", "virus")
    }

    chosen_seed: int | None = None
    split_labels: pd.Series | None = None

    for attempt in range(max_retries):
        cur_seed = seed + attempt

        sgkf_test = StratifiedGroupKFold(
            n_splits=n_splits_test, shuffle=True, random_state=cur_seed
        )
        rem_idx, test_idx = next(sgkf_test.split(work, strat_y, groups))

        sgkf_val = StratifiedGroupKFold(
            n_splits=n_splits_val, shuffle=True, random_state=cur_seed
        )
        rem_df = work.iloc[rem_idx]
        rem_y = strat_y.iloc[rem_idx]
        rem_g = groups.iloc[rem_idx]
        tr_rel, va_rel = next(sgkf_val.split(rem_df, rem_y, rem_g))
        train_idx = rem_idx[tr_rel]
        val_idx = rem_idx[va_rel]

        cur_split = pd.Series("", index=work.index, dtype="object")
        cur_split.iloc[train_idx] = "train"
        cur_split.iloc[val_idx] = "val"
        cur_split.iloc[test_idx] = "test"

        # Verify patient disjointness & balance constraints
        sets = {
            k: set(work.loc[cur_split == k, "patient_key"]) for k in ("train", "val", "test")
        }
        if (sets["train"] & sets["val"]) or (sets["train"] & sets["test"]) or (sets["val"] & sets["test"]):
            continue

        balanced = True
        for k in ("train", "val", "test"):
            mask = cur_split == k
            pos_rate = float(work.loc[mask, "label_idx"].mean())
            if abs(pos_rate - overall_pos) > max_rate_diff:
                balanced = False
                break
            for st, overall_st in overall_subtypes.items():
                st_rate = float((strat_y.loc[mask] == st).mean())
                if abs(st_rate - overall_st) > max_rate_diff:
                    balanced = False
                    break
            if not balanced:
                break

        if balanced:
            chosen_seed = cur_seed
            split_labels = cur_split
            break

    if chosen_seed is None or split_labels is None:
        raise RuntimeError(
            f"Failed to find balanced patient-level split within {max_retries} attempts starting at seed={seed}."
        )

    work["split"] = split_labels
    work["image_id"] = assign_image_ids(work)
    work = work[SPLIT_COLUMNS].sort_values(["split", "label_idx", "image_id"]).reset_index(drop=True)

    # Build stats summary
    per_split_stats: dict[str, Any] = {}
    for k in ("train", "val", "test"):
        sub = work[work["split"] == k]
        sub_counts = sub["subtype"].value_counts().to_dict()
        per_split_stats[k] = {
            "num_images": int(len(sub)),
            "image_ratio": round(len(sub) / len(work), 4),
            "num_patients": int(sub["patient_key"].nunique()),
            "normal_count": int((sub["label_idx"] == 0).sum()),
            "pneumonia_count": int((sub["label_idx"] == 1).sum()),
            "positive_rate": round(float(sub["label_idx"].mean()), 4),
            "subtype_counts": {str(sk): int(sv) for sk, sv in sub_counts.items()},
            "subtype_ratios": {
                st: round(float((sub["subtype"] == st).mean()), 4)
                for st in ("normal", "bacteria", "virus")
            },
        }

    stats = {
        "chosen_seed": chosen_seed,
        "initial_seed": seed,
        "n_splits_test": n_splits_test,
        "n_splits_val": n_splits_val,
        "max_rate_diff": max_rate_diff,
        "total_images_after_dedup": int(len(work)),
        "total_patients_after_dedup": int(work["patient_key"].nunique()),
        "overall_positive_rate": round(overall_pos, 4),
        "overall_subtype_ratios": {k: round(v, 4) for k, v in overall_subtypes.items()},
        "key_parsed_false_count": int((~work["key_parsed"]).sum()),
        "multi_subtype_patients_after_dedup": int(
            (work.groupby("patient_key")["subtype"].nunique() > 1).sum()
        ),
        "splits": per_split_stats,
    }
    return work, stats


def build_splits(cfg_path: str | Path = "configs/data.yaml", force: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full scan -> sha1 dedup -> StratifiedGroupKFold -> save frozen splits."""
    data_cfg = load_yaml_config(cfg_path)["splits"]
    paths = load_paths_config()

    out_csv = REPO_ROOT / data_cfg["out_csv"]
    dup_csv = REPO_ROOT / data_cfg["duplicates_csv"]
    sha1_file = REPO_ROOT / data_cfg["sha1_file"]
    stats_json = REPO_ROOT / data_cfg["stats_json"]

    if sha1_file.exists() and not force:
        raise FileExistsError(
            f"Splits are already frozen ({sha1_file} exists). Pass --force only if intentionally regenerating."
        )

    records, _ = scan_canonical_raw(paths["raw_root"], compute_sha1=True)
    raw_df = pd.DataFrame(records)
    unreadable = raw_df[~raw_df["readable"]]
    if len(unreadable) > 0:
        raise ValueError(f"Found {len(unreadable)} unreadable raw images; fix before splitting.")

    dedup_df, removed_df = deduplicate_by_sha1(raw_df)
    splits_df, stats = split_patient_stratified(
        dedup_df,
        n_splits_test=int(data_cfg["n_splits_test"]),
        n_splits_val=int(data_cfg["n_splits_val"]),
        seed=int(data_cfg["seed"]),
        max_retries=int(data_cfg["max_retries"]),
        max_rate_diff=float(data_cfg["max_rate_diff"]),
    )

    stats["raw_total_images"] = int(len(raw_df))
    stats["duplicates_removed_count"] = int(len(removed_df))
    stats["label_conflict_removed_count"] = int((removed_df["reason"] == "label_conflict").sum())

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n")
    removed_df.to_csv(dup_csv, index=False, encoding="utf-8", lineterminator="\n")

    splits_sha1 = sha1_of_file(out_csv)
    sha1_file.write_text(splits_sha1 + "\n", encoding="utf-8")
    stats["splits_csv_sha1"] = splits_sha1
    stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    return splits_df, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Build patient-level deduplicated train/val/test splits.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument("--force", action="store_true", help="Allow overwriting an existing frozen split.")
    args = parser.parse_args()

    splits_df, stats = build_splits(args.config, force=args.force)
    print("=== BUILD SPLITS SUMMARY ===")
    print(
        f"Raw images: {stats['raw_total_images']} -> Dedup removed: {stats['duplicates_removed_count']} "
        f"(conflicts: {stats['label_conflict_removed_count']}) -> Kept: {stats['total_images_after_dedup']}"
    )
    print(f"Chosen seed: {stats['chosen_seed']} | Unparsed filenames: {stats['key_parsed_false_count']}")
    print(f"Overall pos rate: {stats['overall_positive_rate']:.4f} | SHA1: {stats['splits_csv_sha1']}")
    for k in ("train", "val", "test"):
        s = stats["splits"][k]
        print(
            f"  {k:5s}: {s['num_images']:4d} imgs ({s['image_ratio']*100:5.2f}%) | "
            f"{s['num_patients']:4d} patients | pos={s['positive_rate']*100:5.2f}% | "
            f"subtypes={s['subtype_counts']}"
        )
    assert len(splits_df) == stats["total_images_after_dedup"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
