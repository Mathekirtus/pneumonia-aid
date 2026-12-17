"""Read-only integrity & metadata inspection of canonical raw Kaggle Chest X-Ray data (plan v1.1 §3.2)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from pneumo.config import REPO_ROOT, load_paths_config
from pneumo.data.parse import scan_canonical_raw

EXPECTED_COUNTS = {
    ("train", "NORMAL"): 1341,
    ("train", "PNEUMONIA"): 3875,
    ("val", "NORMAL"): 8,
    ("val", "PNEUMONIA"): 8,
    ("test", "NORMAL"): 234,
    ("test", "PNEUMONIA"): 390,
}


def main() -> int:
    paths = load_paths_config()
    raw_root = paths["raw_root"]
    print(f"Scanning canonical raw root: {raw_root}")

    records, meta = scan_canonical_raw(raw_root, compute_sha1=True)
    df = pd.DataFrame(records)

    # 1. Counts vs expected
    actual_counts = {}
    count_mismatches = {}
    for (sp, lbl), exp in EXPECTED_COUNTS.items():
        cnt = int(((df["orig_split"] == sp) & (df["label"] == lbl)).sum())
        actual_counts[f"{sp}/{lbl}"] = cnt
        if cnt != exp:
            count_mismatches[f"{sp}/{lbl}"] = {"expected": exp, "actual": cnt}

    # 2. Readability & PIL modes & resolutions
    unreadable = df[~df["readable"]][["rel_path", "error"]].to_dict(orient="records")
    mode_counts = {str(k): int(v) for k, v in Counter(df["mode"]).items()}
    subtype_counts = {str(k): int(v) for k, v in Counter(df["subtype"]).items()}

    # 3. patient_key parsing & cross-orig-split overlap & multi-subtype patients
    unparsed_df = df[~df["key_parsed"]]
    unparsed_count = int(len(unparsed_df))
    unparsed_rate = float(unparsed_count / len(df)) if len(df) else 0.0

    key_split_counts = df.groupby("patient_key")["orig_split"].nunique()
    cross_split_keys = key_split_counts[key_split_counts > 1]
    cross_split_by_ns = Counter(k.split(":")[0] for k in cross_split_keys.index)

    # Specifically train vs test overlap
    train_keys = set(df.loc[df["orig_split"] == "train", "patient_key"])
    val_keys = set(df.loc[df["orig_split"] == "val", "patient_key"])
    test_keys = set(df.loc[df["orig_split"] == "test", "patient_key"])

    key_subtype_counts = df.groupby("patient_key")["subtype"].nunique()
    multi_subtype_keys = key_subtype_counts[key_subtype_counts > 1]

    # 4. SHA1 exact duplicate & label-conflict analysis
    sha1_sizes = df.groupby("sha1").size()
    dup_sha1s = sha1_sizes[sha1_sizes > 1]
    dup_groups = []
    conflict_groups = []
    for digest, grp in df[df["sha1"].isin(dup_sha1s.index)].groupby("sha1"):
        labels_set = sorted(grp["label"].unique().tolist())
        entry = {
            "sha1": digest,
            "count": int(len(grp)),
            "labels": labels_set,
            "orig_splits": sorted(grp["orig_split"].unique().tolist()),
            "rel_paths": sorted(grp["rel_path"].tolist()),
        }
        dup_groups.append(entry)
        if len(labels_set) > 1:
            conflict_groups.append(entry)

    # 5. Filename collisions across orig_splits
    stem_counts = df.groupby(["label", "filename"]).size()
    filename_collisions = int((stem_counts > 1).sum())

    summary = {
        "raw_root": meta["raw_root"],
        "extra_entries_ignored": meta["extra_entries_ignored"],
        "non_image_files_ignored_count": len(meta["non_image_files_ignored"]),
        "total_images": int(len(df)),
        "counts_by_orig_split_label": actual_counts,
        "count_mismatches": count_mismatches,
        "unreadable_count": len(unreadable),
        "unreadable_samples": unreadable[:10],
        "mode_distribution": mode_counts,
        "subtype_distribution": subtype_counts,
        "resolution_stats": {
            "width_min": int(df["width"].min()),
            "width_median": int(df["width"].median()),
            "width_max": int(df["width"].max()),
            "height_min": int(df["height"].min()),
            "height_median": int(df["height"].median()),
            "height_max": int(df["height"].max()),
        },
        "patient_key_stats": {
            "unique_patient_keys": int(df["patient_key"].nunique()),
            "unparsed_count": unparsed_count,
            "unparsed_rate": round(unparsed_rate, 6),
            "unparsed_examples": unparsed_df["rel_path"].head(15).tolist(),
            "cross_orig_split_key_count": int(len(cross_split_keys)),
            "cross_orig_split_by_namespace": {str(k): int(v) for k, v in cross_split_by_ns.items()},
            "orig_train_test_overlap_keys": int(len(train_keys & test_keys)),
            "orig_train_val_overlap_keys": int(len(train_keys & val_keys)),
            "orig_val_test_overlap_keys": int(len(val_keys & test_keys)),
            "multi_subtype_patient_keys": int(len(multi_subtype_keys)),
        },
        "sha1_duplicate_stats": {
            "unique_sha1_count": int(df["sha1"].nunique()),
            "duplicate_group_count": len(dup_groups),
            "total_extra_duplicate_files": int(len(df) - df["sha1"].nunique()),
            "label_conflict_group_count": len(conflict_groups),
            "conflict_groups": conflict_groups,
            "duplicate_group_examples": dup_groups[:15],
        },
        "same_label_filename_collisions": filename_collisions,
    }

    out_path = REPO_ROOT / "outputs" / "summary" / "raw_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save raw scan table cache in scratch/temp or print key facts
    print("\n=== RAW CHECK SUMMARY ===")
    print(f"Total images               : {summary['total_images']} (mismatches: {len(count_mismatches)})")
    print(f"Extra dirs ignored         : {summary['extra_entries_ignored']}")
    print(f"Unreadable                 : {summary['unreadable_count']}")
    print(f"Modes                      : {summary['mode_distribution']}")
    print(f"Subtypes                   : {summary['subtype_distribution']}")
    print(f"Unique patient_keys        : {summary['patient_key_stats']['unique_patient_keys']}")
    print(
        f"Unparsed filenames         : {unparsed_count} ({unparsed_rate*100:.2f}%)"
        + (f" | examples: {summary['patient_key_stats']['unparsed_examples'][:5]}" if unparsed_count else "")
    )
    print(
        f"Cross-orig-split keys      : {summary['patient_key_stats']['cross_orig_split_key_count']} "
        f"(train∩test={summary['patient_key_stats']['orig_train_test_overlap_keys']}, "
        f"train∩val={summary['patient_key_stats']['orig_train_val_overlap_keys']}, "
        f"val∩test={summary['patient_key_stats']['orig_val_test_overlap_keys']})"
    )
    print(f"  by namespace             : {summary['patient_key_stats']['cross_orig_split_by_namespace']}")
    print(f"Multi-subtype patient_keys : {summary['patient_key_stats']['multi_subtype_patient_keys']}")
    print(
        f"SHA1 duplicates            : {summary['sha1_duplicate_stats']['duplicate_group_count']} groups, "
        f"{summary['sha1_duplicate_stats']['total_extra_duplicate_files']} extra copies, "
        f"{summary['sha1_duplicate_stats']['label_conflict_group_count']} label-conflict groups"
    )
    print(f"Saved report to            : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
