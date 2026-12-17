"""Filename parsing for patient-level grouping and canonical raw directory scanning."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image

from pneumo.utils import sha1_of_file

VALID_SPLITS = ("train", "val", "test")
VALID_LABELS = ("NORMAL", "PNEUMONIA")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Case-insensitive filename patterns defined in plan v1.1 §3.3.1
# Note: optional (?:_\d+)? on pneumonia handles real dataset case `person447_virus_921_1.jpeg`
_RE_PNEUMONIA = re.compile(r"^person(\d+)_(bacteria|virus)_\d+(?:_\d+)?\.jpe?g$", re.IGNORECASE)
_RE_NORMAL2 = re.compile(r"^NORMAL2-IM-(\d+)-\d+(?:-\d+)?\.jpe?g$", re.IGNORECASE)
_RE_NORMAL = re.compile(r"^IM-(\d+)-\d+(?:-\d+)?\.jpe?g$", re.IGNORECASE)


def parse_filename(filename: str) -> dict[str, Any]:
    """Parse chest X-ray filename into namespaced patient_key, key_parsed, and subtype.

    Namespaces:
      - P:  pneumonia person IDs (e.g. person1000_bacteria_2931.jpeg -> P:person1000)
      - N2: NORMAL2-IM IDs       (e.g. NORMAL2-IM-0927-0001.jpeg -> N2:IM-0927)
      - N:  IM IDs               (e.g. IM-0115-0001.jpeg -> N:IM-0115)
      - U:  unparsed fallback    (single-image group)
    """
    m = _RE_PNEUMONIA.match(filename)
    if m:
        pid = str(int(m.group(1)))  # normalize leading zeros if any
        return {
            "patient_key": f"P:person{pid}",
            "key_parsed": True,
            "subtype": m.group(2).lower(),
        }

    m = _RE_NORMAL2.match(filename)
    if m:
        return {
            "patient_key": f"N2:IM-{m.group(1)}",
            "key_parsed": True,
            "subtype": "normal",
        }

    m = _RE_NORMAL.match(filename)
    if m:
        return {
            "patient_key": f"N:IM-{m.group(1)}",
            "key_parsed": True,
            "subtype": "normal",
        }

    return {
        "patient_key": f"U:{filename}",
        "key_parsed": False,
        "subtype": "unknown",
    }


def scan_canonical_raw(raw_root: str | Path, compute_sha1: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan ONLY canonical raw_root/{train,val,test}/{NORMAL,PNEUMONIA} ignoring __MACOSX/nested dirs.

    Returns (records, meta_info).
    """
    root = Path(raw_root)
    if not root.exists():
        raise FileNotFoundError(f"Canonical raw root does not exist: {root}")

    extra_entries = [
        p.name for p in sorted(root.iterdir()) if p.name not in set(VALID_SPLITS)
    ]

    records: list[dict[str, Any]] = []
    ignored_files: list[str] = []

    for orig_split in VALID_SPLITS:
        for label in VALID_LABELS:
            cls_dir = root / orig_split / label
            if not cls_dir.exists():
                raise FileNotFoundError(f"Missing expected directory: {cls_dir}")

            label_idx = 1 if label == "PNEUMONIA" else 0
            for fpath in sorted(cls_dir.iterdir()):
                if not fpath.is_file():
                    continue
                if fpath.name.startswith("._") or fpath.suffix.lower() not in IMAGE_EXTS:
                    ignored_files.append(fpath.relative_to(root).as_posix())
                    continue

                rel_path = fpath.relative_to(root).as_posix()
                parsed = parse_filename(fpath.name)
                file_size = fpath.stat().st_size

                readable = True
                error = ""
                width = -1
                height = -1
                mode = ""
                try:
                    with Image.open(fpath) as im:
                        im.verify()
                    with Image.open(fpath) as im:
                        im.load()
                        width, height = im.size
                        mode = im.mode
                except Exception as exc:
                    readable = False
                    error = f"{type(exc).__name__}: {exc}"

                digest = sha1_of_file(fpath) if (compute_sha1 and readable) else ""

                records.append(
                    {
                        "rel_path": rel_path,
                        "filename": fpath.name,
                        "orig_split": orig_split,
                        "label": label,
                        "label_idx": label_idx,
                        "patient_key": parsed["patient_key"],
                        "key_parsed": parsed["key_parsed"],
                        "subtype": parsed["subtype"],
                        "width": width,
                        "height": height,
                        "mode": mode,
                        "file_size": file_size,
                        "sha1": digest,
                        "readable": readable,
                        "error": error,
                    }
                )

    meta = {
        "raw_root": str(root),
        "extra_entries_ignored": extra_entries,
        "non_image_files_ignored": ignored_files,
    }
    return records, meta
