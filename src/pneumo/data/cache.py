"""Generate in-memory uint8 256x256 grayscale cache (.npz) from frozen splits_v1.csv (D-06, D-16)."""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from pneumo.config import REPO_ROOT, load_paths_config, load_yaml_config
from pneumo.data.transforms import load_and_standardize
from pneumo.utils import sha1_of_file


def build_cache(cfg_path: str | Path = "configs/data.yaml", force: bool = False) -> Path:
    """Build E:/datasets/chest_xray_pneumonia/cache/cache_256_v1.npz."""
    cfg = load_yaml_config(cfg_path)
    splits_cfg = cfg["splits"]
    cache_cfg = cfg["cache"]
    paths = load_paths_config()

    splits_csv = REPO_ROOT / splits_cfg["out_csv"]
    sha1_file = REPO_ROOT / splits_cfg["sha1_file"]
    expected_sha1 = sha1_file.read_text(encoding="utf-8").strip()
    actual_sha1 = sha1_of_file(splits_csv)
    if actual_sha1 != expected_sha1:
        raise ValueError(
            f"splits_v1.csv SHA1 mismatch! expected={expected_sha1}, actual={actual_sha1}"
        )

    cache_size = int(cache_cfg["size"])
    cache_path = paths["cache_root"] / str(cache_cfg["filename"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force:
        # Validate existing cache integrity & SHA1 instead of blindly trusting it (P3-04)
        with np.load(cache_path, allow_pickle=False) as existing:
            existing_sha1 = str(existing["splits_sha1"].item())
        if existing_sha1 != actual_sha1:
            raise ValueError(
                f"Existing cache SHA1 ({existing_sha1}) != splits_v1.csv SHA1 ({actual_sha1}). "
                "Pass --force to rebuild cache cleanly."
            )
        print(f"Cache already exists and SHA1 verified: {cache_path} (pass --force to rebuild)")
        return cache_path

    df = pd.read_csv(splits_csv)
    n = len(df)
    images = np.empty((n, cache_size, cache_size), dtype=np.uint8)
    # Use explicit fixed-width Unicode array (not pandas object dtype) so allow_pickle=False works cleanly
    image_ids = np.array(df["image_id"].astype(str).tolist(), dtype=str)
    raw_root = paths["raw_root"]

    t0 = time.perf_counter()
    for idx, row in enumerate(tqdm(df.itertuples(index=False), total=n, desc="Caching 256x256 uint8")):
        img_file = raw_root / str(row.rel_path)
        expected_img_sha1 = getattr(row, "sha1", None)
        if expected_img_sha1:
            actual_img_sha1 = sha1_of_file(img_file)
            if actual_img_sha1 != str(expected_img_sha1):
                raise ValueError(
                    f"Raw image SHA1 mismatch for {row.rel_path}: expected={expected_img_sha1}, actual={actual_img_sha1}"
                )
        img_256, _ = load_and_standardize(img_file, cache_size=cache_size)
        images[idx] = np.asarray(img_256, dtype=np.uint8)

    # Multi-process-safe atomic write via unique temp file in same directory (P3-04)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_path.stem}.", suffix=".tmp.npz", dir=str(cache_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f_out:
            np.savez(
                f_out,
                images=images,
                image_ids=image_ids,
                splits_sha1=np.array(actual_sha1),
                cache_size=np.array(cache_size, dtype=np.int32),
            )
        os.replace(tmp_path, cache_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    elapsed = time.perf_counter() - t0
    size_mb = cache_path.stat().st_size / (1024**2)
    print(f"Saved cache: {cache_path} | shape={images.shape} | size={size_mb:.1f} MB | elapsed={elapsed:.1f}s")
    return cache_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 256x256 uint8 grayscale image cache.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data YAML config.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cache file.")
    args = parser.parse_args()
    build_cache(args.config, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
