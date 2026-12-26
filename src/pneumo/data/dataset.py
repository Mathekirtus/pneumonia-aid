"""In-memory PyTorch Dataset backed by cache_256_v1.npz (plan v1.1 §3.4 & D-06)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from pneumo.config import REPO_ROOT, load_paths_config
from pneumo.utils import sha1_of_file


class ChestXrayCache:
    """Shared in-memory container for cache_256_v1.npz (avoids duplicating 0.4 GB per split)."""

    def __init__(self, cache_path: str | Path, expected_splits_sha1: str | None = None) -> None:
        self.cache_path = Path(cache_path)
        if not self.cache_path.exists():
            raise FileNotFoundError(
                f"Image cache not found: {self.cache_path}. "
                "Run `python -m pneumo.data.cache --config configs/data.yaml` first."
            )
        with np.load(self.cache_path, allow_pickle=False) as data:
            self.images: np.ndarray = data["images"]  # uint8 [N, H, W]
            self.image_ids: np.ndarray = data["image_ids"]
            self.splits_sha1: str = str(data["splits_sha1"].item())

        if self.images.ndim != 3 or self.images.dtype != np.uint8:
            raise ValueError(
                f"Invalid cache images array: shape={self.images.shape}, dtype={self.images.dtype} "
                "(expected 3D uint8 [N, H, W])."
            )
        if len(self.image_ids) != self.images.shape[0]:
            raise ValueError(
                f"Cache image_ids length ({len(self.image_ids)}) != images count ({self.images.shape[0]})."
            )

        id_list = [str(iid) for iid in self.image_ids]
        if len(set(id_list)) != len(id_list):
            raise ValueError(f"Duplicate image_ids detected inside cache: {self.cache_path}")

        if expected_splits_sha1 is not None and self.splits_sha1 != expected_splits_sha1:
            raise ValueError(
                f"Cache SHA1 mismatch: cache={self.splits_sha1}, expected={expected_splits_sha1}. "
                "Rebuild cache with `--force`."
            )
        self._id_to_idx: dict[str, int] = {iid: i for i, iid in enumerate(id_list)}

    def get_array(self, image_id: str) -> np.ndarray:
        return self.images[self._id_to_idx[image_id]]

    def get_pil(self, image_id: str) -> Image.Image:
        return Image.fromarray(self.get_array(image_id), mode="L")


class ChestXrayDataset(Dataset):
    """PyTorch Dataset returning (float32 [3,224,224] tensor, int label_idx)."""

    def __init__(
        self,
        split: str,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        cache: ChestXrayCache | None = None,
        splits_csv: str | Path = "data/splits/splits_v1.csv",
        cache_path: str | Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split!r}")

        splits_path = Path(splits_csv)
        if not splits_path.is_absolute():
            splits_path = REPO_ROOT / splits_path

        splits_sha1 = sha1_of_file(splits_path)
        if cache is None:
            if cache_path is None:
                paths = load_paths_config()
                cache_path = paths["cache_root"] / "cache_256_v1.npz"
            cache = ChestXrayCache(cache_path, expected_splits_sha1=splits_sha1)
        elif cache.splits_sha1 != splits_sha1:
            # Always enforce cache/split SHA1 match even when caller passes a shared cache (P1-05)
            raise ValueError(
                f"Shared cache SHA1 mismatch: cache={cache.splits_sha1}, splits_csv={splits_sha1}. "
                "Refusing to mix mismatched cache and split manifest."
            )

        full_df = pd.read_csv(splits_path)
        sub_df = full_df[full_df["split"] == split].reset_index(drop=True)

        if max_samples is not None and max_samples < len(sub_df):
            # Deterministic stratified subset so --smoke always contains both classes
            half = max_samples // 2
            neg = sub_df[sub_df["label_idx"] == 0].head(half)
            pos = sub_df[sub_df["label_idx"] == 1].head(max_samples - len(neg))
            sub_df = pd.concat([neg, pos], ignore_index=True)

        self.split = split
        self.df = sub_df
        self.cache = cache
        self.transform = transform
        self.image_ids: list[str] = self.df["image_id"].astype(str).tolist()
        self.labels: list[int] = self.df["label_idx"].astype(int).tolist()
        self.splits_sha1 = splits_sha1

        missing_ids = [iid for iid in self.image_ids if iid not in cache._id_to_idx]
        if missing_ids:
            raise KeyError(
                f"Cache is missing {len(missing_ids)} image_id(s) required by split={split!r}: {missing_ids[:5]}"
            )

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        img = self.cache.get_pil(self.image_ids[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]

    def compute_balanced_class_weights(self) -> torch.Tensor:
        """Compute w_c = N / (2 * N_c) strictly from this dataset split (D-08)."""
        arr = np.asarray(self.labels, dtype=np.int64)
        n = len(arr)
        counts = np.bincount(arr, minlength=2).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError(f"Cannot compute balanced class weights with zero-count class: {counts}")
        weights = n / (2.0 * counts)
        return torch.tensor(weights, dtype=torch.float32)
