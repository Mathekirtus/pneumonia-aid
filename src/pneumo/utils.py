"""Shared helpers: reproducibility seeding, SHA1 hashing, git commit lookup, timing."""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def sha1_of_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return 40-char lowercase hex SHA1 digest of a file."""
    h = hashlib.sha1()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sha1_of_bytes(data: bytes) -> str:
    """Return 40-char lowercase hex SHA1 digest of raw bytes."""
    return hashlib.sha1(data).hexdigest()


def get_git_commit(repo_root: str | Path | None = None) -> str:
    """Return short HEAD commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


class Timer:
    """High-resolution wall timer with optional CUDA synchronization."""

    def __init__(self, cuda_sync: bool = False) -> None:
        self.cuda_sync = cuda_sync and torch.cuda.is_available()
        self.elapsed_ms: float = 0.0
        self._t0: float = 0.0

    def __enter__(self) -> "Timer":
        if self.cuda_sync:
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        if self.cuda_sync:
            torch.cuda.synchronize()
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
