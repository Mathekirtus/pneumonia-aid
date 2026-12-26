"""Configuration loading utilities with recursive _base_ inheritance."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dict into a copy of base dict."""
    merged = deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


def load_yaml_config(path: str | Path, _visited: set[Path] | None = None) -> dict[str, Any]:
    """Load a YAML config file, resolving optional `_base_` inheritance with cycle detection (P3-02)."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    resolved = cfg_path.resolve()

    visited = set() if _visited is None else set(_visited)
    if resolved in visited:
        raise ValueError(f"Circular `_base_` config inheritance detected at: {resolved}")
    visited.add(resolved)

    with resolved.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    base_ref = raw.pop("_base_", None)
    if base_ref:
        base_path = (resolved.parent / base_ref).resolve()
        base_cfg = load_yaml_config(base_path, _visited=visited)
        return deep_merge(base_cfg, raw)
    return raw


def load_paths_config(path: str | Path = "configs/paths.yaml") -> dict[str, Path]:
    """Load local machine paths from configs/paths.yaml."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing local paths config: {cfg_path}. "
            "Copy configs/paths.example.yaml to configs/paths.yaml and set your paths."
        )
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    data_root = Path(raw["data_root"])
    return {
        "data_root": data_root,
        "raw_root": data_root / raw.get("raw_subdir", "raw/chest_xray"),
        "cache_root": data_root / raw.get("cache_subdir", "cache"),
        "torch_home": Path(raw.get("torch_home", "E:/cache/torch")),
    }
