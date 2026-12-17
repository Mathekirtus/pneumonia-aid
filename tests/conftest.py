"""Pytest configuration: auto-skip gpu/data tests when unavailable."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pneumo.config import REPO_ROOT, load_paths_config


def _data_available() -> bool:
    try:
        paths = load_paths_config()
    except FileNotFoundError:
        return False
    splits_csv = REPO_ROOT / "data" / "splits" / "splits_v1.csv"
    return paths["raw_root"].exists() and splits_csv.exists()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    has_cuda = torch.cuda.is_available()
    has_data = _data_available()
    skip_gpu = pytest.mark.skip(reason="CUDA GPU not available")
    skip_data = pytest.mark.skip(reason="DATA_ROOT or data/splits/splits_v1.csv not available")

    for item in items:
        if "gpu" in item.keywords and not has_cuda:
            item.add_marker(skip_gpu)
        if "data" in item.keywords and not has_data:
            item.add_marker(skip_data)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def data_paths() -> dict[str, Path]:
    return load_paths_config()
