"""Data layer unit & integration tests (G0 fast + G1 data gate, plan v1.1 §3.3.4 & §6.4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from pneumo.data.build_splits import SPLIT_COLUMNS, deduplicate_by_sha1
from pneumo.data.dataset import ChestXrayCache, ChestXrayDataset
from pneumo.data.parse import parse_filename
from pneumo.data.transforms import InvalidImageError, build_transforms, load_and_standardize
from pneumo.utils import sha1_of_file


# ---------------------------------------------------------------------------
# Fast unit tests (run in G0: pytest -q -m "not gpu and not data and not slow")
# ---------------------------------------------------------------------------

def test_parse_filename_patterns() -> None:
    r1 = parse_filename("person1000_bacteria_2931.jpeg")
    assert r1 == {"patient_key": "P:person1000", "key_parsed": True, "subtype": "bacteria"}

    r2 = parse_filename("person447_virus_921_1.jpeg")
    assert r2 == {"patient_key": "P:person447", "key_parsed": True, "subtype": "virus"}

    r3 = parse_filename("NORMAL2-IM-0927-0001.jpeg")
    assert r3 == {"patient_key": "N2:IM-0927", "key_parsed": True, "subtype": "normal"}

    r4 = parse_filename("NORMAL2-IM-0587-0001-0002.jpeg")
    assert r4 == {"patient_key": "N2:IM-0587", "key_parsed": True, "subtype": "normal"}

    r5 = parse_filename("IM-0115-0001.jpeg")
    assert r5 == {"patient_key": "N:IM-0115", "key_parsed": True, "subtype": "normal"}

    r6 = parse_filename("weird_unknown_scan.jpg")
    assert r6 == {"patient_key": "U:weird_unknown_scan.jpg", "key_parsed": False, "subtype": "unknown"}


def test_deduplicate_by_sha1_prefers_train_and_drops_conflicts() -> None:
    df = pd.DataFrame(
        [
            # Exact duplicate across test & train -> keep train
            {"rel_path": "test/NORMAL/a.jpeg", "orig_split": "test", "label": "NORMAL", "sha1": "aaa"},
            {"rel_path": "train/NORMAL/b.jpeg", "orig_split": "train", "label": "NORMAL", "sha1": "aaa"},
            # Label conflict -> drop ENTIRE group
            {"rel_path": "train/NORMAL/c.jpeg", "orig_split": "train", "label": "NORMAL", "sha1": "bbb"},
            {"rel_path": "test/PNEUMONIA/d.jpeg", "orig_split": "test", "label": "PNEUMONIA", "sha1": "bbb"},
            # Unique row -> keep
            {"rel_path": "train/PNEUMONIA/e.jpeg", "orig_split": "train", "label": "PNEUMONIA", "sha1": "ccc"},
        ]
    )
    dedup, removed = deduplicate_by_sha1(df)

    assert sorted(dedup["rel_path"].tolist()) == ["train/NORMAL/b.jpeg", "train/PNEUMONIA/e.jpeg"]
    assert dedup["sha1"].is_unique
    assert len(removed) == 3
    assert set(removed.loc[removed["sha1"] == "bbb", "reason"]) == {"label_conflict"}
    assert removed.loc[removed["sha1"] == "aaa", "kept_rel_path"].iloc[0] == "train/NORMAL/b.jpeg"


def test_load_and_standardize_16bit_minmax_not_all_white() -> None:
    """D-14: 16-bit grayscale (0..4095) must min-max scale to [0, 255], never clip to all-white."""
    grad = np.linspace(0, 4095, 256 * 256, dtype=np.uint16).reshape(256, 256)
    im16 = Image.fromarray(grad)
    assert im16.mode.startswith("I;16")
    out, info = load_and_standardize(im16, cache_size=256)

    arr = np.asarray(out)
    assert out.mode == "L"
    assert out.size == (256, 256)
    assert int(arr.min()) == 0
    assert int(arr.max()) == 255
    assert 110.0 <= float(arr.mean()) <= 145.0
    assert info["orig_mode"].startswith("I;16")
    assert info["mode_converted"] is True


def test_load_and_standardize_16bit_constant_raises() -> None:
    """D-14: Constant 16-bit image (max == min) must raise InvalidImageError instead of divide-by-zero."""
    const = np.full((128, 128), 1024, dtype=np.uint16)
    im16 = Image.fromarray(const)
    with pytest.raises(InvalidImageError):
        load_and_standardize(im16)


def test_load_and_standardize_rgba_la_palette() -> None:
    rgba = Image.new("RGBA", (300, 200), (120, 140, 160, 128))
    out_rgba, info_rgba = load_and_standardize(rgba, cache_size=256)
    assert out_rgba.mode == "L" and out_rgba.size == (256, 256)
    assert info_rgba["orig_mode"] == "RGBA"

    pal = Image.new("P", (200, 200))
    out_p, info_p = load_and_standardize(pal, cache_size=256)
    assert out_p.mode == "L" and out_p.size == (256, 256)
    assert info_p["orig_mode"] == "P"


def test_eval_transform_shape_and_determinism() -> None:
    arr = np.linspace(0, 255, 256 * 256, dtype=np.uint8).reshape(256, 256)
    im = Image.fromarray(arr, mode="L")
    tf = build_transforms(train=False, augment=False, input_size=224)
    t1 = tf(im)
    t2 = tf(im)
    assert t1.dtype == torch.float32
    assert tuple(t1.shape) == (3, 224, 224)
    assert torch.equal(t1, t2)
    # Verify 3 channels come from identical grayscale replicates prior to ImageNet normalization
    from pneumo.data.transforms import IMAGENET_MEAN, IMAGENET_STD
    ch0 = t1[0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]
    ch1 = t1[1] * IMAGENET_STD[1] + IMAGENET_MEAN[1]
    ch2 = t1[2] * IMAGENET_STD[2] + IMAGENET_MEAN[2]
    assert torch.allclose(ch0, ch1, atol=1e-5)
    assert torch.allclose(ch0, ch2, atol=1e-5)


# ---------------------------------------------------------------------------
# Integration tests on frozen splits_v1.csv (G1 data gate)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def splits_df(repo_root: Path) -> pd.DataFrame:
    return pd.read_csv(repo_root / "data" / "splits" / "splits_v1.csv")


@pytest.mark.data
def test_patient_disjoint(splits_df: pd.DataFrame) -> None:
    sets = {
        k: set(splits_df.loc[splits_df["split"] == k, "patient_key"])
        for k in ("train", "val", "test")
    }
    assert not (sets["train"] & sets["val"]), "Patient leak between train and val"
    assert not (sets["train"] & sets["test"]), "Patient leak between train and test"
    assert not (sets["val"] & sets["test"]), "Patient leak between val and test"


@pytest.mark.data
def test_sha1_unique(splits_df: pd.DataFrame) -> None:
    assert splits_df["sha1"].is_unique, splits_df[splits_df["sha1"].duplicated()]["sha1"].tolist()[:5]


@pytest.mark.data
def test_split_file_frozen(repo_root: Path) -> None:
    splits_path = repo_root / "data" / "splits" / "splits_v1.csv"
    expected_sha1 = (repo_root / "data" / "splits" / "SPLITS_SHA1.txt").read_text(encoding="utf-8").strip()
    assert sha1_of_file(splits_path) == expected_sha1


@pytest.mark.data
def test_schema_labels_and_files(splits_df: pd.DataFrame, data_paths: dict[str, Path]) -> None:
    assert list(splits_df.columns) == SPLIT_COLUMNS
    assert splits_df["image_id"].is_unique
    assert set(splits_df["label"]) <= {"NORMAL", "PNEUMONIA"}
    assert set(splits_df["split"]) == {"train", "val", "test"}
    assert (splits_df["label_idx"] == (splits_df["label"] == "PNEUMONIA").astype(int)).all()
    raw_root = data_paths["raw_root"]
    assert all((raw_root / p).exists() for p in splits_df["rel_path"])


@pytest.mark.data
def test_balance(splits_df: pd.DataFrame) -> None:
    overall_pos = float(splits_df["label_idx"].mean())
    for k, sub in splits_df.groupby("split"):
        assert abs(float(sub["label_idx"].mean()) - overall_pos) <= 0.03, f"Positive rate drift in {k}"
        for st in ("normal", "bacteria", "virus"):
            overall_st = float((splits_df["subtype"] == st).mean())
            sub_st = float((sub["subtype"] == st).mean())
            assert abs(sub_st - overall_st) <= 0.03, f"Subtype {st} drift in {k}"


@pytest.mark.data
def test_key_parsed_rate(splits_df: pd.DataFrame, repo_root: Path) -> None:
    unparsed_rate = float((~splits_df["key_parsed"]).mean())
    assert unparsed_rate < 0.01, f"Unparsed filename rate too high: {unparsed_rate:.4f}"
    stats = json.loads((repo_root / "data" / "splits" / "split_stats.json").read_text(encoding="utf-8"))
    assert stats["total_images_after_dedup"] == len(splits_df)


@pytest.mark.data
def test_dataset_cache_output_and_consistency(repo_root: Path, data_paths: dict[str, Path]) -> None:
    cache_path = data_paths["cache_root"] / "cache_256_v1.npz"
    if not cache_path.exists():
        pytest.skip("cache_256_v1.npz not built yet")

    eval_tf = build_transforms(train=False, augment=False, input_size=224)
    cache = ChestXrayCache(cache_path)
    ds_val = ChestXrayDataset("val", transform=eval_tf, cache=cache)
    assert len(ds_val) > 800

    x1, y1 = ds_val[0]
    x2, y2 = ds_val[0]
    assert x1.dtype == torch.float32
    assert tuple(x1.shape) == (3, 224, 224)
    assert y1 in {0, 1} and y1 == y2
    assert torch.equal(x1, x2)

    # Verify cache path equals raw load_and_standardize + eval_transform pixel-for-pixel (D-16)
    rel_path = ds_val.df.iloc[0]["rel_path"]
    raw_im256, _ = load_and_standardize(data_paths["raw_root"] / rel_path, cache_size=256)
    x_raw = eval_tf(raw_im256)
    assert torch.equal(x1, x_raw)

