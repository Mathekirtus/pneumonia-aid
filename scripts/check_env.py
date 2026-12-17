"""Environment self-check script for Pneumonia-Aid (plan v1.1 §2.3)."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from pneumo.config import REPO_ROOT, load_paths_config


def main() -> int:
    print("=== Pneumonia-Aid Environment Self-Check ===")

    # 1. Python 3.11.x
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"[1] Python version      : {py_ver} ({sys.executable})")
    assert sys.version_info.major == 3 and sys.version_info.minor == 11, (
        f"Expected Python 3.11.x, got {py_ver}"
    )

    # 2. Required packages
    pkgs = ["torch", "torchvision", "streamlit", "sklearn", "yaml", "seaborn", "tqdm", "pytest", "PIL"]
    imported = {}
    print("[2] Package versions    :")
    for name in pkgs:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "installed")
        imported[name] = mod
        print(f"    - {name:12s}: {ver}")

    torch = imported["torch"]

    # 3. PyTorch & CUDA version
    torch_ver = torch.__version__
    cuda_ver = torch.version.cuda
    cuda_avail = torch.cuda.is_available()
    print(f"[3] PyTorch / CUDA      : {torch_ver} | cuda={cuda_ver} | available={cuda_avail}")
    assert torch_ver.startswith("2.11."), f"Expected torch 2.11.x, got {torch_ver}"
    assert cuda_ver == "12.8", f"Expected CUDA 12.8, got {cuda_ver}"
    assert cuda_avail, "CUDA GPU is not available"

    # 4. Device name & compute capability
    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"[4] GPU device          : {dev_name} | capability={cap} | "
        f"VRAM free={free_b / (1024**3):.2f} GB / total={total_b / (1024**3):.2f} GB"
    )
    assert "RTX 5070" in dev_name, f"Unexpected GPU device: {dev_name}"

    # 5. GPU matmul + bf16 autocast sanity test
    torch.manual_seed(0)
    a = torch.randn(256, 256, device="cuda", dtype=torch.float32)
    b = torch.randn(256, 256, device="cuda", dtype=torch.float32)
    out_fp32 = a @ b
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_bf16 = (a @ b).float()
    rel_err = ((out_fp32 - out_bf16).norm() / (out_fp32.norm() + 1e-8)).item()
    print(f"[5] GPU bf16 matmul     : rel_err={rel_err:.6f} (threshold < 1e-2)")
    assert rel_err < 1e-2, f"bf16 relative error too large: {rel_err}"

    # 6. TORCH_HOME & KAGGLE_CONFIG_DIR
    torch_home = os.environ.get("TORCH_HOME", "")
    kaggle_dir = os.environ.get("KAGGLE_CONFIG_DIR", "")
    print(f"[6] TORCH_HOME          : {torch_home or '(unset in current shell)'}")
    print(f"    KAGGLE_CONFIG_DIR   : {kaggle_dir or '(unset in current shell)'}")
    assert torch_home.lower().startswith(("e:\\", "e:/")), (
        f"TORCH_HOME must be on E: drive, got '{torch_home}'"
    )

    # 7. DATA_ROOT from configs/paths.yaml
    paths_yaml = REPO_ROOT / "configs" / "paths.yaml"
    assert paths_yaml.exists(), f"Missing {paths_yaml}"
    paths = load_paths_config(paths_yaml)
    print(f"[7] DATA_ROOT           : {paths['data_root']} (exists={paths['data_root'].exists()})")
    print(f"    RAW_ROOT            : {paths['raw_root']} (exists={paths['raw_root'].exists()})")
    assert paths["data_root"].exists(), f"DATA_ROOT does not exist: {paths['data_root']}"
    assert paths["raw_root"].exists(), f"RAW_ROOT does not exist: {paths['raw_root']}"

    print("\nALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
