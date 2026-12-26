"""GPU and CPU single-image inference latency benchmark (warmup=20, iters=200, §4.4.1)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pneumo.config import REPO_ROOT
from pneumo.models.factory import build_model


@torch.inference_mode()
def measure_latency(
    model: torch.nn.Module,
    device: str | torch.device,
    input_size: int = 224,
    warmup: int = 20,
    iters: int = 200,
    cpu_threads: int = 8,
) -> dict[str, float]:
    """Benchmark batch=1 forward latency (median & p95 in ms)."""
    dev = torch.device(device)
    orig_threads: int | None = None
    if dev.type == "cpu":
        orig_threads = torch.get_num_threads()
        torch.set_num_threads(cpu_threads)

    try:
        model = model.to(dev).eval()
        x = torch.randn(1, 3, input_size, input_size, device=dev, dtype=torch.float32)

        for _ in range(warmup):
            _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        times_ms: list[float] = []
        for _ in range(iters):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if orig_threads is not None:
            torch.set_num_threads(orig_threads)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def benchmark_run_dir(
    run_dir: str | Path,
    warmup: int = 20,
    iters: int = 200,
    force: bool = False,
) -> dict[str, Any]:
    rdir = Path(run_dir)
    out_json = rdir / "latency.json"
    if out_json.exists() and not force:
        return json.loads(out_json.read_text(encoding="utf-8"))

    ckpt = torch.load(rdir / "best.pt", map_location="cpu", weights_only=True)
    model = build_model(ckpt["model_name"], **ckpt["arch_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    input_size = int(ckpt["input_size"][0])

    result: dict[str, Any] = {
        "model_name": str(ckpt["model_name"]),
        "warmup": warmup,
        "iters": iters,
    }
    if torch.cuda.is_available():
        gpu_stat = measure_latency(model, "cuda", input_size=input_size, warmup=warmup, iters=iters)
        result["gpu_ms_median"] = gpu_stat["median_ms"]
        result["gpu_ms_p95"] = gpu_stat["p95_ms"]
    else:
        result["gpu_ms_median"] = None
        result["gpu_ms_p95"] = None

    cpu_stat = measure_latency(model, "cpu", input_size=input_size, warmup=warmup, iters=iters, cpu_threads=8)
    result["cpu_ms_median"] = cpu_stat["median_ms"]
    result["cpu_ms_p95"] = cpu_stat["p95_ms"]

    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark GPU & CPU latency for trained runs.")
    parser.add_argument("--runs-dir", default="outputs/runs", help="Directory containing run folders.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--force", action="store_true", help="Re-measure even if latency.json exists.")
    args = parser.parse_args()

    runs_root = Path(args.runs_dir)
    if not runs_root.is_absolute():
        runs_root = REPO_ROOT / runs_root

    # Benchmark once per unique model_name and write to all matching runs (same arch -> identical latency)
    # unless individual runs are explicitly requested; actually benchmark each run cleanly (<5s per run).
    measured_by_key: dict[tuple[str, int, float], dict[str, Any]] = {}
    for rdir in sorted(runs_root.iterdir()):
        if not rdir.is_dir() or rdir.name.startswith("smoke_") or not (rdir / "best.pt").exists():
            continue
        out_json = rdir / "latency.json"
        if out_json.exists() and not args.force:
            print(f"  [skip] {rdir.name} (latency.json exists)")
            continue
        ckpt_meta = torch.load(rdir / "best.pt", map_location="cpu", weights_only=True)
        mname = str(ckpt_meta["model_name"])
        in_sz = int(ckpt_meta.get("input_size", [224, 224])[0])
        dropout = float(ckpt_meta.get("arch_kwargs", {}).get("dropout", 0.3))
        bench_key = (mname, in_sz, dropout)
        if bench_key not in measured_by_key:
            res = benchmark_run_dir(rdir, warmup=args.warmup, iters=args.iters, force=True)
            res["measured_from_run_id"] = rdir.name
            out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            measured_by_key[bench_key] = res
            print(
                f"  [bench] {rdir.name} ({mname}, {in_sz}px): "
                f"GPU={res['gpu_ms_median']}ms (p95 {res['gpu_ms_p95']}ms) | "
                f"CPU={res['cpu_ms_median']}ms (p95 {res['cpu_ms_p95']}ms)"
            )
        else:
            res = dict(measured_by_key[bench_key])
            out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  [copy]  {rdir.name} ({mname}, {in_sz}px) <- {res['measured_from_run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
