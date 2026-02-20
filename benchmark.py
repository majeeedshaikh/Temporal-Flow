"""
benchmark.py — Measure per-frame synthesis latency and throughput.

Usage:
    python benchmark.py
    python benchmark.py --width 1280 --height 720 --n 200 --no-fp16
"""

import argparse
import time

import numpy as np
import torch

from model.RIFE import RIFEInfer, _frame_to_tensor


def make_random_tensor(h: int, w: int, device: torch.device) -> torch.Tensor:
    return torch.rand(1, 3, h, w, device=device)


def warmup(model: RIFEInfer, img0: torch.Tensor, img1: torch.Tensor, steps: int = 10):
    for _ in range(steps):
        model.infer_tensors(img0, img1, 0.5)
    if model.device.type == "cuda":
        torch.cuda.synchronize()


def run_benchmark(
    model: RIFEInfer,
    height: int,
    width: int,
    n: int,
) -> dict:
    device = model.device
    img0 = make_random_tensor(height, width, device)
    img1 = make_random_tensor(height, width, device)

    print(f"Warming up (10 iterations) ...")
    warmup(model, img0, img1)

    latencies = []
    print(f"Benchmarking {n} iterations ...")
    for _ in range(n):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.infer_tensors(img0, img1, 0.5)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies_arr = np.array(latencies)
    total_s = latencies_arr.sum() / 1000.0
    mem_mb = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )

    return {
        "mean_ms": float(latencies_arr.mean()),
        "p50_ms": float(np.percentile(latencies_arr, 50)),
        "p95_ms": float(np.percentile(latencies_arr, 95)),
        "p99_ms": float(np.percentile(latencies_arr, 99)),
        "throughput_fps": float(n / total_s),
        "gpu_mem_mb": mem_mb,
    }


def main():
    parser = argparse.ArgumentParser(description="Temporal-Flow Benchmark")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--n", type=int, default=200, help="Number of benchmark iterations")
    parser.add_argument("--weights", default="train_log")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    print(f"Loading model (fp16={not args.no_fp16}, compile={not args.no_compile}) ...")
    model = RIFEInfer(
        weights_dir=args.weights,
        fp16=not args.no_fp16,
        use_compile=not args.no_compile,
        device=args.device,
    )

    results = run_benchmark(model, args.height, args.width, args.n)

    target_ms = 15.0
    status = "PASS" if results["mean_ms"] < target_ms else "FAIL"

    print("\n" + "=" * 45)
    print(f"  Resolution  : {args.width}x{args.height}")
    print(f"  Iterations  : {args.n}")
    print(f"  FP16        : {not args.no_fp16}")
    print(f"  torch.compile: {not args.no_compile}")
    print("-" * 45)
    print(f"  Mean latency: {results['mean_ms']:.2f} ms  [{status} vs <{target_ms:.0f}ms target]")
    print(f"  P50 latency : {results['p50_ms']:.2f} ms")
    print(f"  P95 latency : {results['p95_ms']:.2f} ms")
    print(f"  P99 latency : {results['p99_ms']:.2f} ms")
    print(f"  Throughput  : {results['throughput_fps']:.1f} synthesized FPS")
    if results["gpu_mem_mb"] > 0:
        print(f"  GPU memory  : {results['gpu_mem_mb']:.1f} MB")
    print("=" * 45)


if __name__ == "__main__":
    main()
