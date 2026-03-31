#!/usr/bin/env python3
"""Benchmark PyTorch reference implementation for comparison."""
import torch
import numpy as np
import time
import json
import os

def main():
    model = torch.export.load('repvit.pt2')
    gm = model.module()

    # Load reference input
    x_np = np.fromfile('repvit_deploy/reference/input.bin', dtype=np.float32).reshape(1, 3, 224, 224)
    x = torch.from_numpy(x_np)

    # Warmup
    print("Warming up (5 runs)...")
    with torch.no_grad():
        for _ in range(5):
            _ = gm(x)

    # Benchmark
    runs = 50
    print(f"Benchmarking ({runs} runs)...")
    times = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            y = gm(x)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    times.sort()
    mean = sum(times) / len(times)
    median = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95)]

    print(f"\n=== PyTorch Performance ===")
    print(f"Mean:   {mean:.2f} ms")
    print(f"Median: {median:.2f} ms")
    print(f"Min:    {times[0]:.2f} ms")
    print(f"Max:    {times[-1]:.2f} ms")
    print(f"P95:    {p95:.2f} ms")
    print(f"FPS:    {1000/mean:.1f}")

    results = {
        'mean_ms': round(mean, 2),
        'median_ms': round(median, 2),
        'min_ms': round(times[0], 2),
        'max_ms': round(times[-1], 2),
        'p95_ms': round(p95, 2),
        'fps': round(1000/mean, 1),
        'runs': runs,
    }
    with open('repvit_deploy/reference/pytorch_results.json', 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == '__main__':
    main()
