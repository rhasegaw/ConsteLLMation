"""Experiment 4 - Part 1a: Measure real pinned-memory H2D PCIe bandwidth on RTX 5060."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch


def query_pcie_link() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "pcie_gen_current": parts[1],
            "pcie_gen_max": parts[2],
            "pcie_width_current": parts[3],
            "pcie_width_max": parts[4],
        }
    except Exception as e:
        return {"error": str(e)}


def bench_transfer(size_mib: int, pinned: bool, direction: str, warmup: int = 5, iters: int = 30) -> dict:
    nbytes = size_mib * 1024 * 1024
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)
    host.fill_(42)
    gpu = torch.empty(nbytes, dtype=torch.uint8, device="cuda")

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    # Warmup (also brings PCIe link out of L0s/Gen2 power-saving state)
    for _ in range(warmup):
        if direction == "h2d":
            gpu.copy_(host, non_blocking=pinned)
        else:
            host.copy_(gpu, non_blocking=pinned)
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        start_ev.record()
        if direction == "h2d":
            gpu.copy_(host, non_blocking=pinned)
        else:
            host.copy_(gpu, non_blocking=pinned)
        end_ev.record()
        torch.cuda.synchronize()
        times_ms.append(float(start_ev.elapsed_time(end_ev)))

    times_ms_sorted = sorted(times_ms)
    med_ms = times_ms_sorted[len(times_ms_sorted) // 2]
    mean_ms = sum(times_ms) / len(times_ms)
    min_ms = times_ms_sorted[0]
    max_ms = times_ms_sorted[-1]

    # GB/s (decimal 10^9 B/s) and GiB/s (binary 2^30 B/s)
    med_gb_s = (nbytes / 1e9) / (med_ms / 1000.0)
    mean_gb_s = (nbytes / 1e9) / (mean_ms / 1000.0)
    peak_gb_s = (nbytes / 1e9) / (min_ms / 1000.0)
    med_gib_s = (nbytes / (1024**3)) / (med_ms / 1000.0)

    del host, gpu
    torch.cuda.empty_cache()

    return {
        "size_mib": size_mib,
        "nbytes": nbytes,
        "pinned": pinned,
        "direction": direction,
        "iters": iters,
        "median_ms": round(med_ms, 4),
        "mean_ms": round(mean_ms, 4),
        "min_ms": round(min_ms, 4),
        "max_ms": round(max_ms, 4),
        "median_gb_s": round(med_gb_s, 3),
        "mean_gb_s": round(mean_gb_s, 3),
        "peak_gb_s": round(peak_gb_s, 3),
        "median_gib_s": round(med_gib_s, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports/exp4_pcie_bench.json"))
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    idle_link = query_pcie_link()
    print(f"GPU Idle Link: {idle_link}")

    # Sustained spin-up transfer to measure active PCIe generation
    spin_h = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    spin_g = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(10):
        spin_g.copy_(spin_h, non_blocking=True)
    active_link = query_pcie_link()
    torch.cuda.synchronize()
    del spin_h, spin_g
    torch.cuda.empty_cache()
    print(f"GPU Active Link: {active_link}")

    sizes_mib = [6, 48, 64, 128, 256, 512]
    pinned_h2d = []
    for sz in sizes_mib:
        iters = 30 if sz <= 256 else 20
        r = bench_transfer(sz, pinned=True, direction="h2d", warmup=5, iters=iters)
        pinned_h2d.append(r)
        print(
            f"  Pinned H2D {sz:4d} MiB: med={r['median_ms']:7.3f} ms | "
            f"{r['median_gb_s']:6.2f} GB/s ({r['median_gib_s']:6.2f} GiB/s) | peak={r['peak_gb_s']:6.2f} GB/s"
        )

    # Also test pageable H2D at 128 MiB and pinned D2H at 128 MiB & 256 MiB for reference
    pageable_128 = bench_transfer(128, pinned=False, direction="h2d", warmup=3, iters=15)
    pinned_d2h_256 = bench_transfer(256, pinned=True, direction="d2h", warmup=5, iters=20)
    print(
        f"  Pageable H2D 128 MiB: {pageable_128['median_gb_s']:.2f} GB/s | "
        f"Pinned D2H 256 MiB: {pinned_d2h_256['median_gb_s']:.2f} GB/s"
    )

    # Realistic 4.32 GiB streaming simulation: 48 sequential 90 MiB pinned chunks -> single 90 MiB GPU slot
    chunk_mib = 90
    n_chunks = 48
    h_chunks = [torch.empty(chunk_mib * 1024 * 1024, dtype=torch.uint8, pin_memory=True) for _ in range(4)]
    g_slots = [torch.empty(chunk_mib * 1024 * 1024, dtype=torch.uint8, device="cuda") for _ in range(2)]
    for i in range(4):
        g_slots[i % 2].copy_(h_chunks[i], non_blocking=True)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for i in range(n_chunks):
        g_slots[i % 2].copy_(h_chunks[i % 4], non_blocking=True)
    ev1.record()
    torch.cuda.synchronize()
    stream_ms = float(ev0.elapsed_time(ev1))
    total_stream_bytes = n_chunks * chunk_mib * 1024 * 1024
    stream_gb_s = (total_stream_bytes / 1e9) / (stream_ms / 1000.0)
    stream_gib_s = (total_stream_bytes / (1024**3)) / (stream_ms / 1000.0)
    del h_chunks, g_slots
    torch.cuda.empty_cache()
    print(
        f"  Sustained 4.32 GiB (48x90 MiB double-buffered) H2D: {stream_ms:.2f} ms | "
        f"{stream_gb_s:.2f} GB/s ({stream_gib_s:.2f} GiB/s)"
    )

    # Sustained realistic 6 MiB expert batch (16 experts = 96 MiB)
    best_large = max(r["median_gb_s"] for r in pinned_h2d if r["size_mib"] >= 64)
    res = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "idle_pcie_link": idle_link,
        "active_pcie_link": active_link,
        "pinned_h2d": pinned_h2d,
        "pageable_h2d_128mib": pageable_128,
        "pinned_d2h_256mib": pinned_d2h_256,
        "sustained_4320mib_double_buf_h2d": {
            "chunk_mib": chunk_mib,
            "n_chunks": n_chunks,
            "total_mib": chunk_mib * n_chunks,
            "elapsed_ms": round(stream_ms, 3),
            "gb_s": round(stream_gb_s, 3),
            "gib_s": round(stream_gib_s, 3),
        },
        "measured_effective_h2d_gb_s": round(stream_gb_s, 3),
        "measured_peak_median_h2d_gb_s": round(best_large, 3),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved PCIe benchmark to {args.out}")


if __name__ == "__main__":
    main()
