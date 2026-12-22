"""Experiment 2 - Part 2: Read-Only Storage Bandwidth & Latency Benchmark on D:\\Models\\Qwen4-35B-A3B.

Uses Win32 CreateFileW + FILE_FLAG_NO_BUFFERING + VirtualAlloc (4 KiB aligned)
to bypass the Windows OS page cache and measure true cold hardware performance,
plus buffered/cached comparisons. Strictly read-only (GENERIC_READ, OPEN_EXISTING).
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from common import DEFAULT_MODEL_DIR

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x00000080
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
FILE_FLAG_RANDOM_ACCESS = 0x10000000
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04
FILE_BEGIN = 0

kernel32.CreateFileW.argtypes = [
    wt.LPCWSTR,
    wt.DWORD,
    wt.DWORD,
    ctypes.c_void_p,
    wt.DWORD,
    wt.DWORD,
    wt.HANDLE,
]
kernel32.CreateFileW.restype = wt.HANDLE

kernel32.ReadFile.argtypes = [
    wt.HANDLE,
    ctypes.c_void_p,
    wt.DWORD,
    ctypes.POINTER(wt.DWORD),
    ctypes.c_void_p,
]
kernel32.ReadFile.restype = wt.BOOL

kernel32.SetFilePointerEx.argtypes = [
    wt.HANDLE,
    ctypes.c_longlong,
    ctypes.POINTER(ctypes.c_longlong),
    wt.DWORD,
]
kernel32.SetFilePointerEx.restype = wt.BOOL

kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.CloseHandle.restype = wt.BOOL

kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
kernel32.VirtualAlloc.restype = ctypes.c_void_p

kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD]
kernel32.VirtualFree.restype = wt.BOOL


def _open_readonly(path: Path, flags: int) -> int:
    handle = kernel32.CreateFileW(
        str(path),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        None,
        OPEN_EXISTING,
        flags,
        None,
    )
    if handle == INVALID_HANDLE_VALUE or handle == 0:
        err = ctypes.get_last_error()
        raise OSError(f"CreateFileW failed for {path} with Win32 error {err}")
    return handle


def _alloc_aligned(size: int) -> int:
    ptr = kernel32.VirtualAlloc(None, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not ptr:
        raise MemoryError(f"VirtualAlloc({size}) failed")
    return ptr


def _free_aligned(ptr: int) -> None:
    kernel32.VirtualFree(ptr, 0, MEM_RELEASE)


def bench_sequential_read(
    path: Path,
    chunk_bytes: int,
    unbuffered: bool,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    file_size = path.stat().st_size
    align = 4096
    target_bytes = file_size if max_bytes is None else min(file_size, max_bytes)
    target_bytes = (target_bytes // align) * align

    flags = FILE_FLAG_SEQUENTIAL_SCAN
    if unbuffered:
        flags |= FILE_FLAG_NO_BUFFERING

    handle = _open_readonly(path, flags)
    buf = _alloc_aligned(chunk_bytes)
    bytes_read = wt.DWORD(0)
    total_read = 0
    try:
        t0 = time.perf_counter()
        remaining = target_bytes
        while remaining > 0:
            to_read = min(chunk_bytes, remaining)
            ok = kernel32.ReadFile(handle, buf, to_read, ctypes.byref(bytes_read), None)
            if not ok:
                err = ctypes.get_last_error()
                raise OSError(f"ReadFile failed with Win32 error {err} after {total_read} bytes")
            n = bytes_read.value
            if n == 0:
                break
            total_read += n
            remaining -= n
        elapsed = time.perf_counter() - t0
    finally:
        _free_aligned(buf)
        kernel32.CloseHandle(handle)

    mb_s = (total_read / 1e6) / elapsed
    mib_s = (total_read / (1024 ** 2)) / elapsed
    return {
        "file": path.name,
        "mode": "unbuffered_direct_io" if unbuffered else "os_buffered",
        "chunk_bytes": chunk_bytes,
        "bytes_read": total_read,
        "elapsed_s": round(elapsed, 4),
        "throughput_mb_s": round(mb_s, 2),
        "throughput_mib_s": round(mib_s, 2),
    }


def bench_random_reads(
    path: Path,
    block_bytes: int,
    num_reads: int,
    concurrency: int,
    unbuffered: bool,
    region_bytes: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    file_size = path.stat().st_size
    align = 4096
    effective_size = file_size if region_bytes is None else min(file_size, region_bytes)
    max_block_idx = (effective_size - block_bytes) // align
    if max_block_idx <= 0:
        raise ValueError("File/region too small for block_bytes")

    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, max_block_idx, size=num_reads, dtype=np.int64) * align

    flags = FILE_FLAG_RANDOM_ACCESS
    if unbuffered:
        flags |= FILE_FLAG_NO_BUFFERING

    # Split offsets across worker threads; each worker holds its own file handle & aligned buffer
    splits = np.array_split(offsets, concurrency)
    latencies_us_per_worker: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * concurrency
    barrier = threading.Barrier(concurrency)

    def worker(wid: int, my_offsets: np.ndarray) -> int:
        h = _open_readonly(path, flags)
        buf = _alloc_aligned(block_bytes)
        bread = wt.DWORD(0)
        new_pos = ctypes.c_longlong(0)
        lats = np.empty(len(my_offsets), dtype=np.float64)
        total_b = 0
        try:
            barrier.wait()
            for i, off in enumerate(my_offsets):
                t_a = time.perf_counter()
                ok_seek = kernel32.SetFilePointerEx(h, int(off), ctypes.byref(new_pos), FILE_BEGIN)
                if not ok_seek:
                    raise OSError(f"SetFilePointerEx failed: {ctypes.get_last_error()}")
                ok_read = kernel32.ReadFile(h, buf, block_bytes, ctypes.byref(bread), None)
                if not ok_read or bread.value != block_bytes:
                    raise OSError(
                        f"ReadFile failed at offset {off}: err={ctypes.get_last_error()}, got={bread.value}"
                    )
                lats[i] = (time.perf_counter() - t_a) * 1e6
                total_b += bread.value
            latencies_us_per_worker[wid] = lats
            return total_b
        finally:
            _free_aligned(buf)
            kernel32.CloseHandle(h)

    t0 = time.perf_counter()
    if concurrency == 1:
        total_bytes = worker(0, splits[0])
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(worker, i, splits[i]) for i in range(concurrency)]
            total_bytes = sum(f.result() for f in futs)
    elapsed = time.perf_counter() - t0

    all_lats = np.concatenate(latencies_us_per_worker)
    iops = num_reads / elapsed
    mb_s = (total_bytes / 1e6) / elapsed
    mib_s = (total_bytes / (1024 ** 2)) / elapsed

    return {
        "file": path.name,
        "mode": "unbuffered_direct_io" if unbuffered else "os_buffered",
        "block_bytes": block_bytes,
        "region_bytes": effective_size,
        "num_reads": num_reads,
        "concurrency": concurrency,
        "elapsed_s": round(elapsed, 4),
        "iops": round(iops, 1),
        "throughput_mb_s": round(mb_s, 2),
        "throughput_mib_s": round(mib_s, 2),
        "latency_us": {
            "mean": round(float(np.mean(all_lats)), 2),
            "p50": round(float(np.percentile(all_lats, 50)), 2),
            "p95": round(float(np.percentile(all_lats, 95)), 2),
            "p99": round(float(np.percentile(all_lats, 99)), 2),
            "min": round(float(np.min(all_lats)), 2),
            "max": round(float(np.max(all_lats)), 2),
        },
    }


def run_storage_benchmarks(model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any]:
    seq_shard = model_dir / "model-00013-of-00033.safetensors"  # 3.22 GB routed experts shard
    ngram_shard = model_dir / "model-00001-of-00033.safetensors"  # 3.84 GB N-gram shard

    results: dict[str, Any] = {
        "model_dir": str(model_dir),
        "seq_shard": seq_shard.name,
        "seq_shard_bytes": seq_shard.stat().st_size,
        "ngram_shard": ngram_shard.name,
        "ngram_shard_bytes": ngram_shard.stat().st_size,
        "sequential": [],
        "random_4k": [],
        "random_expert_sized": [],
    }

    # 1. Sequential read on ~3.22 GB shard (unbuffered full shard: 4 MiB & 16 MiB chunks)
    print("Running sequential unbuffered full-shard read (4 MiB chunks)...")
    r_seq_4m = bench_sequential_read(seq_shard, chunk_bytes=4 * 1024 * 1024, unbuffered=True)
    results["sequential"].append(r_seq_4m)
    print(f"  Unbuffered 4 MiB chunk : {r_seq_4m['throughput_mb_s']:.1f} MB/s ({r_seq_4m['throughput_mib_s']:.1f} MiB/s) in {r_seq_4m['elapsed_s']:.2f}s")

    print("Running sequential unbuffered full-shard read (16 MiB chunks)...")
    r_seq_16m = bench_sequential_read(seq_shard, chunk_bytes=16 * 1024 * 1024, unbuffered=True)
    results["sequential"].append(r_seq_16m)
    print(f"  Unbuffered 16 MiB chunk: {r_seq_16m['throughput_mb_s']:.1f} MB/s ({r_seq_16m['throughput_mib_s']:.1f} MiB/s) in {r_seq_16m['elapsed_s']:.2f}s")

    # Also buffered (1st pass fills OS cache for 512 MiB, 2nd pass measures warm OS cache)
    print("Running sequential OS-buffered read (512 MiB cold-to-cache + warm cache pass)...")
    r_buf_1 = bench_sequential_read(seq_shard, chunk_bytes=4 * 1024 * 1024, unbuffered=False, max_bytes=512 * 1024 * 1024)
    r_buf_1["label"] = "os_buffered_pass1_512MiB"
    r_buf_2 = bench_sequential_read(seq_shard, chunk_bytes=4 * 1024 * 1024, unbuffered=False, max_bytes=512 * 1024 * 1024)
    r_buf_2["label"] = "os_buffered_pass2_cached_512MiB"
    results["sequential"].extend([r_buf_1, r_buf_2])
    print(f"  OS-buffered pass1 (512M): {r_buf_1['throughput_mb_s']:.1f} MB/s")
    print(f"  OS-buffered pass2 (warm): {r_buf_2['throughput_mb_s']:.1f} MB/s")

    # 2. 4 KiB random reads on N-gram shard (model-00001-of-00033.safetensors), unbuffered QD=1, 8, 32
    for qd, n_reads in [(1, 2000), (8, 4000), (32, 8000)]:
        print(f"Running 4 KiB unbuffered random reads (QD={qd}, N={n_reads})...")
        r = bench_random_reads(
            ngram_shard, block_bytes=4096, num_reads=n_reads, concurrency=qd, unbuffered=True, seed=100 + qd
        )
        results["random_4k"].append(r)
        lat = r["latency_us"]
        print(
            f"  Unbuffered 4KiB QD={qd:2d}: {r['iops']:8.1f} IOPS | {r['throughput_mb_s']:6.2f} MB/s | "
            f"lat mean={lat['mean']:.1f}us p50={lat['p50']:.1f}us p95={lat['p95']:.1f}us p99={lat['p99']:.1f}us"
        )

    # Cached 4 KiB random read comparison (warm 64 MiB region first, then read buffered)
    print("Running 4 KiB OS-buffered warm-cache random read comparison (64 MiB region)...")
    _ = bench_sequential_read(ngram_shard, chunk_bytes=4 * 1024 * 1024, unbuffered=False, max_bytes=64 * 1024 * 1024)
    r_4k_cached = bench_random_reads(
        ngram_shard,
        block_bytes=4096,
        num_reads=20000,
        concurrency=1,
        unbuffered=False,
        region_bytes=64 * 1024 * 1024,
        seed=201,
    )
    r_4k_cached["label"] = "os_buffered_warm_64MiB_region"
    results["random_4k"].append(r_4k_cached)
    print(
        f"  OS-buffered warm 4KiB QD=1: {r_4k_cached['iops']:8.1f} IOPS | {r_4k_cached['throughput_mb_s']:6.2f} MB/s | "
        f"lat mean={r_4k_cached['latency_us']['mean']:.2f}us p50={r_4k_cached['latency_us']['p50']:.2f}us"
    )

    # 3. Bonus: Expert-sized random reads (2 MiB = down_proj, 4 MiB = gate_up_proj, 6 MiB = full expert) unbuffered!
    for blk_mib, qd, n_reads in [(2, 1, 128), (4, 1, 128), (6, 1, 96), (6, 4, 128)]:
        print(f"Running {blk_mib} MiB expert-sized unbuffered random reads (QD={qd}, N={n_reads})...")
        r = bench_random_reads(
            seq_shard,
            block_bytes=blk_mib * 1024 * 1024,
            num_reads=n_reads,
            concurrency=qd,
            unbuffered=True,
            seed=300 + blk_mib * 10 + qd,
        )
        results["random_expert_sized"].append(r)
        lat = r["latency_us"]
        print(
            f"  Unbuffered {blk_mib}MiB QD={qd}: {r['throughput_mb_s']:6.1f} MB/s | "
            f"lat mean={lat['mean']/1000:.2f}ms p50={lat['p50']/1000:.2f}ms p95={lat['p95']/1000:.2f}ms"
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = run_storage_benchmarks(args.model_dir)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
