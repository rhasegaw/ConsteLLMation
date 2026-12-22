"""Reproducible runner & JSON aggregator for Experiment 2 (Checkpoint, D: I/O, Exp 2a, Exp 2b)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import DEFAULT_MODEL_DIR
from exp2_bf16_lossless import run_exp2b
from exp2_checkpoint_audit import audit_checkpoint
from exp2_inter_expert import run_exp2a
from exp2_storage_bench import run_storage_benchmarks
from exp2_zstd_decode_isolation import run_zstd_level_sweep


def collect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
    }
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        info["gpu"] = gpu
    except Exception:
        info["gpu"] = "unknown"
    try:
        ps_cmd = (
            "$d = Get-Partition -DriveLetter D | Get-Disk; "
            "$c = Get-CimInstance Win32_Processor; "
            "$m = Get-CimInstance Win32_ComputerSystem; "
            "@{disk_name=$d.FriendlyName; disk_bus=$d.BusType; disk_size_bytes=$d.Size; "
            "cpu_name=$c.Name; cpu_cores=$c.NumberOfCores; cpu_threads=$c.NumberOfLogicalProcessors; "
            "ram_bytes=$m.TotalPhysicalMemory} | ConvertTo-Json -Compress"
        )
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            text=True,
            timeout=10,
        ).strip()
        info.update(json.loads(raw))
    except Exception:
        pass
    return info


def merge_parts(
    part1: dict[str, Any],
    part2: dict[str, Any],
    part3: dict[str, Any],
    part4: dict[str, Any],
    part4_sweep: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        "experiment": "Qwen4-35B-A3B Experiment 2: Checkpoint Audit, D: Bandwidth, Inter-Expert Redundancy & Bit-Exact BF16 Compression",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": collect_hardware_info(),
        "part1_checkpoint_audit": part1,
        "part2_storage_benchmark": part2,
        "part3_exp2a_inter_expert": part3,
        "part4_exp2b_bf16_lossless": part4,
    }
    if part4_sweep is not None:
        out["part4_exp2b_zstd_level_sweep"] = part4_sweep
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, default=Path("reports/exp2_results.json"))
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Merge existing reports/part1..part4 JSON files instead of re-running.",
    )
    args = parser.parse_args()

    if args.merge_only:
        p1 = json.loads(Path("reports/part1_checkpoint_audit.json").read_text(encoding="utf-8"))
        p2 = json.loads(Path("reports/part2_storage_bench.json").read_text(encoding="utf-8"))
        p3 = json.loads(Path("reports/part3_exp2a_inter_expert.json").read_text(encoding="utf-8"))
        p4 = json.loads(Path("reports/part4_exp2b_bf16_lossless.json").read_text(encoding="utf-8"))
        sweep_path = Path("reports/part4b_zstd_sweep.json")
        p4s = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else None
        merged = merge_parts(p1, p2, p3, p4, p4s)
    else:
        t0 = time.perf_counter()
        print("=== Part 1: Checkpoint Integrity & Byte Breakdown ===")
        p1 = audit_checkpoint(args.model_dir)
        print("\n=== Part 2: Storage Bandwidth Benchmark on D: ===")
        p2 = run_storage_benchmarks(args.model_dir)
        print("\n=== Part 3: Exp 2a Inter-Expert Redundancy ===")
        p3 = run_exp2a(args.model_dir)
        print("\n=== Part 4: Exp 2b Bit-Exact Lossless BF16 Compression ===")
        p4 = run_exp2b(args.model_dir)
        print("\n=== Part 4b: Zstd Level Sweep & Decode Isolation ===")
        p4s = run_zstd_level_sweep(args.model_dir)
        merged = merge_parts(p1, p2, p3, p4, p4s)
        merged["total_pipeline_elapsed_s"] = round(time.perf_counter() - t0, 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Wrote combined results to {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
