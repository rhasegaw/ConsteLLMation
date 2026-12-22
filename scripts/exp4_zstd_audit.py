"""Experiment 4 - Part 1b: Bit-Exact rot_exp_only + zstd-1 Audit on Skeleton, lm_head, and MTP.

Strictly read-only access to D:\\Models\\Qwen4-35B-A3B.
Verifies 0 mismatched bits across 100% of every tensor audited:
  - core_skeleton (all 40 layers + final HC mixer + PLE projections, excl. routed experts & N-gram table)
  - lm_head.weight (0.95 GiB)
  - embed_tokens.weight (0.95 GiB)
  - mtp_skeleton (29 non-expert MTP tensors, ~101.7 MiB)
  - mtp_routed_experts (256 experts x 6.00 MiB = 1.50 GiB, per-expert compression)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

from common import (
    DEFAULT_MODEL_DIR,
    DTYPE_NBYTES,
    format_bytes_gb,
    format_bytes_gib,
    load_index,
    read_safetensors_header,
)
from exp2_bf16_lossless import bf16_rot_merge, bf16_rot_split
from exp2_checkpoint_audit import classify_tensor


def read_raw_bytes(model_dir: Path, shard_name: str, header_cache: dict, tensor_name: str) -> tuple[bytes, dict]:
    if shard_name not in header_cache:
        header_cache[shard_name] = read_safetensors_header(model_dir / shard_name)
    data_start, header = header_cache[shard_name]
    meta = header[tensor_name]
    start, end = meta["data_offsets"]
    nbytes = end - start
    with (model_dir / shard_name).open("rb") as f:
        f.seek(data_start + start)
        buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise IOError(f"Short read for {tensor_name}: {len(buf)} != {nbytes}")
    return buf, meta


def compress_and_verify_bf16(
    u16: np.ndarray,
    cctx_l1: zstd.ZstdCompressor,
    cctx_l3: zstd.ZstdCompressor,
    dctx: zstd.ZstdDecompressor,
) -> dict[str, Any]:
    """Bit-exact rot_exp_only + zstd-1 and zstd-3 with 100% roundtrip verification."""
    orig_shape = u16.shape
    raw_bytes = u16.nbytes
    t0 = time.perf_counter()
    rhi, rlo = bf16_rot_split(u16)
    rhi_bytes = rhi.tobytes()
    rlo_bytes = rlo.tobytes()
    c1 = cctx_l1.compress(rhi_bytes)
    enc1_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    d1_hi = np.frombuffer(dctx.decompress(c1), dtype=np.uint8).reshape(orig_shape)
    d1_lo = np.frombuffer(rlo_bytes, dtype=np.uint8).reshape(orig_shape)
    recon1 = bf16_rot_merge(d1_hi, d1_lo)
    dec1_s = time.perf_counter() - t1

    if not np.array_equal(u16, recon1):
        diff = int(np.count_nonzero(u16 != recon1))
        raise AssertionError(f"BIT-EXACTNESS FAILED (zstd-1): {diff} mismatched elements!")

    c3 = cctx_l3.compress(rhi_bytes)
    d3_hi = np.frombuffer(dctx.decompress(c3), dtype=np.uint8).reshape(orig_shape)
    recon3 = bf16_rot_merge(d3_hi, d1_lo)
    if not np.array_equal(u16, recon3):
        diff = int(np.count_nonzero(u16 != recon3))
        raise AssertionError(f"BIT-EXACTNESS FAILED (zstd-3): {diff} mismatched elements!")

    comp1 = len(c1) + len(rlo_bytes)
    comp3 = len(c3) + len(rlo_bytes)
    return {
        "raw_bytes": raw_bytes,
        "rot_exp_zstd1_bytes": comp1,
        "rot_exp_zstd3_bytes": comp3,
        "enc1_s": enc1_s,
        "dec1_s": dec1_s,
        "mismatched_bits": 0,
    }


def compress_and_verify_non_bf16(
    raw: bytes,
    cctx_l1: zstd.ZstdCompressor,
    cctx_l3: zstd.ZstdCompressor,
    dctx: zstd.ZstdDecompressor,
) -> dict[str, Any]:
    """For rare F32/I64 tensors (e.g. A_log, dt_bias, PLE multipliers): raw zstd-1/3 bit-exact check."""
    t0 = time.perf_counter()
    c1 = cctx_l1.compress(raw)
    enc1_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    d1 = dctx.decompress(c1)
    dec1_s = time.perf_counter() - t1
    if d1 != raw:
        raise AssertionError("BIT-EXACTNESS FAILED (non-BF16 zstd-1)!")
    c3 = cctx_l3.compress(raw)
    if dctx.decompress(c3) != raw:
        raise AssertionError("BIT-EXACTNESS FAILED (non-BF16 zstd-3)!")
    # Keep min(compressed, raw) so tiny incompressible F32 buffers don't expand
    return {
        "raw_bytes": len(raw),
        "rot_exp_zstd1_bytes": min(len(c1), len(raw)),
        "rot_exp_zstd3_bytes": min(len(c3), len(raw)),
        "enc1_s": enc1_s,
        "dec1_s": dec1_s,
        "mismatched_bits": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, default=Path("reports/exp4_zstd_audit.json"))
    args = parser.parse_args()

    t_start = time.perf_counter()
    idx = load_index(args.model_dir)
    weight_map: dict[str, str] = idx["weight_map"]
    header_cache: dict[str, Any] = {}

    cctx_l1 = zstd.ZstdCompressor(level=1)
    cctx_l3 = zstd.ZstdCompressor(level=3)
    dctx = zstd.ZstdDecompressor()

    # Groups to audit:
    # 1. core_skeleton_with_ple_proj (all core_skeleton + ple_projections_and_meta)
    # 2. lm_head
    # 3. embed_tokens
    # 4. mtp_skeleton
    # 5. mtp_routed_experts (256 experts individually!)
    agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "raw_bytes": 0,
            "rot_exp_zstd1_bytes": 0,
            "rot_exp_zstd3_bytes": 0,
            "num_tensors": 0,
            "bf16_bytes": 0,
            "non_bf16_bytes": 0,
            "dec1_s": 0.0,
            "mismatched_bits": 0,
        }
    )
    sub_agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "raw_bytes": 0,
            "rot_exp_zstd1_bytes": 0,
            "rot_exp_zstd3_bytes": 0,
            "num_tensors": 0,
            "mismatched_bits": 0,
        }
    )

    def add_stat(bucket: dict, r: dict, is_bf16: bool = True):
        bucket["raw_bytes"] += r["raw_bytes"]
        bucket["rot_exp_zstd1_bytes"] += r["rot_exp_zstd1_bytes"]
        bucket["rot_exp_zstd3_bytes"] += r["rot_exp_zstd3_bytes"]
        bucket["num_tensors"] += 1
        if "dec1_s" in bucket:
            bucket["dec1_s"] += r["dec1_s"]
        if "bf16_bytes" in bucket:
            if is_bf16:
                bucket["bf16_bytes"] += r["raw_bytes"]
            else:
                bucket["non_bf16_bytes"] += r["raw_bytes"]
        bucket["mismatched_bits"] += r["mismatched_bits"]

    # Sort by shard for sequential disk reads!
    items = sorted(weight_map.items(), key=lambda kv: (kv[1], kv[0]))

    for tname, shard_name in items:
        comp, sub = classify_tensor(tname)
        if comp in ("vision", "routed_experts"):
            continue
        if comp == "ngram_ple" and sub == "ngram_embedding_table":
            continue

        buf, meta = read_raw_bytes(args.model_dir, shard_name, header_cache, tname)
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])

        if comp == "mtp" and sub == "mtp_routed_experts":
            # Audit per-expert (256 chunks) just like realistic streaming unit!
            assert dtype == "BF16" and shape[0] == 256
            u16_all = np.frombuffer(buf, dtype="<u2").reshape(shape)
            sum_r = {"raw_bytes": 0, "rot_exp_zstd1_bytes": 0, "rot_exp_zstd3_bytes": 0, "dec1_s": 0.0, "mismatched_bits": 0}
            for e in range(256):
                re_i = compress_and_verify_bf16(u16_all[e], cctx_l1, cctx_l3, dctx)
                sum_r["raw_bytes"] += re_i["raw_bytes"]
                sum_r["rot_exp_zstd1_bytes"] += re_i["rot_exp_zstd1_bytes"]
                sum_r["rot_exp_zstd3_bytes"] += re_i["rot_exp_zstd3_bytes"]
                sum_r["dec1_s"] += re_i["dec1_s"]
                sum_r["mismatched_bits"] += re_i["mismatched_bits"]
            add_stat(agg["mtp_routed_experts"], sum_r, is_bf16=True)
            add_stat(sub_agg[f"mtp/{tname.split('.')[-1]}"], sum_r, is_bf16=True)
            continue

        # Standard tensor
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
            # For large tensors like lm_head/embed_tokens (>128 MiB), compress in 16 MiB chunks
            # (matches streaming chunked lm_head transfer!)
            if u16.nbytes > 64 * 1024 * 1024:
                chunk_rows = max(1, (8 * 1024 * 1024) // (u16.shape[-1] * 2))  # ~8 MiB raw chunks
                r = {"raw_bytes": 0, "rot_exp_zstd1_bytes": 0, "rot_exp_zstd3_bytes": 0, "dec1_s": 0.0, "mismatched_bits": 0}
                for s in range(0, u16.shape[0], chunk_rows):
                    rc = compress_and_verify_bf16(u16[s : s + chunk_rows], cctx_l1, cctx_l3, dctx)
                    r["raw_bytes"] += rc["raw_bytes"]
                    r["rot_exp_zstd1_bytes"] += rc["rot_exp_zstd1_bytes"]
                    r["rot_exp_zstd3_bytes"] += rc["rot_exp_zstd3_bytes"]
                    r["dec1_s"] += rc["dec1_s"]
                    r["mismatched_bits"] += rc["mismatched_bits"]
            else:
                r = compress_and_verify_bf16(u16, cctx_l1, cctx_l3, dctx)
            is_bf16 = True
        else:
            r = compress_and_verify_non_bf16(buf, cctx_l1, cctx_l3, dctx)
            is_bf16 = False

        if comp == "core_skeleton":
            group = "core_skeleton"
        elif comp == "ngram_ple" and sub == "ple_projections_and_meta":
            group = "ple_projections_and_meta"
        elif comp == "embed_lm_head" and sub == "lm_head":
            group = "lm_head"
        elif comp == "embed_lm_head" and sub == "embed_tokens":
            group = "embed_tokens"
        elif comp == "mtp" and sub == "mtp_skeleton":
            group = "mtp_skeleton"
        else:
            raise ValueError(f"Unhandled: {comp}/{sub}")

        add_stat(agg[group], r, is_bf16=is_bf16)
        add_stat(sub_agg[f"{group}/{sub}"], r, is_bf16=is_bf16)

    def summarize(d: dict) -> dict:
        raw = d["raw_bytes"]
        c1 = d["rot_exp_zstd1_bytes"]
        c3 = d["rot_exp_zstd3_bytes"]
        out = {
            "raw_bytes": raw,
            "raw_gb": round(format_bytes_gb(raw), 5),
            "raw_gib": round(format_bytes_gib(raw), 5),
            "raw_mib": round(raw / (1024**2), 3),
            "rot_exp_zstd1_bytes": c1,
            "rot_exp_zstd1_gb": round(format_bytes_gb(c1), 5),
            "rot_exp_zstd1_gib": round(format_bytes_gib(c1), 5),
            "rot_exp_zstd1_mib": round(c1 / (1024**2), 3),
            "rot_exp_zstd1_ratio": round(c1 / max(raw, 1), 5),
            "rot_exp_zstd1_speedup": round(raw / max(c1, 1), 4),
            "rot_exp_zstd3_bytes": c3,
            "rot_exp_zstd3_ratio": round(c3 / max(raw, 1), 5),
            "num_tensors": d["num_tensors"],
            "mismatched_bits": d["mismatched_bits"],
            "bit_exact_verified": d["mismatched_bits"] == 0,
        }
        if "dec1_s" in d and d["dec1_s"] > 0:
            out["decode_mb_s_single_thread"] = round((raw / 1e6) / d["dec1_s"], 2)
        if "bf16_bytes" in d:
            out["bf16_bytes"] = d["bf16_bytes"]
            out["non_bf16_bytes"] = d["non_bf16_bytes"]
        return out

    groups_summary = {k: summarize(v) for k, v in sorted(agg.items())}
    sub_summary = {k: summarize(v) for k, v in sorted(sub_agg.items())}

    # Combined streaming payload: core_skeleton + ple_projections_and_meta + lm_head
    stream_keys = ["core_skeleton", "ple_projections_and_meta", "lm_head"]
    stream_raw = sum(agg[k]["raw_bytes"] for k in stream_keys)
    stream_c1 = sum(agg[k]["rot_exp_zstd1_bytes"] for k in stream_keys)
    stream_c3 = sum(agg[k]["rot_exp_zstd3_bytes"] for k in stream_keys)

    mtp_all_raw = agg["mtp_skeleton"]["raw_bytes"] + agg["mtp_routed_experts"]["raw_bytes"]
    mtp_all_c1 = agg["mtp_skeleton"]["rot_exp_zstd1_bytes"] + agg["mtp_routed_experts"]["rot_exp_zstd1_bytes"]
    mtp_all_c3 = agg["mtp_skeleton"]["rot_exp_zstd3_bytes"] + agg["mtp_routed_experts"]["rot_exp_zstd3_bytes"]

    result = {
        "model_dir": str(args.model_dir),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "all_bit_exact_verified": all(v["mismatched_bits"] == 0 for v in agg.values()),
        "groups": groups_summary,
        "subcomponents": sub_summary,
        "streaming_payload_skeleton_plus_ple_plus_lm_head": {
            "raw_bytes": stream_raw,
            "raw_gb": round(format_bytes_gb(stream_raw), 5),
            "raw_gib": round(format_bytes_gib(stream_raw), 5),
            "rot_exp_zstd1_bytes": stream_c1,
            "rot_exp_zstd1_gb": round(format_bytes_gb(stream_c1), 5),
            "rot_exp_zstd1_gib": round(format_bytes_gib(stream_c1), 5),
            "rot_exp_zstd1_ratio": round(stream_c1 / stream_raw, 5),
            "rot_exp_zstd1_speedup": round(stream_raw / stream_c1, 4),
            "rot_exp_zstd3_bytes": stream_c3,
            "rot_exp_zstd3_ratio": round(stream_c3 / stream_raw, 5),
        },
        "mtp_total": {
            "raw_bytes": mtp_all_raw,
            "raw_gib": round(format_bytes_gib(mtp_all_raw), 5),
            "rot_exp_zstd1_bytes": mtp_all_c1,
            "rot_exp_zstd1_gib": round(format_bytes_gib(mtp_all_c1), 5),
            "rot_exp_zstd1_ratio": round(mtp_all_c1 / mtp_all_raw, 5),
            "rot_exp_zstd3_bytes": mtp_all_c3,
            "rot_exp_zstd3_ratio": round(mtp_all_c3 / mtp_all_raw, 5),
            "per_mtp_expert_raw_mib": 6.0,
            "per_mtp_expert_rot_exp_zstd1_mib": round(
                agg["mtp_routed_experts"]["rot_exp_zstd1_bytes"] / 256 / (1024**2), 4
            ),
        },
    }

    print(f"\n=== Bit-Exact rot_exp_only + zstd Audit ({result['elapsed_s']:.1f}s, 0 bit errors: {result['all_bit_exact_verified']}) ===")
    for k, v in groups_summary.items():
        print(
            f"  {k:26s}: raw={v['raw_gib']:6.4f} GiB ({v['raw_gb']:6.3f} GB) -> "
            f"zstd1={v['rot_exp_zstd1_gib']:6.4f} GiB ({v['rot_exp_zstd1_gb']:6.3f} GB) "
            f"ratio={v['rot_exp_zstd1_ratio']:.4f} ({v['rot_exp_zstd1_speedup']:.2f}x) | zstd3={v['rot_exp_zstd3_ratio']:.4f}"
        )
    sp = result["streaming_payload_skeleton_plus_ple_plus_lm_head"]
    print(
        f"  {'STREAMING PAYLOAD TOTAL':26s}: raw={sp['raw_gib']:6.4f} GiB ({sp['raw_gb']:6.3f} GB) -> "
        f"zstd1={sp['rot_exp_zstd1_gib']:6.4f} GiB ({sp['rot_exp_zstd1_gb']:6.3f} GB) "
        f"ratio={sp['rot_exp_zstd1_ratio']:.4f} ({sp['rot_exp_zstd1_speedup']:.2f}x)"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved audit to {args.out}")


if __name__ == "__main__":
    main()
