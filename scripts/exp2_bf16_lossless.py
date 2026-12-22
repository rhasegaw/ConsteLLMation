"""Experiment 2b: Bit-Exact Lossless BF16 Compression Benchmarks for Qwen4-35B-A3B.

Every single compression method is strictly verified bit-for-bit:
    np.array_equal(orig_u16, decomp_u16)  (0 mismatched bits across 100% of elements).

Measures:
  1. Exact Shannon entropy lower bounds across all 256 experts per tensor:
     - Raw uint16 BF16
     - Unrotated byte-split (hi_byte, lo_byte)
     - Bit-rotated BF16 ((u16 << 1) | (u16 >> 15)): pure 8-bit exponent + (7b mantissa, 1b sign)
     - Exponent histogram concentration
  2. Real lossless compressors (zstd-1, zstd-3, lz4) per-expert (realistic Weight-RAG unit):
     - Raw BF16
     - Unrotated byte-split
     - Bit-rotated exponent-only compressed + raw sign/mantissa (GPU-friendly)
     - Bit-rotated both-planes compressed
     - Exact uint16 delta against BF16 layer mean (XOR, modular sub, sortable-BF16 sub, exp-delta)
     - Value-space BF16 residual analysis (rounding mismatch rate, entropy change, and bit-exact residual+correction size)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import lz4.frame
import numpy as np
import zstandard as zstd

from common import (
    DEFAULT_MODEL_DIR,
    bf16_u16_to_f32,
    f32_to_bf16_u16_rne,
    load_config,
    load_index,
    load_tensor_raw_u16,
)

DEFAULT_LAYERS = [0, 19, 39]
# 32 evenly spaced experts out of 256 per tensor -> 128 MiB gate_up_proj + 64 MiB down_proj per layer
DEFAULT_NUM_BENCH_EXPERTS = 32


def shannon_entropy_bits(arr: np.ndarray, minlength: int) -> float:
    counts = np.bincount(arr.ravel(), minlength=minlength)
    nz = counts[counts > 0].astype(np.float64)
    p = nz / nz.sum()
    return float(-np.sum(p * np.log2(p)))


def bf16_rot_split(u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate left by 1 bit so high byte = pure 8-bit exponent, low byte = (7b mantissa << 1) | sign."""
    rot = ((u16 << np.uint16(1)) | (u16 >> np.uint16(15))).astype(np.uint16)
    rot_hi = (rot >> np.uint16(8)).astype(np.uint8)
    rot_lo = (rot & np.uint16(0xFF)).astype(np.uint8)
    return rot_hi, rot_lo


def bf16_rot_merge(rot_hi: np.ndarray, rot_lo: np.ndarray) -> np.ndarray:
    """Exact inverse of bf16_rot_split."""
    rot = (rot_hi.astype(np.uint16) << np.uint16(8)) | rot_lo.astype(np.uint16)
    return ((rot >> np.uint16(1)) | (rot << np.uint16(15))).astype(np.uint16)


def bf16_to_sortable_u16(u16: np.ndarray) -> np.ndarray:
    """Bijective order-preserving map from IEEE BF16 uint16 to monotonic uint16."""
    neg_mask = np.where((u16 & np.uint16(0x8000)) != 0, np.uint16(0xFFFF), np.uint16(0x8000))
    return (u16 ^ neg_mask).astype(np.uint16)


def sortable_u16_to_bf16(su16: np.ndarray) -> np.ndarray:
    """Exact inverse of bf16_to_sortable_u16."""
    # If original was negative, MSB of su16 is 0 -> XOR 0xFFFF; if non-negative, MSB is 1 -> XOR 0x8000
    inv_mask = np.where((su16 & np.uint16(0x8000)) == 0, np.uint16(0xFFFF), np.uint16(0x8000))
    return (su16 ^ inv_mask).astype(np.uint16)


def compute_entropy_profile(u16: np.ndarray) -> dict[str, Any]:
    """Compute exact Shannon entropy bounds across the full 256-expert tensor."""
    total_elems = u16.size
    h_u16 = shannon_entropy_bits(u16, 65536)

    hi_byte = (u16 >> np.uint16(8)).astype(np.uint8)
    lo_byte = (u16 & np.uint16(0xFF)).astype(np.uint8)
    h_hi = shannon_entropy_bits(hi_byte, 256)
    h_lo = shannon_entropy_bits(lo_byte, 256)

    rot_hi, rot_lo = bf16_rot_split(u16)
    h_exp = shannon_entropy_bits(rot_hi, 256)
    h_sign_mant = shannon_entropy_bits(rot_lo, 256)

    sign = (u16 >> np.uint16(15)).astype(np.uint8)
    mant = (u16 & np.uint16(0x7F)).astype(np.uint8)
    h_sign = shannon_entropy_bits(sign, 2)
    h_mant = shannon_entropy_bits(mant, 128)

    # Exponent distribution diagnostics
    exp_counts = np.bincount(rot_hi.ravel(), minlength=256)
    nonzero_exps = int(np.count_nonzero(exp_counts))
    sorted_idx = np.argsort(exp_counts)[::-1]
    cum_frac = np.cumsum(exp_counts[sorted_idx]) / float(total_elems)
    n_for_99 = int(np.searchsorted(cum_frac, 0.99) + 1)
    n_for_999 = int(np.searchsorted(cum_frac, 0.999) + 1)
    top5_exp = [
        {"exp_u8": int(idx), "exp_unbiased": int(idx) - 127, "frac": round(float(exp_counts[idx] / total_elems), 5)}
        for idx in sorted_idx[:5]
    ]
    zero_frac = float(np.sum((u16 & np.uint16(0x7FFF)) == 0) / total_elems)
    subnormal_frac = float(np.sum((rot_hi == 0) & ((u16 & np.uint16(0x7F)) != 0)) / total_elems)
    special_frac = float(np.sum(rot_hi == 255) / total_elems)

    return {
        "total_elements": int(total_elems),
        "raw_bytes": int(total_elems * 2),
        "shannon_bits_per_param": {
            "raw_u16_joint": round(h_u16, 4),
            "unrotated_hi_byte": round(h_hi, 4),
            "unrotated_lo_byte": round(h_lo, 4),
            "unrotated_hi_plus_lo": round(h_hi + h_lo, 4),
            "rotated_exponent_8b": round(h_exp, 4),
            "rotated_sign_mantissa_8b": round(h_sign_mant, 4),
            "rotated_exp_plus_sign_mant": round(h_exp + h_sign_mant, 4),
            "rotated_exp_only_plus_raw_8b": round(h_exp + 8.0, 4),
            "sign_1b": round(h_sign, 4),
            "mantissa_7b": round(h_mant, 4),
            "conditional_sign_mant_given_exp": round(h_u16 - h_exp, 4),
        },
        "theoretical_min_ratio_vs_bf16": {
            "raw_u16_joint": round(h_u16 / 16.0, 5),
            "unrotated_hi_plus_lo": round((h_hi + h_lo) / 16.0, 5),
            "rotated_exp_plus_sign_mant": round((h_exp + h_sign_mant) / 16.0, 5),
            "rotated_exp_only_plus_raw_8b": round((h_exp + 8.0) / 16.0, 5),
        },
        "exponent_distribution": {
            "distinct_exponents": nonzero_exps,
            "exponents_covering_99pct": n_for_99,
            "exponents_covering_999pct": n_for_999,
            "top5": top5_exp,
            "exact_zero_frac": round(zero_frac, 6),
            "subnormal_frac": round(subnormal_frac, 6),
            "inf_or_nan_frac": round(special_frac, 6),
        },
    }


def compute_layer_mean_u16(u16: np.ndarray) -> np.ndarray:
    """Compute exact layer mean expert in FP64 and round-to-nearest-even to BF16 uint16."""
    n_experts = u16.shape[0]
    acc = np.zeros(u16.shape[1:], dtype=np.float64)
    for i in range(n_experts):
        acc += bf16_u16_to_f32(u16[i])
    mean_f32 = (acc / n_experts).astype(np.float32)
    return f32_to_bf16_u16_rne(mean_f32)


def benchmark_method_per_expert(
    experts_u16: np.ndarray,
    encode_fn: Callable[[np.ndarray], Any],
    decode_fn: Callable[[Any, tuple[int, ...]], np.ndarray],
    payload_bytes_fn: Callable[[Any], int],
    amortized_overhead_bytes_per_expert: float = 0.0,
) -> dict[str, Any]:
    """Run encode + decode on every expert in experts_u16 and assert 100% bit-exactness."""
    n = experts_u16.shape[0]
    raw_bytes_per_expert = experts_u16[0].nbytes
    total_raw_bytes = n * raw_bytes_per_expert
    total_comp_bytes = 0
    total_enc_s = 0.0
    total_dec_s = 0.0
    mismatched_elements = 0

    for i in range(n):
        orig = experts_u16[i]
        t0 = time.perf_counter()
        payload = encode_fn(orig)
        total_enc_s += time.perf_counter() - t0
        total_comp_bytes += payload_bytes_fn(payload)

        t1 = time.perf_counter()
        decomp = decode_fn(payload, orig.shape)
        total_dec_s += time.perf_counter() - t1

        if decomp.dtype != np.uint16 or decomp.shape != orig.shape or not np.array_equal(orig, decomp):
            diff = int(np.count_nonzero(orig != decomp)) if decomp.shape == orig.shape else orig.size
            mismatched_elements += diff
            raise AssertionError(f"BIT-EXACTNESS FAILED on expert {i}: {diff} mismatched elements!")

    ratio = total_comp_bytes / total_raw_bytes
    eff_ratio = (total_comp_bytes + n * amortized_overhead_bytes_per_expert) / total_raw_bytes
    return {
        "num_experts_tested": n,
        "raw_bytes_total": int(total_raw_bytes),
        "compressed_bytes_total": int(total_comp_bytes),
        "compressed_bytes_per_expert_mean": round(total_comp_bytes / n, 1),
        "ratio_vs_bf16": round(ratio, 5),
        "effective_ratio_incl_mean_overhead": round(eff_ratio, 5),
        "bits_per_param": round(ratio * 16.0, 4),
        "space_savings_pct": round((1.0 - ratio) * 100.0, 3),
        "encode_mb_s": round((total_raw_bytes / 1e6) / max(total_enc_s, 1e-9), 2),
        "decode_mb_s": round((total_raw_bytes / 1e6) / max(total_dec_s, 1e-9), 2),
        "decode_ms_per_expert": round((total_dec_s / n) * 1000.0, 3),
        "bit_exact_verified": mismatched_elements == 0,
        "mismatched_elements": mismatched_elements,
    }


def analyze_value_space_bf16_residual(
    experts_u16: np.ndarray,
    mean_u16: np.ndarray,
    cctx_l3: zstd.ZstdCompressor,
    dctx: zstd.ZstdDecompressor,
) -> dict[str, Any]:
    """Empirically test BF16 value-space residual W - mean: rounding loss, entropy, and bit-exact cost."""
    mean_f32 = bf16_u16_to_f32(mean_u16)
    n = experts_u16.shape[0]
    total_elems = experts_u16.size
    mismatch_count = 0
    ulp_abs_diffs: list[int] = []

    res_exp_counts = np.zeros(256, dtype=np.int64)
    res_lo_counts = np.zeros(256, dtype=np.int64)
    corr_counts = np.zeros(65536, dtype=np.int64)

    total_comp_res_only = 0
    total_comp_exact_pair = 0
    total_dec_s = 0.0
    total_raw_bytes = experts_u16.nbytes

    for i in range(n):
        orig = experts_u16[i]
        orig_f32 = bf16_u16_to_f32(orig)
        # Value-space residual rounded to BF16
        r_u16 = f32_to_bf16_u16_rne(orig_f32 - mean_f32)
        # Naive BF16 reconstruction
        recon_u16 = f32_to_bf16_u16_rne(mean_f32 + bf16_u16_to_f32(r_u16))
        # Exact modular uint16 correction needed to guarantee 0 bit errors
        corr_u16 = (orig - recon_u16).astype(np.uint16)

        mm = orig != recon_u16
        mismatch_count += int(np.count_nonzero(mm))
        if np.any(mm):
            # Signed ULP difference in sortable BF16 space
            ulp = np.abs(
                bf16_to_sortable_u16(orig[mm]).astype(np.int32)
                - bf16_to_sortable_u16(recon_u16[mm]).astype(np.int32)
            )
            ulp_abs_diffs.append(int(np.max(ulp)))

        r_hi, r_lo = bf16_rot_split(r_u16)
        res_exp_counts += np.bincount(r_hi.ravel(), minlength=256)
        res_lo_counts += np.bincount(r_lo.ravel(), minlength=256)
        corr_counts += np.bincount(corr_u16.ravel(), minlength=65536)

        # Compress (r_hi, r_lo) + exact correction stream (split hi/lo)
        c_rhi = cctx_l3.compress(r_hi.tobytes())
        c_rlo = cctx_l3.compress(r_lo.tobytes())
        c_chi = cctx_l3.compress((corr_u16 >> np.uint16(8)).astype(np.uint8).tobytes())
        c_clo = cctx_l3.compress((corr_u16 & np.uint16(0xFF)).astype(np.uint8).tobytes())
        total_comp_res_only += len(c_rhi) + len(c_rlo)
        total_comp_exact_pair += len(c_rhi) + len(c_rlo) + len(c_chi) + len(c_clo)

        # Verify bit-exact roundtrip of value-space residual + correction
        t0 = time.perf_counter()
        d_rhi = np.frombuffer(dctx.decompress(c_rhi), dtype=np.uint8).reshape(orig.shape)
        d_rlo = np.frombuffer(dctx.decompress(c_rlo), dtype=np.uint8).reshape(orig.shape)
        d_chi = np.frombuffer(dctx.decompress(c_chi), dtype=np.uint8).reshape(orig.shape)
        d_clo = np.frombuffer(dctx.decompress(c_clo), dtype=np.uint8).reshape(orig.shape)
        d_r = bf16_rot_merge(d_rhi, d_rlo)
        d_corr = (d_chi.astype(np.uint16) << np.uint16(8)) | d_clo.astype(np.uint16)
        d_recon = f32_to_bf16_u16_rne(mean_f32 + bf16_u16_to_f32(d_r))
        d_orig = (d_recon + d_corr).astype(np.uint16)
        total_dec_s += time.perf_counter() - t0
        assert np.array_equal(orig, d_orig), "Bit-exactness failed for value-space residual + correction!"

    def _ent_from_counts(cnt: np.ndarray) -> float:
        nz = cnt[cnt > 0].astype(np.float64)
        p = nz / nz.sum()
        return float(-np.sum(p * np.log2(p)))

    h_r_exp = _ent_from_counts(res_exp_counts)
    h_r_lo = _ent_from_counts(res_lo_counts)
    h_corr = _ent_from_counts(corr_counts)

    return {
        "num_experts_tested": n,
        "naive_bf16_roundtrip_mismatch_frac": round(mismatch_count / float(total_elems), 6),
        "naive_bf16_roundtrip_mismatch_pct": round(100.0 * mismatch_count / float(total_elems), 4),
        "max_ulp_error_without_correction": max(ulp_abs_diffs) if ulp_abs_diffs else 0,
        "residual_bf16_exp_entropy_bits": round(h_r_exp, 4),
        "residual_bf16_sign_mant_entropy_bits": round(h_r_lo, 4),
        "exact_correction_entropy_bits": round(h_corr, 4),
        "lossy_residual_only_zstd_l3_ratio": round(total_comp_res_only / total_raw_bytes, 5),
        "bit_exact_residual_plus_corr_zstd_l3_ratio": round(total_comp_exact_pair / total_raw_bytes, 5),
        "bit_exact_decode_mb_s": round((total_raw_bytes / 1e6) / max(total_dec_s, 1e-9), 2),
        "bit_exact_verified": True,
    }


def benchmark_tensor(
    u16: np.ndarray,
    num_bench_experts: int = DEFAULT_NUM_BENCH_EXPERTS,
) -> dict[str, Any]:
    entropy = compute_entropy_profile(u16)
    mean_u16 = compute_layer_mean_u16(u16)
    mean_rot_hi, mean_rot_lo = bf16_rot_split(mean_u16)
    mean_sortable = bf16_to_sortable_u16(mean_u16)

    # Select evenly spaced experts across [0..255]
    n_experts = u16.shape[0]
    step = max(1, n_experts // num_bench_experts)
    sel_idx = list(range(0, n_experts, step))[:num_bench_experts]
    experts = u16[sel_idx]
    mean_overhead_per_expert = mean_u16.nbytes / float(n_experts)

    cctx_l1 = zstd.ZstdCompressor(level=1)
    cctx_l3 = zstd.ZstdCompressor(level=3)
    dctx = zstd.ZstdDecompressor()

    methods: dict[str, Any] = {}

    # 1. Raw BF16 + zstd-1, zstd-3, lz4
    methods["raw_zstd_l1"] = benchmark_method_per_expert(
        experts,
        encode_fn=lambda a: cctx_l1.compress(a.tobytes()),
        decode_fn=lambda b, shp: np.frombuffer(dctx.decompress(b), dtype="<u2").reshape(shp),
        payload_bytes_fn=len,
    )
    methods["raw_zstd_l3"] = benchmark_method_per_expert(
        experts,
        encode_fn=lambda a: cctx_l3.compress(a.tobytes()),
        decode_fn=lambda b, shp: np.frombuffer(dctx.decompress(b), dtype="<u2").reshape(shp),
        payload_bytes_fn=len,
    )
    methods["raw_lz4"] = benchmark_method_per_expert(
        experts,
        encode_fn=lambda a: lz4.frame.compress(a.tobytes(), compression_level=0),
        decode_fn=lambda b, shp: np.frombuffer(lz4.frame.decompress(b), dtype="<u2").reshape(shp),
        payload_bytes_fn=len,
    )

    # 2. Unrotated byte-split (hi_byte, lo_byte) + zstd-3
    def _enc_bytesplit_z3(a: np.ndarray) -> tuple[bytes, bytes]:
        hi = (a >> np.uint16(8)).astype(np.uint8)
        lo = (a & np.uint16(0xFF)).astype(np.uint8)
        return cctx_l3.compress(hi.tobytes()), cctx_l3.compress(lo.tobytes())

    def _dec_bytesplit_z3(p: tuple[bytes, bytes], shp: tuple[int, ...]) -> np.ndarray:
        hi = np.frombuffer(dctx.decompress(p[0]), dtype=np.uint8).reshape(shp)
        lo = np.frombuffer(dctx.decompress(p[1]), dtype=np.uint8).reshape(shp)
        return (hi.astype(np.uint16) << np.uint16(8)) | lo.astype(np.uint16)

    methods["bytesplit_unrot_both_zstd_l3"] = benchmark_method_per_expert(
        experts, _enc_bytesplit_z3, _dec_bytesplit_z3, lambda p: len(p[0]) + len(p[1])
    )

    # 3. Bit-rotated: Exponent-ONLY compressed (zstd-1, zstd-3, lz4) + RAW sign/mantissa (GPU-friendly!)
    def _make_rot_exp_only(comp_fn: Callable[[bytes], bytes], decomp_fn: Callable[[bytes], bytes]):
        def enc(a: np.ndarray) -> tuple[bytes, bytes]:
            rhi, rlo = bf16_rot_split(a)
            return comp_fn(rhi.tobytes()), rlo.tobytes()

        def dec(p: tuple[bytes, bytes], shp: tuple[int, ...]) -> np.ndarray:
            rhi = np.frombuffer(decomp_fn(p[0]), dtype=np.uint8).reshape(shp)
            rlo = np.frombuffer(p[1], dtype=np.uint8).reshape(shp)
            return bf16_rot_merge(rhi, rlo)

        return enc, dec

    for name, cfn, dfn in [
        ("rot_exp_only_zstd_l1", cctx_l1.compress, dctx.decompress),
        ("rot_exp_only_zstd_l3", cctx_l3.compress, dctx.decompress),
        ("rot_exp_only_lz4", lambda b: lz4.frame.compress(b, compression_level=0), lz4.frame.decompress),
    ]:
        efn, dfn_m = _make_rot_exp_only(cfn, dfn)
        methods[name] = benchmark_method_per_expert(
            experts, efn, dfn_m, lambda p: len(p[0]) + len(p[1])
        )

    # 4. Bit-rotated: BOTH exponent and sign/mantissa planes compressed (zstd-1, zstd-3, lz4)
    def _make_rot_both(comp_fn: Callable[[bytes], bytes], decomp_fn: Callable[[bytes], bytes]):
        def enc(a: np.ndarray) -> tuple[bytes, bytes]:
            rhi, rlo = bf16_rot_split(a)
            return comp_fn(rhi.tobytes()), comp_fn(rlo.tobytes())

        def dec(p: tuple[bytes, bytes], shp: tuple[int, ...]) -> np.ndarray:
            rhi = np.frombuffer(decomp_fn(p[0]), dtype=np.uint8).reshape(shp)
            rlo = np.frombuffer(decomp_fn(p[1]), dtype=np.uint8).reshape(shp)
            return bf16_rot_merge(rhi, rlo)

        return enc, dec

    for name, cfn, dfn in [
        ("rot_both_zstd_l1", cctx_l1.compress, dctx.decompress),
        ("rot_both_zstd_l3", cctx_l3.compress, dctx.decompress),
        ("rot_both_lz4", lambda b: lz4.frame.compress(b, compression_level=0), lz4.frame.decompress),
    ]:
        efn, dfn_m = _make_rot_both(cfn, dfn)
        methods[name] = benchmark_method_per_expert(
            experts, efn, dfn_m, lambda p: len(p[0]) + len(p[1])
        )

    # 5. Exact uint16 deltas against layer mean_u16:
    # 5a. XOR + rot-split + zstd-3
    def _enc_xor_rot_z3(a: np.ndarray) -> tuple[bytes, bytes]:
        x = (a ^ mean_u16).astype(np.uint16)
        rhi, rlo = bf16_rot_split(x)
        return cctx_l3.compress(rhi.tobytes()), cctx_l3.compress(rlo.tobytes())

    def _dec_xor_rot_z3(p: tuple[bytes, bytes], shp: tuple[int, ...]) -> np.ndarray:
        rhi = np.frombuffer(dctx.decompress(p[0]), dtype=np.uint8).reshape(shp)
        rlo = np.frombuffer(dctx.decompress(p[1]), dtype=np.uint8).reshape(shp)
        return (bf16_rot_merge(rhi, rlo) ^ mean_u16).astype(np.uint16)

    methods["delta_xor_rot_both_zstd_l3"] = benchmark_method_per_expert(
        experts, _enc_xor_rot_z3, _dec_xor_rot_z3, lambda p: len(p[0]) + len(p[1]), mean_overhead_per_expert
    )

    # 5b. Modular u16 subtraction + byte-split + zstd-3
    def _enc_modsub_split_z3(a: np.ndarray) -> tuple[bytes, bytes]:
        d = (a - mean_u16).astype(np.uint16)
        hi = (d >> np.uint16(8)).astype(np.uint8)
        lo = (d & np.uint16(0xFF)).astype(np.uint8)
        return cctx_l3.compress(hi.tobytes()), cctx_l3.compress(lo.tobytes())

    def _dec_modsub_split_z3(p: tuple[bytes, bytes], shp: tuple[int, ...]) -> np.ndarray:
        hi = np.frombuffer(dctx.decompress(p[0]), dtype=np.uint8).reshape(shp)
        lo = np.frombuffer(dctx.decompress(p[1]), dtype=np.uint8).reshape(shp)
        d = (hi.astype(np.uint16) << np.uint16(8)) | lo.astype(np.uint16)
        return (d + mean_u16).astype(np.uint16)

    methods["delta_modsub_split_zstd_l3"] = benchmark_method_per_expert(
        experts, _enc_modsub_split_z3, _dec_modsub_split_z3, lambda p: len(p[0]) + len(p[1]), mean_overhead_per_expert
    )

    # 5c. Order-preserving sortable-BF16 modular subtraction + byte-split + zstd-3
    def _enc_sortable_sub_z3(a: np.ndarray) -> tuple[bytes, bytes]:
        d = (bf16_to_sortable_u16(a) - mean_sortable).astype(np.uint16)
        hi = (d >> np.uint16(8)).astype(np.uint8)
        lo = (d & np.uint16(0xFF)).astype(np.uint8)
        return cctx_l3.compress(hi.tobytes()), cctx_l3.compress(lo.tobytes())

    def _dec_sortable_sub_z3(p: tuple[bytes, bytes], shp: tuple[int, ...]) -> np.ndarray:
        hi = np.frombuffer(dctx.decompress(p[0]), dtype=np.uint8).reshape(shp)
        lo = np.frombuffer(dctx.decompress(p[1]), dtype=np.uint8).reshape(shp)
        d = (hi.astype(np.uint16) << np.uint16(8)) | lo.astype(np.uint16)
        return sortable_u16_to_bf16((d + mean_sortable).astype(np.uint16))

    methods["delta_sortable_sub_split_zstd_l3"] = benchmark_method_per_expert(
        experts, _enc_sortable_sub_z3, _dec_sortable_sub_z3, lambda p: len(p[0]) + len(p[1]), mean_overhead_per_expert
    )

    # 5d. Exponent-plane delta (exp - mean_exp mod 256) + raw rot_lo (and both-compressed)
    def _enc_expdelta_only_z3(a: np.ndarray) -> tuple[bytes, bytes]:
        rhi, rlo = bf16_rot_split(a)
        d_exp = (rhi - mean_rot_hi).astype(np.uint8)
        return cctx_l3.compress(d_exp.tobytes()), rlo.tobytes()

    def _dec_expdelta_only_z3(p: tuple[bytes, bytes], shp: tuple[int, ...]) -> np.ndarray:
        d_exp = np.frombuffer(dctx.decompress(p[0]), dtype=np.uint8).reshape(shp)
        rlo = np.frombuffer(p[1], dtype=np.uint8).reshape(shp)
        rhi = (d_exp + mean_rot_hi).astype(np.uint8)
        return bf16_rot_merge(rhi, rlo)

    methods["delta_exp_sub_exp_only_zstd_l3"] = benchmark_method_per_expert(
        experts, _enc_expdelta_only_z3, _dec_expdelta_only_z3, lambda p: len(p[0]) + len(p[1]), mean_overhead_per_expert
    )

    # 6. Value-space BF16 residual analysis (lossy rounding error + bit-exact correction cost)
    value_space = analyze_value_space_bf16_residual(experts, mean_u16, cctx_l3, dctx)

    return {
        "shape": list(u16.shape),
        "bench_expert_indices": sel_idx,
        "entropy": entropy,
        "methods": methods,
        "value_space_bf16_residual": value_space,
    }


def run_exp2b(
    model_dir: Path = DEFAULT_MODEL_DIR,
    layers: list[int] = DEFAULT_LAYERS,
    num_bench_experts: int = DEFAULT_NUM_BENCH_EXPERTS,
) -> dict[str, Any]:
    config = load_config(model_dir)
    index = load_index(model_dir)
    weight_map = index["weight_map"]
    layer_types = config["text_config"]["layer_types"]

    results: dict[str, Any] = {
        "model_dir": str(model_dir),
        "sampled_layers": layers,
        "num_bench_experts_per_tensor": num_bench_experts,
        "layers": {},
    }

    t_start = time.perf_counter()
    for L in layers:
        ltype = layer_types[L]
        layer_out: dict[str, Any] = {"layer_type": ltype}
        for proj in ["gate_up_proj", "down_proj"]:
            t0 = time.perf_counter()
            tname = f"model.language_model.layers.{L}.mlp.experts.{proj}"
            u16, meta = load_tensor_raw_u16(model_dir, weight_map, tname)
            res = benchmark_tensor(u16, num_bench_experts=num_bench_experts)
            res["dtype"] = meta["dtype"]
            res["shard"] = weight_map[tname]
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            layer_out[proj] = res

            ent = res["entropy"]["shannon_bits_per_param"]
            m = res["methods"]
            vs = res["value_space_bf16_residual"]
            print(
                f"L{L:02d} ({ltype:16s}) {proj:12s} | "
                f"H(u16)={ent['raw_u16_joint']:.3f}b H(exp)={ent['rotated_exponent_8b']:.3f}b H(sm)={ent['rotated_sign_mantissa_8b']:.3f}b | "
                f"raw_z3={m['raw_zstd_l3']['ratio_vs_bf16']:.4f} "
                f"rot_exp_z3={m['rot_exp_only_zstd_l3']['ratio_vs_bf16']:.4f} ({m['rot_exp_only_zstd_l3']['decode_mb_s']:.0f}MB/s) "
                f"rot_both_z3={m['rot_both_zstd_l3']['ratio_vs_bf16']:.4f} "
                f"xor_z3={m['delta_xor_rot_both_zstd_l3']['ratio_vs_bf16']:.4f} "
                f"val_mm={vs['naive_bf16_roundtrip_mismatch_pct']:.1f}% val_exact={vs['bit_exact_residual_plus_corr_zstd_l3_ratio']:.4f} "
                f"[{res['elapsed_s']:.1f}s]"
            )
            del u16
        results["layers"][str(L)] = layer_out

    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--num-experts", type=int, default=DEFAULT_NUM_BENCH_EXPERTS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = run_exp2b(args.model_dir, args.layers, args.num_experts)
    print(f"\nExp 2b completed in {res['total_elapsed_s']:.2f}s (100% bit-exact verified)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
