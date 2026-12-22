"""Unit test & DDR5 bandwidth microbenchmark for csrc/bf16_moe_cpu.dll.

Verifies:
1. Bit-exact AVX2 BF16 rotate-split & rotate-merge (0 mismatched bits).
2. Numerical exactness of `bf16_moe_forward_batch` vs PyTorch BF16/FP32 reference
   across N = 1, 5, 9, 17 tokens (max_abs_err < 1e-3, cos > 0.999999).
3. Real achieved DDR5 GB/s and projected ms per 40-layer pass at N = 1, 5, 9, 17
   (using realistic Qwen4-35B-A3B unique expert counts per layer: 8, 21, 31, 41).
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from build_cpu_kernel import build_dll

H = 2048
I = 512
GU_ELEMS = 2 * I * H
DN_ELEMS = H * I
EXPERT_ELEMS = GU_ELEMS + DN_ELEMS
EXPERT_BYTES = EXPERT_ELEMS * 2  # 6.00 MiB = 6,291,456 B


def load_lib() -> ctypes.CDLL:
    dll_path = build_dll(force=False)
    lib = ctypes.CDLL(str(dll_path))
    lib.bf16_moe_forward_batch.argtypes = [
        ctypes.c_void_p,  # X
        ctypes.c_void_p,  # Y
        ctypes.c_int,     # N_tokens
        ctypes.c_int,     # H
        ctypes.c_int,     # I
        ctypes.c_int,     # num_experts
        ctypes.c_void_p,  # gate_up_ptrs
        ctypes.c_void_p,  # down_ptrs
        ctypes.c_void_p,  # exp_offsets
        ctypes.c_void_p,  # tok_indices
        ctypes.c_void_p,  # tok_weights
        ctypes.c_int,     # num_threads
    ]
    lib.bf16_moe_forward_batch.restype = None

    lib.bf16_rot_split_avx2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.bf16_rot_split_avx2.restype = None

    lib.bf16_rot_merge_avx2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.bf16_rot_merge_avx2.restype = None

    lib.bf16_moe_get_max_threads.argtypes = []
    lib.bf16_moe_get_max_threads.restype = ctypes.c_int
    return lib


def test_rot_split_merge(lib: ctypes.CDLL) -> dict:
    rng = np.random.default_rng(42)
    orig = rng.integers(0, 65536, size=EXPERT_ELEMS, dtype=np.uint16)
    exp_plane = np.empty(EXPERT_ELEMS, dtype=np.uint8)
    lo_plane = np.empty(EXPERT_ELEMS, dtype=np.uint8)
    recon = np.empty(EXPERT_ELEMS, dtype=np.uint16)

    # Reference NumPy rotate-split
    rot_ref = ((orig << np.uint16(1)) | (orig >> np.uint16(15))).astype(np.uint16)
    exp_ref = (rot_ref >> np.uint16(8)).astype(np.uint8)
    lo_ref = (rot_ref & np.uint16(0xFF)).astype(np.uint8)

    lib.bf16_rot_split_avx2(orig.ctypes.data, exp_plane.ctypes.data, lo_plane.ctypes.data, EXPERT_ELEMS, 0)
    assert np.array_equal(exp_plane, exp_ref), "bf16_rot_split_avx2 exp_plane mismatch!"
    assert np.array_equal(lo_plane, lo_ref), "bf16_rot_split_avx2 lo_plane mismatch!"

    lib.bf16_rot_merge_avx2(exp_plane.ctypes.data, lo_plane.ctypes.data, recon.ctypes.data, EXPERT_ELEMS, 0)
    assert np.array_equal(recon, orig), "bf16_rot_merge_avx2 reconstruction mismatch!"

    # Benchmark rot_merge speed
    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        lib.bf16_rot_merge_avx2(exp_plane.ctypes.data, lo_plane.ctypes.data, recon.ctypes.data, EXPERT_ELEMS, 0)
    dt = (time.perf_counter() - t0) / iters
    gb_s = (EXPERT_BYTES / 1e9) / dt
    print(f"[test_rot_split_merge] PASS (0 mismatched bits) | merge={dt*1000:.3f} ms ({gb_s:.1f} GB/s)")
    return {"bit_exact": True, "merge_ms": round(dt * 1000, 3), "merge_gb_s": round(gb_s, 2)}


def test_correctness(lib: ctypes.CDLL) -> dict:
    torch.manual_seed(123)
    num_pool = 48
    # Create realistic-scale BF16 expert weights (std ~ 0.02 matching Qwen4)
    pool_gu = (torch.randn(num_pool, 2 * I, H) * 0.02).to(torch.bfloat16).contiguous()
    pool_dn = (torch.randn(num_pool, H, I) * 0.02).to(torch.bfloat16).contiguous()

    results = {}
    for N in (1, 2, 3, 5, 9, 17):
        x_bf16 = torch.randn(N, H, dtype=torch.bfloat16)
        x_f32 = x_bf16.float().contiguous()

        # Assign top-8 unique experts per token
        top_k_idx = torch.stack([torch.randperm(num_pool)[:8] for _ in range(N)], dim=0)
        top_k_w = F.softmax(torch.randn(N, 8), dim=-1)

        # PyTorch exact FP32 reference (exact BF16 weight values promoted to FP32)
        y_ref_f32 = torch.zeros(N, H, dtype=torch.float32)
        y_ref_bf16 = torch.zeros(N, H, dtype=torch.bfloat16)
        for n in range(N):
            for k in range(8):
                eid = int(top_k_idx[n, k].item())
                w = float(top_k_w[n, k].item())
                gu_f = pool_gu[eid].float()
                dn_f = pool_dn[eid].float()
                g, u = F.linear(x_f32[n : n + 1], gu_f).chunk(2, dim=-1)
                h = F.silu(g) * u
                y_ref_f32[n] += w * F.linear(h, dn_f)[0]

                g_b, u_b = F.linear(x_bf16[n : n + 1], pool_gu[eid]).chunk(2, dim=-1)
                h_b = F.silu(g_b) * u_b
                y_ref_bf16[n] += (F.linear(h_b, pool_dn[eid])[0] * top_k_w[n, k].to(torch.bfloat16)).to(torch.bfloat16)

        # Build CSR expert-batched arrays
        by_exp: dict[int, list[tuple[int, float]]] = {}
        for n in range(N):
            for k in range(8):
                eid = int(top_k_idx[n, k].item())
                by_exp.setdefault(eid, []).append((n, float(top_k_w[n, k].item())))

        unique_eids = sorted(by_exp.keys())
        gu_ptrs = np.array([pool_gu[eid].data_ptr() for eid in unique_eids], dtype=np.uint64)
        dn_ptrs = np.array([pool_dn[eid].data_ptr() for eid in unique_eids], dtype=np.uint64)
        offsets = [0]
        t_idx = []
        t_w = []
        for eid in unique_eids:
            for n, w in by_exp[eid]:
                t_idx.append(n)
                t_w.append(w)
            offsets.append(len(t_idx))

        exp_offsets = np.array(offsets, dtype=np.int32)
        tok_indices = np.array(t_idx, dtype=np.int32)
        tok_weights = np.array(t_w, dtype=np.float32)
        y_cpp = np.empty((N, H), dtype=np.float32)

        lib.bf16_moe_forward_batch(
            x_f32.data_ptr(),
            y_cpp.ctypes.data,
            N,
            H,
            I,
            len(unique_eids),
            gu_ptrs.ctypes.data,
            dn_ptrs.ctypes.data,
            exp_offsets.ctypes.data,
            tok_indices.ctypes.data,
            tok_weights.ctypes.data,
            0,
        )

        y_cpp_t = torch.from_numpy(y_cpp)
        diff_f32 = (y_cpp_t - y_ref_f32).abs()
        max_abs_f32 = float(diff_f32.max().item())
        cos_f32 = float(F.cosine_similarity(y_cpp_t.double().flatten(), y_ref_f32.double().flatten(), dim=0).item())

        diff_bf16 = (y_cpp_t.to(torch.bfloat16).float() - y_ref_bf16.float()).abs()
        max_abs_bf16 = float(diff_bf16.max().item())
        cos_bf16 = float(
            F.cosine_similarity(y_cpp_t.to(torch.bfloat16).double().flatten(), y_ref_bf16.double().flatten(), dim=0).item()
        )

        print(
            f"[test_correctness] N={N:2d} (U={len(unique_eids):2d}) | "
            f"vs FP32-ref: max_abs={max_abs_f32:.3e}, cos={cos_f32:.10f} | "
            f"vs BF16-ref: max_abs={max_abs_bf16:.3e}, cos={cos_bf16:.7f}"
        )
        assert max_abs_f32 < 1e-4, f"FP32 max_abs_err too large: {max_abs_f32}"
        assert cos_f32 > 0.999999, f"FP32 cosine similarity too low: {cos_f32}"
        results[str(N)] = {
            "unique_experts": len(unique_eids),
            "max_abs_err_vs_f32": max_abs_f32,
            "cos_vs_f32": cos_f32,
            "max_abs_err_vs_bf16": max_abs_bf16,
            "cos_vs_bf16": cos_bf16,
        }
    return results


def bench_ddr5_bandwidth(lib: ctypes.CDLL) -> dict:
    # Allocate 256 experts (1.50 GiB) so they CANNOT fit in L3 cache (30 MiB on Ultra 7 265) -> true DDR5 BW!
    num_pool = 256
    print(f"\n[bench_ddr5] Allocating {num_pool} experts ({num_pool * 6 / 1024:.2f} GiB) in DDR5 (busting L3 cache)...")
    pool = torch.empty((num_pool, EXPERT_ELEMS), dtype=torch.bfloat16)
    # Touch pages with realistic non-zero BF16 data
    pool.view(torch.uint16).fill_(0x3C00)  # ~0.0078125 in BF16

    # Realistic Qwen4-35B-A3B per-layer unique expert counts from Exp 4:
    # N=1 -> 8, N=5 (K=4) -> 21, N=9 (K=8) -> 31, N=17 (K=16) -> 41
    cases = [
        (1, 8, 40),
        (5, 21, 30),
        (9, 31, 20),
        (17, 41, 15),
    ]
    max_t = lib.bf16_moe_get_max_threads()
    print(f"[bench_ddr5] OpenMP max_threads = {max_t}")

    rng = np.random.default_rng(7)
    bench_results = {}
    for N, U_layer, n_iters in cases:
        x_f32 = torch.randn(N, H, dtype=torch.float32).contiguous()
        y_cpp = np.empty((N, H), dtype=np.float32)

        # Pre-generate rotating batches cycling across all 256 experts so every iteration hits cold DDR5!
        batches = []
        cursor = 0
        for it in range(n_iters + 4):
            eids = [(cursor + j) % num_pool for j in range(U_layer)]
            cursor = (cursor + U_layer) % num_pool
            # Distribute N * 8 assignments across U_layer experts (at least 1 per expert)
            assigns = [[] for _ in range(U_layer)]
            for j in range(U_layer):
                assigns[j].append((j % N, 0.125))
            rem = N * 8 - U_layer
            for _ in range(max(0, rem)):
                j = int(rng.integers(0, U_layer))
                t = int(rng.integers(0, N))
                assigns[j].append((t, 0.125))

            base_ptr = pool.data_ptr()
            gu_ptrs = np.array([base_ptr + eid * EXPERT_BYTES for eid in eids], dtype=np.uint64)
            dn_ptrs = np.array([base_ptr + eid * EXPERT_BYTES + GU_ELEMS * 2 for eid in eids], dtype=np.uint64)
            offsets = [0]
            t_idx = []
            t_w = []
            for a_list in assigns:
                for t, w in a_list:
                    t_idx.append(t)
                    t_w.append(w)
                offsets.append(len(t_idx))
            batches.append((
                gu_ptrs,
                dn_ptrs,
                np.array(offsets, dtype=np.int32),
                np.array(t_idx, dtype=np.int32),
                np.array(t_w, dtype=np.float32),
            ))

        # Warmup
        for b in batches[:4]:
            lib.bf16_moe_forward_batch(
                x_f32.data_ptr(), y_cpp.ctypes.data, N, H, I, U_layer,
                b[0].ctypes.data, b[1].ctypes.data, b[2].ctypes.data, b[3].ctypes.data, b[4].ctypes.data, 0
            )

        times_s = []
        for b in batches[4:]:
            t0 = time.perf_counter()
            lib.bf16_moe_forward_batch(
                x_f32.data_ptr(), y_cpp.ctypes.data, N, H, I, U_layer,
                b[0].ctypes.data, b[1].ctypes.data, b[2].ctypes.data, b[3].ctypes.data, b[4].ctypes.data, 0
            )
            times_s.append(time.perf_counter() - t0)

        med_s = float(np.median(times_s))
        mean_s = float(np.mean(times_s))
        bytes_per_layer = U_layer * EXPERT_BYTES
        gb_s = (bytes_per_layer / 1e9) / med_s
        ms_40l = med_s * 40.0 * 1000.0
        print(
            f"[bench_ddr5] N={N:2d} (U={U_layer:2d}/L, {bytes_per_layer/1e6:5.1f} MB/L) | "
            f"med={med_s*1000:5.2f} ms/L | 40L={ms_40l:6.1f} ms | achieved DDR5={gb_s:5.2f} GB/s"
        )
        bench_results[str(N)] = {
            "N_tokens": N,
            "U_per_layer": U_layer,
            "U_40_layers": U_layer * 40,
            "mb_per_layer": round(bytes_per_layer / 1e6, 2),
            "median_ms_per_layer": round(med_s * 1000.0, 3),
            "mean_ms_per_layer": round(mean_s * 1000.0, 3),
            "ms_per_40_layers": round(ms_40l, 2),
            "achieved_ddr5_gb_s": round(gb_s, 2),
        }
    return {"max_threads": max_t, "cases": bench_results}


def main():
    lib = load_lib()
    rot_res = test_rot_split_merge(lib)
    corr_res = test_correctness(lib)
    bench_res = bench_ddr5_bandwidth(lib)

    out = {
        "rot_split_merge": rot_res,
        "correctness": corr_res,
        "ddr5_benchmark": bench_res,
    }
    out_path = ROOT_DIR / "reports" / "cpu_kernel_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved CPU kernel verification & benchmark to {out_path}")


if __name__ == "__main__":
    main()
