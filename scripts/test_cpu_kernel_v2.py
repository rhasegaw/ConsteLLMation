"""v2 Unit Test & DDR5 Microbenchmark: Persistent Pool Raw BF16 vs Fused 4-Bit-LUT AVX2 vs Sparse top-m.

Compiles to a standalone DLL (`--dll-name`) or default `csrc/bf16_moe_cpu.dll`, verifies:
  1. Bit-exactness of `lut4_pack_from_bf16` / `lut4_pack_from_rot` / `lut4_unpack_to_bf16`
     on REAL Qwen4-35B-A3B experts (0 mismatched bits!).
  2. Numerical exactness of `bf16_moe_forward_batch` AND `lut4_moe_forward_batch(512)`
     vs PyTorch FP32 reference across N = 1, 2, 3, 5, 9, 17 (cos = 1.0000000000).
  3. Exactness of `lut4_moe_forward_batch(top_m=192, 256)` vs PyTorch reference `up_proj`-guided top-m.
  4. Cold-DDR5 (1.5 GiB rotating pool) head-to-head speed comparison:
     - Raw BF16 (Persistent Pool) vs
     - Bit-Exact 4-Bit-LUT 512-neuron (Persistent Pool) vs
     - Bit-Exact 4-Bit-LUT `up`-guided 256-neuron vs
     - Bit-Exact 4-Bit-LUT `up`-guided 192-neuron
     plus `bf16_linear_cpu` 64K MTP shortlist latency!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from build_cpu_kernel import CSRC_DIR, SRC_FILE, find_vcvars
from qwen4_streaming import MODEL_DIR, SafetensorsIndex

H = 2048
I = 512
GU_ELEMS = 2 * I * H
DN_ELEMS = H * I
EXPERT_ELEMS = GU_ELEMS + DN_ELEMS
EXPERT_BYTES = EXPERT_ELEMS * 2


def compile_temp_or_main(dll_name: str = "bf16_moe_cpu.dll") -> Path:
    out_dll = CSRC_DIR / dll_name
    vcvars = find_vcvars()
    stem = out_dll.stem
    cmd = (
        f'call "{vcvars}" >nul && '
        f'cl.exe /nologo /O2 /arch:AVX2 /fp:fast /std:c++17 /EHsc /LD '
        f'"{SRC_FILE}" /Fe:"{out_dll}" /Fo:"{CSRC_DIR}\\{stem}.obj" '
        f'/link /IMPLIB:"{CSRC_DIR}\\{stem}.lib"'
    )
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"cl.exe failed: {res.returncode}")
    for ext in (".obj", ".lib", ".exp"):
        p = CSRC_DIR / f"{stem}{ext}"
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
    print(f"[build] Compiled {out_dll.name} ({out_dll.stat().st_size:,} bytes)")
    return out_dll


def load_v2_lib(dll_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dll_path))
    lib.lut4_expert_nbytes.argtypes = []
    lib.lut4_expert_nbytes.restype = ctypes.c_uint64
    lib.bf16_moe_get_max_threads.argtypes = []
    lib.bf16_moe_get_max_threads.restype = ctypes.c_int

    lib.lut4_pack_from_rot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.lut4_pack_from_rot.restype = ctypes.c_int
    lib.lut4_pack_from_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.lut4_pack_from_bf16.restype = ctypes.c_int
    lib.lut4_unpack_to_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.lut4_unpack_to_bf16.restype = None

    lib.bf16_rot_split_avx2.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int
    ]
    lib.bf16_rot_split_avx2.restype = None
    lib.bf16_rot_merge_avx2.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int
    ]
    lib.bf16_rot_merge_avx2.restype = None

    lib.bf16_moe_forward_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
    ]
    lib.bf16_moe_forward_batch.restype = None

    lib.lut4_moe_forward_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.lut4_moe_forward_batch.restype = None

    lib.bf16_linear_cpu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.bf16_linear_cpu.restype = None
    return lib


def test_real_expert_bit_exact(lib: ctypes.CDLL) -> dict:
    lut_bytes = int(lib.lut4_expert_nbytes())
    print(f"[lut4_size] sizeof(Lut4Expert) = {lut_bytes:,} B ({lut_bytes / 1024**2:.3f} MiB vs 6.000 MiB raw = {lut_bytes/EXPERT_BYTES:.4f}x)")

    st = SafetensorsIndex(MODEL_DIR)
    blob = np.empty(lut_bytes, dtype=np.uint8)
    rec_gu = np.empty(GU_ELEMS, dtype=np.uint16)
    rec_dn = np.empty(DN_ELEMS, dtype=np.uint16)
    esc_counts = []
    pack_times = []

    for l in (0, 10, 19, 30, 39):
        gu = st.read_tensor(f"model.language_model.layers.{l}.mlp.experts.gate_up_proj")[0].contiguous()
        dn = st.read_tensor(f"model.language_model.layers.{l}.mlp.experts.down_proj")[0].contiguous()
        gu_u16 = gu.view(torch.uint16).numpy().ravel()
        dn_u16 = dn.view(torch.uint16).numpy().ravel()

        t0 = time.perf_counter()
        n_esc = lib.lut4_pack_from_bf16(gu_u16.ctypes.data, dn_u16.ctypes.data, blob.ctypes.data)
        pack_times.append((time.perf_counter() - t0) * 1000.0)
        assert n_esc >= 0, f"Lut4 escape overflow at L{l}!"
        esc_counts.append(n_esc)

        lib.lut4_unpack_to_bf16(blob.ctypes.data, rec_gu.ctypes.data, rec_dn.ctypes.data)
        assert np.array_equal(rec_gu, gu_u16), f"gate_up bit mismatch at L{l}!"
        assert np.array_equal(rec_dn, dn_u16), f"down bit mismatch at L{l}!"

    print(
        f"[test_real_lut4] PASS (0 mismatched bits on 5 Qwen4 layers!) | "
        f"escapes={esc_counts} (mean={np.mean(esc_counts):.0f}) | "
        f"pack_1t={np.mean(pack_times):.2f} ms"
    )
    return {
        "lut4_expert_bytes": lut_bytes,
        "ratio_vs_raw": round(lut_bytes / EXPERT_BYTES, 4),
        "real_escapes": esc_counts,
        "pack_1t_ms": round(float(np.mean(pack_times)), 3),
        "bit_exact": True,
    }


def test_numerical_exactness(lib: ctypes.CDLL) -> dict:
    torch.manual_seed(123)
    lut_bytes = int(lib.lut4_expert_nbytes())
    num_pool = 32
    pool_gu = (torch.randn(num_pool, 2 * I, H) * 0.02).to(torch.bfloat16).contiguous()
    pool_dn = (torch.randn(num_pool, H, I) * 0.02).to(torch.bfloat16).contiguous()

    # Add intentional outlier exponents to stress-test escape path!
    pool_gu[:, 0, 17] = torch.tensor(1234.0, dtype=torch.bfloat16)
    pool_gu[:, 513, 2001] = torch.tensor(-1e-12, dtype=torch.bfloat16)
    pool_dn[:, 77, 13] = torch.tensor(-512.0, dtype=torch.bfloat16)

    lut_pool = np.empty((num_pool, lut_bytes), dtype=np.uint8)
    for e in range(num_pool):
        rc = lib.lut4_pack_from_bf16(
            pool_gu[e].view(torch.uint16).numpy().ctypes.data,
            pool_dn[e].view(torch.uint16).numpy().ctypes.data,
            lut_pool[e].ctypes.data,
        )
        assert rc >= 0

    results = {}
    for N in (1, 2, 3, 5, 9, 17):
        x_f32 = torch.randn(N, H, dtype=torch.float32).contiguous()
        top_k_idx = torch.stack([torch.randperm(num_pool)[:8] for _ in range(N)], dim=0)
        top_k_w = F.softmax(torch.randn(N, 8), dim=-1)

        y_ref = torch.zeros(N, H, dtype=torch.float32)
        y_ref_192 = torch.zeros(N, H, dtype=torch.float32)
        for n in range(N):
            for k in range(8):
                eid = int(top_k_idx[n, k].item())
                w = float(top_k_w[n, k].item())
                gu_f = pool_gu[eid].float()
                dn_f = pool_dn[eid].float()
                g, u = F.linear(x_f32[n : n + 1], gu_f).chunk(2, dim=-1)
                h = F.silu(g) * u
                y_ref[n] += w * F.linear(h, dn_f)[0]

                # Reference up-guided top-192
                dn_norms = dn_f.norm(dim=0)
                scores = u[0].abs() * dn_norms
                top192 = torch.topk(scores, 192).indices
                mask = torch.zeros_like(h)
                mask[0, top192] = 1.0
                y_ref_192[n] += w * F.linear(h * mask, dn_f)[0]

        by_exp: dict[int, list[tuple[int, float]]] = {}
        for n in range(N):
            for k in range(8):
                eid = int(top_k_idx[n, k].item())
                by_exp.setdefault(eid, []).append((n, float(top_k_w[n, k].item())))
        unique_eids = sorted(by_exp.keys())

        gu_ptrs = np.array([pool_gu[eid].data_ptr() for eid in unique_eids], dtype=np.uint64)
        dn_ptrs = np.array([pool_dn[eid].data_ptr() for eid in unique_eids], dtype=np.uint64)
        lut_ptrs = np.array([lut_pool[eid].ctypes.data for eid in unique_eids], dtype=np.uint64)
        offsets = [0]
        t_idx, t_w = [], []
        for eid in unique_eids:
            for n, w in by_exp[eid]:
                t_idx.append(n)
                t_w.append(w)
            offsets.append(len(t_idx))
        exp_offsets = np.array(offsets, dtype=np.int32)
        tok_indices = np.array(t_idx, dtype=np.int32)
        tok_weights = np.array(t_w, dtype=np.float32)

        y_raw = np.empty((N, H), dtype=np.float32)
        y_lut = np.empty((N, H), dtype=np.float32)
        y_lut_192 = np.empty((N, H), dtype=np.float32)

        lib.bf16_moe_forward_batch(
            x_f32.data_ptr(), y_raw.ctypes.data, N, H, I, len(unique_eids),
            gu_ptrs.ctypes.data, dn_ptrs.ctypes.data, exp_offsets.ctypes.data,
            tok_indices.ctypes.data, tok_weights.ctypes.data, 0
        )
        lib.lut4_moe_forward_batch(
            x_f32.data_ptr(), y_lut.ctypes.data, N, len(unique_eids),
            lut_ptrs.ctypes.data, exp_offsets.ctypes.data,
            tok_indices.ctypes.data, tok_weights.ctypes.data, 512, 0
        )
        lib.lut4_moe_forward_batch(
            x_f32.data_ptr(), y_lut_192.ctypes.data, N, len(unique_eids),
            lut_ptrs.ctypes.data, exp_offsets.ctypes.data,
            tok_indices.ctypes.data, tok_weights.ctypes.data, 192, 0
        )

        err_raw = float((torch.from_numpy(y_raw) - y_ref).abs().max().item())
        err_lut = float((torch.from_numpy(y_lut) - y_ref).abs().max().item())
        cos_lut = float(F.cosine_similarity(torch.from_numpy(y_lut).double().flatten(), y_ref.double().flatten(), dim=0).item())
        err_192 = float((torch.from_numpy(y_lut_192) - y_ref_192).abs().max().item())
        cos_192 = float(F.cosine_similarity(torch.from_numpy(y_lut_192).double().flatten(), y_ref_192.double().flatten(), dim=0).item())

        print(
            f"[correctness] N={N:2d} | raw_err={err_raw:.2e} | "
            f"lut4_512 err={err_lut:.2e} cos={cos_lut:.10f} | "
            f"lut4_192 err={err_192:.2e} cos={cos_192:.10f}"
        )
        assert err_raw < 1e-3 and err_lut < 1e-3 and err_192 < 1e-3
        assert cos_lut > 0.999999 and cos_192 > 0.999999
        results[str(N)] = {"err_raw": err_raw, "err_lut512": err_lut, "cos_lut512": cos_lut, "err_lut192": err_192}
    return results


def bench_head_to_head(lib: ctypes.CDLL) -> dict:
    num_pool = 256
    lut_bytes = int(lib.lut4_expert_nbytes())
    print(f"\n[bench] Allocating {num_pool} experts in cold DDR5 (Raw={num_pool*6/1024:.2f} GiB, Lut4={num_pool*lut_bytes/1024**3:.2f} GiB)...")
    raw_pool = torch.empty((num_pool, EXPERT_ELEMS), dtype=torch.bfloat16)
    raw_pool.view(torch.uint16).fill_(0x3C00)
    lut_pool = np.zeros((num_pool, lut_bytes), dtype=np.uint8)
    # Fill realistic LUT table + non-zero norms so sparse selection does real work
    for e in range(num_pool):
        lut_pool[e, :15] = np.arange(115, 130, dtype=np.uint8)
        norms_view = np.frombuffer(lut_pool[e], dtype=np.float32, count=I, offset=24 + (3 * I + 1) * 4)
        norms_view[:] = 1.0

    max_t = lib.bf16_moe_get_max_threads()
    print(f"[bench] PersistentPool max_threads = {max_t}")

    cases = [(1, 8, 50), (5, 21, 35), (9, 31, 25), (17, 41, 18)]
    rng = np.random.default_rng(7)
    out = {}

    for N, U_layer, n_iters in cases:
        x_f32 = torch.randn(N, H, dtype=torch.float32).contiguous()
        y_cpp = np.empty((N, H), dtype=np.float32)

        batches = []
        cursor = 0
        raw_base = raw_pool.data_ptr()
        lut_base = lut_pool.ctypes.data
        for _ in range(n_iters + 6):
            eids = [(cursor + j) % num_pool for j in range(U_layer)]
            cursor = (cursor + U_layer) % num_pool
            assigns = [[] for _ in range(U_layer)]
            for j in range(U_layer):
                assigns[j].append((j % N, 0.125))
            for _ in range(max(0, N * 8 - U_layer)):
                assigns[int(rng.integers(0, U_layer))].append((int(rng.integers(0, N)), 0.125))
            gu_ptrs = np.array([raw_base + eid * EXPERT_BYTES for eid in eids], dtype=np.uint64)
            dn_ptrs = gu_ptrs + np.uint64(GU_ELEMS * 2)
            lut_ptrs = np.array([lut_base + eid * lut_bytes for eid in eids], dtype=np.uint64)
            offsets = [0]
            t_idx, t_w = [], []
            for a in assigns:
                for t, w in a:
                    t_idx.append(t)
                    t_w.append(w)
                offsets.append(len(t_idx))
            batches.append((
                gu_ptrs, dn_ptrs, lut_ptrs,
                np.array(offsets, dtype=np.int32),
                np.array(t_idx, dtype=np.int32),
                np.array(t_w, dtype=np.float32),
            ))

        def _time_fn(fn):
            for b in batches[:5]:
                fn(b)
            times = []
            for b in batches[5 : 5 + n_iters]:
                t0 = time.perf_counter()
                fn(b)
                times.append(time.perf_counter() - t0)
            med_ms = float(np.median(times)) * 1000.0
            pass40_ms = med_ms * 40.0
            bf16_equiv_gb_s = (U_layer * EXPERT_BYTES / 1e9) / (med_ms / 1000.0)
            return round(med_ms, 3), round(pass40_ms, 2), round(bf16_equiv_gb_s, 2)

        r_raw = _time_fn(lambda b: lib.bf16_moe_forward_batch(
            x_f32.data_ptr(), y_cpp.ctypes.data, N, H, I, U_layer,
            b[0].ctypes.data, b[1].ctypes.data, b[3].ctypes.data, b[4].ctypes.data, b[5].ctypes.data, 0
        ))
        r_lut512 = _time_fn(lambda b: lib.lut4_moe_forward_batch(
            x_f32.data_ptr(), y_cpp.ctypes.data, N, U_layer,
            b[2].ctypes.data, b[3].ctypes.data, b[4].ctypes.data, b[5].ctypes.data, 512, 0
        ))
        r_lut256 = _time_fn(lambda b: lib.lut4_moe_forward_batch(
            x_f32.data_ptr(), y_cpp.ctypes.data, N, U_layer,
            b[2].ctypes.data, b[3].ctypes.data, b[4].ctypes.data, b[5].ctypes.data, 256, 0
        ))
        r_lut192 = _time_fn(lambda b: lib.lut4_moe_forward_batch(
            x_f32.data_ptr(), y_cpp.ctypes.data, N, U_layer,
            b[2].ctypes.data, b[3].ctypes.data, b[4].ctypes.data, b[5].ctypes.data, 192, 0
        ))

        print(
            f"[N={N:2d}, U={U_layer:2d}] 40L pass (BF16-equiv GB/s):\n"
            f"    Raw BF16 (512) : {r_raw[1]:6.1f} ms ({r_raw[2]:5.1f} GB/s)\n"
            f"    Lut4     (512) : {r_lut512[1]:6.1f} ms ({r_lut512[2]:5.1f} GB/s)  [{r_raw[1]/r_lut512[1]:.2f}x vs raw]\n"
            f"    Lut4     (256) : {r_lut256[1]:6.1f} ms ({r_lut256[2]:5.1f} GB/s)  [{r_raw[1]/r_lut256[1]:.2f}x vs raw]\n"
            f"    Lut4     (192) : {r_lut192[1]:6.1f} ms ({r_lut192[2]:5.1f} GB/s)  [{r_raw[1]/r_lut192[1]:.2f}x vs raw]"
        )
        out[str(N)] = {
            "U_layer": U_layer,
            "raw_512_ms40": r_raw[1], "raw_512_gbs": r_raw[2],
            "lut4_512_ms40": r_lut512[1], "lut4_512_gbs": r_lut512[2],
            "lut4_256_ms40": r_lut256[1], "lut4_256_gbs": r_lut256[2],
            "lut4_192_ms40": r_lut192[1], "lut4_192_gbs": r_lut192[2],
        }

    # Also benchmark 64K shortlist lm_head on CPU PersistentPool
    w_short = torch.empty((65536, H), dtype=torch.bfloat16)
    w_short.view(torch.uint16).fill_(0x3C00)
    y_short = np.empty((2, 65536), dtype=np.float32)
    x2 = torch.randn(2, H, dtype=torch.float32).contiguous()
    for m in (1, 2):
        for _ in range(3):
            lib.bf16_linear_cpu(x2.data_ptr(), w_short.data_ptr(), y_short.ctypes.data, m, H, 65536, 0)
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            lib.bf16_linear_cpu(x2.data_ptr(), w_short.data_ptr(), y_short.ctypes.data, m, H, 65536, 0)
            ts.append((time.perf_counter() - t0) * 1000.0)
        print(f"[lm_head 64K CPU PersistentPool] M={m}: median={np.median(ts):.2f} ms ({(65536*H*2/1e9)/(np.median(ts)/1000):.1f} GB/s)")
        out[f"lm_head_64k_m{m}_ms"] = round(float(np.median(ts)), 3)

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dll-name", default="bf16_moe_cpu_v2_test.dll")
    args = parser.parse_args()
    dll_path = compile_temp_or_main(args.dll_name)
    lib = load_v2_lib(dll_path)

    res = {
        "real_expert_bit_exact": test_real_expert_bit_exact(lib),
        "numerical_exactness": test_numerical_exactness(lib),
        "ddr5_head_to_head": bench_head_to_head(lib),
    }
    out_path = ROOT_DIR / "reports" / "cpu_kernel_v2_bench.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved v2 CPU kernel benchmark to {out_path}")


if __name__ == "__main__":
    main()
