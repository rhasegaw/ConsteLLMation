"""One-Time Bit-Exact Single-File Packed Expert Store Builder for Qwen4-35B-A3B.

Reads all 40 layers x 256 routed experts (10,240 experts, 60.00 GiB raw BF16) strictly
READ-ONLY from `D:\\Models\\Qwen4-35B-A3B`, packs each expert (`gate_up_proj` + `down_proj`
contiguous) with bit-exact `rot_exp_only + zstd-1` (using native AVX2 `bf16_rot_split_avx2`
+ multi-threaded `zstd -1`), and writes a single 4 KiB-aligned sequential file:

  - `D:\\Models\\Qwen4-35B-A3B-packed\\experts_rot_zstd1.pack` (~40.9 GiB)
  - `D:\\Models\\Qwen4-35B-A3B-packed\\index.json`

Verification Gate:
  Samples 40 experts (1 per layer across all 40 layers), reads back from `.pack`,
  decompresses + AVX2-merges, and asserts LITERALLY 0 mismatched bits against the
  original read-only safetensors shards in `D:\\Models\\Qwen4-35B-A3B`!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from build_cpu_kernel import build_dll
from qwen4_streaming import MODEL_DIR, SafetensorsIndex

DEFAULT_PACK_DIR = Path(r"D:\Models\Qwen4-35B-A3B-packed")
PACK_FILENAME = "experts_rot_zstd1.pack"
INDEX_FILENAME = "index.json"

H_DIM = 2048
I_DIM = 512
GU_ELEMS = 2 * I_DIM * H_DIM       # 2,097,152 BF16 = 4.00 MiB
DN_ELEMS = H_DIM * I_DIM           # 1,048,576 BF16 = 2.00 MiB
EXPERT_ELEMS = GU_ELEMS + DN_ELEMS # 3,145,728 BF16 = 6.00 MiB
GU_BYTES = GU_ELEMS * 2
DN_BYTES = DN_ELEMS * 2
EXPERT_BYTES = EXPERT_ELEMS * 2
ALIGN_4K = 4096


def _align_up_4k(n: int) -> int:
    return (n + ALIGN_4K - 1) & ~(ALIGN_4K - 1)


def _load_rot_lib() -> ctypes.CDLL:
    dll_path = build_dll(force=False)
    lib = ctypes.CDLL(str(dll_path))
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
    return lib


def build_pack_store(
    model_dir: Path = MODEL_DIR,
    pack_dir: Path = DEFAULT_PACK_DIR,
    num_workers: int = 16,
    num_layers: int = 40,
    experts_per_layer: int = 256,
    verify_only: bool = False,
) -> dict:
    pack_dir = Path(pack_dir)
    pack_path = pack_dir / PACK_FILENAME
    index_path = pack_dir / INDEX_FILENAME

    st_index = SafetensorsIndex(model_dir)
    lib = _load_rot_lib()

    if not verify_only:
        pack_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[pack_experts] Source (READ-ONLY): {model_dir}\n"
            f"[pack_experts] Output: {pack_path} (4 KiB aligned, {num_workers} zstd-1 threads)"
        )

        tls = threading.local()

        def _pack_one_expert(
            e: int, gu_arr: np.ndarray, dn_arr: np.ndarray
        ) -> tuple[int, bytes, bytes]:
            cctx = getattr(tls, "cctx", None)
            if cctx is None:
                cctx = zstd.ZstdCompressor(level=1)
                tls.cctx = cctx
            exp_buf = getattr(tls, "exp_buf", None)
            if exp_buf is None:
                exp_buf = np.empty(EXPERT_ELEMS, dtype=np.uint8)
                tls.exp_buf = exp_buf
            lo_buf = getattr(tls, "lo_buf", None)
            if lo_buf is None:
                lo_buf = np.empty(EXPERT_ELEMS, dtype=np.uint8)
                tls.lo_buf = lo_buf

            gu_e = gu_arr[e]
            dn_e = dn_arr[e]
            lib.bf16_rot_split_avx2(
                gu_e.ctypes.data,
                exp_buf.ctypes.data,
                lo_buf.ctypes.data,
                GU_ELEMS,
                1,
            )
            lib.bf16_rot_split_avx2(
                dn_e.ctypes.data,
                exp_buf.ctypes.data + GU_ELEMS,
                lo_buf.ctypes.data + GU_ELEMS,
                DN_ELEMS,
                1,
            )
            comp_exp = cctx.compress(memoryview(exp_buf))
            raw_lo = lo_buf.tobytes()
            return e, comp_exp, raw_lo

        # Reusable 1.50 GiB layer buffers (zero per-layer malloc churn!)
        gu_layer_t = torch.empty((experts_per_layer, 2 * I_DIM, H_DIM), dtype=torch.bfloat16)
        dn_layer_t = torch.empty((experts_per_layer, H_DIM, I_DIM), dtype=torch.bfloat16)
        gu_layer_u16 = gu_layer_t.view(torch.uint16).numpy()
        dn_layer_u16 = dn_layer_t.view(torch.uint16).numpy()
        gu_mv = memoryview(gu_layer_t.view(torch.uint8).numpy().reshape(-1))
        dn_mv = memoryview(dn_layer_t.view(torch.uint8).numpy().reshape(-1))

        # Index table: entries[layer][expert] = [offset, comp_size, exp_comp_size, raw_lo_size]
        entries: list[list[list[int]]] = []
        zero_pad = b"\x00" * ALIGN_4K

        t0 = time.perf_counter()
        cur_offset = 0
        total_raw_bytes = 0
        total_payload_bytes = 0
        read_s = 0.0
        comp_s = 0.0
        write_s = 0.0

        tmp_pack_path = pack_dir / (PACK_FILENAME + ".tmp")
        with ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="pack_z1") as pool:
            with open(tmp_pack_path, "wb", buffering=16 * 1024 * 1024) as out_f:
                for l in range(num_layers):
                    tl0 = time.perf_counter()
                    gu_info = st_index.tensors[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
                    dn_info = st_index.tensors[f"model.language_model.layers.{l}.mlp.experts.down_proj"]
                    assert gu_info.shape == (experts_per_layer, 2 * I_DIM, H_DIM) and gu_info.dtype_str == "BF16"
                    assert dn_info.shape == (experts_per_layer, H_DIM, I_DIM) and dn_info.dtype_str == "BF16"

                    # Sequential read of full layer gate_up (1.00 GiB) + down (0.50 GiB)
                    with open(gu_info.file_path, "rb") as f:
                        f.seek(gu_info.abs_offset)
                        got = f.readinto(gu_mv)
                        if got != gu_info.nbytes:
                            raise IOError(f"Short read gate_up L{l}: {got}/{gu_info.nbytes}")
                    with open(dn_info.file_path, "rb") as f:
                        f.seek(dn_info.abs_offset)
                        got = f.readinto(dn_mv)
                        if got != dn_info.nbytes:
                            raise IOError(f"Short read down L{l}: {got}/{dn_info.nbytes}")
                    t_r = time.perf_counter()
                    read_s += t_r - tl0

                    # Parallel AVX2 rot_split + zstd-1 compress across all 256 experts in this layer
                    futs = [pool.submit(_pack_one_expert, e, gu_layer_u16, dn_layer_u16) for e in range(experts_per_layer)]
                    packed_layer = [fut.result() for fut in futs]
                    t_c = time.perf_counter()
                    comp_s += t_c - t_r

                    layer_entries: list[list[int]] = []
                    for e, comp_exp, raw_lo in packed_layer:
                        exp_sz = len(comp_exp)
                        lo_sz = len(raw_lo)
                        assert lo_sz == EXPERT_ELEMS
                        comp_sz = exp_sz + lo_sz
                        aligned_sz = _align_up_4k(comp_sz)
                        pad_len = aligned_sz - comp_sz

                        out_f.write(comp_exp)
                        out_f.write(raw_lo)
                        if pad_len:
                            out_f.write(zero_pad[:pad_len])

                        layer_entries.append([cur_offset, comp_sz, exp_sz, lo_sz])
                        cur_offset += aligned_sz
                        total_raw_bytes += EXPERT_BYTES
                        total_payload_bytes += comp_sz

                    entries.append(layer_entries)
                    t_w = time.perf_counter()
                    write_s += t_w - t_c

                    if (l + 1) % 4 == 0 or l == 0 or l == num_layers - 1:
                        elapsed = t_w - t0
                        ratio = total_payload_bytes / max(1, total_raw_bytes)
                        gb_done = total_raw_bytes / (1024**3)
                        eta = elapsed * (num_layers - (l + 1)) / (l + 1)
                        print(
                            f"  [L{l:02d}/{num_layers-1}] {gb_done:5.2f}/60.00 GiB raw -> "
                            f"{cur_offset / (1024**3):5.2f} GiB packed (ratio={ratio:.4f}) | "
                            f"elapsed={elapsed:5.1f}s (read={read_s:.1f}s comp={comp_s:.1f}s write={write_s:.1f}s) | "
                            f"ETA={eta:4.1f}s",
                            flush=True,
                        )
                out_f.flush()

        # Atomic rename into final path
        if pack_path.exists():
            pack_path.unlink()
        os.replace(tmp_pack_path, pack_path)

        total_elapsed = time.perf_counter() - t0
        meta = {
            "format": "qwen4_rot_exp_only_zstd1_v1",
            "pack_file": PACK_FILENAME,
            "source_model_dir": str(model_dir),
            "num_layers": num_layers,
            "experts_per_layer": experts_per_layer,
            "hidden_size": H_DIM,
            "moe_intermediate_size": I_DIM,
            "gu_elems": GU_ELEMS,
            "dn_elems": DN_ELEMS,
            "expert_elems": EXPERT_ELEMS,
            "expert_raw_bytes": EXPERT_BYTES,
            "align_bytes": ALIGN_4K,
            "total_raw_bytes": total_raw_bytes,
            "total_payload_bytes": total_payload_bytes,
            "total_file_bytes": cur_offset,
            "compression_ratio": round(total_payload_bytes / max(1, total_raw_bytes), 5),
            "disk_ratio_aligned": round(cur_offset / max(1, total_raw_bytes), 5),
            "build_time_s": round(total_elapsed, 2),
            "entry_fields": ["offset", "comp_size", "exp_comp_size", "raw_lo_size"],
            "entries": entries,
        }
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        print(
            f"[pack_experts] Built {pack_path} ({cur_offset / (1024**3):.3f} GiB, "
            f"ratio={meta['compression_ratio']:.4f}) in {total_elapsed:.1f}s!"
        )
    else:
        with open(index_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        entries = meta["entries"]

    # =========================================================================
    # VERIFICATION GATE: 40 sampled experts (1 per layer) -> 0 mismatched bits!
    # =========================================================================
    print(f"\n[verify] Verifying 40 sampled experts (1 per layer) bit-for-bit against {model_dir}...")
    t_v0 = time.perf_counter()
    dctx = zstd.ZstdDecompressor()
    recon = np.empty(EXPERT_ELEMS, dtype=np.uint16)
    orig_buf = np.empty(EXPERT_ELEMS, dtype=np.uint16)
    orig_mv = memoryview(orig_buf.view(np.uint8))

    total_mismatched_bits = 0
    sampled = []
    with open(pack_path, "rb") as pf:
        for l in range(num_layers):
            e = (l * 37 + 13) % experts_per_layer
            offset, comp_sz, exp_sz, lo_sz = entries[l][e]
            assert offset % ALIGN_4K == 0, f"Unaligned offset at L{l} E{e}: {offset}"
            assert comp_sz == exp_sz + lo_sz and lo_sz == EXPERT_ELEMS

            pf.seek(offset)
            blob = pf.read(comp_sz)
            assert len(blob) == comp_sz
            exp_raw = dctx.decompress(blob[:exp_sz], max_output_size=EXPERT_ELEMS)
            exp_arr = np.frombuffer(exp_raw, dtype=np.uint8)
            lo_arr = np.frombuffer(blob, dtype=np.uint8, count=lo_sz, offset=exp_sz)

            lib.bf16_rot_merge_avx2(
                exp_arr.ctypes.data,
                lo_arr.ctypes.data,
                recon.ctypes.data,
                EXPERT_ELEMS,
                0,
            )

            # Read exact ground truth directly from D:\Models\Qwen4-35B-A3B
            gu_info = st_index.tensors[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
            dn_info = st_index.tensors[f"model.language_model.layers.{l}.mlp.experts.down_proj"]
            with open(gu_info.file_path, "rb") as f:
                f.seek(gu_info.abs_offset + e * GU_BYTES)
                assert f.readinto(orig_mv[:GU_BYTES]) == GU_BYTES
            with open(dn_info.file_path, "rb") as f:
                f.seek(dn_info.abs_offset + e * DN_BYTES)
                assert f.readinto(orig_mv[GU_BYTES:]) == DN_BYTES

            diff = np.bitwise_xor(recon, orig_buf)
            nz = int(np.count_nonzero(diff))
            if nz != 0:
                total_mismatched_bits += int(np.unpackbits(diff.view(np.uint8)).sum())
                raise AssertionError(f"BIT MISMATCH at L{l} E{e}: {nz} elements differ!")
            sampled.append((l, e, comp_sz))

    t_v = time.perf_counter() - t_v0
    print(
        f"[verify] PASS! All {len(sampled)} sampled experts (1 per layer x 40 layers, "
        f"{len(sampled) * EXPERT_ELEMS * 16:,} bits) roundtripped with LITERALLY "
        f"{total_mismatched_bits} mismatched bits in {t_v:.2f}s!"
    )
    return {
        "pack_path": str(pack_path),
        "index_path": str(index_path),
        "total_file_gib": round(meta["total_file_bytes"] / (1024**3), 3),
        "compression_ratio": meta["compression_ratio"],
        "verified_experts": len(sampled),
        "mismatched_bits": total_mismatched_bits,
        "verify_time_s": round(t_v, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Build bit-exact rot_exp_only+zstd-1 packed expert store")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    build_pack_store(
        model_dir=args.model_dir,
        pack_dir=args.pack_dir,
        num_workers=args.workers,
        verify_only=args.verify_only,
    )


if __name__ == "__main__":
    main()
