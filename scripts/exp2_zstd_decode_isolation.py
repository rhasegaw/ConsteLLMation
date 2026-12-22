"""Supplementary Exp 2b microbenchmark: zstd level sweep (-5..6) & pure C-zstd vs NumPy merge decode isolation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

from common import DEFAULT_MODEL_DIR, load_index, load_tensor_raw_u16
from exp2_bf16_lossless import bf16_rot_merge, bf16_rot_split


def run_zstd_level_sweep(
    model_dir: Path = DEFAULT_MODEL_DIR,
    tensor_name: str = "model.language_model.layers.19.mlp.experts.gate_up_proj",
    num_experts: int = 16,
    levels: list[int] | None = None,
) -> dict[str, Any]:
    if levels is None:
        levels = [-5, -3, -1, 1, 3, 6]
    weight_map = load_index(model_dir)["weight_map"]
    u16, _ = load_tensor_raw_u16(model_dir, weight_map, tensor_name)
    ex = u16[:num_experts]
    raw_bytes = int(ex.nbytes)
    n_elems = int(ex.size)

    # Pre-split once so encode/decode isolation is clean
    splits = [bf16_rot_split(ex[i]) for i in range(num_experts)]
    raw_lo_bytes = [rlo.tobytes() for _, rlo in splits]
    raw_hi_bytes = [rhi.tobytes() for rhi, _ in splits]

    rows: list[dict[str, Any]] = []
    dctx = zstd.ZstdDecompressor()
    for lvl in levels:
        cctx = zstd.ZstdCompressor(level=lvl)
        t_enc0 = time.perf_counter()
        comp_exp = [cctx.compress(b) for b in raw_hi_bytes]
        t_enc = time.perf_counter() - t_enc0

        comp_exp_bytes = sum(len(b) for b in comp_exp)
        total_comp_bytes = comp_exp_bytes + sum(len(b) for b in raw_lo_bytes)

        # Pure C-library zstd decompression time (exponent stream only)
        t_dec0 = time.perf_counter()
        dec_exp = [dctx.decompress(b) for b in comp_exp]
        t_zstd = time.perf_counter() - t_dec0

        # NumPy bit-rotate merge + strict bit-exactness verification
        t_m0 = time.perf_counter()
        for i in range(num_experts):
            rhi = np.frombuffer(dec_exp[i], dtype=np.uint8).reshape(ex[i].shape)
            rlo = np.frombuffer(raw_lo_bytes[i], dtype=np.uint8).reshape(ex[i].shape)
            out = bf16_rot_merge(rhi, rlo)
            if not np.array_equal(out, ex[i]):
                raise AssertionError(f"Bit-exactness failed at zstd level {lvl}, expert {i}")
        t_merge = time.perf_counter() - t_m0

        ratio = total_comp_bytes / raw_bytes
        rows.append(
            {
                "zstd_level": lvl,
                "ratio_vs_bf16": round(ratio, 5),
                "bits_per_param": round(ratio * 16.0, 4),
                "exp_bits_per_param": round(8.0 * comp_exp_bytes / n_elems, 4),
                "space_savings_pct": round((1.0 - ratio) * 100.0, 3),
                "pure_zstd_encode_bf16_equiv_mb_s": round((raw_bytes / 1e6) / t_enc, 2),
                "pure_zstd_decode_bf16_equiv_mb_s": round((raw_bytes / 1e6) / t_zstd, 2),
                "pure_zstd_decode_exp_plane_mb_s": round((raw_bytes / 2 / 1e6) / t_zstd, 2),
                "numpy_merge_bf16_equiv_mb_s": round((raw_bytes / 1e6) / t_merge, 2),
                "bit_exact_verified": True,
            }
        )

    return {
        "tensor": tensor_name,
        "num_experts": num_experts,
        "raw_bytes": raw_bytes,
        "levels": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = run_zstd_level_sweep(args.model_dir)
    for r in res["levels"]:
        print(
            f"lvl={r['zstd_level']:2d} | ratio={r['ratio_vs_bf16']:.5f} ({r['bits_per_param']:.3f}b, exp={r['exp_bits_per_param']:.3f}b) | "
            f"pure_zstd_dec={r['pure_zstd_decode_bf16_equiv_mb_s']:7.1f} MB/s | numpy_merge={r['numpy_merge_bf16_equiv_mb_s']:6.1f} MB/s"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
