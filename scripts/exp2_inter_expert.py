"""Experiment 2a: Inter-Expert Redundancy & Spectral Structure for Qwen4-35B-A3B.

Computes exact Frobenius norms, mean-subtraction residual energy, shared-basis SVD
via the 256x256 Gram matrix (both raw and mean-centered), pairwise expert cosine
similarity distributions, and intra-expert SVD spectra on representative layers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_MODEL_DIR,
    bf16_u16_to_f32,
    load_config,
    load_index,
    load_tensor_raw_u16,
)

DEFAULT_LAYERS = [0, 5, 10, 19, 20, 30, 39]
INTRA_SVD_LAYERS = {0, 19, 39}
RANKS = [1, 4, 8, 16, 32, 64]


def compute_gram_and_stats(u16: np.ndarray, chunk_cols: int = 131072) -> dict[str, Any]:
    """Compute exact inter-expert Gram matrices (raw & mean-centered) in chunked FP32/FP64."""
    n_experts = u16.shape[0]
    flat_u16 = u16.reshape(n_experts, -1)
    dim = flat_u16.shape[1]

    # Pass 1: chunked Gram matrix G = X X^T and mean vector (in FP64 for numerical exactness)
    gram_raw = np.zeros((n_experts, n_experts), dtype=np.float64)
    gram_centered = np.zeros((n_experts, n_experts), dtype=np.float64)
    mean_norm_sq = 0.0

    for c0 in range(0, dim, chunk_cols):
        c1 = min(c0 + chunk_cols, dim)
        x = bf16_u16_to_f32(flat_u16[:, c0:c1])  # (256, chunk)
        # Raw Gram contribution (FP32 BLAS gemm accumulated in FP64)
        gram_raw += (x @ x.T).astype(np.float64)
        # Exact mean over experts in FP64 -> subtract in FP32/FP64
        mu = x.mean(axis=0, dtype=np.float64)
        mean_norm_sq += float(np.dot(mu, mu))
        xc = (x.astype(np.float64) - mu).astype(np.float32)
        gram_centered += (xc @ xc.T).astype(np.float64)

    # Symmetrize tiny floating-point asymmetry
    gram_raw = 0.5 * (gram_raw + gram_raw.T)
    gram_centered = 0.5 * (gram_centered + gram_centered.T)

    # Per-expert energies
    raw_sq = np.diag(gram_raw)  # ||W_i||_F^2
    cent_sq = np.diag(gram_centered)  # ||W_i - W_bar||_F^2
    total_raw_sq = float(np.sum(raw_sq))
    total_cent_sq = float(np.sum(cent_sq))
    overall_rms = float(np.sqrt(total_raw_sq / (n_experts * dim)))
    centered_rms = float(np.sqrt(total_cent_sq / (n_experts * dim)))
    mean_rms = float(np.sqrt(mean_norm_sq / dim))

    per_expert_res_frac = cent_sq / np.maximum(raw_sq, 1e-30)

    # Eigenvalues of Gram matrices (= squared singular values of X and X_c)
    eig_raw = np.linalg.eigvalsh(gram_raw)[::-1]
    eig_raw = np.maximum(eig_raw, 0.0)
    eig_cent = np.linalg.eigvalsh(gram_centered)[::-1]
    eig_cent = np.maximum(eig_cent, 0.0)

    sum_eig_raw = float(np.sum(eig_raw))
    sum_eig_cent = float(np.sum(eig_cent))

    raw_residual_by_rank: dict[str, float] = {}
    cent_residual_rel_cent: dict[str, float] = {}
    cent_residual_rel_raw: dict[str, float] = {}
    for r in RANKS:
        raw_res = max(0.0, 1.0 - float(np.sum(eig_raw[:r])) / sum_eig_raw)
        c_res_cent = max(0.0, 1.0 - float(np.sum(eig_cent[:r])) / sum_eig_cent)
        c_res_raw = max(0.0, float(np.sum(eig_cent[r:])) / sum_eig_raw)
        raw_residual_by_rank[str(r)] = round(raw_res, 6)
        cent_residual_rel_cent[str(r)] = round(c_res_cent, 6)
        cent_residual_rel_raw[str(r)] = round(c_res_raw, 6)

    # Effective rank (participation ratio & Roy-Vetterli entropy rank) on 256 experts
    def _eff_ranks(eigs: np.ndarray) -> dict[str, float]:
        s = float(np.sum(eigs))
        p = eigs / s
        pr = (s * s) / float(np.sum(eigs * eigs))
        p_nz = p[p > 1e-15]
        ent_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
        return {
            "participation_ratio": round(pr, 3),
            "spectral_entropy_rank": round(ent_rank, 3),
        }

    # Pairwise cosine similarity for all 256*255/2 = 32,640 expert pairs
    def _pairwise_cos(gram: np.ndarray) -> dict[str, float]:
        norms = np.sqrt(np.maximum(np.diag(gram), 1e-30))
        cos_mat = gram / np.outer(norms, norms)
        iu = np.triu_indices(n_experts, k=1)
        vals = cos_mat[iu]
        return {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals)), 6),
            "min": round(float(np.min(vals)), 6),
            "p10": round(float(np.percentile(vals, 10)), 6),
            "p50": round(float(np.percentile(vals, 50)), 6),
            "p90": round(float(np.percentile(vals, 90)), 6),
            "p99": round(float(np.percentile(vals, 99)), 6),
            "max": round(float(np.max(vals)), 6),
        }

    return {
        "shape": list(u16.shape),
        "num_experts": n_experts,
        "expert_dim": dim,
        "total_frobenius_sq": round(total_raw_sq, 4),
        "mean_frobenius_sq": round(mean_norm_sq, 4),
        "overall_rms": round(overall_rms, 6),
        "mean_expert_rms": round(mean_rms, 6),
        "centered_rms": round(centered_rms, 6),
        "per_expert_frob_norm": {
            "min": round(float(np.sqrt(np.min(raw_sq))), 4),
            "p10": round(float(np.sqrt(np.percentile(raw_sq, 10))), 4),
            "median": round(float(np.sqrt(np.median(raw_sq))), 4),
            "p90": round(float(np.sqrt(np.percentile(raw_sq, 90))), 4),
            "max": round(float(np.sqrt(np.max(raw_sq))), 4),
        },
        "mean_subtraction": {
            "global_residual_energy_frac": round(total_cent_sq / total_raw_sq, 6),
            "energy_removed_frac": round(1.0 - total_cent_sq / total_raw_sq, 6),
            "per_expert_residual_frac": {
                "mean": round(float(np.mean(per_expert_res_frac)), 6),
                "min": round(float(np.min(per_expert_res_frac)), 6),
                "p10": round(float(np.percentile(per_expert_res_frac, 10)), 6),
                "median": round(float(np.median(per_expert_res_frac)), 6),
                "p90": round(float(np.percentile(per_expert_res_frac, 90)), 6),
                "max": round(float(np.max(per_expert_res_frac)), 6),
            },
        },
        "shared_basis_svd": {
            "raw_residual_energy_frac_by_rank": raw_residual_by_rank,
            "centered_residual_rel_centered_by_rank": cent_residual_rel_cent,
            "centered_residual_rel_raw_by_rank": cent_residual_rel_raw,
            "top10_singular_values_raw": [round(float(np.sqrt(v)), 4) for v in eig_raw[:10]],
            "top10_singular_values_centered": [round(float(np.sqrt(v)), 4) for v in eig_cent[:10]],
            "raw_effective_rank_out_of_256": _eff_ranks(eig_raw),
            "centered_effective_rank_out_of_255": _eff_ranks(eig_cent[:-1]),
        },
        "pairwise_cosine_raw": _pairwise_cos(gram_raw),
        "pairwise_cosine_centered": _pairwise_cos(gram_centered),
    }


def compute_intra_expert_svd(
    u16: np.ndarray,
    proj_name: str,
    expert_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Check effective rank of individual experts W_i and deltas Delta_i."""
    if expert_indices is None:
        expert_indices = [0, 32, 64, 96, 128, 160, 192, 224]

    # Compute exact layer mean in FP32 (shape: [out, in])
    n_experts = u16.shape[0]
    mean_mat = np.zeros(u16.shape[1:], dtype=np.float64)
    for i in range(n_experts):
        mean_mat += bf16_u16_to_f32(u16[i])
    mean_mat = (mean_mat / n_experts).astype(np.float32)

    ks = [32, 64, 128, 256]

    def _svd_summary(mat: np.ndarray) -> dict[str, Any]:
        # Compute squared singular values via smaller Gram matrix
        r, c = mat.shape
        if r <= c:
            g = (mat @ mat.T).astype(np.float64)
        else:
            g = (mat.T @ mat).astype(np.float64)
        g = 0.5 * (g + g.T)
        eigs = np.maximum(np.linalg.eigvalsh(g)[::-1], 0.0)
        tot = float(np.sum(eigs))
        cap = {str(k): float(np.sum(eigs[:k]) / tot) for k in ks if k <= len(eigs)}
        p = eigs / tot
        p_nz = p[p > 1e-15]
        ent_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
        pr = (tot * tot) / float(np.sum(eigs * eigs))
        return {"max_rank": len(eigs), "captured": cap, "pr": pr, "ent_rank": ent_rank}

    def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
        max_r = records[0]["max_rank"]
        cap_mean = {
            k: round(float(np.mean([rec["captured"][k] for rec in records])), 5)
            for k in records[0]["captured"]
        }
        return {
            "max_rank": max_r,
            "energy_captured_by_top_k_mean": cap_mean,
            "participation_ratio_mean": round(float(np.mean([r["pr"] for r in records])), 2),
            "spectral_entropy_rank_mean": round(float(np.mean([r["ent_rank"] for r in records])), 2),
        }

    out: dict[str, Any] = {"sampled_experts": expert_indices}
    if proj_name == "down_proj":
        # Shape (2048, 512)
        raw_recs = []
        delta_recs = []
        for idx in expert_indices:
            w = bf16_u16_to_f32(u16[idx])
            raw_recs.append(_svd_summary(w))
            delta_recs.append(_svd_summary(w - mean_mat))
        out["full_2048x512_raw"] = _aggregate(raw_recs)
        out["full_2048x512_delta"] = _aggregate(delta_recs)
    else:
        # gate_up_proj shape (1024, 2048): check gate [0:512], up [512:1024], and combined [1024, 2048]
        gate_raw, gate_delta = [], []
        up_raw, up_delta = [], []
        comb_raw, comb_delta = [], []
        for idx in expert_indices:
            w = bf16_u16_to_f32(u16[idx])
            d = w - mean_mat
            gate_raw.append(_svd_summary(w[:512]))
            gate_delta.append(_svd_summary(d[:512]))
            up_raw.append(_svd_summary(w[512:]))
            up_delta.append(_svd_summary(d[512:]))
            comb_raw.append(_svd_summary(w))
            comb_delta.append(_svd_summary(d))
        out["gate_512x2048_raw"] = _aggregate(gate_raw)
        out["gate_512x2048_delta"] = _aggregate(gate_delta)
        out["up_512x2048_raw"] = _aggregate(up_raw)
        out["up_512x2048_delta"] = _aggregate(up_delta)
        out["combined_1024x2048_raw"] = _aggregate(comb_raw)
        out["combined_1024x2048_delta"] = _aggregate(comb_delta)

    return out


def run_exp2a(
    model_dir: Path = DEFAULT_MODEL_DIR,
    layers: list[int] = DEFAULT_LAYERS,
) -> dict[str, Any]:
    config = load_config(model_dir)
    index = load_index(model_dir)
    weight_map = index["weight_map"]
    layer_types = config["text_config"]["layer_types"]

    results: dict[str, Any] = {
        "model_dir": str(model_dir),
        "sampled_layers": layers,
        "ranks": RANKS,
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
            t_load = time.perf_counter() - t0
            stats = compute_gram_and_stats(u16)
            stats["dtype"] = meta["dtype"]
            stats["shard"] = weight_map[tname]
            if L in INTRA_SVD_LAYERS:
                stats["intra_expert_svd"] = compute_intra_expert_svd(u16, proj)
            t_tot = time.perf_counter() - t0
            stats["elapsed_s"] = round(t_tot, 2)
            layer_out[proj] = stats

            ms = stats["mean_subtraction"]
            sb = stats["shared_basis_svd"]
            cos = stats["pairwise_cosine_raw"]
            print(
                f"L{L:02d} ({ltype:16s}) {proj:12s} | "
                f"RMS={stats['overall_rms']:.5f} | "
                f"mean-sub res={ms['global_residual_energy_frac']*100:6.2f}% "
                f"(med={ms['per_expert_residual_frac']['median']*100:5.2f}%) | "
                f"r=1:{sb['raw_residual_energy_frac_by_rank']['1']*100:5.2f}% "
                f"r=16:{sb['raw_residual_energy_frac_by_rank']['16']*100:5.2f}% "
                f"r=64:{sb['raw_residual_energy_frac_by_rank']['64']*100:5.2f}% | "
                f"cos(p50={cos['p50']:+.4f}, p90={cos['p90']:+.4f}) | "
                f"load={t_load:.2f}s tot={t_tot:.2f}s"
            )
            del u16
        results["layers"][str(L)] = layer_out

    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = run_exp2a(args.model_dir, args.layers)
    print(f"\nExp 2a completed in {res['total_elapsed_s']:.2f}s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
