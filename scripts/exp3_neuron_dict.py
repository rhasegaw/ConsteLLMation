"""Experiment 3 — Goldmine 1: Permutation-Invariant Cross-Expert Neuron Dictionary.

Tests whether the 256 * 512 = 131,072 SwiGLU neurons in each Qwen4-35B-A3B MoE layer
exhibit cross-expert duplication, tight clustering, low-rank neuron-subspace concentration,
or compressibility via a shared dictionary G_theta of size M in {1024, 4096, 8192, 16384}
+ pointer indices z (and optional scalar scales alpha).

Strictly read-only access to D:\\Models\\Qwen4-35B-A3B, zero weight quantization.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_MODEL_DIR, load_config, load_index, load_tensor_raw_u16

DEFAULT_LAYERS = [0, 10, 19, 30, 39]
KMEANS_LAYERS = [0, 19, 39]
DICT_SIZES = [1024, 4096, 8192, 16384]
NUM_EXPERTS = 256
NEURONS_PER_EXPERT = 512
TOTAL_NEURONS = NUM_EXPERTS * NEURONS_PER_EXPERT  # 131,072
HIDDEN_DIM = 2048


def _percentiles(arr: np.ndarray) -> dict[str, float]:
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr)), 5),
        "min": round(float(np.min(arr)), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "p50": round(float(np.percentile(arr, 50)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "p95": round(float(np.percentile(arr, 95)), 5),
        "p99": round(float(np.percentile(arr, 99)), 5),
        "p99_9": round(float(np.percentile(arr, 99.9)), 5),
        "max": round(float(np.max(arr)), 5),
        "frac_gt_0_3": round(float(np.mean(arr > 0.3)), 6),
        "frac_gt_0_5": round(float(np.mean(arr > 0.5)), 6),
        "frac_gt_0_7": round(float(np.mean(arr > 0.7)), 6),
        "frac_gt_0_9": round(float(np.mean(arr > 0.9)), 6),
    }


def load_layer_neurons_bf16(
    model_dir: Path, weight_map: dict[str, str], layer_idx: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load (w_gate, w_up, w_down_T) each of shape [131072, 2048] in exact raw BF16 on GPU."""
    gu_name = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
    dn_name = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"

    gu_u16, _ = load_tensor_raw_u16(model_dir, weight_map, gu_name)  # (256, 1024, 2048)
    dn_u16, _ = load_tensor_raw_u16(model_dir, weight_map, dn_name)  # (256, 2048, 512)

    # Zero-copy reinterpret uint16 -> torch.bfloat16
    gu = torch.from_numpy(gu_u16).view(torch.bfloat16)  # (256, 1024, 2048)
    dn = torch.from_numpy(dn_u16).view(torch.bfloat16)  # (256, 2048, 512)

    w_gate = gu[:, :512, :].reshape(TOTAL_NEURONS, HIDDEN_DIM).contiguous().to(device)
    w_up = gu[:, 512:, :].reshape(TOTAL_NEURONS, HIDDEN_DIM).contiguous().to(device)
    w_down = dn.transpose(1, 2).reshape(TOTAL_NEURONS, HIDDEN_DIM).contiguous().to(device)
    del gu, dn, gu_u16, dn_u16
    return w_gate, w_up, w_down


@torch.inference_mode()
def compute_subspace_spectrum(w_bf16: torch.Tensor) -> dict[str, Any]:
    """Exact 2048x2048 covariance spectrum across all 131,072 neurons."""
    # Accumulate W^T W in FP64 in chunks for exactness
    gram = torch.zeros((HIDDEN_DIM, HIDDEN_DIM), dtype=torch.float64, device=w_bf16.device)
    mean_vec = torch.zeros((HIDDEN_DIM,), dtype=torch.float64, device=w_bf16.device)
    chunk = 16384
    for s in range(0, w_bf16.shape[0], chunk):
        x = w_bf16[s : s + chunk].float()
        gram += (x.T @ x).double()
        mean_vec += x.double().sum(dim=0)
    mean_vec /= w_bf16.shape[0]
    gram = 0.5 * (gram + gram.T)
    eigs = torch.linalg.eigvalsh(gram).flip(0).clamp_min(0.0).cpu().numpy()
    tot = float(eigs.sum())
    p = eigs / max(tot, 1e-30)
    pr = (tot * tot) / float((eigs * eigs).sum())
    p_nz = p[p > 1e-15]
    ent_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))

    cum = np.cumsum(eigs) / max(tot, 1e-30)
    rank_for = {}
    for target in [0.50, 0.80, 0.90, 0.95, 0.99]:
        idx = int(np.searchsorted(cum, target)) + 1
        rank_for[f"{int(target * 100)}pct"] = min(idx, HIDDEN_DIM)

    cap_at = {str(r): round(float(cum[r - 1]), 5) for r in [16, 64, 128, 256, 512, 1024]}
    mean_energy_frac = float((w_bf16.shape[0] * (mean_vec @ mean_vec)).item() / max(tot, 1e-30))
    return {
        "participation_ratio_of_2048": round(pr, 2),
        "spectral_entropy_rank_of_2048": round(ent_rank, 2),
        "mean_vector_energy_frac": round(mean_energy_frac, 6),
        "energy_captured_by_rank": cap_at,
        "rank_for_energy": rank_for,
    }


@torch.inference_mode()
def exact_cross_expert_nn(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    chunk_experts: int = 2,
) -> dict[str, Any]:
    """Exact all-pairs cross-expert nearest-neighbor cosine across all 131,072 neurons.

    Computes for every neuron i in expert e(i) its maximum cosine similarity against all
    130,560 neurons in OTHER experts (e != e(i)), plus intra-expert max cosine (other 511
    neurons in same expert), for:
      - w_gate (signed & abs)
      - w_up (signed & abs)
      - w_down (signed & abs)
      - joint triplet (mean of 3 unit cosines): signed AND SwiGLU sign-flip invariant
        max((c_g + c_u + c_d)/3, (c_g - c_u - c_d)/3).
    """
    device = w_gate.device
    eps = 1e-12

    g_norms = w_gate.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    u_norms = w_up.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    d_norms = w_down.float().norm(dim=-1, keepdim=True).clamp_min(eps)

    # Keep unit-normalized matrices in BF16 (512 MiB each = 1.5 GiB total)
    ug = (w_gate.float() / g_norms).to(torch.bfloat16)
    uu = (w_up.float() / u_norms).to(torch.bfloat16)
    ud = (w_down.float() / d_norms).to(torch.bfloat16)

    N = TOTAL_NEURONS
    max_g_signed = torch.empty(N, dtype=torch.float32, device=device)
    max_g_abs = torch.empty(N, dtype=torch.float32, device=device)
    max_u_abs = torch.empty(N, dtype=torch.float32, device=device)
    max_d_abs = torch.empty(N, dtype=torch.float32, device=device)
    max_joint_signed = torch.empty(N, dtype=torch.float32, device=device)
    max_joint_swiglu = torch.empty(N, dtype=torch.float32, device=device)
    intra_joint_swiglu = torch.empty(N, dtype=torch.float32, device=device)
    intra_g_abs = torch.empty(N, dtype=torch.float32, device=device)

    # Track best cross-expert neighbor's expert ID for distribution analysis
    nn_joint_expert = torch.empty(N, dtype=torch.int16, device=device)

    B = chunk_experts * NEURONS_PER_EXPERT  # e.g. 1024 -> each S is [1024, 131072] BF16 = 256 MiB
    t0 = time.perf_counter()
    for e_start in range(0, NUM_EXPERTS, chunk_experts):
        e_end = min(e_start + chunk_experts, NUM_EXPERTS)
        q0 = e_start * NEURONS_PER_EXPERT
        q1 = e_end * NEURONS_PER_EXPERT
        qb = q1 - q0

        sg = ug[q0:q1] @ ug.T  # [qb, N] BF16
        su = uu[q0:q1] @ uu.T
        sd = ud[q0:q1] @ ud.T

        # Build same-expert mask for this chunk: [qb, N]
        # Each expert block inside [q0:q1] corresponds to columns [e*512 : (e+1)*512]
        # Compute intra-expert stats first before masking out same-expert columns
        for local_e in range(e_end - e_start):
            e_abs = e_start + local_e
            r0 = local_e * NEURONS_PER_EXPERT
            r1 = r0 + NEURONS_PER_EXPERT
            c0 = e_abs * NEURONS_PER_EXPERT
            c1 = c0 + NEURONS_PER_EXPERT

            # Intra-expert 512x512 blocks
            ig = sg[r0:r1, c0:c1].float()
            iu = su[r0:r1, c0:c1].float()
            id_ = sd[r0:r1, c0:c1].float()
            diag_idx = torch.arange(NEURONS_PER_EXPERT, device=device)

            ij_pos = (ig + iu + id_) / 3.0
            ij_neg = (ig - iu - id_) / 3.0
            ij = torch.maximum(ij_pos, ij_neg)
            ij[diag_idx, diag_idx] = -2.0
            intra_joint_swiglu[c0:c1] = ij.max(dim=-1).values

            ig_abs = ig.abs()
            ig_abs[diag_idx, diag_idx] = -2.0
            intra_g_abs[c0:c1] = ig_abs.max(dim=-1).values

            # Mask out same expert for cross-expert search
            sg[r0:r1, c0:c1] = -2.0
            su[r0:r1, c0:c1] = 0.0
            sd[r0:r1, c0:c1] = 0.0

        # Signed gate max
        max_g_signed[q0:q1] = sg.max(dim=-1).values.float()

        # Abs max for gate, up, down (note masked entries in sg were -2.0 -> temporarily set 0 for abs)
        # Re-mask sg to 0 for abs
        sg_for_joint = sg  # keep -2.0 so joint is strongly negative on same-expert
        # Compute joint before modifying sg
        j_pos = (sg_for_joint + su + sd) * (1.0 / 3.0)
        j_neg = (sg_for_joint - su - sd) * (1.0 / 3.0)
        max_joint_signed[q0:q1] = j_pos.max(dim=-1).values.float()
        j_best = torch.maximum(j_pos, j_neg)
        jv, jidx = j_best.max(dim=-1)
        max_joint_swiglu[q0:q1] = jv.float()
        nn_joint_expert[q0:q1] = (jidx // NEURONS_PER_EXPERT).to(torch.int16)
        del j_pos, j_neg, j_best

        # For abs max of gate, zero out the masked same-expert blocks
        for local_e in range(e_end - e_start):
            e_abs = e_start + local_e
            r0 = local_e * NEURONS_PER_EXPERT
            r1 = r0 + NEURONS_PER_EXPERT
            c0 = e_abs * NEURONS_PER_EXPERT
            c1 = c0 + NEURONS_PER_EXPERT
            sg[r0:r1, c0:c1] = 0.0

        max_g_abs[q0:q1] = sg.abs().max(dim=-1).values.float()
        max_u_abs[q0:q1] = su.abs().max(dim=-1).values.float()
        max_d_abs[q0:q1] = sd.abs().max(dim=-1).values.float()
        del sg, su, sd

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Pairwise expert-to-expert permutation-aligned similarity (greedy best-match mean) on 32 expert pairs
    # Tests: do ANY two experts share many neurons in different order?
    # Check both random pairs AND top-matching expert pairs found by nn_joint_expert votes!
    nn_e_np = nn_joint_expert.cpu().numpy().reshape(NUM_EXPERTS, NEURONS_PER_EXPERT)
    pair_votes = np.zeros((NUM_EXPERTS, NUM_EXPERTS), dtype=np.int32)
    for e in range(NUM_EXPERTS):
        vals, cnts = np.unique(nn_e_np[e], return_counts=True)
        pair_votes[e, vals] = cnts
    sym_votes = pair_votes + pair_votes.T
    iu = np.triu_indices(NUM_EXPERTS, k=1)
    top_pair_flat = np.argsort(sym_votes[iu])[::-1][:16]
    top_pairs = [(int(iu[0][k]), int(iu[1][k]), int(sym_votes[iu[0][k], iu[1][k]])) for k in top_pair_flat]

    # For top-16 most-voted expert pairs, compute exact 512x512 SwiGLU-invariant similarity matrix
    # and both max-per-row and 1-to-1 greedy matching mean!
    pair_match_stats = []
    for e1, e2, votes in top_pairs[:8]:
        a0, a1 = e1 * 512, (e1 + 1) * 512
        b0, b1 = e2 * 512, (e2 + 1) * 512
        mg = (ug[a0:a1] @ ug[b0:b1].T).float()
        mu = (uu[a0:a1] @ uu[b0:b1].T).float()
        md = (ud[a0:a1] @ ud[b0:b1].T).float()
        mj = torch.maximum((mg + mu + md) / 3.0, (mg - mu - md) / 3.0)
        row_max = mj.max(dim=-1).values.cpu().numpy()
        pair_match_stats.append(
            {
                "experts": [e1, e2],
                "nn_votes": votes,
                "row_max_mean": round(float(row_max.mean()), 5),
                "row_max_p90": round(float(np.percentile(row_max, 90)), 5),
                "row_max_max": round(float(row_max.max()), 5),
                "n_gt_0_3": int((row_max > 0.3).sum()),
                "n_gt_0_5": int((row_max > 0.5).sum()),
            }
        )

    del ug, uu, ud
    torch.cuda.empty_cache()

    return {
        "elapsed_s": round(elapsed, 2),
        "cross_expert_gate_signed_nn": _percentiles(max_g_signed.cpu().numpy()),
        "cross_expert_gate_abs_nn": _percentiles(max_g_abs.cpu().numpy()),
        "cross_expert_up_abs_nn": _percentiles(max_u_abs.cpu().numpy()),
        "cross_expert_down_abs_nn": _percentiles(max_d_abs.cpu().numpy()),
        "cross_expert_joint_signed_nn": _percentiles(max_joint_signed.cpu().numpy()),
        "cross_expert_joint_swiglu_nn": _percentiles(max_joint_swiglu.cpu().numpy()),
        "intra_expert_gate_abs_nn": _percentiles(intra_g_abs.cpu().numpy()),
        "intra_expert_joint_swiglu_nn": _percentiles(intra_joint_swiglu.cpu().numpy()),
        "top_voted_expert_pairs": pair_match_stats,
        "neuron_norm_cv": {
            "gate": round(float(g_norms.std().item() / g_norms.mean().item()), 4),
            "up": round(float(u_norms.std().item() / u_norms.mean().item()), 4),
            "down": round(float(d_norms.std().item() / d_norms.mean().item()), 4),
        },
    }


@torch.inference_mode()
def random_isotropic_null_baseline(device: torch.device, seed: int = 42) -> dict[str, Any]:
    """Exact empirical null baseline for 131,072 random unit vectors in R^2048 (and 3x2048 triplet)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    # Sample 4096 queries against 131,072 random keys in R^2048 (same N=131,072!)
    n_q = 4096
    keys_g = torch.randn((TOTAL_NEURONS, HIDDEN_DIM), dtype=torch.bfloat16, device=device, generator=gen)
    keys_g = (keys_g.float() / keys_g.float().norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    keys_u = torch.randn((TOTAL_NEURONS, HIDDEN_DIM), dtype=torch.bfloat16, device=device, generator=gen)
    keys_u = (keys_u.float() / keys_u.float().norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    keys_d = torch.randn((TOTAL_NEURONS, HIDDEN_DIM), dtype=torch.bfloat16, device=device, generator=gen)
    keys_d = (keys_d.float() / keys_d.float().norm(dim=-1, keepdim=True)).to(torch.bfloat16)

    q_g = keys_g[:n_q]
    q_u = keys_u[:n_q]
    q_d = keys_d[:n_q]

    max_single_signed = []
    max_single_abs = []
    max_joint_swiglu = []
    for s in range(0, n_q, 512):
        e = s + 512
        sg = q_g[s:e] @ keys_g.T
        su = q_u[s:e] @ keys_u.T
        sd = q_d[s:e] @ keys_d.T
        # Mask self (512 block)
        sg[:, s:e] = -2.0
        su[:, s:e] = 0.0
        sd[:, s:e] = 0.0
        max_single_signed.append(sg.max(dim=-1).values.float().cpu().numpy())
        j = torch.maximum((sg + su + sd) / 3.0, (sg - su - sd) / 3.0)
        max_joint_swiglu.append(j.max(dim=-1).values.float().cpu().numpy())
        sg[:, s:e] = 0.0
        max_single_abs.append(sg.abs().max(dim=-1).values.float().cpu().numpy())
        del sg, su, sd, j

    del keys_g, keys_u, keys_d
    torch.cuda.empty_cache()

    return {
        "single_2048_signed_nn": _percentiles(np.concatenate(max_single_signed)),
        "single_2048_abs_nn": _percentiles(np.concatenate(max_single_abs)),
        "joint_3x2048_swiglu_nn": _percentiles(np.concatenate(max_joint_swiglu)),
    }


@torch.inference_mode()
def gpu_spherical_kmeans(
    w_bf16: torch.Tensor,
    m_codes: int,
    n_iters: int = 15,
    allow_sign_flip: bool = False,
    seed: int = 123,
) -> dict[str, Any]:
    """GPU full-batch spherical k-means with optimal per-neuron scalar scale alpha_n.

    Reconstructs w_n ≈ alpha_n * d_{z_n} where ||d_k||_2 = 1 and alpha_n = <w_n, d_{z_n}>.
    If allow_sign_flip=True (valid for up/down when paired, or single matrix with signed alpha),
    picks argmax_k |<w_n, d_k>|, which gives optimal rank-1 dictionary reconstruction error:
        ||w_n - alpha_n d_k||^2 = ||w_n||^2 * (1 - cos^2).
    """
    device = w_bf16.device
    N, D = w_bf16.shape
    t0 = time.perf_counter()

    # Precompute neuron norms and unit-normalized BF16 copies
    norms_sq = w_bf16.float().pow(2).sum(dim=-1)  # [N]
    norms = norms_sq.sqrt().clamp_min(1e-12)
    total_energy = float(norms_sq.sum().item())
    w_unit = (w_bf16.float() / norms.unsqueeze(-1)).to(torch.bfloat16)

    # Init centroids by random subset of real unit neurons
    gen = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(N, generator=gen, device=device)[:m_codes]
    centroids = w_unit[perm].clone()  # [M, D] BF16

    chunk_q = 4096
    assign = torch.empty(N, dtype=torch.int32, device=device)
    best_cos = torch.empty(N, dtype=torch.float32, device=device)
    best_sign = torch.ones(N, dtype=torch.float32, device=device)

    for it in range(n_iters):
        # E-step: exact nearest centroid for all 131,072 neurons
        for s in range(0, N, chunk_q):
            e = min(s + chunk_q, N)
            sim = w_unit[s:e] @ centroids.T  # [chunk_q, M] BF16
            if allow_sign_flip:
                abs_sim = sim.abs()
                v, idx = abs_sim.max(dim=-1)
                raw_v = sim.gather(1, idx.unsqueeze(1)).squeeze(1)
                best_cos[s:e] = v.float()
                best_sign[s:e] = torch.where(raw_v >= 0, 1.0, -1.0)
                assign[s:e] = idx.to(torch.int32)
            else:
                v, idx = sim.max(dim=-1)
                best_cos[s:e] = v.float()
                assign[s:e] = idx.to(torch.int32)

        if it == n_iters - 1:
            break

        # M-step: weighted spherical mean (weighting by ||w_n|| minimizes exact Frobenius MSE!)
        new_c = torch.zeros((m_codes, D), dtype=torch.float32, device=device)
        for s in range(0, N, chunk_q):
            e = min(s + chunk_q, N)
            a_chunk = assign[s:e].long()
            # Exact contribution: sign_n * w_n (note: weighting by ||w_n||^2 * cos or ||w_n||)
            contrib = w_bf16[s:e].float()
            if allow_sign_flip:
                contrib = contrib * best_sign[s:e].unsqueeze(-1)
            new_c.index_add_(0, a_chunk, contrib)

        c_norms = new_c.norm(dim=-1, keepdim=True)
        empty_mask = (c_norms.squeeze(-1) < 1e-8)
        n_empty = int(empty_mask.sum().item())
        if n_empty > 0:
            # Re-seed empty centroids with worst-reconstructed neurons
            worst = torch.topk(best_cos, k=n_empty, largest=False).indices
            new_c[empty_mask] = w_unit[worst].float()
            c_norms = new_c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        centroids = (new_c / c_norms.clamp_min(1e-12)).to(torch.bfloat16)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Exact Frobenius residual energy with optimal scalar alpha_n = <w_n, d_{z_n}>:
    # ||w_n - alpha_n d_{z_n}||^2 = ||w_n||^2 * (1 - cos_n^2)
    # (For allow_sign_flip=False, clamp alpha_n >= 0 if cos < 0 -> residual = ||w_n||^2)
    cos_eff = best_cos if allow_sign_flip else best_cos.clamp_min(0.0)
    res_energy_per_n = norms_sq * (1.0 - cos_eff.pow(2)).clamp_min(0.0)
    rel_mse = float(res_energy_per_n.sum().item() / max(total_energy, 1e-30))
    rel_l2 = math.sqrt(max(rel_mse, 0.0))

    # Cluster utilization stats
    counts = torch.bincount(assign.long(), minlength=m_codes).cpu().numpy()
    used_codes = int((counts > 0).sum())
    cos_np = best_cos.cpu().numpy()

    # Exact byte size for 1 matrix [131072, 2048] (raw = 512 MiB)
    raw_bytes = N * D * 2
    dict_bytes = m_codes * D * 2  # BF16 codebook
    idx_bytes = N * (2 if m_codes <= 65536 else 4)  # uint16 pointer z
    scale_bytes = N * 2  # BF16 scalar alpha_n
    total_comp_bytes = dict_bytes + idx_bytes + scale_bytes

    return {
        "m_codes": m_codes,
        "allow_sign_flip": allow_sign_flip,
        "n_iters": n_iters,
        "elapsed_s": round(elapsed, 2),
        "rel_frobenius_mse": round(rel_mse, 5),
        "rel_frobenius_l2": round(rel_l2, 5),
        "energy_captured": round(1.0 - rel_mse, 5),
        "cosine_mean": round(float(cos_np.mean()), 5),
        "cosine_p50": round(float(np.percentile(cos_np, 50)), 5),
        "cosine_p90": round(float(np.percentile(cos_np, 90)), 5),
        "cosine_p10": round(float(np.percentile(cos_np, 10)), 5),
        "used_codes": used_codes,
        "cluster_size_p50": round(float(np.median(counts)), 1),
        "cluster_size_p90": round(float(np.percentile(counts, 90)), 1),
        "cluster_size_max": int(counts.max()),
        "raw_mib": round(raw_bytes / (1024**2), 2),
        "dict_plus_z_mib": round(total_comp_bytes / (1024**2), 2),
        "compression_ratio": round(raw_bytes / total_comp_bytes, 2),
    }


@torch.inference_mode()
def gpu_joint_triplet_kmeans(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    m_codes: int,
    n_iters: int = 12,
    seed: int = 123,
) -> dict[str, Any]:
    """Shared dictionary on the FULL 6144-dim neuron triplet (w_gate, w_up, w_down).

    Each codebook entry stores (d_g, d_u, d_d) in R^6144; each neuron stores pointer z_n
    and 3 scalar scales (alpha_g, alpha_u, alpha_d) (with SwiGLU (-up, -down) sign flip allowed).
    """
    device = w_gate.device
    N = TOTAL_NEURONS
    t0 = time.perf_counter()

    # Concatenate into [N, 6144] in BF16 (1.5 GiB VRAM - fits easily in 8 GiB alongside 3*512 MiB?
    # Better: keep separate unit tensors [N, 2048] to stay well under 4 GiB VRAM!)
    g_nsq = w_gate.float().pow(2).sum(dim=-1)
    u_nsq = w_up.float().pow(2).sum(dim=-1)
    d_nsq = w_down.float().pow(2).sum(dim=-1)
    tot_energy = float((g_nsq + u_nsq + d_nsq).sum().item())

    ug = (w_gate.float() / g_nsq.sqrt().clamp_min(1e-12).unsqueeze(-1)).to(torch.bfloat16)
    uu = (w_up.float() / u_nsq.sqrt().clamp_min(1e-12).unsqueeze(-1)).to(torch.bfloat16)
    ud = (w_down.float() / d_nsq.sqrt().clamp_min(1e-12).unsqueeze(-1)).to(torch.bfloat16)

    gen = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(N, generator=gen, device=device)[:m_codes]
    cg = ug[perm].clone()
    cu = uu[perm].clone()
    cd = ud[perm].clone()

    chunk_q = 2048
    assign = torch.empty(N, dtype=torch.int32, device=device)
    flip_ud = torch.ones(N, dtype=torch.float32, device=device)
    cos_g = torch.empty(N, dtype=torch.float32, device=device)
    cos_u = torch.empty(N, dtype=torch.float32, device=device)
    cos_d = torch.empty(N, dtype=torch.float32, device=device)
    best_joint = torch.empty(N, dtype=torch.float32, device=device)

    for it in range(n_iters):
        for s in range(0, N, chunk_q):
            e = min(s + chunk_q, N)
            sg = ug[s:e] @ cg.T
            su = uu[s:e] @ cu.T
            sd = ud[s:e] @ cd.T
            j_pos = (sg + su + sd) * (1.0 / 3.0)
            j_neg = (sg - su - sd) * (1.0 / 3.0)
            use_neg = j_neg > j_pos
            j_best = torch.where(use_neg, j_neg, j_pos)
            v, idx = j_best.max(dim=-1)
            idx_col = idx.unsqueeze(1)
            fl = torch.where(use_neg.gather(1, idx_col).squeeze(1), -1.0, 1.0)
            assign[s:e] = idx.to(torch.int32)
            flip_ud[s:e] = fl
            best_joint[s:e] = v.float()
            cos_g[s:e] = sg.gather(1, idx_col).squeeze(1).float()
            cos_u[s:e] = su.gather(1, idx_col).squeeze(1).float() * fl
            cos_d[s:e] = sd.gather(1, idx_col).squeeze(1).float() * fl
            del sg, su, sd, j_pos, j_neg, j_best

        if it == n_iters - 1:
            break

        # M-step
        for w_orig, c_out, use_flip in [(w_gate, cg, False), (w_up, cu, True), (w_down, cd, True)]:
            acc = torch.zeros((m_codes, HIDDEN_DIM), dtype=torch.float32, device=device)
            for s in range(0, N, chunk_q):
                e = min(s + chunk_q, N)
                contrib = w_orig[s:e].float()
                if use_flip:
                    contrib = contrib * flip_ud[s:e].unsqueeze(-1)
                acc.index_add_(0, assign[s:e].long(), contrib)
            cn = acc.norm(dim=-1, keepdim=True)
            empty = cn.squeeze(-1) < 1e-8
            if empty.any():
                n_emp = int(empty.sum().item())
                worst = torch.topk(best_joint, k=n_emp, largest=False).indices
                acc[empty] = w_orig[worst].float()
                cn = acc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            c_out.copy_((acc / cn.clamp_min(1e-12)).to(torch.bfloat16))
            del acc

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Exact per-component residual energy using optimal scalar scale per component
    res_g = g_nsq * (1.0 - cos_g.clamp_min(0.0).pow(2)).clamp_min(0.0)
    res_u = u_nsq * (1.0 - cos_u.clamp_min(0.0).pow(2)).clamp_min(0.0)
    res_d = d_nsq * (1.0 - cos_d.clamp_min(0.0).pow(2)).clamp_min(0.0)
    rel_mse_total = float((res_g + res_u + res_d).sum().item() / max(tot_energy, 1e-30))

    raw_bytes = N * 3 * HIDDEN_DIM * 2  # 1.50 GiB
    dict_bytes = m_codes * 3 * HIDDEN_DIM * 2
    idx_bytes = N * 2  # 1 shared uint16 pointer z per neuron triplet
    scale_bytes = N * 3 * 2  # 3 BF16 scalars
    comp_bytes = dict_bytes + idx_bytes + scale_bytes

    del ug, uu, ud, cg, cu, cd
    torch.cuda.empty_cache()

    return {
        "m_codes": m_codes,
        "elapsed_s": round(elapsed, 2),
        "rel_frobenius_mse_total": round(rel_mse_total, 5),
        "energy_captured_total": round(1.0 - rel_mse_total, 5),
        "joint_cos_mean": round(float(best_joint.mean().item()), 5),
        "joint_cos_p50": round(float(np.percentile(best_joint.cpu().numpy(), 50)), 5),
        "joint_cos_p90": round(float(np.percentile(best_joint.cpu().numpy(), 90)), 5),
        "gate_cos_mean": round(float(cos_g.mean().item()), 5),
        "up_cos_mean": round(float(cos_u.mean().item()), 5),
        "down_cos_mean": round(float(cos_d.mean().item()), 5),
        "raw_mib": round(raw_bytes / (1024**2), 2),
        "dict_plus_z_mib": round(comp_bytes / (1024**2), 2),
        "compression_ratio": round(raw_bytes / comp_bytes, 2),
    }


def run_goldmine1(
    model_dir: Path = DEFAULT_MODEL_DIR,
    layers: list[int] = DEFAULT_LAYERS,
    kmeans_layers: list[int] = KMEANS_LAYERS,
) -> dict[str, Any]:
    device = torch.device("cuda")
    config = load_config(model_dir)
    index = load_index(model_dir)
    weight_map = index["weight_map"]
    layer_types = config["text_config"]["layer_types"]

    t_all = time.perf_counter()
    print("=== [Goldmine 1] Computing Random Isotropic Null Baseline (131,072 vectors in R^2048) ===")
    null_base = random_isotropic_null_baseline(device)
    print(
        f"  Null baseline: single_signed_p50={null_base['single_2048_signed_nn']['p50']:.4f} "
        f"single_abs_p50={null_base['single_2048_abs_nn']['p50']:.4f} "
        f"joint_swiglu_p50={null_base['joint_3x2048_swiglu_nn']['p50']:.4f}"
    )

    results: dict[str, Any] = {
        "layers_analyzed": layers,
        "kmeans_layers": kmeans_layers,
        "dict_sizes": DICT_SIZES,
        "random_isotropic_null_baseline": null_base,
        "layers": {},
    }

    for L in layers:
        ltype = layer_types[L]
        t_l = time.perf_counter()
        print(f"\n=== [Goldmine 1] Layer L{L:02d} ({ltype}) ===")
        w_gate, w_up, w_down = load_layer_neurons_bf16(model_dir, weight_map, L, device)

        spec = {
            "gate": compute_subspace_spectrum(w_gate),
            "up": compute_subspace_spectrum(w_up),
            "down": compute_subspace_spectrum(w_down),
        }
        print(
            f"  Neuron-pool 2048-dim PR: gate={spec['gate']['participation_ratio_of_2048']}, "
            f"up={spec['up']['participation_ratio_of_2048']}, "
            f"down={spec['down']['participation_ratio_of_2048']} / 2048"
        )

        nn_stats = exact_cross_expert_nn(w_gate, w_up, w_down, chunk_experts=2)
        print(
            f"  Exact 131K Cross-Expert NN ({nn_stats['elapsed_s']:.1f}s) | "
            f"gate_abs p50={nn_stats['cross_expert_gate_abs_nn']['p50']:.4f} (p99={nn_stats['cross_expert_gate_abs_nn']['p99']:.4f}, >0.5={nn_stats['cross_expert_gate_abs_nn']['frac_gt_0_5']*100:.3f}%) | "
            f"up_abs p50={nn_stats['cross_expert_up_abs_nn']['p50']:.4f} | "
            f"down_abs p50={nn_stats['cross_expert_down_abs_nn']['p50']:.4f} | "
            f"joint_swiglu p50={nn_stats['cross_expert_joint_swiglu_nn']['p50']:.4f} (p99={nn_stats['cross_expert_joint_swiglu_nn']['p99']:.4f}, max={nn_stats['cross_expert_joint_swiglu_nn']['max']:.4f})"
        )

        km_out: dict[str, Any] = {}
        if L in kmeans_layers:
            km_out["gate_separate"] = {}
            km_out["up_separate"] = {}
            km_out["down_separate"] = {}
            km_out["joint_triplet"] = {}
            for m in DICT_SIZES:
                kg = gpu_spherical_kmeans(w_gate, m_codes=m, n_iters=15, allow_sign_flip=False)
                ku = gpu_spherical_kmeans(w_up, m_codes=m, n_iters=15, allow_sign_flip=True)
                kd = gpu_spherical_kmeans(w_down, m_codes=m, n_iters=15, allow_sign_flip=True)
                kj = gpu_joint_triplet_kmeans(w_gate, w_up, w_down, m_codes=m, n_iters=12)
                km_out["gate_separate"][str(m)] = kg
                km_out["up_separate"][str(m)] = ku
                km_out["down_separate"][str(m)] = kd
                km_out["joint_triplet"][str(m)] = kj
                print(
                    f"  K-Means M={m:5d} ({kg['compression_ratio']:4.1f}x) | "
                    f"gate MSE={kg['rel_frobenius_mse']*100:5.2f}% (cos={kg['cosine_mean']:.3f}) | "
                    f"up MSE={ku['rel_frobenius_mse']*100:5.2f}% | "
                    f"down MSE={kd['rel_frobenius_mse']*100:5.2f}% | "
                    f"joint6144 MSE={kj['rel_frobenius_mse_total']*100:5.2f}% (cos={kj['joint_cos_mean']:.3f})"
                )

        results["layers"][str(L)] = {
            "layer_type": ltype,
            "neuron_subspace_spectrum": spec,
            "exact_cross_expert_nn": nn_stats,
            "shared_dictionary_kmeans": km_out,
            "layer_elapsed_s": round(time.perf_counter() - t_l, 2),
        }
        del w_gate, w_up, w_down
        gc.collect()
        torch.cuda.empty_cache()

    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    print(f"\n[Goldmine 1] Completed all {len(layers)} layers in {results['total_elapsed_s']:.1f}s.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    parser.add_argument("--kmeans-layers", type=int, nargs="+", default=KMEANS_LAYERS)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "reports" / "exp3_goldmine1.json",
    )
    args = parser.parse_args()

    res = run_goldmine1(args.model_dir, args.layers, args.kmeans_layers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved Goldmine 1 results to {args.out}")


if __name__ == "__main__":
    main()
