"""Experiment 3 — Goldmine 2: Activation-Aware Effective Rank of W_i x & Cross-Expert Output-Space Similarity.

Reads real BF16 hidden states x_l and routing traces saved by exp3_collect_and_sparsity.py
(traces/exp3_activations.pt) and evaluates:
  1. Layer-level input covariance Sigma_{x,l} (all 40 layers, pooled & per-prompt, raw & centered,
     with size-matched random-subset null control).
  2. Per-expert routed input covariance Sigma_{x,l,i} for hot experts (n_i >= 20 and n_i >= 50)
     vs size-matched random layer subsets.
  3. Activation-Aware SVD of gate, up, and down at r in {8, 16, 32, 64, 128, 256} / 512 on
     representative layers L0, L10, L19, L30, L39:
       - Unweighted SVD baseline evaluated on real routed inputs
       - Out-of-sample Layer-Level Activation-Aware SVD (4 train prompts -> 4 held-out prompts)
       - Per-Expert Activation-Aware SVD (in-sample Eckart-Young lower bound & 50/50 held-out split)
       - Full expert output MSE & cosine similarity with BF16 rank-r (gate, up, down) factors
  4. Bonus: Low-rank gate_proj sketch (rank 32, 64, 128) predictability of top-m firing neurons.
  5. Cross-expert output-space similarity: pass the SAME real hidden states X through all 256
     experts in L0, L10, L19, L30, L39 and measure functional Gram matrix, effective rank / 256,
     and pairwise output cosine (all pairs & co-occurring top-8 pairs).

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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_MODEL_DIR, load_config, load_index, load_tensor_raw_u16

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = REPO_ROOT / "traces"
REPORTS_DIR = REPO_ROOT / "reports"

REP_LAYERS = [0, 10, 19, 30, 39]
RANKS = [8, 16, 32, 64, 128, 256]
OUT_SPACE_RANKS = [1, 4, 8, 16, 32, 64]

TRAIN_PROMPTS = ["code_cuda_gemv", "math_trains", "jp_recipe", "tech_hybrid_attn"]
TEST_PROMPTS = ["code_py_lru", "math_combinatorics", "jp_sankin_kotai", "pivot_jp_to_cuda"]


def _spectrum_stats(eigs: np.ndarray, max_dim: int) -> dict[str, Any]:
    eigs = np.maximum(eigs, 0.0)
    tot = float(eigs.sum())
    if tot <= 1e-30:
        return {"pr": 0.0, "ent_rank": 0.0, "rank_for_energy": {}, "energy_by_rank": {}}
    p = eigs / tot
    pr = (tot * tot) / float((eigs * eigs).sum())
    p_nz = p[p > 1e-15]
    ent_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    cum = np.cumsum(eigs) / tot
    rank_for = {}
    for tgt in [0.50, 0.80, 0.90, 0.95, 0.99]:
        idx = int(np.searchsorted(cum, tgt)) + 1
        rank_for[f"{int(tgt * 100)}pct"] = min(idx, len(eigs))
    cap = {}
    for r in [8, 16, 32, 64, 128, 256, 512]:
        if r <= len(eigs):
            cap[str(r)] = round(float(cum[r - 1]), 5)
    return {
        "max_possible_rank": min(max_dim, len(eigs)),
        "pr": round(pr, 2),
        "ent_rank": round(ent_rank, 2),
        "rank_for_energy": rank_for,
        "energy_by_rank": cap,
    }


@torch.inference_mode()
def cov_eigs_from_X(X: torch.Tensor, center: bool = False) -> np.ndarray:
    """Exact eigenvalues of (1/N) X^T X (or centered covariance) via smaller Gram matrix."""
    xf = X.float()
    if center:
        xf = xf - xf.mean(dim=0, keepdim=True)
    n, d = xf.shape
    if n <= d:
        g = (xf @ xf.T).double() / max(n, 1)
    else:
        g = (xf.T @ xf).double() / max(n, 1)
    g = 0.5 * (g + g.T)
    eigs = torch.linalg.eigvalsh(g).flip(0).clamp_min(0.0).cpu().numpy()
    return eigs


@torch.inference_mode()
def build_whitening_basis(X_cal: torch.Tensor, shrink_alpha: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-rank Ledoit-Wolf regularized covariance whitening S (d x d) and exact S_inv (d x d).

    Forms Sigma_reg = (1 - alpha) * (1/N) X^T X + alpha * (tr/d) * I_d, which is strictly
    positive definite and full-rank even when N < d, so (W @ S) @ S_inv == W exactly at full
    rank and tail directions outside span(X_cal) are preserved rather than zeroed out.
    """
    xf = X_cal.float()
    n, d = xf.shape
    cov = (xf.T @ xf).double() / max(n, 1)
    cov = 0.5 * (cov + cov.T)
    tr_mean = float(torch.trace(cov).item()) / max(d, 1)
    if tr_mean <= 1e-20:
        eye = torch.eye(d, dtype=torch.float32, device=X_cal.device)
        return eye, eye
    eye_d = torch.eye(d, dtype=torch.float64, device=X_cal.device)
    cov_reg = (1.0 - shrink_alpha) * cov + (shrink_alpha * tr_mean) * eye_d
    eigs, Q = torch.linalg.eigh(cov_reg)
    eigs = eigs.clamp_min(1e-12)
    sqrt_e = eigs.sqrt().float()
    inv_sqrt_e = (1.0 / sqrt_e)
    Qf = Q.float()
    S = Qf * sqrt_e.unsqueeze(0)          # [d, d]
    S_inv = inv_sqrt_e.unsqueeze(1) * Qf.T  # [d, d]
    return S, S_inv


@torch.inference_mode()
def diag_asvd_factorize_bf16(W: torch.Tensor, X_cal: torch.Tensor, ranks: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Diagonal activation-aware SVD (Yuan et al. ASVD): S = diag(rms(x))."""
    rms = X_cal.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-5)  # [d_in]
    M = W.float() * rms.unsqueeze(0)
    U, sig, Vh = torch.linalg.svd(M, full_matrices=False)
    R_all = Vh / rms.unsqueeze(0)
    out = {}
    max_r = U.shape[1]
    for r in ranks:
        rr = min(r, max_r)
        sqrt_s = sig[:rr].clamp_min(0.0).sqrt()
        A = (U[:, :rr] * sqrt_s.unsqueeze(0)).to(torch.bfloat16)
        B = (sqrt_s.unsqueeze(1) * R_all[:rr, :]).to(torch.bfloat16)
        out[r] = (A, B)
    return out


@torch.inference_mode()
def activation_aware_factorize_bf16(
    W: torch.Tensor, S: torch.Tensor, S_pinv: torch.Tensor, ranks: list[int]
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Compute exact Activation-Aware rank-r BF16 factorizations W ≈ A_r @ B_r for all r in ranks."""
    # M = W @ S  ([d_out, k])
    M = W.float() @ S
    U, sig, Vh = torch.linalg.svd(M, full_matrices=False)
    # Full transformed right factor: R_all = Vh @ S_pinv ([min(d_out,k), d_in])
    R_all = Vh @ S_pinv
    out = {}
    max_r = U.shape[1]
    for r in ranks:
        rr = min(r, max_r)
        # Split sqrt(sig) symmetrically between A and B for optimal BF16 dynamic range!
        sqrt_s = sig[:rr].clamp_min(0.0).sqrt()
        A = (U[:, :rr] * sqrt_s.unsqueeze(0)).to(torch.bfloat16)
        B = (sqrt_s.unsqueeze(1) * R_all[:rr, :]).to(torch.bfloat16)
        out[r] = (A, B)
    return out


@torch.inference_mode()
def unweighted_factorize_bf16(W: torch.Tensor, ranks: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    U, sig, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    out = {}
    max_r = U.shape[1]
    for r in ranks:
        rr = min(r, max_r)
        sqrt_s = sig[:rr].clamp_min(0.0).sqrt()
        A = (U[:, :rr] * sqrt_s.unsqueeze(0)).to(torch.bfloat16)
        B = (sqrt_s.unsqueeze(1) * Vh[:rr, :]).to(torch.bfloat16)
        out[r] = (A, B)
    return out


def _eval_linear_residual(
    W: torch.Tensor, factors: dict[int, tuple[torch.Tensor, torch.Tensor]], X_eval: torch.Tensor
) -> dict[int, float]:
    """Compute exact ||(W - A_r B_r) X_eval^T||_F^2 / ||W X_eval^T||_F^2."""
    Y_true = F.linear(X_eval, W).float()
    denom = float(Y_true.pow(2).sum().item())
    if denom <= 1e-20:
        return {r: 0.0 for r in factors}
    res = {}
    for r, (A, B) in factors.items():
        # Exact BF16 two-step matmul: (X @ B^T) @ A^T
        Y_hat = F.linear(F.linear(X_eval, B), A).float()
        num = float((Y_true - Y_hat).pow(2).sum().item())
        res[r] = num / denom
    return res


@torch.inference_mode()
def analyze_input_covariances(acts_data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Parts 2A & 2B: Layer-level, per-prompt, and per-expert routed input covariance spectra."""
    layer_types = acts_data["layer_types"]
    prompts = acts_data["prompts"]
    prompt_ids = list(prompts.keys())
    num_layers = len(layer_types)

    layer_pooled_raw = {}
    layer_pooled_cent = {}
    per_prompt_pr_list = []
    rand_matched_prompt_pr_list = []

    per_expert_ge20 = {"pr": [], "rand_pr": [], "r90": [], "rand_r90": [], "r95": [], "rand_r95": [], "n_tok": []}
    per_expert_ge50 = {"pr": [], "rand_pr": [], "r90": [], "rand_r90": [], "r95": [], "rand_r95": [], "n_tok": []}
    per_expert_by_layer: dict[str, Any] = {}

    rng = np.random.default_rng(42)

    for l in range(num_layers):
        xs = [prompts[pid]["x"][l] for pid in prompt_ids]
        idxs = [prompts[pid]["top_k_idx"][l] for pid in prompt_ids]
        X_all = torch.cat(xs, dim=0).to(device)  # [N_tot, 2048]
        idx_all = torch.cat(idxs, dim=0)         # [N_tot, 8]
        N_tot = X_all.shape[0]

        eigs_raw = cov_eigs_from_X(X_all, center=False)
        eigs_cent = cov_eigs_from_X(X_all, center=True)
        st_raw = _spectrum_stats(eigs_raw, 2048)
        st_cent = _spectrum_stats(eigs_cent, 2048)

        if l in REP_LAYERS or l % 5 == 0:
            layer_pooled_raw[str(l)] = {"layer_type": layer_types[l], **st_raw}
            layer_pooled_cent[str(l)] = {"layer_type": layer_types[l], **st_cent}

        # Per-prompt vs size-matched random subset on representative layers
        if l in REP_LAYERS:
            for pid in prompt_ids:
                xp = prompts[pid]["x"][l].to(device)
                st_p = _spectrum_stats(cov_eigs_from_X(xp, center=False), 2048)
                per_prompt_pr_list.append(st_p["pr"])
                # Size-matched random subset from pooled X_all
                ridx = torch.from_numpy(rng.choice(N_tot, size=xp.shape[0], replace=False)).to(device)
                st_r = _spectrum_stats(cov_eigs_from_X(X_all[ridx], center=False), 2048)
                rand_matched_prompt_pr_list.append(st_r["pr"])

        # Per-expert routed input covariance on representative layers
        if l in REP_LAYERS:
            l_ge20_pr, l_ge20_rand, l_ge50_pr, l_ge50_rand = [], [], [], []
            idx_np = idx_all.numpy()  # [N_tot, 8]
            for eid in range(256):
                tok_mask = np.any(idx_np == eid, axis=-1)
                n_e = int(tok_mask.sum())
                if n_e < 20:
                    continue
                xe = X_all[torch.from_numpy(np.where(tok_mask)[0]).to(device)]
                st_e = _spectrum_stats(cov_eigs_from_X(xe, center=False), 2048)
                # Size-matched random subset from same layer
                ridx = torch.from_numpy(rng.choice(N_tot, size=n_e, replace=False)).to(device)
                st_rnd = _spectrum_stats(cov_eigs_from_X(X_all[ridx], center=False), 2048)

                per_expert_ge20["pr"].append(st_e["pr"])
                per_expert_ge20["rand_pr"].append(st_rnd["pr"])
                per_expert_ge20["r90"].append(st_e["rank_for_energy"]["90pct"])
                per_expert_ge20["rand_r90"].append(st_rnd["rank_for_energy"]["90pct"])
                per_expert_ge20["r95"].append(st_e["rank_for_energy"]["95pct"])
                per_expert_ge20["rand_r95"].append(st_rnd["rank_for_energy"]["95pct"])
                per_expert_ge20["n_tok"].append(n_e)
                l_ge20_pr.append(st_e["pr"])
                l_ge20_rand.append(st_rnd["pr"])

                if n_e >= 50:
                    per_expert_ge50["pr"].append(st_e["pr"])
                    per_expert_ge50["rand_pr"].append(st_rnd["pr"])
                    per_expert_ge50["r90"].append(st_e["rank_for_energy"]["90pct"])
                    per_expert_ge50["rand_r90"].append(st_rnd["rank_for_energy"]["90pct"])
                    per_expert_ge50["r95"].append(st_e["rank_for_energy"]["95pct"])
                    per_expert_ge50["rand_r95"].append(st_rnd["rank_for_energy"]["95pct"])
                    per_expert_ge50["n_tok"].append(n_e)
                    l_ge50_pr.append(st_e["pr"])
                    l_ge50_rand.append(st_rnd["pr"])

            per_expert_by_layer[str(l)] = {
                "n_experts_ge20": len(l_ge20_pr),
                "ge20_pr_mean": round(float(np.mean(l_ge20_pr)), 2) if l_ge20_pr else None,
                "ge20_rand_pr_mean": round(float(np.mean(l_ge20_rand)), 2) if l_ge20_rand else None,
                "n_experts_ge50": len(l_ge50_pr),
                "ge50_pr_mean": round(float(np.mean(l_ge50_pr)), 2) if l_ge50_pr else None,
                "ge50_rand_pr_mean": round(float(np.mean(l_ge50_rand)), 2) if l_ge50_rand else None,
            }
        del X_all

    # Summary across all 40 layers (using the sampled + all layers)
    all40_pr_raw = []
    all40_r90_raw = []
    all40_r95_raw = []
    for l in range(num_layers):
        X_all = torch.cat([prompts[pid]["x"][l] for pid in prompt_ids], dim=0).to(device)
        st = _spectrum_stats(cov_eigs_from_X(X_all, center=False), 2048)
        all40_pr_raw.append(st["pr"])
        all40_r90_raw.append(st["rank_for_energy"]["90pct"])
        all40_r95_raw.append(st["rank_for_energy"]["95pct"])
        del X_all

    def _agg_bucket(b: dict[str, list]) -> dict[str, Any]:
        if not b["pr"]:
            return {"count": 0}
        return {
            "count": len(b["pr"]),
            "mean_n_tok": round(float(np.mean(b["n_tok"])), 1),
            "routed_pr_mean": round(float(np.mean(b["pr"])), 2),
            "size_matched_random_pr_mean": round(float(np.mean(b["rand_pr"])), 2),
            "pr_ratio_routed_vs_random": round(float(np.mean(b["pr"]) / max(np.mean(b["rand_pr"]), 1e-6)), 3),
            "routed_rank90_mean": round(float(np.mean(b["r90"])), 2),
            "random_rank90_mean": round(float(np.mean(b["rand_r90"])), 2),
            "routed_rank95_mean": round(float(np.mean(b["r95"])), 2),
            "random_rank95_mean": round(float(np.mean(b["rand_r95"])), 2),
        }

    return {
        "all_40L_pooled_summary": {
            "n_tokens_pooled": int(sum(prompts[pid]["seq_len"] for pid in prompt_ids)),
            "pr_raw_mean": round(float(np.mean(all40_pr_raw)), 2),
            "pr_raw_min": round(float(np.min(all40_pr_raw)), 2),
            "pr_raw_max": round(float(np.max(all40_pr_raw)), 2),
            "rank90_raw_mean": round(float(np.mean(all40_r90_raw)), 2),
            "rank95_raw_mean": round(float(np.mean(all40_r95_raw)), 2),
        },
        "per_prompt_vs_random_rep5L": {
            "per_prompt_pr_mean": round(float(np.mean(per_prompt_pr_list)), 2),
            "size_matched_random_pr_mean": round(float(np.mean(rand_matched_prompt_pr_list)), 2),
            "pr_ratio": round(float(np.mean(per_prompt_pr_list) / max(np.mean(rand_matched_prompt_pr_list), 1e-6)), 3),
        },
        "layer_pooled_raw_spectra": layer_pooled_raw,
        "layer_pooled_centered_spectra": layer_pooled_cent,
        "per_expert_routed_rep5L": {
            "hot_ge20": _agg_bucket(per_expert_ge20),
            "hot_ge50": _agg_bucket(per_expert_ge50),
            "by_layer": per_expert_by_layer,
        },
    }


@torch.inference_mode()
def analyze_layer_asvd_and_output_space(
    model_dir: Path,
    weight_map: dict[str, str],
    layer_idx: int,
    layer_type: str,
    acts_data: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Parts 2C, 2E, and Bonus low-rank gate predictor on one representative layer."""
    prompts = acts_data["prompts"]
    prompt_ids = list(prompts.keys())

    t0 = time.perf_counter()
    gu_name = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
    dn_name = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
    gu_u16, _ = load_tensor_raw_u16(model_dir, weight_map, gu_name)
    dn_u16, _ = load_tensor_raw_u16(model_dir, weight_map, dn_name)
    gu_all = torch.from_numpy(gu_u16).view(torch.bfloat16)  # CPU [256, 1024, 2048]
    dn_all = torch.from_numpy(dn_u16).view(torch.bfloat16)  # CPU [256, 2048, 512]

    # Collect train/test hidden states & routing for this layer
    X_train = torch.cat([prompts[p]["x"][layer_idx] for p in TRAIN_PROMPTS if p in prompts], dim=0).to(device)
    X_test = torch.cat([prompts[p]["x"][layer_idx] for p in TEST_PROMPTS if p in prompts], dim=0).to(device)
    idx_train = torch.cat([prompts[p]["top_k_idx"][layer_idx] for p in TRAIN_PROMPTS if p in prompts], dim=0).numpy()
    idx_test = torch.cat([prompts[p]["top_k_idx"][layer_idx] for p in TEST_PROMPTS if p in prompts], dim=0).numpy()

    X_all = torch.cat([prompts[p]["x"][layer_idx] for p in prompt_ids], dim=0).to(device)
    idx_all = torch.cat([prompts[p]["top_k_idx"][layer_idx] for p in prompt_ids], dim=0).numpy()

    # Build full-rank regularized layer-level whitening basis strictly from TRAIN prompts (OOS for TEST!)
    S_layer_train, S_layer_train_pinv = build_whitening_basis(X_train, shrink_alpha=0.05)

    # ================================================================
    # Part 2C: Activation-Aware SVD on Hot Experts (n_all >= 20, plus OOS test)
    # ================================================================
    # Pick up to 24 hottest experts in this layer (all with n_all >= 20, sorted by total tokens desc)
    counts_all = np.array([(idx_all == e).any(axis=-1).sum() for e in range(256)])
    counts_test = np.array([(idx_test == e).any(axis=-1).sum() for e in range(256)])
    hot_eids = [int(e) for e in np.argsort(counts_all)[::-1] if counts_all[e] >= 20][:24]

    # Accumulators: regime -> proj -> rank -> list of residual energies
    regimes = ["unweighted_svd", "diag_asvd_oos", "layer_asvd_oos", "expert_asvd_insample", "expert_asvd_oos_split"]
    proj_res = {reg: {p: {r: [] for r in RANKS} for p in ["gate", "up", "down"]} for reg in regimes}
    full_out_mse = {reg: {r: [] for r in RANKS} for reg in ["unweighted_svd", "diag_asvd_oos", "layer_asvd_oos", "expert_asvd_oos_split"]}
    full_out_cos = {reg: {r: [] for r in RANKS} for reg in ["unweighted_svd", "diag_asvd_oos", "layer_asvd_oos", "expert_asvd_oos_split"]}

    # Bonus: low-rank gate_proj sketch predicting active top-m neurons (m=64, 128)
    gate_sketch_ranks = [32, 64, 128]
    gate_sketch_stats = {
        mode: {gr: {m: {"recall": [], "cos": []} for m in [64, 128]} for gr in gate_sketch_ranks}
        for mode in ["unweighted_gate", "layer_asvd_gate"]
    }

    for eid in hot_eids:
        wg = gu_all[eid, :512, :].to(device)
        wu = gu_all[eid, 512:, :].to(device)
        wd = dn_all[eid].to(device)  # [2048, 512]

        tok_all = np.where((idx_all == eid).any(axis=-1))[0]
        xe_all = X_all[torch.from_numpy(tok_all).to(device)]
        n_all = xe_all.shape[0]

        # Exact SwiGLU intermediate h and output y on all routed tokens
        g_all = F.linear(xe_all, wg)
        u_all = F.linear(xe_all, wu)
        h_all = F.silu(g_all) * u_all
        y_all = F.linear(h_all, wd)

        # 1. Unweighted SVD evaluated on real routed inputs
        f_wg_unw = unweighted_factorize_bf16(wg, RANKS)
        f_wu_unw = unweighted_factorize_bf16(wu, RANKS)
        f_wd_unw = unweighted_factorize_bf16(wd, RANKS)

        res_g_u = _eval_linear_residual(wg, f_wg_unw, xe_all)
        res_u_u = _eval_linear_residual(wu, f_wu_unw, xe_all)
        res_d_u = _eval_linear_residual(wd, f_wd_unw, h_all)
        for r in RANKS:
            proj_res["unweighted_svd"]["gate"][r].append(res_g_u[r])
            proj_res["unweighted_svd"]["up"][r].append(res_u_u[r])
            proj_res["unweighted_svd"]["down"][r].append(res_d_u[r])

        # Full expert output MSE & cos for unweighted SVD
        y_all_f = y_all.float()
        y_denom = float(y_all_f.pow(2).sum().item())
        for r in RANKS:
            ag, bg = f_wg_unw[r]
            au, bu = f_wu_unw[r]
            ad, bd = f_wd_unw[r]
            gh = F.linear(F.linear(xe_all, bg), ag)
            uh = F.linear(F.linear(xe_all, bu), au)
            hh = F.silu(gh) * uh
            yh = F.linear(F.linear(hh, bd), ad).float()
            full_out_mse["unweighted_svd"][r].append(float((y_all_f - yh).pow(2).sum().item() / max(y_denom, 1e-20)))
            c = F.cosine_similarity(yh, y_all_f, dim=-1).mean().item()
            full_out_cos["unweighted_svd"][r].append(float(c))

        # 2. Out-of-sample Layer-Level ASVD (calibrated strictly on TRAIN_PROMPTS, evaluated on TEST_PROMPTS!)
        tok_test = np.where((idx_test == eid).any(axis=-1))[0]
        if len(tok_test) >= 8:
            xe_test = X_test[torch.from_numpy(tok_test).to(device)]
            g_te = F.linear(xe_test, wg)
            u_te = F.linear(xe_test, wu)
            h_te = F.silu(g_te) * u_te
            y_te_f = F.linear(h_te, wd).float()
            y_te_denom = float(y_te_f.pow(2).sum().item())

            # For down_proj, calibrate h covariance on TRAIN tokens routed to this expert (or all train tokens if few)
            tok_tr = np.where((idx_train == eid).any(axis=-1))[0]
            if len(tok_tr) >= 16:
                x_hcal = X_train[torch.from_numpy(tok_tr).to(device)]
            else:
                x_hcal = X_train[:256]
            h_cal = F.silu(F.linear(x_hcal, wg)) * F.linear(x_hcal, wu)
            S_h_tr, S_h_tr_pinv = build_whitening_basis(h_cal, shrink_alpha=0.05)

            # 2a. Diagonal ASVD OOS (S = diag(rms(x)))
            f_wg_da = diag_asvd_factorize_bf16(wg, X_train, RANKS)
            f_wu_da = diag_asvd_factorize_bf16(wu, X_train, RANKS)
            f_wd_da = diag_asvd_factorize_bf16(wd, h_cal, RANKS)
            res_g_da = _eval_linear_residual(wg, f_wg_da, xe_test)
            res_u_da = _eval_linear_residual(wu, f_wu_da, xe_test)
            res_d_da = _eval_linear_residual(wd, f_wd_da, h_te)
            for r in RANKS:
                proj_res["diag_asvd_oos"]["gate"][r].append(res_g_da[r])
                proj_res["diag_asvd_oos"]["up"][r].append(res_u_da[r])
                proj_res["diag_asvd_oos"]["down"][r].append(res_d_da[r])
                ag, bg = f_wg_da[r]
                au, bu = f_wu_da[r]
                ad, bd = f_wd_da[r]
                gh = F.linear(F.linear(xe_test, bg), ag)
                uh = F.linear(F.linear(xe_test, bu), au)
                yh = F.linear(F.linear(F.silu(gh) * uh, bd), ad).float()
                full_out_mse["diag_asvd_oos"][r].append(float((y_te_f - yh).pow(2).sum().item() / max(y_te_denom, 1e-20)))
                full_out_cos["diag_asvd_oos"][r].append(float(F.cosine_similarity(yh, y_te_f, dim=-1).mean().item()))

            # 2b. Full-rank Regularized Covariance Layer-ASVD OOS
            f_wg_la = activation_aware_factorize_bf16(wg, S_layer_train, S_layer_train_pinv, RANKS)
            f_wu_la = activation_aware_factorize_bf16(wu, S_layer_train, S_layer_train_pinv, RANKS)
            f_wd_la = activation_aware_factorize_bf16(wd, S_h_tr, S_h_tr_pinv, RANKS)

            res_g_la = _eval_linear_residual(wg, f_wg_la, xe_test)
            res_u_la = _eval_linear_residual(wu, f_wu_la, xe_test)
            res_d_la = _eval_linear_residual(wd, f_wd_la, h_te)
            for r in RANKS:
                proj_res["layer_asvd_oos"]["gate"][r].append(res_g_la[r])
                proj_res["layer_asvd_oos"]["up"][r].append(res_u_la[r])
                proj_res["layer_asvd_oos"]["down"][r].append(res_d_la[r])

                ag, bg = f_wg_la[r]
                au, bu = f_wu_la[r]
                ad, bd = f_wd_la[r]
                gh = F.linear(F.linear(xe_test, bg), ag)
                uh = F.linear(F.linear(xe_test, bu), au)
                yh = F.linear(F.linear(F.silu(gh) * uh, bd), ad).float()
                full_out_mse["layer_asvd_oos"][r].append(float((y_te_f - yh).pow(2).sum().item() / max(y_te_denom, 1e-20)))
                full_out_cos["layer_asvd_oos"][r].append(float(F.cosine_similarity(yh, y_te_f, dim=-1).mean().item()))

            # Bonus: Low-rank gate_proj sketch predicting active top-64 & top-128 neurons on xe_test!
            dn_norms = wd.float().norm(dim=0)
            up_norms = wu.float().norm(dim=-1)
            true_c = h_te.float().abs() * dn_norms.unsqueeze(0)
            true_ord = torch.argsort(true_c, dim=-1, descending=True)
            for mode, f_dict in [("unweighted_gate", f_wg_unw), ("layer_asvd_gate", f_wg_la)]:
                for gr in gate_sketch_ranks:
                    ag, bg = f_dict[gr]
                    g_approx = F.linear(F.linear(xe_test, bg), ag)
                    pred_score = F.silu(g_approx.float()).abs() * (up_norms * dn_norms).unsqueeze(0)
                    pred_ord = torch.argsort(pred_score, dim=-1, descending=True)
                    for m in [64, 128]:
                        t_mask = torch.zeros_like(true_c, dtype=torch.bool).scatter_(1, true_ord[:, :m], True)
                        p_mask = torch.zeros_like(true_c, dtype=torch.bool).scatter_(1, pred_ord[:, :m], True)
                        rec = ((t_mask & p_mask).sum(dim=-1).float() / float(m)).mean().item()
                        y_p = F.linear(h_te * p_mask.to(h_te.dtype), wd).float()
                        c_p = F.cosine_similarity(y_p, y_te_f, dim=-1).mean().item()
                        gate_sketch_stats[mode][gr][m]["recall"].append(float(rec))
                        gate_sketch_stats[mode][gr][m]["cos"].append(float(c_p))

        # 3. Per-Expert In-Sample ASVD (exact Eckart-Young lower bound on all routed tokens)
        S_ex, S_ex_pinv = build_whitening_basis(xe_all, shrink_alpha=1e-5)
        S_hx, S_hx_pinv = build_whitening_basis(h_all, shrink_alpha=1e-5)
        f_wg_in = activation_aware_factorize_bf16(wg, S_ex, S_ex_pinv, RANKS)
        f_wu_in = activation_aware_factorize_bf16(wu, S_ex, S_ex_pinv, RANKS)
        f_wd_in = activation_aware_factorize_bf16(wd, S_hx, S_hx_pinv, RANKS)
        res_g_in = _eval_linear_residual(wg, f_wg_in, xe_all)
        res_u_in = _eval_linear_residual(wu, f_wu_in, xe_all)
        res_d_in = _eval_linear_residual(wd, f_wd_in, h_all)
        for r in RANKS:
            proj_res["expert_asvd_insample"]["gate"][r].append(res_g_in[r])
            proj_res["expert_asvd_insample"]["up"][r].append(res_u_in[r])
            proj_res["expert_asvd_insample"]["down"][r].append(res_d_in[r])

        # 4. Per-Expert Out-of-Sample 50/50 Split (even vs odd routed tokens, for experts with n_all >= 40)
        if n_all >= 40:
            xe_cal = xe_all[0::2]
            xe_val = xe_all[1::2]
            h_cal2 = h_all[0::2]
            h_val2 = h_all[1::2]
            y_val2_f = y_all[1::2].float()
            y_val2_denom = float(y_val2_f.pow(2).sum().item())

            S_c, S_c_pinv = build_whitening_basis(xe_cal, shrink_alpha=0.10)
            S_hc, S_hc_pinv = build_whitening_basis(h_cal2, shrink_alpha=0.10)
            f_wg_sp = activation_aware_factorize_bf16(wg, S_c, S_c_pinv, RANKS)
            f_wu_sp = activation_aware_factorize_bf16(wu, S_c, S_c_pinv, RANKS)
            f_wd_sp = activation_aware_factorize_bf16(wd, S_hc, S_hc_pinv, RANKS)

            rg = _eval_linear_residual(wg, f_wg_sp, xe_val)
            ru = _eval_linear_residual(wu, f_wu_sp, xe_val)
            rd = _eval_linear_residual(wd, f_wd_sp, h_val2)
            for r in RANKS:
                proj_res["expert_asvd_oos_split"]["gate"][r].append(rg[r])
                proj_res["expert_asvd_oos_split"]["up"][r].append(ru[r])
                proj_res["expert_asvd_oos_split"]["down"][r].append(rd[r])
                ag, bg = f_wg_sp[r]
                au, bu = f_wu_sp[r]
                ad, bd = f_wd_sp[r]
                gh = F.linear(F.linear(xe_val, bg), ag)
                uh = F.linear(F.linear(xe_val, bu), au)
                yh = F.linear(F.linear(F.silu(gh) * uh, bd), ad).float()
                full_out_mse["expert_asvd_oos_split"][r].append(
                    float((y_val2_f - yh).pow(2).sum().item() / max(y_val2_denom, 1e-20))
                )
                full_out_cos["expert_asvd_oos_split"][r].append(
                    float(F.cosine_similarity(yh, y_val2_f, dim=-1).mean().item())
                )

    # ================================================================
    # Part 2E: Cross-Expert Output-Space Similarity (ALL 256 experts on SAME X!)
    # ================================================================
    # Test both (a) 128 diverse tokens strided across all 8 prompts and (b) 64 tokens from code_py_lru
    stride = max(1, X_all.shape[0] // 128)
    X_div = X_all[::stride][:128]  # [128, 2048]
    X_single = prompts["code_py_lru"]["x"][layer_idx][:64].to(device)  # [64, 2048]

    # Also find top co-occurring expert pairs in this layer from idx_all
    cooc = np.zeros((256, 256), dtype=np.int32)
    for row in idx_all:
        for a in range(8):
            for b in range(a + 1, 8):
                ea, eb = int(row[a]), int(row[b])
                if ea > eb:
                    ea, eb = eb, ea
                cooc[ea, eb] += 1
    iu = np.triu_indices(256, k=1)
    cooc_vals = cooc[iu]
    top_cooc_idx = np.argsort(cooc_vals)[::-1][:100]

    def _cross_expert_output_gram(X_probe: torch.Tensor) -> dict[str, Any]:
        T_p = X_probe.shape[0]
        # Compute f_i(X_probe) for all 256 experts: [256, T_p * 2048]
        # 256 * 128 * 2048 * 2 B = 128 MiB BF16 -> fits effortlessly on GPU!
        outs = torch.empty((256, T_p * 2048), dtype=torch.float32, device=device)
        for e in range(256):
            gu_e = gu_all[e].to(device)
            dn_e = dn_all[e].to(device)
            g_e, u_e = F.linear(X_probe, gu_e).chunk(2, dim=-1)
            y_e = F.linear(F.silu(g_e) * u_e, dn_e)
            outs[e] = y_e.float().reshape(-1)

        gram_raw = (outs @ outs.T).double()
        gram_raw = 0.5 * (gram_raw + gram_raw.T)
        mu = outs.mean(dim=0, keepdim=True)
        oc = outs - mu
        gram_cent = (oc @ oc.T).double()
        gram_cent = 0.5 * (gram_cent + gram_cent.T)

        eigs_raw = torch.linalg.eigvalsh(gram_raw).flip(0).clamp_min(0.0).cpu().numpy()
        eigs_cent = torch.linalg.eigvalsh(gram_cent).flip(0).clamp_min(0.0).cpu().numpy()
        tot_raw = float(eigs_raw.sum())
        tot_cent = float(eigs_cent.sum())

        # Pairwise cosine across all 32,640 pairs and top-100 co-occurring pairs
        norms = torch.diag(gram_raw).clamp_min(1e-20).sqrt()
        cos_mat = (gram_raw / torch.outer(norms, norms)).cpu().numpy()
        all_cos = cos_mat[iu]
        cooc_cos = all_cos[top_cooc_idx]

        raw_res = {str(r): round(max(0.0, 1.0 - float(eigs_raw[:r].sum()) / tot_raw), 5) for r in OUT_SPACE_RANKS}
        cent_res = {str(r): round(max(0.0, 1.0 - float(eigs_cent[:r].sum()) / tot_cent), 5) for r in OUT_SPACE_RANKS}

        def _er(eigs_a: np.ndarray) -> dict[str, float]:
            s = float(eigs_a.sum())
            p = eigs_a / max(s, 1e-30)
            pr = (s * s) / float((eigs_a * eigs_a).sum())
            pnz = p[p > 1e-15]
            return {"pr": round(pr, 2), "ent_rank": round(float(np.exp(-np.sum(pnz * np.log(pnz)))), 2)}

        del outs, oc
        return {
            "n_probe_tokens": T_p,
            "mean_sub_residual_frac": round(tot_cent / max(tot_raw, 1e-30), 5),
            "raw_residual_by_rank": raw_res,
            "centered_residual_by_rank": cent_res,
            "raw_eff_rank_of_256": _er(eigs_raw),
            "centered_eff_rank_of_255": _er(eigs_cent[:-1]),
            "pairwise_output_cos_all": {
                "mean": round(float(all_cos.mean()), 5),
                "p50": round(float(np.percentile(all_cos, 50)), 5),
                "p90": round(float(np.percentile(all_cos, 90)), 5),
                "p99": round(float(np.percentile(all_cos, 99)), 5),
                "max": round(float(all_cos.max()), 5),
            },
            "pairwise_output_cos_top100_cooccurring": {
                "mean": round(float(cooc_cos.mean()), 5),
                "p50": round(float(np.percentile(cooc_cos, 50)), 5),
                "p90": round(float(np.percentile(cooc_cos, 90)), 5),
                "max": round(float(cooc_cos.max()), 5),
            },
        }

    out_space_div = _cross_expert_output_gram(X_div)
    out_space_single = _cross_expert_output_gram(X_single)

    del gu_all, dn_all, gu_u16, dn_u16
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate layer ASVD stats
    def _mean_dict(d: dict[int, list[float]]) -> dict[str, float | None]:
        return {str(k): (round(float(np.mean(v)), 5) if v else None) for k, v in d.items()}

    asvd_summary = {
        "n_hot_experts_tested": len(hot_eids),
        "n_hot_experts_oos_layer": len(proj_res["layer_asvd_oos"]["gate"][RANKS[0]]),
        "n_hot_experts_oos_split": len(proj_res["expert_asvd_oos_split"]["gate"][RANKS[0]]),
        "residual_energy_by_regime": {
            reg: {p: _mean_dict(proj_res[reg][p]) for p in ["gate", "up", "down"]}
            for reg in regimes
        },
        "full_expert_output_mse": {reg: _mean_dict(full_out_mse[reg]) for reg in full_out_mse},
        "full_expert_output_cos": {reg: _mean_dict(full_out_cos[reg]) for reg in full_out_cos},
        "low_rank_gate_neuron_predictor": {
            mode: {
                str(gr): {
                    str(m): {
                        "recall": round(float(np.mean(gate_sketch_stats[mode][gr][m]["recall"])), 4)
                        if gate_sketch_stats[mode][gr][m]["recall"] else None,
                        "cos": round(float(np.mean(gate_sketch_stats[mode][gr][m]["cos"])), 4)
                        if gate_sketch_stats[mode][gr][m]["cos"] else None,
                    }
                    for m in [64, 128]
                }
                for gr in gate_sketch_ranks
            }
            for mode in gate_sketch_stats
        },
    }

    return {
        "layer_type": layer_type,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "asvd": asvd_summary,
        "cross_expert_output_space_diverse128": out_space_div,
        "cross_expert_output_space_single_prompt64": out_space_single,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--acts", type=Path, default=TRACES_DIR / "exp3_activations.pt")
    parser.add_argument("--layers", type=int, nargs="+", default=REP_LAYERS)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "exp3_goldmine2_offline.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    t_all = time.perf_counter()
    print(f"=== [Goldmine 2] Loading activations from {args.acts} ===")
    acts_data = torch.load(args.acts, map_location="cpu", weights_only=False)
    config = load_config(args.model_dir)
    index = load_index(args.model_dir)
    weight_map = index["weight_map"]
    layer_types = config["text_config"]["layer_types"]

    print("=== [Goldmine 2A/2B] Computing Input Covariance Effective Ranks (Layer, Prompt, Per-Expert) ===")
    cov_res = analyze_input_covariances(acts_data, device)
    print(
        f"  All-40L pooled input PR={cov_res['all_40L_pooled_summary']['pr_raw_mean']} / 2048 "
        f"(rank90={cov_res['all_40L_pooled_summary']['rank90_raw_mean']}, "
        f"rank95={cov_res['all_40L_pooled_summary']['rank95_raw_mean']})"
    )
    print(
        f"  Per-prompt PR={cov_res['per_prompt_vs_random_rep5L']['per_prompt_pr_mean']} vs "
        f"size-matched random={cov_res['per_prompt_vs_random_rep5L']['size_matched_random_pr_mean']} "
        f"(ratio={cov_res['per_prompt_vs_random_rep5L']['pr_ratio']})"
    )
    print(f"  Per-expert (>=20 tok): {cov_res['per_expert_routed_rep5L']['hot_ge20']}")
    print(f"  Per-expert (>=50 tok): {cov_res['per_expert_routed_rep5L']['hot_ge50']}")

    layer_results = {}
    for L in args.layers:
        print(f"\n=== [Goldmine 2C/2E] Layer L{L:02d} ({layer_types[L]}) ===")
        lres = analyze_layer_asvd_and_output_space(
            args.model_dir, weight_map, L, layer_types[L], acts_data, device
        )
        layer_results[str(L)] = lres
        asvd = lres["asvd"]
        os_d = lres["cross_expert_output_space_diverse128"]
        print(
            f"  Layer-ASVD OOS full-expert cos: "
            + ", ".join(f"r={r}:{asvd['full_expert_output_cos']['layer_asvd_oos'][str(r)]:.3f}" for r in [32, 64, 128, 256])
        )
        print(
            f"  Diag-ASVD  OOS full-expert cos: "
            + ", ".join(f"r={r}:{asvd['full_expert_output_cos']['diag_asvd_oos'][str(r)]:.3f}" for r in [32, 64, 128, 256])
        )
        print(
            f"  Unweighted SVD full-expert cos: "
            + ", ".join(f"r={r}:{asvd['full_expert_output_cos']['unweighted_svd'][str(r)]:.3f}" for r in [32, 64, 128, 256])
        )
        print(
            f"  Cross-Expert Output-Space (128 div tok): PR={os_d['raw_eff_rank_of_256']['pr']}/256, "
            f"mean-sub res={os_d['mean_sub_residual_frac']*100:.2f}%, "
            f"r=16 res={os_d['raw_residual_by_rank']['16']*100:.2f}%, r=64 res={os_d['raw_residual_by_rank']['64']*100:.2f}%, "
            f"cos p50={os_d['pairwise_output_cos_all']['p50']:+.4f} (cooc p50={os_d['pairwise_output_cos_top100_cooccurring']['p50']:+.4f})"
        )

    # Aggregate ASVD across the 5 representative layers
    def _agg_5L(path_fn):
        vals = [path_fn(layer_results[str(L)]) for L in args.layers]
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), 5) if vals else None

    agg_asvd = {
        "residual_energy_5L_mean": {
            reg: {
                p: {str(r): _agg_5L(lambda lr: lr["asvd"]["residual_energy_by_regime"][reg][p][str(r)]) for r in RANKS}
                for p in ["gate", "up", "down"]
            }
            for reg in ["unweighted_svd", "diag_asvd_oos", "layer_asvd_oos", "expert_asvd_insample", "expert_asvd_oos_split"]
        },
        "full_expert_output_mse_5L_mean": {
            reg: {str(r): _agg_5L(lambda lr: lr["asvd"]["full_expert_output_mse"][reg][str(r)]) for r in RANKS}
            for reg in ["unweighted_svd", "diag_asvd_oos", "layer_asvd_oos", "expert_asvd_oos_split"]
        },
        "full_expert_output_cos_5L_mean": {
            reg: {str(r): _agg_5L(lambda lr: lr["asvd"]["full_expert_output_cos"][reg][str(r)]) for r in RANKS}
            for reg in ["unweighted_svd", "diag_asvd_oos", "layer_asvd_oos", "expert_asvd_oos_split"]
        },
        "low_rank_gate_predictor_5L_mean": {
            mode: {
                str(gr): {
                    str(m): {
                        "recall": _agg_5L(lambda lr: lr["asvd"]["low_rank_gate_neuron_predictor"][mode][str(gr)][str(m)]["recall"]),
                        "cos": _agg_5L(lambda lr: lr["asvd"]["low_rank_gate_neuron_predictor"][mode][str(gr)][str(m)]["cos"]),
                    }
                    for m in [64, 128]
                }
                for gr in [32, 64, 128]
            }
            for mode in ["unweighted_gate", "layer_asvd_gate"]
        },
    }

    out = {
        "rep_layers": args.layers,
        "ranks": RANKS,
        "train_prompts": TRAIN_PROMPTS,
        "test_prompts": TEST_PROMPTS,
        "input_covariance_analysis": cov_res,
        "aggregate_asvd_5L": agg_asvd,
        "per_layer": layer_results,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Goldmine 2 offline results to {args.out} ({out['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
