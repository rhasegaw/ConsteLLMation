"""Experiment 3 — Unified BF16 Activation Collector & Goldmine 3 Offline SwiGLU Sparsity Analyzer.

Runs a single exact raw-BF16 teacher-forced pass over 8 diverse prompts (using exact
Exp 1a prompt + generated sequences, ~1,370 real tokens across all 40 layers):
  1. Records exact MoE input hidden states x_l ([T, 2048] BF16), top-8 router indices,
     and router weights across ALL 40 layers -> saves to traces/exp3_activations.pt
     (gitignored) for Goldmine 2 activation-aware rank analysis.
  2. Records exact baseline teacher-forced output logits for the 4 end-to-end eval prompts
     (code_py_lru, math_combinatorics, jp_sankin_kotai, pivot_jp_to_cuda) -> saves to
     traces/exp3_ref_logits.pt.
  3. Simultaneously measures Goldmine 3 across ALL 40 layers on every active (token, expert):
     - Exact per-token SwiGLU 512-neuron firing sparsity (vector L2 error, energy captured,
       cosine similarity at m in {16,32,48,64,96,128,160,192,256,320,384} + exact m for
       80/90/95/99% output energy).
     - Per-prompt Neuron Union ("Neuron-Level Constellation"): union size of top-32/64/128
       across hot experts (n>=10, n>=20, n>=40), union growth curve with activation count,
       and exact output quality of static oracle & causal prefill-only neuron row subsets!
     - Predictability of active neurons from gate_proj alone (raw |SiLU(gate)| and
       norm-weighted |SiLU(gate)| * ||w_up|| * ||w_down||) vs |up| * ||w_down||.

Strictly read-only access to D:\\Models\\Qwen4-35B-A3B, zero weight quantization.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_streaming import MODEL_DIR, Qwen4StreamingEngine, StreamingMoEExperts

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = REPO_ROOT / "traces"
REPORTS_DIR = REPO_ROOT / "reports"

COLLECT_PROMPTS = [
    "code_py_lru",
    "code_cuda_gemv",
    "math_trains",
    "math_combinatorics",
    "jp_sankin_kotai",
    "jp_recipe",
    "tech_hybrid_attn",
    "pivot_jp_to_cuda",
]

EVAL_4_PROMPTS = [
    "code_py_lru",
    "math_combinatorics",
    "jp_sankin_kotai",
    "pivot_jp_to_cuda",
]

TOKEN_M_LIST = [16, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384]
PRED_M_LIST = [32, 64, 128, 192, 256]
STATIC_M_LIST = [64, 128, 192, 256, 320, 384]


def find_exp1a_traces_dir(explicit: Path | None = None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.append(REPO_ROOT / "traces")
    candidates.append(REPO_ROOT.parent / "exp1-constellation" / "traces")
    for c in candidates:
        if (c / "exp1a_manifest.json").exists():
            return c
    raise FileNotFoundError(
        "Could not locate exp1a_manifest.json in traces/ or ../exp1-constellation/traces/. "
        "Pass --exp1a-traces-dir explicitly."
    )


class SparsityAccumulator:
    """Online exact accumulator for Goldmine 3 stats across all 40 layers and 8 prompts."""

    def __init__(self, layer_types: list[str]):
        self.layer_types = layer_types
        self.num_layers = len(layer_types)

        # Per-token sparsity accumulators per layer (sums + counts for exact means)
        # Keys: m -> [sum_rel_l2, sum_rel_sq, sum_cos, sum_energy_cap, count]
        self.layer_tok_stats = [
            {m: np.zeros(5, dtype=np.float64) for m in TOKEN_M_LIST}
            for _ in range(self.num_layers)
        ]
        self.domain_tok_stats: dict[str, dict[int, np.ndarray]] = {}

        # Exact m needed to reach 80/90/95/99% vector energy (interpolated/bracketed on TOKEN_M_LIST + 512)
        # Plus exact neuron-energy cumulative count (ignoring cross-terms) for comparison
        self.m_for_vec_energy_counts = {t: [] for t in [80, 90, 95, 99]}
        self.m_for_c2_energy_counts = {t: [] for t in [80, 90, 95, 99]}
        self.layer_m_for_90 = [[] for _ in range(self.num_layers)]
        self.layer_m_for_95 = [[] for _ in range(self.num_layers)]

        # Predictor stats: pred_name -> m -> [sum_recall, sum_rel_l2, sum_rel_sq, sum_cos, count]
        self.pred_names = ["gate_raw", "gate_normed", "up_normed"]
        self.pred_stats = {
            pname: {m: np.zeros(5, dtype=np.float64) for m in PRED_M_LIST}
            for pname in self.pred_names
        }
        # Over-fetch test: select top-2m with gate_normed vs oracle top-m
        self.gate_overfetch_stats = {
            (64, 128): np.zeros(4, dtype=np.float64),   # [sum_recall_of_true64, sum_rel_l2, sum_cos, count]
            (64, 192): np.zeros(4, dtype=np.float64),
            (128, 256): np.zeros(4, dtype=np.float64),
        }

        # Per-prompt hot-expert Neuron Union ("Neuron-Level Constellation") records
        self.union_records: list[dict[str, Any]] = []
        # Static oracle & causal prefill-only subset accumulators (only for experts with >=10 tokens)
        self.static_oracle_stats = {m: np.zeros(4, dtype=np.float64) for m in STATIC_M_LIST}  # [l2, sq, cos, cnt]
        self.static_causal_stats = {m: np.zeros(4, dtype=np.float64) for m in STATIC_M_LIST}

        # Union growth curve buckets: step k -> list of union sizes for top-64 and top-128
        self.growth_steps = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
        self.growth_top64: dict[int, list[int]] = {k: [] for k in self.growth_steps}
        self.growth_top128: dict[int, list[int]] = {k: [] for k in self.growth_steps}

        # Current prompt context
        self.cur_prompt_id = ""
        self.cur_domain = ""
        self.cur_prompt_len = 0

        # Saved activations for Goldmine 2 (populated per prompt)
        self.cur_layer_x: list[torch.Tensor | None] = [None] * self.num_layers
        self.cur_layer_topk_idx: list[torch.Tensor | None] = [None] * self.num_layers
        self.cur_layer_topk_w: list[torch.Tensor | None] = [None] * self.num_layers

    def start_prompt(self, prompt_id: str, domain: str, prompt_len: int):
        self.cur_prompt_id = prompt_id
        self.cur_domain = domain
        self.cur_prompt_len = prompt_len
        if domain not in self.domain_tok_stats:
            self.domain_tok_stats[domain] = {m: np.zeros(5, dtype=np.float64) for m in TOKEN_M_LIST}
        self.cur_layer_x = [None] * self.num_layers
        self.cur_layer_topk_idx = [None] * self.num_layers
        self.cur_layer_topk_w = [None] * self.num_layers

    @torch.inference_mode()
    def record_layer_inputs(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ):
        self.cur_layer_x[layer_idx] = hidden_states.detach().to("cpu", dtype=torch.bfloat16)
        self.cur_layer_topk_idx[layer_idx] = top_k_index.detach().to("cpu", dtype=torch.uint8)
        self.cur_layer_topk_w[layer_idx] = top_k_weights.detach().to("cpu", dtype=torch.float16)

    @torch.inference_mode()
    def analyze_expert_batch(
        self,
        layer_idx: int,
        eid: int,
        token_idx: torch.Tensor,
        gate: torch.Tensor,
        up: torch.Tensor,
        h: torch.Tensor,
        y_full: torch.Tensor,
        gu: torch.Tensor,
        dn: torch.Tensor,
    ):
        """Exact GPU analysis of one active expert across all tokens hitting it in this prompt."""
        n_tok = h.shape[0]
        if n_tok == 0:
            return

        h_f = h.float()             # [n_tok, 512]
        y_f = y_full.float()        # [n_tok, 2048]
        dn_f = dn.float()           # [2048, 512]
        y_norm_sq = y_f.pow(2).sum(dim=-1).clamp_min(1e-12)  # [n_tok]
        y_norm = y_norm_sq.sqrt()

        # Exact column norms of down_proj and row norms of up_proj
        dn_norms = dn_f.norm(dim=0)                # [512]
        up_norms = gu[512:].float().norm(dim=-1)   # [512]

        # True per-neuron output contribution norm: c_j = |h_j| * ||w_down[:, j]||_2
        contrib = h_f.abs() * dn_norms.unsqueeze(0)  # [n_tok, 512]
        order = torch.argsort(contrib, dim=-1, descending=True)  # [n_tok, 512]

        # 1. Exact per-token sparsity at all m in TOKEN_M_LIST in ONE batched matmul!
        # Build masked h of shape [K * n_tok, 512]
        K = len(TOKEN_M_LIST)
        # Ranks of each neuron j for each token: inv_order[t, j] in 0..511
        ranks = torch.empty_like(order)
        ar512 = torch.arange(512, device=h.device).unsqueeze(0).expand(n_tok, 512)
        ranks.scatter_(1, order, ar512)

        m_thresh = torch.tensor(TOKEN_M_LIST, device=h.device).view(K, 1, 1)  # [K, 1, 1]
        masks = (ranks.unsqueeze(0) < m_thresh).to(h.dtype)  # [K, n_tok, 512] BF16
        h_masked = (masks * h.unsqueeze(0)).reshape(K * n_tok, 512)
        y_masked = F.linear(h_masked, dn).float().view(K, n_tok, 2048)

        diff_sq = (y_masked - y_f.unsqueeze(0)).pow(2).sum(dim=-1)  # [K, n_tok]
        rel_sq = (diff_sq / y_norm_sq.unsqueeze(0)).clamp_min(0.0)
        rel_l2 = rel_sq.sqrt()
        ym_norm = y_masked.norm(dim=-1).clamp_min(1e-12)
        cos = ((y_masked * y_f.unsqueeze(0)).sum(dim=-1) / (ym_norm * y_norm.unsqueeze(0))).clamp(-1.0, 1.0)
        eng_cap = (1.0 - rel_sq).clamp(0.0, 1.0)

        rel_l2_sum = rel_l2.sum(dim=-1).cpu().numpy()
        rel_sq_sum = rel_sq.sum(dim=-1).cpu().numpy()
        cos_sum = cos.sum(dim=-1).cpu().numpy()
        eng_sum = eng_cap.sum(dim=-1).cpu().numpy()

        lt_dict = self.layer_tok_stats[layer_idx]
        dom_dict = self.domain_tok_stats[self.cur_domain]
        for ki, m in enumerate(TOKEN_M_LIST):
            vec = np.array([rel_l2_sum[ki], rel_sq_sum[ki], cos_sum[ki], eng_sum[ki], n_tok], dtype=np.float64)
            lt_dict[m] += vec
            dom_dict[m] += vec

        # Compute exact m needed for 80/90/95/99% vector energy (piecewise-linear between TOKEN_M_LIST & 512)
        # Also exact m for c_j^2 energy
        eng_np = eng_cap.cpu().numpy()  # [K, n_tok]
        ms_ext = np.array([0] + TOKEN_M_LIST + [512], dtype=np.float32)
        eng_ext = np.vstack([np.zeros((1, n_tok), dtype=np.float32), eng_np, np.ones((1, n_tok), dtype=np.float32)])
        # Vectorized linear interpolation per token
        for target_pct in [80, 90, 95, 99]:
            tgt = target_pct / 100.0
            # First index where eng_ext >= tgt
            ge = eng_ext >= tgt
            idx_hi = np.argmax(ge, axis=0)  # [n_tok]
            idx_lo = np.maximum(idx_hi - 1, 0)
            cols = np.arange(n_tok)
            e_lo = eng_ext[idx_lo, cols]
            e_hi = eng_ext[idx_hi, cols]
            m_lo = ms_ext[idx_lo]
            m_hi = ms_ext[idx_hi]
            frac = np.where(e_hi > e_lo + 1e-8, (tgt - e_lo) / np.maximum(e_hi - e_lo, 1e-8), 0.0)
            m_est = m_lo + frac * (m_hi - m_lo)
            # Store mean for this batch (weighted or subsample? store per-token float16 values on representative
            # or accumulate exact sum & count + subsample! Actually ~1.37k * 40 * 8 = 438k values -> float16 is only 0.8 MB!)
            self.m_for_vec_energy_counts[target_pct].append(m_est.astype(np.float16))
            if target_pct == 90:
                self.layer_m_for_90[layer_idx].append(m_est.astype(np.float16))
            elif target_pct == 95:
                self.layer_m_for_95[layer_idx].append(m_est.astype(np.float16))

        # c_j^2 cumulative energy count (exact 1..512 ignoring down_proj cross-terms)
        c2_sorted = contrib.gather(1, order).pow(2)
        c2_cum = c2_sorted.cumsum(dim=-1) / c2_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        for target_pct in [80, 90, 95, 99]:
            tgt = target_pct / 100.0
            m_c2 = (c2_cum < tgt).sum(dim=-1).cpu().numpy().astype(np.int16) + 1
            self.m_for_c2_energy_counts[target_pct].append(m_c2)

        del masks, h_masked, y_masked, diff_sq, rel_sq, rel_l2, ym_norm, cos, eng_cap

        # 2. Gate-only & Up-only Predictability (every active token-expert!)
        silu_gate = F.silu(gate.float()).abs()  # [n_tok, 512]
        pred_scores = {
            "gate_raw": silu_gate,
            "gate_normed": silu_gate * (up_norms * dn_norms).unsqueeze(0),
            "up_normed": up.float().abs() * dn_norms.unsqueeze(0),
        }
        Kp = len(PRED_M_LIST)
        pm_thresh = torch.tensor(PRED_M_LIST, device=h.device).view(Kp, 1, 1)

        for pname, pscore in pred_scores.items():
            p_ord = torch.argsort(pscore, dim=-1, descending=True)
            p_ranks = torch.empty_like(p_ord)
            p_ranks.scatter_(1, p_ord, ar512)
            p_masks = (p_ranks.unsqueeze(0) < pm_thresh)  # [Kp, n_tok, 512] bool
            t_masks = (ranks.unsqueeze(0) < pm_thresh)    # [Kp, n_tok, 512] bool

            # Recall = |Pred_TopM & True_TopM| / M
            inter = (p_masks & t_masks).sum(dim=-1).float()  # [Kp, n_tok]
            recall_sum = (inter / pm_thresh.squeeze(-1).float()).sum(dim=-1).cpu().numpy()

            # Actual output error using predicted mask
            ph_masked = (p_masks.to(h.dtype) * h.unsqueeze(0)).reshape(Kp * n_tok, 512)
            py_masked = F.linear(ph_masked, dn).float().view(Kp, n_tok, 2048)
            p_diff_sq = (py_masked - y_f.unsqueeze(0)).pow(2).sum(dim=-1)
            p_rel_sq = (p_diff_sq / y_norm_sq.unsqueeze(0)).clamp_min(0.0)
            p_rel_l2 = p_rel_sq.sqrt()
            py_norm = py_masked.norm(dim=-1).clamp_min(1e-12)
            p_cos = ((py_masked * y_f.unsqueeze(0)).sum(dim=-1) / (py_norm * y_norm.unsqueeze(0))).clamp(-1.0, 1.0)

            p_l2_sum = p_rel_l2.sum(dim=-1).cpu().numpy()
            p_sq_sum = p_rel_sq.sum(dim=-1).cpu().numpy()
            p_cos_sum = p_cos.sum(dim=-1).cpu().numpy()

            for ki, m in enumerate(PRED_M_LIST):
                self.pred_stats[pname][m] += np.array(
                    [recall_sum[ki], p_l2_sum[ki], p_sq_sum[ki], p_cos_sum[ki], n_tok], dtype=np.float64
                )

            if pname == "gate_normed":
                # Over-fetch check: predict top-M_fetch with gate_normed, check recall of true top-M_true
                for (m_true, m_fetch) in [(64, 128), (64, 192), (128, 256)]:
                    idx_t = PRED_M_LIST.index(m_true)
                    idx_f = PRED_M_LIST.index(m_fetch)
                    rec_ov = ((p_masks[idx_f] & t_masks[idx_t]).sum(dim=-1).float() / float(m_true)).sum().item()
                    self.gate_overfetch_stats[(m_true, m_fetch)] += np.array(
                        [rec_ov, p_l2_sum[idx_f], p_cos_sum[idx_f], n_tok], dtype=np.float64
                    )

            del p_masks, t_masks, ph_masked, py_masked

        # 3. Per-Prompt Neuron Union ("Neuron-Level Constellation") for hot experts (n_tok >= 10)
        if n_tok >= 10:
            tok_cpu = token_idx.detach().cpu().numpy()
            # Ensure chronological token order
            sort_t = np.argsort(tok_cpu)
            tok_sorted = tok_cpu[sort_t]
            ord_sorted = order[torch.from_numpy(sort_t).to(h.device)]

            # Union sizes across all activations in prompt
            u32 = int(torch.unique(ord_sorted[:, :32]).numel())
            u64 = int(torch.unique(ord_sorted[:, :64]).numel())
            u128 = int(torch.unique(ord_sorted[:, :128]).numel())

            # Separate generation-only union (tokens >= prompt_len)
            gen_mask_np = tok_sorted >= self.cur_prompt_len
            pre_mask_np = ~gen_mask_np
            n_gen_e = int(gen_mask_np.sum())
            n_pre_e = int(pre_mask_np.sum())
            u64_gen = int(torch.unique(ord_sorted[gen_mask_np, :64]).numel()) if n_gen_e >= 5 else -1
            u128_gen = int(torch.unique(ord_sorted[gen_mask_np, :128]).numel()) if n_gen_e >= 5 else -1

            self.union_records.append(
                {
                    "prompt_id": self.cur_prompt_id,
                    "domain": self.cur_domain,
                    "layer": layer_idx,
                    "expert": eid,
                    "n_tok": n_tok,
                    "n_pre": n_pre_e,
                    "n_gen": n_gen_e,
                    "union_top32": u32,
                    "union_top64": u64,
                    "union_top128": u128,
                    "union_top64_gen": u64_gen,
                    "union_top128_gen": u128_gen,
                }
            )

            # Union growth curve as activations accumulate
            ord_cpu = ord_sorted.cpu().numpy()
            for k in self.growth_steps:
                if n_tok >= k:
                    self.growth_top64[k].append(int(np.unique(ord_cpu[:k, :64]).size))
                    self.growth_top128[k].append(int(np.unique(ord_cpu[:k, :128]).size))

            # Static prompt-level fixed neuron subset (Oracle across whole prompt)
            Ks = len(STATIC_M_LIST)
            tot_e_per_neuron = contrib.pow(2).sum(dim=0)  # [512]
            ora_ord = torch.argsort(tot_e_per_neuron, descending=True)
            ora_ranks = torch.empty_like(ora_ord)
            ora_ranks.scatter_(0, ora_ord, torch.arange(512, device=h.device))
            sm_thresh = torch.tensor(STATIC_M_LIST, device=h.device).view(Ks, 1)
            s_masks = (ora_ranks.unsqueeze(0) < sm_thresh).to(h.dtype)  # [Ks, 512]
            # Evaluate [Ks, n_tok, 512]
            sh = (s_masks.unsqueeze(1) * h.unsqueeze(0)).reshape(Ks * n_tok, 512)
            sy = F.linear(sh, dn).float().view(Ks, n_tok, 2048)
            s_diff_sq = (sy - y_f.unsqueeze(0)).pow(2).sum(dim=-1)
            s_rel_sq = (s_diff_sq / y_norm_sq.unsqueeze(0)).clamp_min(0.0)
            s_rel_l2 = s_rel_sq.sqrt()
            sy_norm = sy.norm(dim=-1).clamp_min(1e-12)
            s_cos = ((sy * y_f.unsqueeze(0)).sum(dim=-1) / (sy_norm * y_norm.unsqueeze(0))).clamp(-1.0, 1.0)
            for ki, m in enumerate(STATIC_M_LIST):
                self.static_oracle_stats[m] += np.array(
                    [
                        s_rel_l2[ki].sum().item(),
                        s_rel_sq[ki].sum().item(),
                        s_cos[ki].sum().item(),
                        n_tok,
                    ],
                    dtype=np.float64,
                )
            del s_masks, sh, sy

            # Causal prefill-only static subset evaluated strictly on generation tokens
            if n_pre_e >= 3 and n_gen_e >= 3:
                pre_idx_t = torch.where(token_idx < self.cur_prompt_len)[0]
                gen_idx_t = torch.where(token_idx >= self.cur_prompt_len)[0]
                pre_e = contrib[pre_idx_t].pow(2).sum(dim=0)
                cau_ord = torch.argsort(pre_e, descending=True)
                cau_ranks = torch.empty_like(cau_ord)
                cau_ranks.scatter_(0, cau_ord, torch.arange(512, device=h.device))
                c_masks = (cau_ranks.unsqueeze(0) < sm_thresh).to(h.dtype)  # [Ks, 512]
                h_gen = h[gen_idx_t]
                y_gen = y_f[gen_idx_t]
                yg_nsq = y_norm_sq[gen_idx_t]
                yg_n = y_norm[gen_idx_t]
                ng = h_gen.shape[0]
                ch = (c_masks.unsqueeze(1) * h_gen.unsqueeze(0)).reshape(Ks * ng, 512)
                cy = F.linear(ch, dn).float().view(Ks, ng, 2048)
                c_diff_sq = (cy - y_gen.unsqueeze(0)).pow(2).sum(dim=-1)
                c_rel_sq = (c_diff_sq / yg_nsq.unsqueeze(0)).clamp_min(0.0)
                c_rel_l2 = c_rel_sq.sqrt()
                cy_norm = cy.norm(dim=-1).clamp_min(1e-12)
                c_cos = ((cy * y_gen.unsqueeze(0)).sum(dim=-1) / (cy_norm * yg_n.unsqueeze(0))).clamp(-1.0, 1.0)
                for ki, m in enumerate(STATIC_M_LIST):
                    self.static_causal_stats[m] += np.array(
                        [
                            c_rel_l2[ki].sum().item(),
                            c_rel_sq[ki].sum().item(),
                            c_cos[ki].sum().item(),
                            ng,
                        ],
                        dtype=np.float64,
                    )
                del c_masks, ch, cy

    def summarize(self) -> dict[str, Any]:
        # 1. Global per-token sparsity
        global_tok = {}
        for m in TOKEN_M_LIST:
            tot = sum(self.layer_tok_stats[l][m] for l in range(self.num_layers))
            cnt = max(tot[4], 1.0)
            global_tok[str(m)] = {
                "rel_l2_err_mean": round(float(tot[0] / cnt), 5),
                "rel_sq_err_mean": round(float(tot[1] / cnt), 5),
                "energy_captured_mean": round(float(tot[3] / cnt), 5),
                "cosine_sim_mean": round(float(tot[2] / cnt), 5),
                "n_token_experts": int(tot[4]),
            }

        # Depth & layer-type breakdown at m=64, 128, 256
        def _agg_layers(l_indices: list[int]) -> dict[str, Any]:
            out = {}
            for m in [32, 64, 128, 192, 256]:
                tot = np.zeros(5, dtype=np.float64)
                for l in l_indices:
                    tot += self.layer_tok_stats[l][m]
                cnt = max(tot[4], 1.0)
                out[str(m)] = {
                    "rel_l2_err": round(float(tot[0] / cnt), 5),
                    "energy_captured": round(float(tot[3] / cnt), 5),
                    "cosine_sim": round(float(tot[2] / cnt), 5),
                }
            return out

        lin_layers = [l for l, lt in enumerate(self.layer_types) if lt == "linear_attention"]
        full_layers = [l for l, lt in enumerate(self.layer_types) if lt != "linear_attention"]
        depth_breakdown = {
            "shallow_L0_9": _agg_layers(list(range(0, 10))),
            "mid_L10_29": _agg_layers(list(range(10, 30))),
            "deep_L30_39": _agg_layers(list(range(30, 40))),
            "linear_attention_30L": _agg_layers(lin_layers),
            "full_attention_10L": _agg_layers(full_layers),
        }

        domain_breakdown = {}
        for dom, dmap in self.domain_tok_stats.items():
            domain_breakdown[dom] = {}
            for m in [32, 64, 128, 256]:
                tot = dmap[m]
                cnt = max(tot[4], 1.0)
                domain_breakdown[dom][str(m)] = {
                    "rel_l2_err": round(float(tot[0] / cnt), 5),
                    "energy_captured": round(float(tot[3] / cnt), 5),
                    "cosine_sim": round(float(tot[2] / cnt), 5),
                }

        # Exact m needed for 80/90/95/99% energy
        m_needed_vec = {}
        m_needed_c2 = {}
        for t in [80, 90, 95, 99]:
            v = np.concatenate(self.m_for_vec_energy_counts[t]).astype(np.float32)
            c = np.concatenate(self.m_for_c2_energy_counts[t]).astype(np.float32)
            m_needed_vec[f"{t}pct"] = {
                "mean": round(float(v.mean()), 2),
                "p50": round(float(np.percentile(v, 50)), 2),
                "p90": round(float(np.percentile(v, 90)), 2),
            }
            m_needed_c2[f"{t}pct"] = {
                "mean": round(float(c.mean()), 2),
                "p50": round(float(np.percentile(c, 50)), 2),
                "p90": round(float(np.percentile(c, 90)), 2),
            }

        per_layer_m90_m95 = {}
        for l in range(self.num_layers):
            v90 = np.concatenate(self.layer_m_for_90[l]).astype(np.float32)
            v95 = np.concatenate(self.layer_m_for_95[l]).astype(np.float32)
            per_layer_m90_m95[str(l)] = {
                "layer_type": self.layer_types[l],
                "m_for_90pct_mean": round(float(v90.mean()), 1),
                "m_for_95pct_mean": round(float(v95.mean()), 1),
            }

        # 2. Predictability from gate_proj alone
        pred_summary = {}
        for pname in self.pred_names:
            pred_summary[pname] = {}
            for m in PRED_M_LIST:
                tot = self.pred_stats[pname][m]
                cnt = max(tot[4], 1.0)
                pred_summary[pname][str(m)] = {
                    "topm_recall": round(float(tot[0] / cnt), 5),
                    "rel_l2_err": round(float(tot[1] / cnt), 5),
                    "energy_captured": round(float(1.0 - tot[2] / cnt), 5),
                    "cosine_sim": round(float(tot[3] / cnt), 5),
                }

        overfetch_summary = {}
        for (mt, mf), tot in self.gate_overfetch_stats.items():
            cnt = max(tot[3], 1.0)
            overfetch_summary[f"pred_{mf}_for_true_{mt}"] = {
                "recall_of_true_topm": round(float(tot[0] / cnt), 5),
                "rel_l2_err": round(float(tot[1] / cnt), 5),
                "cosine_sim": round(float(tot[2] / cnt), 5),
            }

        # 3. Per-prompt Neuron Union ("Neuron-Level Constellation")
        def _union_bucket(min_tok: int) -> dict[str, Any]:
            recs = [r for r in self.union_records if r["n_tok"] >= min_tok]
            if not recs:
                return {"count": 0}
            return {
                "count": len(recs),
                "mean_n_tok": round(float(np.mean([r["n_tok"] for r in recs])), 1),
                "union_top32_mean": round(float(np.mean([r["union_top32"] for r in recs])), 1),
                "union_top32_p50": round(float(np.median([r["union_top32"] for r in recs])), 1),
                "union_top64_mean": round(float(np.mean([r["union_top64"] for r in recs])), 1),
                "union_top64_p50": round(float(np.median([r["union_top64"] for r in recs])), 1),
                "union_top128_mean": round(float(np.mean([r["union_top128"] for r in recs])), 1),
                "union_top128_p50": round(float(np.median([r["union_top128"] for r in recs])), 1),
                "frac_of_512_top64": round(float(np.mean([r["union_top64"] for r in recs]) / 512.0), 4),
                "frac_of_512_top128": round(float(np.mean([r["union_top128"] for r in recs]) / 512.0), 4),
            }

        gen_recs = [r for r in self.union_records if r["n_gen"] >= 10]
        gen_only_union = (
            {
                "count": len(gen_recs),
                "mean_n_gen": round(float(np.mean([r["n_gen"] for r in gen_recs])), 1),
                "union_top64_gen_mean": round(float(np.mean([r["union_top64_gen"] for r in gen_recs])), 1),
                "union_top128_gen_mean": round(float(np.mean([r["union_top128_gen"] for r in gen_recs])), 1),
                "frac_of_512_top64_gen": round(float(np.mean([r["union_top64_gen"] for r in gen_recs]) / 512.0), 4),
                "frac_of_512_top128_gen": round(float(np.mean([r["union_top128_gen"] for r in gen_recs]) / 512.0), 4),
            }
            if gen_recs
            else {"count": 0}
        )

        growth_curve = {}
        for k in self.growth_steps:
            if self.growth_top64[k]:
                growth_curve[str(k)] = {
                    "n_experts": len(self.growth_top64[k]),
                    "union_top64_mean": round(float(np.mean(self.growth_top64[k])), 1),
                    "union_top128_mean": round(float(np.mean(self.growth_top128[k])), 1),
                }

        static_oracle = {}
        static_causal = {}
        for m in STATIC_M_LIST:
            to = self.static_oracle_stats[m]
            co = max(to[3], 1.0)
            static_oracle[str(m)] = {
                "rel_l2_err": round(float(to[0] / co), 5),
                "energy_captured": round(float(1.0 - to[1] / co), 5),
                "cosine_sim": round(float(to[2] / co), 5),
                "n_token_experts": int(to[3]),
            }
            tc = self.static_causal_stats[m]
            cc = max(tc[3], 1.0)
            static_causal[str(m)] = {
                "rel_l2_err": round(float(tc[0] / cc), 5),
                "energy_captured": round(float(1.0 - tc[1] / cc), 5),
                "cosine_sim": round(float(tc[2] / cc), 5),
                "n_token_experts": int(tc[3]),
            }

        return {
            "per_token_sparsity_all40L": global_tok,
            "m_needed_for_vector_energy": m_needed_vec,
            "m_needed_for_c2_energy_no_crossterms": m_needed_c2,
            "depth_and_type_breakdown": depth_breakdown,
            "domain_breakdown": domain_breakdown,
            "per_layer_m90_m95": per_layer_m90_m95,
            "gate_predictability": pred_summary,
            "gate_overfetch": overfetch_summary,
            "per_prompt_neuron_union": {
                "hot_ge_10_tokens": _union_bucket(10),
                "hot_ge_20_tokens": _union_bucket(20),
                "hot_ge_40_tokens": _union_bucket(40),
                "gen_only_ge_10_tokens": gen_only_union,
                "union_growth_curve_by_activations": growth_curve,
                "static_oracle_prompt_subset": static_oracle,
                "static_causal_prefill_subset_on_gen": static_causal,
            },
        }


class InstrumentedStreamingExperts(StreamingMoEExperts):
    """Exact BF16 StreamingMoEExperts that also feeds SparsityAccumulator during forward."""

    def __init__(self, orig: StreamingMoEExperts, acc: SparsityAccumulator):
        super().__init__(orig.layer_idx, type("Cfg", (), {
            "num_experts": orig.num_experts,
            "hidden_size": orig.hidden_dim,
            "moe_intermediate_size": orig.intermediate_dim,
        })(), orig.store)
        self.acc = acc

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        self.acc.record_layer_inputs(self.layer_idx, hidden_states, top_k_index, top_k_weights)
        final_hidden_states = torch.zeros_like(hidden_states)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            hit_ids = [int(x.item()) for x in expert_hit[:, 0] if int(x.item()) < self.num_experts]

        if not hit_ids:
            return final_hidden_states

        chunk_size = 16
        for start in range(0, len(hit_ids), chunk_size):
            chunk_ids = hit_ids[start : start + chunk_size]
            weights_map = self.store.fetch_batch_for_layer(self.layer_idx, chunk_ids, cache_on_gpu=False)
            for eid in chunk_ids:
                top_k_pos, token_idx = torch.where(expert_mask[eid])
                current_state = hidden_states[token_idx]
                gu, dn = weights_map[eid]
                gate, up = F.linear(current_state, gu).chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                y = F.linear(h, dn)
                self.acc.analyze_expert_batch(self.layer_idx, eid, token_idx, gate, up, h, y, gu, dn)
                y_weighted = y * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, y_weighted.to(final_hidden_states.dtype))
            del weights_map

        return final_hidden_states


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--exp1a-traces-dir", type=Path, default=None)
    parser.add_argument("--prompts", type=str, nargs="+", default=COLLECT_PROMPTS)
    parser.add_argument("--out-json", type=Path, default=REPORTS_DIR / "exp3_goldmine3_offline.json")
    parser.add_argument("--out-acts", type=Path, default=TRACES_DIR / "exp3_activations.pt")
    parser.add_argument("--out-logits", type=Path, default=TRACES_DIR / "exp3_ref_logits.pt")
    args = parser.parse_args()

    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    exp1a_dir = find_exp1a_traces_dir(args.exp1a_traces_dir)
    with open(exp1a_dir / "exp1a_manifest.json", "r", encoding="utf-8") as f:
        manifest = {r["id"]: r for r in json.load(f)}

    # Keep RAM footprint safe (~4.5 GiB CPU cache, ~0.75 GiB GPU cache)
    engine = Qwen4StreamingEngine(
        model_dir=args.model_dir,
        gpu_cache_experts=128,
        cpu_cache_experts=768,
    )
    layer_types = list(engine.config.layer_types)
    acc = SparsityAccumulator(layer_types)
    for l in range(engine.config.num_hidden_layers):
        orig = engine.model.model.layers[l].mlp.experts
        engine.model.model.layers[l].mlp.experts = InstrumentedStreamingExperts(orig, acc)

    saved_prompts: dict[str, Any] = {}
    ref_logits_map: dict[str, Any] = {}
    t_all = time.perf_counter()

    try:
        for idx, pid in enumerate(args.prompts):
            rec = manifest[pid]
            npz = np.load(exp1a_dir / rec["npz_file"])
            prompt_ids = torch.tensor(npz["prompt_ids"], dtype=torch.long).unsqueeze(0)
            gen_ids = npz["generated_ids"].tolist()
            p_len = int(npz["prompt_len"])

            t0 = time.perf_counter()
            acc.start_prompt(pid, rec["domain"], p_len)
            logits, _ = engine.teacher_forced_logits(prompt_ids, gen_ids, record_traces=False)
            dt = time.perf_counter() - t0

            seq_len = p_len + len(gen_ids) - 1
            saved_prompts[pid] = {
                "domain": rec["domain"],
                "prompt_len": p_len,
                "gen_len": len(gen_ids),
                "seq_len": seq_len,
                "x": torch.stack(acc.cur_layer_x, dim=0),             # [40, T, 2048] BF16
                "top_k_idx": torch.stack(acc.cur_layer_topk_idx, dim=0),  # [40, T, 8] uint8
                "top_k_w": torch.stack(acc.cur_layer_topk_w, dim=0),      # [40, T, 8] fp16
            }
            if pid in EVAL_4_PROMPTS:
                ref_logits_map[pid] = {
                    "prompt_ids": prompt_ids[0].clone(),
                    "gen_ids": gen_ids,
                    "prompt_len": p_len,
                    "ref_logits": logits.to(torch.float32),  # [n_gen, vocab]
                }

            print(
                f"[{idx+1}/{len(args.prompts)}] {pid:20s} ({rec['domain']:9s}) | "
                f"T={seq_len:3d} (p={p_len:3d}, g={len(gen_ids):3d}) | {dt:.1f}s"
            )
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        engine.close()

    total_elapsed = round(time.perf_counter() - t_all, 2)
    # Save raw activations & ref logits FIRST so work is never lost
    torch.save(
        {
            "layer_types": layer_types,
            "prompts": saved_prompts,
        },
        args.out_acts,
    )
    torch.save(ref_logits_map, args.out_logits)
    print(f"Saved activations to {args.out_acts} and ref logits to {args.out_logits}")

    summary = acc.summarize()
    summary["prompts"] = args.prompts
    summary["total_tokens_collected"] = int(sum(v["seq_len"] for v in saved_prompts.values()))
    summary["total_elapsed_s"] = total_elapsed
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved activations to {args.out_acts}, ref logits to {args.out_logits}, Goldmine 3 offline stats to {args.out_json}")
    print(f"Total tokens={summary['total_tokens_collected']} in {total_elapsed:.1f}s")
    print("\n=== Per-Token SwiGLU Sparsity (40-Layer Mean) ===")
    for m in [16, 32, 64, 128, 192, 256]:
        s = summary["per_token_sparsity_all40L"][str(m)]
        print(
            f"  Top-{m:3d}/512 | EnergyCap={s['energy_captured_mean']*100:5.2f}% | "
            f"RelL2={s['rel_l2_err_mean']:.4f} | Cos={s['cosine_sim_mean']:.4f}"
        )
    print("\n=== Neurons Needed for Target Vector Energy ===")
    print(json.dumps(summary["m_needed_for_vector_energy"], indent=2))
    print("\n=== Gate-Only Predictability ===")
    for pname in ["gate_raw", "gate_normed", "up_normed"]:
        row = " | ".join(
            f"m={m}: rec={summary['gate_predictability'][pname][str(m)]['topm_recall']*100:.1f}%, cos={summary['gate_predictability'][pname][str(m)]['cosine_sim']:.3f}"
            for m in [64, 128, 256]
        )
        print(f"  {pname:12s}: {row}")
    print("\n=== Per-Prompt Neuron Union (Hot Experts >= 20 tokens) ===")
    print(json.dumps(summary["per_prompt_neuron_union"]["hot_ge_20_tokens"], indent=2))


if __name__ == "__main__":
    main()
