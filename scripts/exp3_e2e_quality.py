"""Experiment 3 — End-to-End Full-Model Quality & Autoregressive Evaluation (Goldmines 2 & 3).

Runs exact raw-BF16 full-model forward passes across ALL 40 layers of Qwen4-35B-A3B on
the 4 evaluation prompts (code_py_lru, math_combinatorics, jp_sankin_kotai, pivot_jp_to_cuda):

  1. Batched Teacher-Forced Exact KL / Top-1 / In-Top-5 (verifying slot-0 full baseline):
     - Goldmine 3 True-Contrib Top-m Neuron Pruning: m in {32, 64, 128, 192, 256} / 512
     - Goldmine 3 Gate-Only Predicted Top-m Pruning: m in {64, 128, 192, 256} / 512
     - Goldmine 3 Causal Prefill-Selected Static Neuron Subset: M in {128, 256} / 512
     - Goldmine 2 Out-of-Sample Layer-Level Activation-Aware SVD: r in {64, 128, 256} / 512
       (calibrated strictly on the 4 OTHER training prompts, zero data leakage!)
       + Unweighted SVD r=128 baseline for direct comparison.
  2. Real Autoregressive Greedy Generation (raw BF16) across all 4 prompts at key
     operating points so actual generated text quality can be audited side-by-side.

Strictly read-only access to D:\\Models\\Qwen4-35B-A3B, zero weight quantization.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp3_activation_rank import TRAIN_PROMPTS
from qwen4_streaming import MODEL_DIR, Qwen4StreamingEngine, StreamingMoEExperts

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = REPO_ROOT / "traces"
REPORTS_DIR = REPO_ROOT / "reports"

EVAL_4_PROMPTS = [
    "code_py_lru",
    "math_combinatorics",
    "jp_sankin_kotai",
    "pivot_jp_to_cuda",
]


def kl_and_agreement(ref_logits: torch.Tensor, var_logits: torch.Tensor) -> dict[str, float]:
    log_p = F.log_softmax(ref_logits, dim=-1)
    log_q = F.log_softmax(var_logits, dim=-1)
    p = log_p.exp()
    kl_t = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0).numpy()

    ref_top5 = torch.topk(ref_logits, 5, dim=-1).indices
    var_top5 = torch.topk(var_logits, 5, dim=-1).indices
    ref_top1 = ref_top5[:, 0]
    var_top1 = var_top5[:, 0]

    top1_match = float((ref_top1 == var_top1).float().mean().item())
    ref_in_top5 = float((var_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).float().mean().item())
    overlap = float(
        np.mean([len(set(ref_top5[i].tolist()) & set(var_top5[i].tolist())) / 5.0 for i in range(ref_logits.shape[0])])
    )
    return {
        "kl_mean": round(float(np.mean(kl_t)), 5),
        "kl_median": round(float(np.median(kl_t)), 5),
        "kl_p95": round(float(np.percentile(kl_t, 95)), 5),
        "top1_match": round(top1_match, 5),
        "ref_in_var_top5": round(ref_in_top5, 5),
        "top5_set_overlap": round(overlap, 5),
    }


def build_reg_cov(X_cal: torch.Tensor, shrink_alpha: float = 0.05) -> torch.Tensor:
    """Full-rank Ledoit-Wolf regularized covariance Sigma_reg [d, d] FP32 on GPU."""
    xf = X_cal.float()
    n, d = xf.shape
    cov = (xf.T @ xf).double() / max(n, 1)
    cov = 0.5 * (cov + cov.T)
    tr_mean = float(torch.trace(cov).item()) / max(d, 1)
    eye = torch.eye(d, dtype=torch.float64, device=X_cal.device)
    cov_reg = (1.0 - shrink_alpha) * cov + (shrink_alpha * tr_mean) * eye
    return cov_reg.float()


def parallel_cpu_eigh(batch_mats_gpu: torch.Tensor, executor: ThreadPoolExecutor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact symmetric eigendecomposition on [K, 512, 512] via 16-thread CPU pool (~43ms for K=16)."""
    device = batch_mats_gpu.device
    mats_cpu = batch_mats_gpu.detach().to("cpu", dtype=torch.float32)
    K = mats_cpu.shape[0]
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        outs = list(executor.map(lambda i: torch.linalg.eigh(mats_cpu[i]), range(K)))
    finally:
        torch.set_num_threads(prev_threads)
    vals = torch.stack([o[0] for o in outs], dim=0).to(device)
    vecs = torch.stack([o[1] for o in outs], dim=0).to(device)
    return vals, vecs


@dataclass
class VariantSpec:
    name: str
    kind: str  # "full", "true_topm", "gate_topm", "static_prefill", "layer_asvd", "unw_svd"
    param: int = 512


class PerturbedStreamingExperts(StreamingMoEExperts):
    """Multi-variant batched (or single-sequence) exact BF16 MoE expert execution."""

    def __init__(
        self,
        orig: StreamingMoEExperts,
        layer_asvd_ctx: dict[str, Any] | None = None,
        eigh_pool: ThreadPoolExecutor | None = None,
    ):
        super().__init__(
            orig.layer_idx,
            type(
                "Cfg",
                (),
                {
                    "num_experts": orig.num_experts,
                    "hidden_size": orig.hidden_dim,
                    "moe_intermediate_size": orig.intermediate_dim,
                },
            )(),
            orig.store,
        )
        self.variants: list[VariantSpec] = [VariantSpec("full", "full", 512)]
        self.seq_len: int = 1
        self.prompt_len: int = 0
        self.layer_asvd_ctx = layer_asvd_ctx  # {"cov_reg": [2048,2048], "X_train_sub": [256,2048]}
        self.eigh_pool = eigh_pool

    def _batch_compute_asvd(
        self,
        chunk_ids: list[int],
        weights_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
        asvd_ranks: list[int],
        unw_ranks: list[int],
    ) -> dict[int, dict[str, dict[int, tuple[torch.Tensor, ...]]]]:
        """Exact fast chunk-batched ASVD & unweighted SVD using exact 512x512 eigh identities."""
        assert self.layer_asvd_ctx is not None and self.eigh_pool is not None
        cov_reg = self.layer_asvd_ctx["cov_reg"]      # [2048, 2048] FP32
        X_tr = self.layer_asvd_ctx["X_train_sub"]     # [N_tr, 2048] BF16
        device = cov_reg.device
        K = len(chunk_ids)
        eye512 = torch.eye(512, dtype=torch.float32, device=device).unsqueeze(0)

        wgs = torch.stack([weights_map[e][0][:512, :].float() for e in chunk_ids], dim=0)  # [K, 512, 2048]
        wus = torch.stack([weights_map[e][0][512:, :].float() for e in chunk_ids], dim=0)  # [K, 512, 2048]
        wds = torch.stack([weights_map[e][1].float() for e in chunk_ids], dim=0)           # [K, 2048, 512]

        out: dict[int, dict[str, dict[int, tuple[torch.Tensor, ...]]]] = {
            e: {"layer_asvd": {}, "unw_svd": {}} for e in chunk_ids
        }

        if asvd_ranks:
            # 1. Exact Gate & Up ASVD: G = W @ cov_reg @ W^T ([K, 512, 512])
            #    W_hat_r = U_r @ (U_r^T @ W)  (exact identity: S_inv cancels!)
            gg = torch.bmm(wgs @ cov_reg, wgs.transpose(1, 2))
            gg = 0.5 * (gg + gg.transpose(1, 2))
            gu_m = torch.bmm(wus @ cov_reg, wus.transpose(1, 2))
            gu_m = 0.5 * (gu_m + gu_m.transpose(1, 2))

            _, Ug = parallel_cpu_eigh(gg, self.eigh_pool)    # [K, 512, 512] ascending
            _, Uu = parallel_cpu_eigh(gu_m, self.eigh_pool)

            # 2. Exact Down ASVD: calibrate Sigma_{h,reg} on X_tr ([K, 512, 512])
            X_tr_f = X_tr.float()  # [N_tr, 2048]
            # [K, N_tr, 512]
            g_tr = torch.matmul(X_tr_f.unsqueeze(0), wgs.transpose(1, 2))
            u_tr = torch.matmul(X_tr_f.unsqueeze(0), wus.transpose(1, 2))
            h_tr = F.silu(g_tr) * u_tr
            cov_h = torch.bmm(h_tr.transpose(1, 2), h_tr) / float(X_tr_f.shape[0])
            cov_h = 0.5 * (cov_h + cov_h.transpose(1, 2))
            tr_h = cov_h.diagonal(dim1=1, dim2=2).mean(dim=-1).clamp_min(1e-12)  # [K]
            cov_h_reg = 0.95 * cov_h + (0.05 * tr_h).view(K, 1, 1) * eye512

            eh, Qh = parallel_cpu_eigh(cov_h_reg, self.eigh_pool)
            eh_sqrt = eh.clamp_min(1e-12).sqrt()
            Sh = Qh * eh_sqrt.unsqueeze(1)                    # [K, 512, 512]
            Sh_inv = (1.0 / eh_sqrt).unsqueeze(2) * Qh.transpose(1, 2)

            # M^T M = Sh^T (Wd^T Wd) Sh ([K, 512, 512])
            wd_gram = torch.bmm(wds.transpose(1, 2), wds)
            gd = torch.bmm(Sh.transpose(1, 2), torch.bmm(wd_gram, Sh))
            gd = 0.5 * (gd + gd.transpose(1, 2))
            _, Vd = parallel_cpu_eigh(gd, self.eigh_pool)     # [K, 512, 512] ascending

            # Precompute Wd @ Sh ([K, 2048, 512])
            wd_Sh = torch.bmm(wds, Sh)

            for r in asvd_ranks:
                ug_r = Ug[:, :, -r:]                           # [K, 512, r]
                bg_r = torch.bmm(ug_r.transpose(1, 2), wgs)    # [K, r, 2048]
                uu_r = Uu[:, :, -r:]
                bu_r = torch.bmm(uu_r.transpose(1, 2), wus)
                vd_r = Vd[:, :, -r:]                           # [K, 512, r]
                ad_r = torch.bmm(wd_Sh, vd_r)                  # [K, 2048, r]
                bd_r = torch.bmm(vd_r.transpose(1, 2), Sh_inv) # [K, r, 512]

                # Balance norms symmetrically between A and B for clean BF16 range
                for ki, eid in enumerate(chunk_ids):
                    out[eid]["layer_asvd"][r] = (
                        ug_r[ki].to(torch.bfloat16),
                        bg_r[ki].to(torch.bfloat16),
                        uu_r[ki].to(torch.bfloat16),
                        bu_r[ki].to(torch.bfloat16),
                        ad_r[ki].to(torch.bfloat16),
                        bd_r[ki].to(torch.bfloat16),
                    )

        if unw_ranks:
            gg_u = torch.bmm(wgs, wgs.transpose(1, 2))
            gu_u = torch.bmm(wus, wus.transpose(1, 2))
            gd_u = torch.bmm(wds.transpose(1, 2), wds)
            _, Ug0 = parallel_cpu_eigh(0.5 * (gg_u + gg_u.transpose(1, 2)), self.eigh_pool)
            _, Uu0 = parallel_cpu_eigh(0.5 * (gu_u + gu_u.transpose(1, 2)), self.eigh_pool)
            _, Vd0 = parallel_cpu_eigh(0.5 * (gd_u + gd_u.transpose(1, 2)), self.eigh_pool)

            for r in unw_ranks:
                ug_r = Ug0[:, :, -r:]
                bg_r = torch.bmm(ug_r.transpose(1, 2), wgs)
                uu_r = Uu0[:, :, -r:]
                bu_r = torch.bmm(uu_r.transpose(1, 2), wus)
                vd_r = Vd0[:, :, -r:]
                ad_r = torch.bmm(wds, vd_r)
                bd_r = vd_r.transpose(1, 2)
                for ki, eid in enumerate(chunk_ids):
                    out[eid]["unw_svd"][r] = (
                        ug_r[ki].to(torch.bfloat16),
                        bg_r[ki].to(torch.bfloat16),
                        uu_r[ki].to(torch.bfloat16),
                        bu_r[ki].to(torch.bfloat16),
                        ad_r[ki].to(torch.bfloat16),
                        bd_r[ki].to(torch.bfloat16),
                    )

        return out

    def _apply_variant_swiglu(
        self,
        v: VariantSpec,
        x: torch.Tensor,
        seq_pos: torch.Tensor,
        gu: torch.Tensor,
        dn: torch.Tensor,
        svd_entry: dict[str, dict[int, tuple[torch.Tensor, ...]]] | None,
    ) -> torch.Tensor:
        if v.kind == "full":
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            return F.linear(self.act_fn(gate) * up, dn)

        if v.kind == "true_topm":
            m = v.param
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            dn_norms = dn.float().norm(dim=0)
            score = h.float().abs() * dn_norms.unsqueeze(0)
            top_idx = torch.topk(score, k=m, dim=-1).indices
            mask = torch.zeros_like(h, dtype=torch.bool).scatter_(1, top_idx, True)
            return F.linear(h * mask.to(h.dtype), dn)

        if v.kind == "gate_topm":
            m = v.param
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            dn_norms = dn.float().norm(dim=0)
            up_norms = gu[512:].float().norm(dim=-1)
            score = self.act_fn(gate.float()).abs() * (up_norms * dn_norms).unsqueeze(0)
            top_idx = torch.topk(score, k=m, dim=-1).indices
            mask = torch.zeros_like(gate, dtype=torch.bool).scatter_(1, top_idx, True)
            h = (self.act_fn(gate) * up) * mask.to(gate.dtype)
            return F.linear(h, dn)

        if v.kind == "static_prefill":
            m = v.param
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            pre_mask = seq_pos < self.prompt_len
            gen_mask = ~pre_mask
            if pre_mask.any() and gen_mask.any():
                dn_norms = dn.float().norm(dim=0)
                pre_c2 = (h[pre_mask].float().abs() * dn_norms.unsqueeze(0)).pow(2).sum(dim=0)
                top_idx = torch.topk(pre_c2, k=m).indices
                row_mask = torch.zeros(512, device=x.device, dtype=h.dtype)
                row_mask[top_idx] = 1.0
                h = h.clone()
                h[gen_mask] = h[gen_mask] * row_mask.unsqueeze(0)
            return F.linear(h, dn)

        if v.kind in ("layer_asvd", "unw_svd"):
            assert svd_entry is not None
            ag, bg, au, bu, ad, bd = svd_entry[v.kind][v.param]
            gh = F.linear(F.linear(x, bg), ag)
            uh = F.linear(F.linear(x, bu), au)
            hh = self.act_fn(gh) * uh
            return F.linear(F.linear(hh, bd), ad)

        raise ValueError(f"Unknown variant kind: {v.kind}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        n_flat = hidden_states.shape[0]
        n_vars = len(self.variants)
        T = self.seq_len if n_vars > 1 else n_flat

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            hit_ids = [int(x.item()) for x in expert_hit[:, 0] if int(x.item()) < self.num_experts]

        if not hit_ids:
            return final_hidden_states

        asvd_ranks = sorted({v.param for v in self.variants if v.kind == "layer_asvd"})
        unw_ranks = sorted({v.param for v in self.variants if v.kind == "unw_svd"})
        need_svd = bool(asvd_ranks or unw_ranks)
        cache_gpu = (n_vars == 1 and n_flat == 1 and len(hit_ids) <= 16)

        chunk_size = 16
        for start in range(0, len(hit_ids), chunk_size):
            chunk_ids = hit_ids[start : start + chunk_size]
            weights_map = self.store.fetch_batch_for_layer(self.layer_idx, chunk_ids, cache_on_gpu=cache_gpu)
            svd_chunk = (
                self._batch_compute_asvd(chunk_ids, weights_map, asvd_ranks, unw_ranks) if need_svd else None
            )

            for eid in chunk_ids:
                top_k_pos, token_idx = torch.where(expert_mask[eid])
                gu, dn = weights_map[eid]
                svd_entry = svd_chunk[eid] if svd_chunk is not None else None

                if n_vars == 1:
                    x_e = hidden_states[token_idx]
                    y_e = self._apply_variant_swiglu(self.variants[0], x_e, token_idx, gu, dn, svd_entry)
                    y_e = y_e * top_k_weights[token_idx, top_k_pos, None]
                    final_hidden_states.index_add_(0, token_idx, y_e.to(final_hidden_states.dtype))
                else:
                    var_ids = token_idx // T
                    pos_ids = token_idx % T
                    for vi, v in enumerate(self.variants):
                        vmask = var_ids == vi
                        if not vmask.any():
                            continue
                        sub_tok = token_idx[vmask]
                        sub_kpos = top_k_pos[vmask]
                        sub_pos = pos_ids[vmask]
                        x_v = hidden_states[sub_tok]
                        y_v = self._apply_variant_swiglu(v, x_v, sub_pos, gu, dn, svd_entry)
                        y_v = y_v * top_k_weights[sub_tok, sub_kpos, None]
                        final_hidden_states.index_add_(0, sub_tok, y_v.to(final_hidden_states.dtype))
            del weights_map, svd_chunk

        return final_hidden_states


@torch.inference_mode()
def run_batched_teacher_forced(
    engine: Qwen4StreamingEngine,
    perturbed_layers: list[PerturbedStreamingExperts],
    prompt_ids: torch.Tensor,
    gen_ids: list[int],
    prompt_len: int,
    variants: list[VariantSpec],
) -> dict[str, torch.Tensor]:
    if len(gen_ids) > 1:
        seq = torch.cat(
            [prompt_ids.unsqueeze(0).to(engine.device), torch.tensor([gen_ids[:-1]], dtype=torch.long, device=engine.device)],
            dim=1,
        )
    else:
        seq = prompt_ids.unsqueeze(0).to(engine.device)

    B = len(variants)
    T = int(seq.shape[1])
    n_gen = len(gen_ids)

    for pl in perturbed_layers:
        pl.variants = variants
        pl.seq_len = T
        pl.prompt_len = prompt_len

    engine.control.reset_traces()
    engine.control.record = False
    seq_b = seq.expand(B, T).contiguous()
    out = engine.model(input_ids=seq_b, cache=None, use_cache=False, logits_to_keep=n_gen)
    torch.cuda.synchronize()
    logits_b = out.logits.float().cpu()
    return {v.name: logits_b[i] for i, v in enumerate(variants)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--acts", type=Path, default=TRACES_DIR / "exp3_activations.pt")
    parser.add_argument("--ref-logits", type=Path, default=TRACES_DIR / "exp3_ref_logits.pt")
    parser.add_argument("--max-ar-tokens", type=int, default=64)
    parser.add_argument("--skip-tf", action="store_true")
    parser.add_argument("--skip-ar", action="store_true")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "exp3_e2e_quality.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    print(f"Loading activations from {args.acts} and ref logits from {args.ref_logits}...")
    acts_data = torch.load(args.acts, map_location="cpu", weights_only=False)
    ref_map = torch.load(args.ref_logits, map_location="cpu", weights_only=False)

    engine = Qwen4StreamingEngine(
        model_dir=args.model_dir,
        gpu_cache_experts=220,
        cpu_cache_experts=768,
    )
    eigh_pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="asvd_eigh")

    print("Precomputing out-of-sample regularized layer covariances (40 layers, strictly from TRAIN_PROMPTS)...")
    prompts_acts = acts_data["prompts"]
    perturbed_layers: list[PerturbedStreamingExperts] = []
    for l in range(engine.config.num_hidden_layers):
        X_tr = torch.cat([prompts_acts[p]["x"][l] for p in TRAIN_PROMPTS if p in prompts_acts], dim=0).to(engine.device)
        cov_reg = build_reg_cov(X_tr, shrink_alpha=0.05)
        stride = max(1, X_tr.shape[0] // 256)
        X_tr_sub = X_tr[::stride][:256].contiguous()
        ctx = {"cov_reg": cov_reg, "X_train_sub": X_tr_sub}
        orig = engine.model.model.layers[l].mlp.experts
        pl = PerturbedStreamingExperts(orig, layer_asvd_ctx=ctx, eigh_pool=eigh_pool)
        engine.model.model.layers[l].mlp.experts = pl
        perturbed_layers.append(pl)
        del X_tr
    del acts_data, prompts_acts
    gc.collect()
    torch.cuda.empty_cache()

    batch_groups: list[list[VariantSpec]] = [
        [
            VariantSpec("full_batch_check", "full", 512),
            VariantSpec("true_top32", "true_topm", 32),
            VariantSpec("true_top64", "true_topm", 64),
            VariantSpec("true_top128", "true_topm", 128),
            VariantSpec("true_top192", "true_topm", 192),
            VariantSpec("true_top256", "true_topm", 256),
        ],
        [
            VariantSpec("gate_top64", "gate_topm", 64),
            VariantSpec("gate_top128", "gate_topm", 128),
            VariantSpec("gate_top192", "gate_topm", 192),
            VariantSpec("gate_top256", "gate_topm", 256),
            VariantSpec("static_prefill_128", "static_prefill", 128),
            VariantSpec("static_prefill_256", "static_prefill", 256),
        ],
        [
            VariantSpec("asvd_r64", "layer_asvd", 64),
            VariantSpec("asvd_r128", "layer_asvd", 128),
            VariantSpec("asvd_r256", "layer_asvd", 256),
            VariantSpec("unw_svd_r128", "unw_svd", 128),
        ],
    ]

    # Load existing partial results if resuming with --skip-tf
    tf_results: dict[str, dict[str, Any]] = {}
    ar_results: dict[str, dict[str, Any]] = {}
    if args.skip_tf and args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        tf_results = prev.get("per_prompt_teacher_forced", {})

    try:
        if not args.skip_tf:
            for pid in EVAL_4_PROMPTS:
                print(f"\n=== [E2E Teacher-Forced] {pid} ===")
                info = ref_map[pid]
                prompt_ids = info["prompt_ids"]
                gen_ids = info["gen_ids"]
                p_len = info["prompt_len"]
                ref_logits = info["ref_logits"]
                tf_results[pid] = {"prompt_len": p_len, "gen_len": len(gen_ids), "configs": {}}

                for gi, grp in enumerate(batch_groups):
                    t0 = time.perf_counter()
                    logits_map = run_batched_teacher_forced(
                        engine, perturbed_layers, prompt_ids, gen_ids, p_len, grp
                    )
                    dt = time.perf_counter() - t0
                    for v in grp:
                        m = kl_and_agreement(ref_logits, logits_map[v.name])
                        if v.name == "full_batch_check":
                            m["max_abs_logit_diff_vs_b1"] = round(
                                float((ref_logits - logits_map[v.name]).abs().max().item()), 5
                            )
                        tf_results[pid]["configs"][v.name] = m
                        print(
                            f"  {v.name:20s} | KL={m['kl_mean']:.4f} (med={m['kl_median']:.4f}) | "
                            f"Top1={m['top1_match']*100:5.1f}% | InTop5={m['ref_in_var_top5']*100:5.1f}%"
                        )
                    print(f"  [Batch {gi+1}/{len(batch_groups)} ({len(grp)} variants) done in {dt:.1f}s]")
                    del logits_map
                    gc.collect()
                    torch.cuda.empty_cache()

        if not args.skip_ar:
            # Free ASVD GPU buffers before AR decoding so GPU L1 cache has max headroom
            for pl in perturbed_layers:
                pl.layer_asvd_ctx = None
            gc.collect()
            torch.cuda.empty_cache()

            ar_variants = [
                VariantSpec("true_top64", "true_topm", 64),
                VariantSpec("true_top128", "true_topm", 128),
                VariantSpec("gate_top128", "gate_topm", 128),
                VariantSpec("gate_top192", "gate_topm", 192),
            ]
            for pid in EVAL_4_PROMPTS:
                print(f"\n=== [E2E Autoregressive Gen ({args.max_ar_tokens} tok)] {pid} ===")
                info = ref_map[pid]
                prompt_ids = info["prompt_ids"].unsqueeze(0)
                base_text = engine.tokenizer.decode(info["gen_ids"][: args.max_ar_tokens])
                ar_results[pid] = {
                    "baseline_full_first_N": base_text,
                    "variants": {},
                }
                for v in ar_variants:
                    for pl in perturbed_layers:
                        pl.variants = [v]
                        pl.seq_len = 1
                        pl.prompt_len = info["prompt_len"]
                    res = engine.generate_greedy(
                        prompt_ids,
                        max_new_tokens=args.max_ar_tokens,
                        record_traces=False,
                        return_logits=False,
                    )
                    ar_results[pid]["variants"][v.name] = {
                        "gen_len": len(res["generated_ids"]),
                        "decode_tok_s": round(res["decode_tok_s"], 2),
                        "generated_text": res["generated_text"],
                    }
                    prev = res["generated_text"].replace("\n", " ")[:120]
                    print(f"  {v.name:14s} | {len(res['generated_ids']):2d} tok ({res['decode_tok_s']:.2f} t/s) | {prev}")

    finally:
        eigh_pool.shutdown(wait=True)
        engine.close()

    agg_tf = {}
    if tf_results and EVAL_4_PROMPTS[0] in tf_results:
        all_cfg_names = list(tf_results[EVAL_4_PROMPTS[0]]["configs"].keys())
        for cname in all_cfg_names:
            vals = [tf_results[pid]["configs"][cname] for pid in EVAL_4_PROMPTS if pid in tf_results]
            agg_tf[cname] = {
                "kl_mean": round(float(np.mean([v["kl_mean"] for v in vals])), 5),
                "kl_median": round(float(np.mean([v["kl_median"] for v in vals])), 5),
                "kl_p95": round(float(np.mean([v["kl_p95"] for v in vals])), 5),
                "top1_match": round(float(np.mean([v["top1_match"] for v in vals])), 5),
                "ref_in_var_top5": round(float(np.mean([v["ref_in_var_top5"] for v in vals])), 5),
                "top5_set_overlap": round(float(np.mean([v["top5_set_overlap"] for v in vals])), 5),
            }

    out = {
        "eval_prompts": EVAL_4_PROMPTS,
        "aggregate_teacher_forced": agg_tf,
        "per_prompt_teacher_forced": tf_results,
        "autoregressive_samples": ar_results,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E2E quality results to {args.out} ({out['total_elapsed_s']:.1f}s)")
    if agg_tf:
        print("\n=== Aggregate 4-Prompt Teacher-Forced Summary ===")
        for cname, s in agg_tf.items():
            print(
                f"  {cname:20s} | KL={s['kl_mean']:.4f} (med={s['kl_median']:.4f}) | "
                f"Top1={s['top1_match']*100:5.1f}% | InTop5={s['ref_in_var_top5']*100:5.1f}%"
            )


if __name__ == "__main__":
    main()
