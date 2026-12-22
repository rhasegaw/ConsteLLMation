"""Experiment 1b: Constellation-Restricted Quality, Top-k Truncation,
Side-by-Side Autoregressive Generation, and 40 MB Router Coverage Monitor ROC-AUC.

100% raw unquantized BF16 (zero quantization).
Reads Exp 1a traces from traces/exp1a_*.npz and saves results to reports/exp1b_results.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_streaming import Qwen4StreamingEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = REPO_ROOT / "traces"
REPORTS_DIR = REPO_ROOT / "reports"

NUM_LAYERS = 40
NUM_EXPERTS = 256

EVAL_PROMPT_IDS = [
    "code_py_lru",
    "math_trains",
    "math_combinatorics",
    "jp_sankin_kotai",
    "pivot_jp_to_cuda",
]

AUTOREG_PROMPT_IDS = [
    "code_py_lru",
    "math_combinatorics",
    "jp_sankin_kotai",
    "pivot_jp_to_cuda",
]


def kl_and_agreement(ref_logits: torch.Tensor, var_logits: torch.Tensor) -> dict[str, Any]:
    """Compute exact KL(P_ref || P_var), Top-1 match, Top-5 match, and per-token arrays."""
    log_p = F.log_softmax(ref_logits, dim=-1)
    log_q = F.log_softmax(var_logits, dim=-1)
    p = log_p.exp()
    kl_t = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0).numpy()  # (N,)

    ref_top5 = torch.topk(ref_logits, 5, dim=-1).indices  # (N, 5)
    var_top5 = torch.topk(var_logits, 5, dim=-1).indices  # (N, 5)
    ref_top1 = ref_top5[:, 0]
    var_top1 = var_top5[:, 0]

    top1_match_t = (ref_top1 == var_top1).numpy().astype(np.bool_)
    ref_in_var_top5_t = (var_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).numpy().astype(np.bool_)
    # Top-5 set overlap fraction
    overlap_t = np.array(
        [len(set(ref_top5[i].tolist()) & set(var_top5[i].tolist())) / 5.0 for i in range(ref_logits.shape[0])],
        dtype=np.float32,
    )
    # Var logit margin (top1 - top2) for confidence monitor
    var_top2_vals = torch.topk(var_logits, 2, dim=-1).values
    var_margin_t = (var_top2_vals[:, 0] - var_top2_vals[:, 1]).numpy().astype(np.float32)

    return {
        "kl_mean": float(np.mean(kl_t)),
        "kl_median": float(np.median(kl_t)),
        "kl_p95": float(np.percentile(kl_t, 95)),
        "top1_match": float(top1_match_t.mean()),
        "ref_in_var_top5": float(ref_in_var_top5_t.mean()),
        "top5_set_overlap": float(overlap_t.mean()),
        "kl_t": kl_t,
        "top1_match_t": top1_match_t,
        "var_margin_t": var_margin_t,
    }


def build_constellation_mask(
    npz_target: dict[str, np.ndarray],
    loo_global_mass: np.ndarray,
    m_per_layer: int,
    causal: bool,
) -> np.ndarray:
    """Build a [40, 256] boolean mask with exactly m_per_layer experts per layer.

    - causal=True:  rank experts by prompt prefill router mass first, then fill up to m_per_layer
                    using leave-one-out global mass from the other 11 prompts (zero future leakage!).
    - causal=False: rank experts by full prompt+gen router mass on this prompt (oracle upper bound).
    """
    p_len = int(npz_target["prompt_len"])
    t8 = npz_target["top16_ids"][:, :, :8]
    p8 = npz_target["top16_probs"][:, :, :8]
    p8n = p8 / np.maximum(p8.sum(axis=-1, keepdims=True), 1e-12)

    mask = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    for l in range(NUM_LAYERS):
        if causal:
            pre_mass = np.zeros(NUM_EXPERTS, dtype=np.float64)
            np.add.at(pre_mass, t8[l, :p_len].reshape(-1), p8n[l, :p_len].reshape(-1))
            # Active prefill experts sorted by mass descending
            pre_active = np.where(pre_mass > 0)[0]
            pre_order = pre_active[np.argsort(pre_mass[pre_active])[::-1]].tolist()
            selected = pre_order[:m_per_layer]
            if len(selected) < m_per_layer:
                sel_set = set(selected)
                glob_order = np.argsort(loo_global_mass[l])[::-1].tolist()
                for e in glob_order:
                    if e not in sel_set:
                        selected.append(e)
                        sel_set.add(e)
                        if len(selected) == m_per_layer:
                            break
            mask[l, selected] = True
        else:
            full_mass = np.zeros(NUM_EXPERTS, dtype=np.float64)
            np.add.at(full_mass, t8[l].reshape(-1), p8n[l].reshape(-1))
            # Tie-break with LOO global mass if fewer than m_per_layer activated
            score = full_mass + 1e-9 * loo_global_mass[l]
            top_e = np.argsort(score)[::-1][:m_per_layer]
            mask[l, top_e] = True
    return mask


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRACES_DIR / "exp1a_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest_by_id = {r["id"]: r for r in manifest}

    # Load all 12 prompts' traces to compute exact leave-one-out global expert mass
    all_npz = {}
    per_prompt_mass = {}
    for rec in manifest:
        pid = rec["id"]
        d = dict(np.load(TRACES_DIR / rec["npz_file"]))
        all_npz[pid] = d
        t8 = d["top16_ids"][:, :, :8]
        p8 = d["top16_probs"][:, :, :8]
        p8n = p8 / np.maximum(p8.sum(axis=-1, keepdims=True), 1e-12)
        m = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
        for l in range(NUM_LAYERS):
            np.add.at(m[l], t8[l].reshape(-1), p8n[l].reshape(-1))
        per_prompt_mass[pid] = m

    engine = Qwen4StreamingEngine(gpu_cache_experts=240)
    t_all = time.perf_counter()

    teacher_forced_results: dict[str, dict[str, Any]] = {}
    monitor_samples: dict[str, list[dict[str, Any]]] = {
        "causal_32": [],
        "causal_64": [],
        "causal_96": [],
    }
    autoreg_results: dict[str, dict[str, Any]] = {}

    try:
        # ================================================================
        # Part 3.1a + 3.2: Teacher-Forced Exact Comparison & Monitor Data
        # ================================================================
        for pid in EVAL_PROMPT_IDS:
            print(f"\n=== [Exp 1b Teacher-Forced] {pid} ===")
            rec = manifest_by_id[pid]
            npz = all_npz[pid]
            prompt_ids = torch.tensor(npz["prompt_ids"], dtype=torch.long).unsqueeze(0)
            gen_ids = npz["generated_ids"].tolist()
            p_len = int(npz["prompt_len"])
            n_gen = len(gen_ids)

            loo_mass = sum(per_prompt_mass[other] for other in all_npz if other != pid)

            # 1. Baseline Full Top-8 teacher-forced reference
            engine.control.mode = "full"
            engine.control.override_top_k = 8
            engine.control.constellation_mask = None
            t0 = time.perf_counter()
            ref_logits, _ = engine.teacher_forced_logits(prompt_ids, gen_ids, record_traces=False)
            print(f"  Baseline Full Top-8 teacher-forced ({n_gen} gen tokens) in {time.perf_counter()-t0:.1f}s")

            prompt_res: dict[str, Any] = {"prompt_len": p_len, "gen_len": n_gen, "configs": {}}

            # Define variants
            configs: list[tuple[str, dict[str, Any]]] = [
                ("topk_6", {"mode": "topk", "k": 6}),
                ("topk_4", {"mode": "topk", "k": 4}),
                ("topk_2", {"mode": "topk", "k": 2}),
                ("causal_96", {"mode": "constellation", "m": 96, "causal": True}),
                ("causal_64", {"mode": "constellation", "m": 64, "causal": True}),
                ("causal_32", {"mode": "constellation", "m": 32, "causal": True}),
                ("oracle_96", {"mode": "constellation", "m": 96, "causal": False}),
                ("oracle_64", {"mode": "constellation", "m": 64, "causal": False}),
                ("oracle_32", {"mode": "constellation", "m": 32, "causal": False}),
                ("dyn_causal_64_t070", {"mode": "dynamic_constellation", "m": 64, "causal": True, "thresh": 0.70}),
                ("dyn_causal_64_t085", {"mode": "dynamic_constellation", "m": 64, "causal": True, "thresh": 0.85}),
            ]

            for cname, cfg in configs:
                t0 = time.perf_counter()
                engine.control.mode = cfg["mode"]
                engine.control.override_top_k = cfg.get("k", 8)
                engine.control.dynamic_layer_threshold = cfg.get("thresh", 0.0)
                engine.control.dynamic_grow = False

                mask_np = None
                if "m" in cfg:
                    mask_np = build_constellation_mask(npz, loo_mass, cfg["m"], causal=cfg["causal"])
                    engine.control.constellation_mask = torch.from_numpy(mask_np).to(engine.device)
                else:
                    engine.control.constellation_mask = None

                var_logits, traces = engine.teacher_forced_logits(prompt_ids, gen_ids, record_traces=False)
                metrics = kl_and_agreement(ref_logits, var_logits)

                # Extract per-layer coverage for the n_gen predicted positions (last n_gen positions of seq)
                cov_mean = None
                cov_min_layer = None
                if engine.control.cov_per_layer[0]:
                    cov_arr = np.stack([np.concatenate(engine.control.cov_per_layer[l], axis=0) for l in range(40)], axis=0)
                    # Last n_gen positions correspond 1:1 with the n_gen output logits
                    cov_gen = cov_arr[:, -n_gen:]  # (40, n_gen)
                    cov_mean_t = cov_gen.mean(axis=0)
                    cov_min_t = cov_gen.min(axis=0)
                    cov_p10_t = np.percentile(cov_gen, 10, axis=0)
                    cov_shallow_t = cov_gen[:10].mean(axis=0)
                    cov_deep_t = cov_gen[30:].mean(axis=0)
                    cov_mean = float(cov_mean_t.mean())
                    cov_min_layer = float(cov_min_t.mean())

                    if cname in monitor_samples:
                        for ti in range(n_gen):
                            monitor_samples[cname].append(
                                {
                                    "prompt_id": pid,
                                    "tok_idx": ti,
                                    "disagree": int(not metrics["top1_match_t"][ti]),
                                    "kl": float(metrics["kl_t"][ti]),
                                    "cov_mean": float(cov_mean_t[ti]),
                                    "cov_min": float(cov_min_t[ti]),
                                    "cov_p10": float(cov_p10_t[ti]),
                                    "cov_shallow": float(cov_shallow_t[ti]),
                                    "cov_deep": float(cov_deep_t[ti]),
                                    "var_margin": float(metrics["var_margin_t"][ti]),
                                }
                            )

                fb_rate = (
                    engine.control.fallback_count / max(engine.control.total_layer_tokens, 1)
                    if cfg["mode"] == "dynamic_constellation"
                    else 0.0
                )
                entry = {
                    "kl_mean": round(metrics["kl_mean"], 5),
                    "kl_median": round(metrics["kl_median"], 5),
                    "kl_p95": round(metrics["kl_p95"], 5),
                    "top1_match": round(metrics["top1_match"], 5),
                    "ref_in_var_top5": round(metrics["ref_in_var_top5"], 5),
                    "top5_set_overlap": round(metrics["top5_set_overlap"], 5),
                    "cov_mean": round(cov_mean, 5) if cov_mean is not None else None,
                    "cov_min_layer_mean": round(cov_min_layer, 5) if cov_min_layer is not None else None,
                    "fallback_rate": round(fb_rate, 5),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
                prompt_res["configs"][cname] = entry
                print(
                    f"  {cname:18s} | KL={entry['kl_mean']:.4f} | Top1={entry['top1_match']*100:5.1f}% | "
                    f"InTop5={entry['ref_in_var_top5']*100:5.1f}% | Cov={entry['cov_mean'] if entry['cov_mean'] is not None else -1:.3f} | "
                    f"FB={entry['fallback_rate']*100:4.1f}% ({entry['elapsed_s']:.1f}s)"
                )

            teacher_forced_results[pid] = prompt_res

        # ================================================================
        # Part 3.1b: Real Autoregressive Side-by-Side Generation
        # ================================================================
        for pid in AUTOREG_PROMPT_IDS:
            print(f"\n=== [Exp 1b Autoregressive Free Gen] {pid} ===")
            rec = manifest_by_id[pid]
            npz = all_npz[pid]
            prompt_ids = torch.tensor(npz["prompt_ids"], dtype=torch.long).unsqueeze(0)
            max_new = 96 if pid == "pivot_jp_to_cuda" else 80
            loo_mass = sum(per_prompt_mass[other] for other in all_npz if other != pid)

            autoreg_results[pid] = {
                "prompt": rec["prompt"],
                "baseline_full_top8": rec["generated_text"],
                "variants": {},
            }

            ar_variants = [
                ("topk_4", {"mode": "topk", "k": 4}),
                ("causal_96", {"mode": "constellation", "m": 96, "causal": True}),
                ("causal_64", {"mode": "constellation", "m": 64, "causal": True}),
                ("dyn_causal_64_t075_grow", {"mode": "dynamic_constellation", "m": 64, "causal": True, "thresh": 0.75, "grow": True}),
            ]
            for vname, vcfg in ar_variants:
                engine.control.mode = vcfg["mode"]
                engine.control.override_top_k = vcfg.get("k", 8)
                engine.control.dynamic_layer_threshold = vcfg.get("thresh", 0.0)
                engine.control.dynamic_grow = vcfg.get("grow", False)
                if "m" in vcfg:
                    mask_np = build_constellation_mask(npz, loo_mass, vcfg["m"], causal=vcfg["causal"])
                    engine.control.constellation_mask = torch.from_numpy(mask_np).to(engine.device)
                else:
                    engine.control.constellation_mask = None

                res = engine.generate_greedy(
                    prompt_ids,
                    max_new_tokens=max_new,
                    record_traces=False,
                    return_logits=False,
                )
                fb_rate = (
                    engine.control.fallback_count / max(engine.control.total_layer_tokens, 1)
                    if vcfg["mode"] == "dynamic_constellation"
                    else 0.0
                )
                final_mask_size = (
                    int(engine.control.constellation_mask.sum().item())
                    if engine.control.constellation_mask is not None
                    else 10240
                )
                autoreg_results[pid]["variants"][vname] = {
                    "gen_len": len(res["generated_ids"]),
                    "decode_tok_s": round(res["decode_tok_s"], 2),
                    "fallback_rate": round(fb_rate, 4),
                    "final_constellation_size": final_mask_size,
                    "generated_text": res["generated_text"],
                }
                preview = res["generated_text"].replace("\n", " ")[:120]
                print(
                    f"  {vname:24s} | {len(res['generated_ids']):2d} tok ({res['decode_tok_s']:.2f} t/s) | "
                    f"FB={fb_rate*100:4.1f}% | C_end={final_mask_size} | {preview}"
                )

    finally:
        engine.close()

    # ================================================================
    # Aggregate Teacher-Forced Table & 40 MB Router Coverage Monitor ROC-AUC
    # ================================================================
    config_names = list(teacher_forced_results[EVAL_PROMPT_IDS[0]]["configs"].keys())
    agg_tf = {}
    for cname in config_names:
        vals = [teacher_forced_results[pid]["configs"][cname] for pid in EVAL_PROMPT_IDS]
        covs = [v["cov_mean"] for v in vals if v["cov_mean"] is not None]
        agg_tf[cname] = {
            "kl_mean": round(float(np.mean([v["kl_mean"] for v in vals])), 5),
            "kl_median": round(float(np.mean([v["kl_median"] for v in vals])), 5),
            "top1_match": round(float(np.mean([v["top1_match"] for v in vals])), 5),
            "ref_in_var_top5": round(float(np.mean([v["ref_in_var_top5"] for v in vals])), 5),
            "top5_set_overlap": round(float(np.mean([v["top5_set_overlap"] for v in vals])), 5),
            "cov_mean": round(float(np.mean(covs)), 5) if covs else None,
            "fallback_rate": round(float(np.mean([v["fallback_rate"] for v in vals])), 5),
        }

    # ROC-AUC of 40 MB Router Coverage Monitor for predicting argmax disagreement
    monitor_analysis = {}
    for cname, rows in monitor_samples.items():
        y = np.array([r["disagree"] for r in rows], dtype=np.int32)
        n_tot = len(y)
        n_dis = int(y.sum())
        if n_dis == 0 or n_dis == n_tot:
            monitor_analysis[cname] = {"n_tokens": n_tot, "n_disagree": n_dis, "auc": None}
            continue

        # Higher risk score = lower coverage / lower margin -> negate features!
        feats = {
            "mean_40layer_cov": -np.array([r["cov_mean"] for r in rows]),
            "min_layer_cov": -np.array([r["cov_min"] for r in rows]),
            "p10_layer_cov": -np.array([r["cov_p10"] for r in rows]),
            "shallow_L0_9_cov": -np.array([r["cov_shallow"] for r in rows]),
            "deep_L30_39_cov": -np.array([r["cov_deep"] for r in rows]),
            "var_logit_margin": -np.array([r["var_margin"] for r in rows]),
        }
        # Combined standardized score: z(-cov_mean) + z(-var_margin)
        def znorm(x):
            return (x - x.mean()) / max(x.std(), 1e-8)

        feats["combined_cov_plus_margin"] = znorm(feats["mean_40layer_cov"]) + znorm(feats["var_logit_margin"])
        feats["combined_cov_p10_plus_margin"] = znorm(feats["p10_layer_cov"]) + znorm(feats["var_logit_margin"])

        aucs = {k: round(float(roc_auc_score(y, v)), 4) for k, v in feats.items()}

        # Operating curve for pure 40 MB Router Coverage Monitor (mean_40layer_cov < tau)
        cov_arr = np.array([r["cov_mean"] for r in rows])
        kl_arr = np.array([r["kl"] for r in rows])
        thresholds = [0.25, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
        op_curve = []
        for tau in thresholds:
            reloaded = cov_arr < tau
            reload_rate = float(reloaded.mean())
            # Reloaded tokens become exact Full Top-8 (0 disagreement, 0 KL)
            caught_dis = int((y[reloaded] == 1).sum())
            recall = float(caught_dis / max(n_dis, 1))
            residual_dis_rate = float((y[~reloaded] == 1).sum() / n_tot)
            residual_kl = float(kl_arr[~reloaded].sum() / n_tot)
            op_curve.append(
                {
                    "threshold_cov": tau,
                    "reload_rate": round(reload_rate, 4),
                    "disagree_recall": round(recall, 4),
                    "residual_top1_match": round(1.0 - residual_dis_rate, 4),
                    "residual_kl_mean": round(residual_kl, 5),
                }
            )

        # Correlation between cov_mean and KL divergence
        corr_cov_kl = float(np.corrcoef(cov_arr, kl_arr)[0, 1])

        monitor_analysis[cname] = {
            "n_tokens": n_tot,
            "n_disagree": n_dis,
            "base_disagree_rate": round(n_dis / n_tot, 4),
            "base_top1_match": round(1.0 - n_dis / n_tot, 4),
            "pearson_r_cov_vs_kl": round(corr_cov_kl, 4),
            "roc_auc": aucs,
            "operating_curve_mean_cov": op_curve,
        }

    out = {
        "eval_prompt_ids": EVAL_PROMPT_IDS,
        "autoreg_prompt_ids": AUTOREG_PROMPT_IDS,
        "aggregate_teacher_forced": agg_tf,
        "per_prompt_teacher_forced": teacher_forced_results,
        "coverage_monitor_40mb": monitor_analysis,
        "autoregressive_samples": autoreg_results,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }

    out_path = REPORTS_DIR / "exp1b_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved Experiment 1b results to {out_path} (total {out['total_elapsed_s']}s)")
    print("\nAggregate Teacher-Forced Summary:")
    print(json.dumps(agg_tf, indent=2))
    print("\n40 MB Router Coverage Monitor ROC-AUC:")
    for k, v in monitor_analysis.items():
        print(f"  {k}: base_top1={v.get('base_top1_match')}, AUCs={v.get('roc_auc')}")


if __name__ == "__main__":
    main()
