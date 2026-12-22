"""Comprehensive v2 5-Prompt Cold & Warm End-to-End Benchmark (`llm-at-home` v2 -> 50 eff jp tok/s).

Benchmarks all 5 prompts (`code_py_lru`, `math_combinatorics`, `tech_hybrid_attn`,
`edit_rag_refactor`, `jp_sankin_kotai`) in BOTH Cold-Start AND Warm Multi-Turn Session across:
  1. `sub1gb` (< 1 GB VRAM) + Exact 512-neuron (`auto/en2ja`)
  2. `sub1gb` (< 1 GB VRAM) + `up`-guided 192-neuron (`auto/en2ja`)
  3. `resident` (8 GB GPU)  + Exact 512-neuron (`auto/en2ja`)
  4. `resident` (8 GB GPU)  + `up`-guided 192-neuron (`auto/en2ja`)

Also runs:
  - Strict 4K-context `< 1 GB VRAM` audit in `sub1gb` mode (`torch` + `nvidia-smi`).
  - MTP `top_k=2` vs `top_k=8` warm ablation on `code_py_lru`.
  - Side-by-side output quality comparison (`neuron_top_m=192` vs `512`).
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

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.cli import parse_tree_k, run_single_turn
from src.engine import Qwen4HybridEngine, Qwen4StateCache
from src.expert_cache import DEFAULT_PACK_DIR
from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier
from src.translator import CPUTranslatorBackend, resolve_lang_mode

from scripts.bench_v1_engine import BENCH_PROMPTS, verify_4k_context_vram


def compact_record(res: dict[str, Any]) -> dict[str, Any]:
    g = res["generation"]
    tr = res["translation"]
    n_passes = max(1, g["timing"].get("forward_passes", 1))
    cache = g["cache"]
    timing = g["timing"]
    per_pass_ms = {
        "ssd_ms": round(cache["ssd_time_s"] * 1000.0 / n_passes, 2),
        "gemm_ms": round(cache["gemm_time_s"] * 1000.0 / n_passes, 2),
        "decomp_ms": round(cache["decomp_time_s"] * 1000.0 / n_passes, 2),
        "evict_ms": round(cache["evict_comp_time_s"] * 1000.0 / n_passes, 2),
        "transfer_ms": round(cache["transfer_time_s"] * 1000.0 / n_passes, 2),
        "gpu_attn_ms": round(timing["gpu_attn_s"] * 1000.0 / n_passes, 2),
        "cpu_moe_wall_ms": round(timing["cpu_moe_s"] * 1000.0 / n_passes, 2),
        "lm_head_ms": round(timing["lm_head_s"] * 1000.0 / n_passes, 2),
        "mtp_draft_ms": round(timing.get("mtp_draft_s", 0.0) * 1000.0 / n_passes, 2),
        "pcie_wait_ms": round(timing["pcie_wait_s"] * 1000.0 / n_passes, 2),
        "ple_io_ms": round(timing["ple_io_s"] * 1000.0 / n_passes, 2),
    }
    return {
        "resolved_lang_mode": res["resolved_lang_mode"],
        "prompt_len": g["prompt_len"],
        "n_generated": g["n_generated"],
        "eff_ja_tokens": res["eff_ja_tokens"],
        "prefill_s": g["prefill_s"],
        "decode_s": g["decode_s"],
        "ttft_s": res["ttft_s"],
        "eng_decode_tok_s": g["decode_tok_s"],
        "eff_jp_tok_s": res["eff_jp_tok_s"],
        "mean_tau": g["mean_tau"],
        "n_verify_passes": g.get("n_verify_passes", 0),
        "pld_triggers": g.get("pld_triggers", 0),
        "mtp_triggers": g.get("mtp_triggers", 0),
        "k_history": g.get("k_history", []),
        "vram": g["vram"],
        "cache": cache,
        "timing": timing,
        "per_pass_ms": per_pass_ms,
        "translation_stats": (
            {k: v for k, v in tr.items() if k != "translated_text"} if tr is not None else None
        ),
        "english_text": res["english_text"],
        "output_text": res["output_text"],
        "footer": res["footer"],
    }


def summarize_regime(per_prompt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    vals = list(per_prompt.values())
    en2ja_vals = [v for v in vals if v["resolved_lang_mode"] == "en2ja"]
    return {
        "mean_eng_decode_tok_s": round(float(np.mean([v["eng_decode_tok_s"] for v in vals])), 3),
        "mean_eff_jp_tok_s": round(float(np.mean([v["eff_jp_tok_s"] for v in vals])), 3),
        "en2ja_4prompt_mean_eff_jp_tok_s": round(
            float(np.mean([v["eff_jp_tok_s"] for v in en2ja_vals])), 3
        ) if en2ja_vals else 0.0,
        "max_eff_jp_tok_s": round(max(v["eff_jp_tok_s"] for v in vals), 3),
        "mean_tau": round(float(np.mean([v["mean_tau"] for v in vals])), 3),
        "mean_ram_hit_rate": round(float(np.mean([v["cache"]["ram_hit_rate"] for v in vals])), 4),
        "mean_tier1_hit_rate": round(float(np.mean([v["cache"]["tier1_hit_rate"] for v in vals])), 4),
        "mean_tier2_hit_rate": round(float(np.mean([v["cache"]["tier2_hit_rate"] for v in vals])), 4),
        "mean_ssd_miss_rate": round(float(np.mean([v["cache"]["ssd_miss_rate"] for v in vals])), 4),
        "mean_ttft_s": round(float(np.mean([v["ttft_s"] for v in vals])), 3),
        "max_torch_alloc_mib": round(max(v["vram"]["torch_max_alloc_mib"] for v in vals), 2),
        "max_nvidia_smi_delta_mib": max(
            (v["vram"]["nvidia_smi_delta_mib"] or 0.0) for v in vals
        ),
        "max_nvidia_smi_total_mib": max(
            (v["vram"]["nvidia_smi_total_mib"] or 0.0) for v in vals
        ),
        "max_process_rss_gib": round(max(v["vram"]["process_rss_gib"] for v in vals), 3),
    }


def run_5prompt_sweep(
    engine: Qwen4HybridEngine,
    verifier: SpeculativeVerifier,
    translator: CPUTranslatorBackend,
    label: str,
    tree_k: int | str,
    max_new_tokens: int,
    warm_per_prompt: bool = False,
) -> dict[str, Any]:
    print(f"\n--- {label} ---")
    per_prompt: dict[str, Any] = {}
    for item in BENCH_PROMPTS:
        pid = item["id"]
        if warm_per_prompt:
            # Realistic warm multi-turn session: Turn 1 warms this topic's Constellation,
            # Turn 2 measures steady-state warm chat throughput!
            _ = run_single_turn(
                engine,
                verifier,
                translator,
                item["prompt"],
                lang_mode="auto",
                spec_mode="tree",
                tree_k=tree_k,
                max_new_tokens=max_new_tokens,
                stream_stdout=False,
            )
        res = run_single_turn(
            engine,
            verifier,
            translator,
            item["prompt"],
            lang_mode="auto",
            spec_mode="tree",
            tree_k=tree_k,
            max_new_tokens=max_new_tokens,
            stream_stdout=False,
        )
        rec = compact_record(res)
        per_prompt[pid] = rec
        pp = rec["per_pass_ms"]
        print(
            f"  {pid:18s} | {rec['eff_jp_tok_s']:6.2f} eff jp/s (eng {rec['eng_decode_tok_s']:5.2f}, tau {rec['mean_tau']:4.2f}) | "
            f"RAM {rec['cache']['ram_hit_rate']*100:5.1f}% (T1 {rec['cache']['tier1_hit_rate']*100:4.1f}%) | "
            f"ms/p[ssd={pp['ssd_ms']:.0f} gemm={pp['gemm_ms']:.0f} dec={pp['decomp_ms']:.0f} "
            f"gpu={pp['gpu_attn_ms']:.0f} mtp={pp['mtp_draft_ms']:.0f} lm={pp['lm_head_ms']:.0f}]",
            flush=True,
        )
    summ = summarize_regime(per_prompt)
    print(
        f"  ==> MEAN: {summ['mean_eff_jp_tok_s']:.2f} eff jp tok/s "
        f"(en2ja-4: {summ['en2ja_4prompt_mean_eff_jp_tok_s']:.2f}, peak: {summ['max_eff_jp_tok_s']:.2f}) | "
        f"RAM hit {summ['mean_ram_hit_rate']*100:.1f}% | "
        f"VRAM max {summ['max_torch_alloc_mib']:.1f} MiB (smi +{summ['max_nvidia_smi_delta_mib']:.0f} MiB) | "
        f"RSS {summ['max_process_rss_gib']:.2f} GiB",
        flush=True,
    )
    return {"summary": summ, "per_prompt": per_prompt}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--ram-budget-gb", type=float, default=24.0)
    parser.add_argument("--tree-k", type=str, default="auto")
    parser.add_argument("--mtp-top-k", type=int, default=8)
    parser.add_argument("--pack-dir", type=str, default=str(DEFAULT_PACK_DIR))
    parser.add_argument("--phase", choices=["all", "sub1gb", "resident"], default="all")
    args = parser.parse_args()

    tree_k = parse_tree_k(args.tree_k)
    t_all0 = time.perf_counter()
    translator = CPUTranslatorBackend(intra_threads=4)
    print(f"[bench_v2] Loaded CPU translator: {translator.model_name} (0 MiB GPU VRAM)")

    out_path = ROOT_DIR / "reports" / "v2_bench_results.json"
    if args.phase != "all" and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {
            "config": {
                "max_new_tokens": args.max_new_tokens,
                "ram_budget_gb": args.ram_budget_gb,
                "tree_k": tree_k,
                "mtp_top_k": args.mtp_top_k,
                "pack_dir": args.pack_dir,
                "translator_model": translator.model_name,
                "prompts": [
                    {
                        "id": p["id"],
                        "domain": p["domain"],
                        "auto_resolved_lang": resolve_lang_mode(p["prompt"], "auto"),
                    }
                    for p in BENCH_PROMPTS
                ],
            },
            "vram_4k_audit": {},
            "regimes": {},
            "ablations": {},
        }

    # =========================================================================
    # PHASE 1: `sub1gb` (< 1 GB VRAM) Mode
    # =========================================================================
    if args.phase in ("all", "sub1gb"):
        print("\n" + "=" * 78)
        print("PHASE 1: `sub1gb` (< 1 GB VRAM) Mode")
        print("=" * 78)
        eng_sub = Qwen4HybridEngine(
            pack_dir=args.pack_dir,
            vram_mode="sub1gb",
            ram_budget_gb=args.ram_budget_gb,
            neuron_top_m=512,
            include_mtp_ram=True,
            reserve_translator_gb=0.15,
        )
        mtp_sub = Qwen4MTPDrafter(eng_sub, mtp_top_k=args.mtp_top_k, use_shortlist=True)
        ver_sub = SpeculativeVerifier(eng_sub, mtp_sub, enable_pld=True, pld_min_n=4, pld_max_draft=16)

        results["vram_4k_audit"]["sub1gb"] = verify_4k_context_vram(eng_sub)

        try:
            eng_sub.neuron_top_m = 512
            eng_sub.expert_cache.neuron_top_m = 512
            eng_sub.expert_cache.clear()
            results["regimes"]["sub1gb_exact512_cold"] = run_5prompt_sweep(
                eng_sub, ver_sub, translator,
                f"[1A] sub1gb + Exact 512 + tree({tree_k}) — COLD-START",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens,
            )

            results["regimes"]["sub1gb_exact512_warm"] = run_5prompt_sweep(
                eng_sub, ver_sub, translator,
                f"[1B] sub1gb + Exact 512 + tree({tree_k}) — WARM MULTI-TURN SESSION",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
            )

            eng_sub.neuron_top_m = 192
            eng_sub.expert_cache.neuron_top_m = 192
            eng_sub.expert_cache.clear()
            results["regimes"]["sub1gb_sparse192_cold"] = run_5prompt_sweep(
                eng_sub, ver_sub, translator,
                f"[1C] sub1gb + up-guided 192 + tree({tree_k}) — COLD-START",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
            )

            results["regimes"]["sub1gb_sparse192_warm"] = run_5prompt_sweep(
                eng_sub, ver_sub, translator,
                f"[1D] sub1gb + up-guided 192 + tree({tree_k}) — WARM MULTI-TURN SESSION",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
            )
        finally:
            del ver_sub, mtp_sub
            eng_sub.close()
            del eng_sub
            gc.collect()
            torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: `resident` (8 GB GPU) Mode
    # =========================================================================
    if args.phase in ("all", "resident"):
        print("\n" + "=" * 78)
        print("PHASE 2: `resident` (8 GB GPU) Mode")
        print("=" * 78)
        eng_res = Qwen4HybridEngine(
            pack_dir=args.pack_dir,
            vram_mode="resident",
            ram_budget_gb=args.ram_budget_gb,
            neuron_top_m=512,
            include_mtp_ram=True,
            reserve_translator_gb=0.15,
        )
        mtp_res = Qwen4MTPDrafter(eng_res, mtp_top_k=args.mtp_top_k, use_shortlist=True)
        ver_res = SpeculativeVerifier(eng_res, mtp_res, enable_pld=True, pld_min_n=4, pld_max_draft=16)

        try:
            eng_res.neuron_top_m = 512
            eng_res.expert_cache.neuron_top_m = 512
            eng_res.expert_cache.clear()
            results["regimes"]["resident_exact512_cold"] = run_5prompt_sweep(
                eng_res, ver_res, translator,
                f"[2A] resident + Exact 512 + tree({tree_k}) — COLD-START",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens,
            )

            results["regimes"]["resident_exact512_warm"] = run_5prompt_sweep(
                eng_res, ver_res, translator,
                f"[2B] resident + Exact 512 + tree({tree_k}) — WARM MULTI-TURN SESSION",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
            )

            eng_res.neuron_top_m = 192
            eng_res.expert_cache.neuron_top_m = 192
            eng_res.expert_cache.clear()
            results["regimes"]["resident_sparse192_cold"] = run_5prompt_sweep(
                eng_res, ver_res, translator,
                f"[2C] resident + up-guided 192 + tree({tree_k}) — COLD-START",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
            )

            results["regimes"]["resident_sparse192_warm"] = run_5prompt_sweep(
                eng_res, ver_res, translator,
                f"[2D] resident + up-guided 192 + tree({tree_k}) — WARM MULTI-TURN SESSION",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
            )

            print("\n--- [2E] Warm Ablation: mtp_top_k=2 vs 8 (resident, code_py_lru, K=4) ---")
            for m_val in (512, 192):
                eng_res.neuron_top_m = m_val
                eng_res.expert_cache.neuron_top_m = m_val
                _ = run_single_turn(
                    eng_res, ver_res, translator, BENCH_PROMPTS[0]["prompt"],
                    lang_mode="auto", spec_mode="tree", tree_k=4,
                    max_new_tokens=args.max_new_tokens, stream_stdout=False,
                )
                for mk in (8, 2):
                    mtp_res.mtp_top_k = mk
                    r = run_single_turn(
                        eng_res, ver_res, translator, BENCH_PROMPTS[0]["prompt"],
                        lang_mode="auto", spec_mode="tree", tree_k=4,
                        max_new_tokens=args.max_new_tokens, stream_stdout=False,
                    )
                    rec = compact_record(r)
                    results["ablations"][f"res_m{m_val}_mtpk{mk}_code_py_lru"] = rec
                    print(
                        f"  m={m_val} mtp_top_k={mk} | {rec['eff_jp_tok_s']:6.2f} eff jp/s "
                        f"(eng {rec['eng_decode_tok_s']:5.2f}, tau {rec['mean_tau']:4.2f}, "
                        f"mtp={rec['per_pass_ms']['mtp_draft_ms']:.1f}ms/p, RAM={rec['cache']['ram_hit_rate']*100:.1f}%)"
                    )
        finally:
            del ver_res, mtp_res
            eng_res.close()
            del eng_res
            gc.collect()
            torch.cuda.empty_cache()

    results["total_bench_wall_s"] = round(time.perf_counter() - t_all0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[bench_v2] Complete in {results['total_bench_wall_s']}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
