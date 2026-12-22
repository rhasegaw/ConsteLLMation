"""Comprehensive v3 50-tok/s Benchmark, Coverage Sweep & `< 1 GB VRAM` Audit (`llm-at-home` v3).

Evaluates all 4 v3 Pillars (Zero Weight Quantization — 100% Raw BF16!):
  - Pillar 1: Layer-Level Coverage SSD-Skip (`--ssd-skip-cov`) + Non-Blocking Background Prefetch
  - Pillar 2: Split Per-Layer CUDA Graphs (`g_A1`, `g_A2`, `g_B`) + Cached PLE + Batched 30L Commit
  - Pillar 3: Auto-Sized Raw-BF16 GPU L1 Hot-Star Cache (`resident`) Simultaneous with 16T CPU Lut4
  - Pillar 4: Fused Zero-Cat MTP + Wider Trees (`K=8..12`) + PLD (`K=24`)

Outputs `reports/v3_bench_results.json` containing:
  1. Strict 4K-context `< 1 GB VRAM` audit in `sub1gb` mode (including CUDA Graphs!).
  2. SSD-Skip coverage sweep (`cov = 1.0, 0.85, 0.80, 0.75, 0.70, 0.60`) in `resident` mode.
  3. Full 5-prompt Cold & Warm Multi-Turn benchmarks (`max_new_tokens=96`) across:
     - `resident` Exact `512` (`cov=0.70`, Cold & Warm)
     - `resident` `L1-miss up-192` (`cov=0.70`, Cold & Warm)
     - `resident` Fast Sweet-Spot (`cov=0.60`, Warm `exact-512` & `L1-miss up-192`)
     - `sub1gb` (`< 1 GB VRAM`) Exact `512` (`cov=0.70`, Cold & Warm)
     - `sub1gb` (`< 1 GB VRAM`) `up-192` (`cov=0.70`, Cold & Warm)
  4. Complete real English & translated Japanese outputs for honest quality verification!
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
from src.engine import Qwen4HybridEngine
from src.expert_cache import DEFAULT_PACK_DIR
from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier
from src.translator import CPUTranslatorBackend, resolve_lang_mode

from scripts.bench_v1_engine import BENCH_PROMPTS, verify_4k_context_vram


def compact_record(res: dict[str, Any]) -> dict[str, Any]:
    g = res["generation"]
    tr = res["translation"]
    n_passes = max(1, g["timing"].get("forward_passes", 1))
    n_ver = max(1, g.get("n_verify_passes", n_passes))
    cache = g["cache"]
    timing = g["timing"]
    per_pass_ms = {
        "pass_ms": round(g["decode_s"] * 1000.0 / n_ver, 2),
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
        )
        if en2ja_vals
        else 0.0,
        "max_eff_jp_tok_s": round(max(v["eff_jp_tok_s"] for v in vals), 3),
        "mean_tau": round(float(np.mean([v["mean_tau"] for v in vals])), 3),
        "mean_pass_ms": round(float(np.mean([v["per_pass_ms"]["pass_ms"] for v in vals])), 2),
        "mean_gpu_l1_hit_rate": round(
            float(np.mean([v["cache"].get("gpu_l1_hit_rate", 0.0) for v in vals])), 4
        ),
        "mean_ram_hit_rate": round(float(np.mean([v["cache"]["ram_hit_rate"] for v in vals])), 4),
        "mean_tier1_hit_rate": round(float(np.mean([v["cache"]["tier1_hit_rate"] for v in vals])), 4),
        "mean_token_cov": round(
            float(np.mean([v["cache"].get("mean_token_cov", 1.0) for v in vals])), 4
        ),
        "mean_ssd_ms": round(float(np.mean([v["per_pass_ms"]["ssd_ms"] for v in vals])), 2),
        "mean_gpu_attn_ms": round(float(np.mean([v["per_pass_ms"]["gpu_attn_ms"] for v in vals])), 2),
        "mean_gemm_ms": round(float(np.mean([v["per_pass_ms"]["gemm_ms"] for v in vals])), 2),
        "mean_mtp_ms": round(float(np.mean([v["per_pass_ms"]["mtp_draft_ms"] for v in vals])), 2),
        "mean_ttft_s": round(float(np.mean([v["ttft_s"] for v in vals])), 3),
        "max_torch_alloc_mib": round(max(v["vram"]["torch_max_alloc_mib"] for v in vals), 2),
        "max_nvidia_smi_delta_mib": max((v["vram"]["nvidia_smi_delta_mib"] or 0.0) for v in vals),
        "max_nvidia_smi_total_mib": max((v["vram"]["nvidia_smi_total_mib"] or 0.0) for v in vals),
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
    print(f"\n--- {label} ---", flush=True)
    per_prompt: dict[str, Any] = {}
    for item in BENCH_PROMPTS:
        pid = item["id"]
        if warm_per_prompt:
            # Turn 1 warms this prompt's Constellation + GPU L1; brief pause lets bg prefetch settle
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
            time.sleep(0.25)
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
        c = rec["cache"]
        print(
            f"  {pid:18s} | {rec['eff_jp_tok_s']:6.2f} eff jp/s (eng {rec['eng_decode_tok_s']:5.2f}, "
            f"tau {rec['mean_tau']:5.2f}, pass={pp['pass_ms']:5.1f}ms) | "
            f"L1={c.get('gpu_l1_hit_rate', 0)*100:4.1f}% T1={c['tier1_hit_rate']*100:4.1f}% cov={c.get('mean_token_cov', 1.0):.3f} | "
            f"ms/p[gpu={pp['gpu_attn_ms']:.0f} gemm={pp['gemm_ms']:.0f} ssd={pp['ssd_ms']:.0f} "
            f"dec={pp['decomp_ms']:.0f} mtp={pp['mtp_draft_ms']:.0f} ple={pp['ple_io_ms']:.0f}]",
            flush=True,
        )
    summ = summarize_regime(per_prompt)
    print(
        f"  ==> MEAN: {summ['mean_eff_jp_tok_s']:.2f} eff jp tok/s "
        f"(en2ja-4: {summ['en2ja_4prompt_mean_eff_jp_tok_s']:.2f}, peak: {summ['max_eff_jp_tok_s']:.2f}) | "
        f"pass={summ['mean_pass_ms']:.1f}ms | L1={summ['mean_gpu_l1_hit_rate']*100:.1f}% | "
        f"cov={summ['mean_token_cov']:.3f} | VRAM max {summ['max_torch_alloc_mib']:.1f} MiB "
        f"(smi +{summ['max_nvidia_smi_delta_mib']:.0f} MiB) | RSS {summ['max_process_rss_gib']:.2f} GiB",
        flush=True,
    )
    return {"summary": summ, "per_prompt": per_prompt}


def save_results(out_path: Path, results: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--ram-budget-gb", type=float, default=22.0)
    parser.add_argument("--tree-k", type=str, default="auto")
    parser.add_argument("--mtp-top-k", type=int, default=8)
    parser.add_argument("--pack-dir", type=str, default=str(DEFAULT_PACK_DIR))
    parser.add_argument(
        "--phase", choices=["all", "sweep", "resident", "sub1gb"], default="all"
    )
    args = parser.parse_args()

    tree_k = parse_tree_k(args.tree_k)
    t_all0 = time.perf_counter()
    translator = CPUTranslatorBackend(intra_threads=2)
    print(f"[bench_v3] Loaded CPU translator: {translator.model_name} (0 MiB GPU VRAM)")

    out_path = ROOT_DIR / "reports" / "v3_bench_results.json"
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
            "cov_sweep": {},
            "regimes": {},
        }

    # =========================================================================
    # PHASE 1: SSD-Skip Coverage Sweep (`resident`, warm `code_py_lru` & `edit_rag_refactor`)
    # =========================================================================
    if args.phase in ("all", "sweep", "resident"):
        print("\n" + "=" * 80)
        print("PHASE 1 & 2: `resident` (8 GB GPU) + GPU L1 + CUDA Graphs + Coverage Sweep")
        print("=" * 80)
        eng_res = Qwen4HybridEngine(
            pack_dir=args.pack_dir,
            vram_mode="resident",
            ram_budget_gb=args.ram_budget_gb,
            neuron_top_m=512,
            ssd_skip_cov=0.75,
            use_cuda_graphs=True,
            include_mtp_ram=True,
            reserve_translator_gb=0.15,
        )
        mtp_res = Qwen4MTPDrafter(eng_res, mtp_top_k=args.mtp_top_k, use_shortlist=True)
        ver_res = SpeculativeVerifier(eng_res, mtp_res, enable_pld=True, pld_min_n=4, pld_max_draft=24)

        try:
            if args.phase in ("all", "sweep"):
                print("\n--- [S1] SSD-Skip Coverage Sweep (resident, warm code_py_lru & edit_rag_refactor) ---")
                for p_idx in (0, 3):  # code_py_lru, edit_rag_refactor
                    item = BENCH_PROMPTS[p_idx]
                    pid = item["id"]
                    eng_res.set_neuron_top_m(512)
                    eng_res.set_ssd_skip_cov(0.75)
                    # Warm Turn 1
                    _ = run_single_turn(
                        eng_res, ver_res, translator, item["prompt"],
                        lang_mode="auto", spec_mode="tree", tree_k=tree_k,
                        max_new_tokens=args.max_new_tokens, stream_stdout=False,
                    )
                    time.sleep(0.25)
                    for cov in (1.0, 0.85, 0.80, 0.75, 0.70, 0.60):
                        eng_res.set_ssd_skip_cov(cov)
                        for m_val in (512, 192):
                            if cov in (1.0, 0.85) and m_val == 192:
                                continue
                            eng_res.set_neuron_top_m(m_val)
                            r = run_single_turn(
                                eng_res, ver_res, translator, item["prompt"],
                                lang_mode="auto", spec_mode="tree", tree_k=tree_k,
                                max_new_tokens=args.max_new_tokens, stream_stdout=False,
                            )
                            rec = compact_record(r)
                            key = f"{pid}_cov{cov:.2f}_m{m_val}"
                            results["cov_sweep"][key] = rec
                            pp = rec["per_pass_ms"]
                            c = rec["cache"]
                            print(
                                f"  {key:32s} | {rec['eff_jp_tok_s']:6.2f} eff jp/s (eng {rec['eng_decode_tok_s']:5.2f}, "
                                f"tau {rec['mean_tau']:5.2f}, pass={pp['pass_ms']:5.1f}ms) | "
                                f"L1={c['gpu_l1_hit_rate']*100:4.1f}% cov={c['mean_token_cov']:.3f} | "
                                f"ms/p[gpu={pp['gpu_attn_ms']:.0f} gemm={pp['gemm_ms']:.0f} ssd={pp['ssd_ms']:.0f} "
                                f"dec={pp['decomp_ms']:.0f} mtp={pp['mtp_draft_ms']:.0f}]",
                                flush=True,
                            )
                save_results(out_path, results)

            if args.phase in ("all", "resident"):
                # 2A: resident + exact-512 + cov=0.70 COLD & WARM
                eng_res.clear_caches()
                eng_res.set_neuron_top_m(512)
                eng_res.set_ssd_skip_cov(0.70)
                results["regimes"]["resident_exact512_cov070_cold"] = run_5prompt_sweep(
                    eng_res, ver_res, translator,
                    f"[2A] resident + Exact 512 + cov=0.70 + tree({tree_k}) — COLD-START",
                    tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
                )
                save_results(out_path, results)

                results["regimes"]["resident_exact512_cov070_warm"] = run_5prompt_sweep(
                    eng_res, ver_res, translator,
                    f"[2B] resident + Exact 512 + cov=0.70 + tree({tree_k}) — WARM MULTI-TURN",
                    tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
                )
                save_results(out_path, results)

                # 2C: resident + L1-miss up-192 + cov=0.70 COLD & WARM
                eng_res.clear_caches()
                eng_res.set_neuron_top_m(192)
                eng_res.set_ssd_skip_cov(0.70)
                results["regimes"]["resident_l1miss192_cov070_cold"] = run_5prompt_sweep(
                    eng_res, ver_res, translator,
                    f"[2C] resident + L1-miss up-192 + cov=0.70 + tree({tree_k}) — COLD-START",
                    tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
                )
                save_results(out_path, results)

                results["regimes"]["resident_l1miss192_cov070_warm"] = run_5prompt_sweep(
                    eng_res, ver_res, translator,
                    f"[2D] resident + L1-miss up-192 + cov=0.70 + tree({tree_k}) — WARM MULTI-TURN",
                    tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
                )
                save_results(out_path, results)

                # 2E: resident + L1-miss up-192 + cov=0.60 WARM (max-speed zero-stall sweet spot!)
                eng_res.set_neuron_top_m(192)
                eng_res.set_ssd_skip_cov(0.60)
                results["regimes"]["resident_l1miss192_cov060_warm"] = run_5prompt_sweep(
                    eng_res, ver_res, translator,
                    f"[2E] resident + L1-miss up-192 + cov=0.60 + tree({tree_k}) — WARM MAX-SPEED",
                    tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
                )
                save_results(out_path, results)
        finally:
            del ver_res, mtp_res
            eng_res.close()
            del eng_res
            gc.collect()
            torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 3: `sub1gb` (< 1 GB VRAM) + CUDA Graphs + Coverage SSD-Skip
    # =========================================================================
    if args.phase in ("all", "sub1gb"):
        print("\n" + "=" * 80)
        print("PHASE 3: `sub1gb` (< 1 GB VRAM) + CUDA Graphs + Coverage SSD-Skip")
        print("=" * 80)
        eng_sub = Qwen4HybridEngine(
            pack_dir=args.pack_dir,
            vram_mode="sub1gb",
            ram_budget_gb=args.ram_budget_gb,
            neuron_top_m=512,
            ssd_skip_cov=0.70,
            use_cuda_graphs=True,
            include_mtp_ram=True,
            reserve_translator_gb=0.15,
        )
        mtp_sub = Qwen4MTPDrafter(eng_sub, mtp_top_k=args.mtp_top_k, use_shortlist=True)
        ver_sub = SpeculativeVerifier(eng_sub, mtp_sub, enable_pld=True, pld_min_n=4, pld_max_draft=16)

        results["vram_4k_audit"]["sub1gb"] = verify_4k_context_vram(eng_sub)
        save_results(out_path, results)

        try:
            eng_sub.clear_caches()
            eng_sub.set_neuron_top_m(512)
            eng_sub.set_ssd_skip_cov(0.70)
            results["regimes"]["sub1gb_exact512_cov070_cold"] = run_5prompt_sweep(
                eng_sub, ver_sub, translator,
                f"[3A] sub1gb (<1 GB VRAM) + Exact 512 + cov=0.70 + tree({tree_k}) — COLD-START",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
            )
            save_results(out_path, results)

            results["regimes"]["sub1gb_exact512_cov070_warm"] = run_5prompt_sweep(
                eng_sub, ver_sub, translator,
                f"[3B] sub1gb (<1 GB VRAM) + Exact 512 + cov=0.70 + tree({tree_k}) — WARM MULTI-TURN",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
            )
            save_results(out_path, results)

            eng_sub.set_neuron_top_m(192)
            eng_sub.set_ssd_skip_cov(0.70)
            results["regimes"]["sub1gb_sparse192_cov070_warm"] = run_5prompt_sweep(
                eng_sub, ver_sub, translator,
                f"[3C] sub1gb (<1 GB VRAM) + up-192 + cov=0.70 + tree({tree_k}) — WARM MULTI-TURN",
                tree_k=tree_k, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
            )
            save_results(out_path, results)
        finally:
            del ver_sub, mtp_sub
            eng_sub.close()
            del eng_sub
            gc.collect()
            torch.cuda.empty_cache()

    results["total_bench_wall_s"] = round(time.perf_counter() - t_all0, 2)
    save_results(out_path, results)
    print(f"\n[bench_v3] Complete in {results['total_bench_wall_s']}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
