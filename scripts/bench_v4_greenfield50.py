"""Comprehensive v4 Pure-Greenfield 50+ eff jp tok/s Benchmark, Sweep & Quality Audit (`llm-at-home` v4).

Evaluates all 4 v4 Engineering Pillars (ZERO weight quantization on Qwen4-35B-A3B — 100% raw BF16!):
  - Pillar 1: Zero-Stall Async Decode (`--zero-stall-decode`) + Idle-Window Tier-2->Tier-1 Promotion
  - Pillar 2: GPU-Resident CUDA-Graphed MTP (`48-64` hot stars in VRAM) + Wider Trees (`K=8, 12, 16`)
  - Pillar 3: Fused `g_BA1[l]` (`g_B + g_A1[l+1]`) CUDA Graphs + Root DeltaNet Zero-Copy + Early sub1gb H2D
  - Pillar 4: Dynamic Probability-Mass Nucleus Routing (`--nucleus-p`, `--min-k`, `--max-k`)
              + Expanded GPU L1 Cache + 2-Chunk Parallel Sparse AVX2 Lut4 (`m=512`, `256`, `192`)

Saves full telemetry & verbatim 128-token outputs to `reports/v4_bench_results.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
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

GREENFIELD_IDS = ("code_py_lru", "math_combinatorics", "tech_hybrid_attn")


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
    gf_vals = [per_prompt[k] for k in GREENFIELD_IDS if k in per_prompt]
    return {
        "mean_eng_decode_tok_s": round(float(np.mean([v["eng_decode_tok_s"] for v in vals])), 3),
        "mean_eff_jp_tok_s": round(float(np.mean([v["eff_jp_tok_s"] for v in vals])), 3),
        "greenfield_3prompt_mean_eff_jp_tok_s": round(
            float(np.mean([v["eff_jp_tok_s"] for v in gf_vals])), 3
        )
        if gf_vals
        else 0.0,
        "greenfield_3prompt_mean_eng_tok_s": round(
            float(np.mean([v["eng_decode_tok_s"] for v in gf_vals])), 3
        )
        if gf_vals
        else 0.0,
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
        "mean_decomp_ms": round(float(np.mean([v["per_pass_ms"]["decomp_ms"] for v in vals])), 2),
        "mean_gpu_attn_ms": round(float(np.mean([v["per_pass_ms"]["gpu_attn_ms"] for v in vals])), 2),
        "mean_gemm_ms": round(float(np.mean([v["per_pass_ms"]["gemm_ms"] for v in vals])), 2),
        "mean_mtp_ms": round(float(np.mean([v["per_pass_ms"]["mtp_draft_ms"] for v in vals])), 2),
        "mean_ttft_s": round(float(np.mean([v["ttft_s"] for v in vals])), 3),
        "max_torch_alloc_mib": round(max(v["vram"]["torch_max_alloc_mib"] for v in vals), 2),
        "max_nvidia_smi_delta_mib": max((v["vram"]["nvidia_smi_delta_mib"] or 0.0) for v in vals),
        "max_nvidia_smi_total_mib": max((v["vram"]["nvidia_smi_total_mib"] or 0.0) for v in vals),
        "max_process_rss_gib": round(max(v["vram"]["process_rss_gib"] for v in vals), 3),
    }


def check_quality_flags(pid: str, rec: dict[str, Any]) -> list[str]:
    """Heuristic sanity checks for arithmetic / kanji / truncation issues (printed alongside full text)."""
    flags: list[str] = []
    txt = rec["english_text"] + "\n" + rec["output_text"]
    if pid == "math_combinatorics":
        # Catch genuine truncation/arithmetic glitch like `99999 - 100` (NOT `99999 - 10000`!)
        if re.search(r"99999\s*-\s*100(?!00)\b", txt):
            flags.append("ARITH_GLITCH(99999-100)")
        if "90,000" not in txt and "90000" not in txt and "90{,}000" not in txt:
            flags.append("MISSING_90000")
    if pid == "jp_sankin_kotai":
        if "徳綱" in txt:
            flags.append("KANJI_GLITCH(徳綱)")
    if pid == "code_py_lru":
        if "class " not in txt:
            flags.append("MISSING_CLASS")
        if "OrderedDict" not in txt:
            flags.append("MISSING_ORDEREDDICT")
    return flags


def run_prompt_list(
    engine: Qwen4HybridEngine,
    verifier: SpeculativeVerifier,
    translator: CPUTranslatorBackend,
    label: str,
    prompts: list[dict[str, Any]],
    tree_k: int | str,
    max_new_tokens: int,
    warm_per_prompt: bool = False,
    idle_heal_s: float = 0.35,
) -> dict[str, Any]:
    print(f"\n--- {label} ---", flush=True)
    per_prompt: dict[str, Any] = {}
    for item in prompts:
        pid = item["id"]
        if warm_per_prompt:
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
            time.sleep(idle_heal_s)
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
        flags = check_quality_flags(pid, rec)
        rec["quality_flags"] = flags
        per_prompt[pid] = rec
        pp = rec["per_pass_ms"]
        c = rec["cache"]
        f_str = f" FLAGS={flags}" if flags else " OK"
        print(
            f"  {pid:18s} | {rec['eff_jp_tok_s']:6.2f} eff jp/s (eng {rec['eng_decode_tok_s']:5.2f}, "
            f"tau {rec['mean_tau']:5.2f}, pass={pp['pass_ms']:5.1f}ms) | "
            f"L1={c.get('gpu_l1_hit_rate', 0)*100:4.1f}% T1={c['tier1_hit_rate']*100:4.1f}% cov={c.get('mean_token_cov', 1.0):.3f} | "
            f"ms/p[gpu={pp['gpu_attn_ms']:.0f} gemm={pp['gemm_ms']:.0f} mtp={pp['mtp_draft_ms']:.1f} "
            f"ssd={pp['ssd_ms']:.1f} dec={pp['decomp_ms']:.1f} ple={pp['ple_io_ms']:.1f} tr={pp['transfer_ms']:.1f}]{f_str}",
            flush=True,
        )
    summ = summarize_regime(per_prompt)
    print(
        f"  ==> MEAN: {summ['mean_eff_jp_tok_s']:.2f} eff jp/s | "
        f"GF-3: {summ['greenfield_3prompt_mean_eff_jp_tok_s']:.2f} eff jp/s ({summ['greenfield_3prompt_mean_eng_tok_s']:.2f} eng) | "
        f"en2ja-4: {summ['en2ja_4prompt_mean_eff_jp_tok_s']:.2f} | peak: {summ['max_eff_jp_tok_s']:.2f} | "
        f"pass={summ['mean_pass_ms']:.1f}ms | L1={summ['mean_gpu_l1_hit_rate']*100:.1f}% T1={summ['mean_tier1_hit_rate']*100:.1f}% | "
        f"VRAM max {summ['max_torch_alloc_mib']:.0f} MiB (smi +{summ['max_nvidia_smi_delta_mib']:.0f} MiB)",
        flush=True,
    )
    return {"summary": summ, "per_prompt": per_prompt}


def save_results(out_path: Path, results: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--ram-budget-gb", type=float, default=22.0)
    parser.add_argument("--pack-dir", type=str, default=str(DEFAULT_PACK_DIR))
    parser.add_argument("--phase", choices=["all", "sweep", "final", "sub1gb"], default="all")
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    translator = CPUTranslatorBackend(intra_threads=2)
    print(f"[bench_v4] Loaded CPU translator: {translator.model_name} (0 MiB GPU VRAM)")

    out_path = ROOT_DIR / "reports" / "v4_bench_results.json"
    if args.phase != "all" and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {
            "config": {
                "max_new_tokens": args.max_new_tokens,
                "ram_budget_gb": args.ram_budget_gb,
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
            "greenfield_sweep": {},
            "regimes": {},
        }

    gf_prompts = [p for p in BENCH_PROMPTS if p["id"] in GREENFIELD_IDS]

    # =========================================================================
    # PHASE 1: Greenfield 50+ Sweep (`resident`, warm, max_new_tokens=128)
    # =========================================================================
    if args.phase in ("all", "sweep", "final"):
        print("\n" + "=" * 84)
        print("PHASE 1 & 2: `resident` v4 (Zero-Stall + GPU-Graphed MTP + Fused BA1 + Nucleus)")
        print("=" * 84)
        eng = Qwen4HybridEngine(
            pack_dir=args.pack_dir,
            vram_mode="resident",
            ram_budget_gb=args.ram_budget_gb,
            neuron_top_m=512,
            ssd_skip_cov=0.78,
            zero_stall_decode=True,
            zero_stall_floor=0.50,
            nucleus_p=0.88,
            min_k=5,
            max_k=7,
            batch_coalesce_cov=0.75,
            batch_coalesce_root_cov=1.0,
            use_cuda_graphs=True,
            gpu_l1_slots="auto",
            include_mtp_ram=True,
            reserve_translator_gb=0.15,
        )
        mtp = Qwen4MTPDrafter(eng, mtp_top_k=4, use_shortlist=True, gpu_mtp_slots="auto", use_cuda_graphs=True)
        ver = SpeculativeVerifier(eng, mtp, enable_pld=True, pld_min_n=4, pld_max_draft=24)
        results["config"]["resident_gpu_l1_slots"] = eng.gpu_l1.slots_per_layer if eng.gpu_l1 else 0
        results["config"]["resident_gpu_mtp_slots"] = mtp.gpu_mtp_slots
        results["config"]["resident_tier1_cap"] = eng.expert_cache.tier1_cap
        results["config"]["resident_tier2_cap"] = eng.expert_cache.tier2_cap

        try:
            # Pre-warm CUDA graph bucket (n_pad=9) once so steady-state runs have zero mid-turn graph capture!
            _ = run_single_turn(
                eng, ver, translator, BENCH_PROMPTS[0]["prompt"],
                lang_mode="auto", spec_mode="tree", tree_k=8, max_new_tokens=24, stream_stdout=False,
            )

            if args.phase in ("all", "final"):
                # 1. `balanced` preset (exact-512, Full Top-8, cov=0.75, no zero-stall) — Cold & Warm
                eng.clear_caches()
                eng.set_neuron_top_m(512)
                eng.set_ssd_skip_cov(0.75)
                eng.set_zero_stall(False, floor=0.45)
                eng.set_nucleus(1.0, 8, 8, l1_free=False)
                eng.set_batch_coalesce(1.0, 1.0)
                results["regimes"]["v4_resident_balanced_cold"] = run_prompt_list(
                    eng, ver, translator,
                    "[1A] v4 resident `balanced` (Exact-512, Full Top-8, cov=0.75, K=8) — COLD",
                    prompts=BENCH_PROMPTS, tree_k=8, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
                )
                save_results(out_path, results)

                results["regimes"]["v4_resident_balanced_warm"] = run_prompt_list(
                    eng, ver, translator,
                    "[1B] v4 resident `balanced` (Exact-512, Full Top-8, cov=0.75, K=8) — WARM",
                    prompts=BENCH_PROMPTS, tree_k=8, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
                    idle_heal_s=0.60,
                )
                save_results(out_path, results)

                # 2. `turbo50` preset (Exact-512, Zero-Stall, Boundary-Protected Nucleus 5..7 p=0.88 + Tier-1 Leaf Coalesce 0.75/1.0) — Cold & Warm
                eng.clear_caches()
                eng.set_neuron_top_m(512)
                eng.set_ssd_skip_cov(0.78)
                eng.set_zero_stall(True, floor=0.50)
                eng.set_nucleus(0.88, 5, 7, l1_free=True)
                eng.set_batch_coalesce(0.75, 1.0)
                results["regimes"]["v4_resident_turbo50_cold"] = run_prompt_list(
                    eng, ver, translator,
                    "[2A] v4 resident `turbo50` (Exact-512, Zero-Stall, Nuc 5..7 p=0.88, Coal 0.75/1.0, K=8) — COLD",
                    prompts=BENCH_PROMPTS, tree_k=8, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
                )
                save_results(out_path, results)

                results["regimes"]["v4_resident_turbo50_warm"] = run_prompt_list(
                    eng, ver, translator,
                    "[2B] v4 resident `turbo50` (Exact-512, Zero-Stall, Nuc 5..7 p=0.88, Coal 0.75/1.0, K=8) — WARM",
                    prompts=BENCH_PROMPTS, tree_k=8, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
                    idle_heal_s=0.60,
                )
                save_results(out_path, results)

                # 3. `turbo50-fast` Greenfield Frontier (Exact-512, Zero-Stall, Nuc 4..6 p=0.82, Coal 0.70/1.0) — WARM
                eng.set_neuron_top_m(512)
                eng.set_ssd_skip_cov(0.75)
                eng.set_zero_stall(True, floor=0.45)
                eng.set_nucleus(0.82, 4, 6, l1_free=True)
                eng.set_batch_coalesce(0.70, 1.0)
                results["regimes"]["v4_resident_turbo50_nuc46_warm"] = run_prompt_list(
                    eng, ver, translator,
                    "[2C] v4 resident `turbo50-nuc46` (Exact-512, Zero-Stall, Nuc 4..6 p=0.82, Coal 0.70/1.0, K=8) — WARM",
                    prompts=BENCH_PROMPTS, tree_k=8, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
                    idle_heal_s=0.60,
                )
                save_results(out_path, results)
        finally:
            del ver, mtp
            eng.close()
            del eng
            gc.collect()
            torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 3: `sub1gb` (< 1 GB VRAM) Verification + v4 Speedup Benchmark
    # =========================================================================
    if args.phase in ("all", "sub1gb"):
        print("\n" + "=" * 84)
        print("PHASE 3: `sub1gb` (< 1 GB VRAM) 4K Audit + v4 Zero-Stall & Fused-Graph Speedup")
        print("=" * 84)
        eng_sub = Qwen4HybridEngine(
            pack_dir=args.pack_dir,
            vram_mode="sub1gb",
            ram_budget_gb=args.ram_budget_gb,
            neuron_top_m=512,
            ssd_skip_cov=0.78,
            zero_stall_decode=True,
            zero_stall_floor=0.50,
            nucleus_p=0.88,
            min_k=5,
            max_k=7,
            batch_coalesce_cov=0.75,
            batch_coalesce_root_cov=1.0,
            use_cuda_graphs=True,
            include_mtp_ram=True,
            reserve_translator_gb=0.15,
        )
        mtp_sub = Qwen4MTPDrafter(eng_sub, mtp_top_k=4, use_shortlist=True, gpu_mtp_slots=0, use_cuda_graphs=True)
        ver_sub = SpeculativeVerifier(eng_sub, mtp_sub, enable_pld=True, pld_min_n=4, pld_max_draft=16)

        results["vram_4k_audit"]["sub1gb"] = verify_4k_context_vram(eng_sub)
        save_results(out_path, results)

        try:
            eng_sub.clear_caches()
            eng_sub.set_neuron_top_m(512)
            eng_sub.set_ssd_skip_cov(0.78)
            eng_sub.set_zero_stall(True, floor=0.50)
            eng_sub.set_nucleus(0.88, 5, 7, l1_free=True)
            eng_sub.set_batch_coalesce(0.75, 1.0)
            results["regimes"]["v4_sub1gb_cold"] = run_prompt_list(
                eng_sub, ver_sub, translator,
                "[3A] v4 `sub1gb` (<1 GB VRAM, Exact-512, Zero-Stall, Nuc 5..7 p=0.88, Coal 0.75/1.0, K=8) — COLD",
                prompts=BENCH_PROMPTS, tree_k=8, max_new_tokens=args.max_new_tokens, warm_per_prompt=False,
            )
            save_results(out_path, results)

            results["regimes"]["v4_sub1gb_warm"] = run_prompt_list(
                eng_sub, ver_sub, translator,
                "[3B] v4 `sub1gb` (<1 GB VRAM, Exact-512, Zero-Stall, Nuc 5..7 p=0.88, Coal 0.75/1.0, K=8) — WARM",
                prompts=BENCH_PROMPTS, tree_k=8, max_new_tokens=args.max_new_tokens, warm_per_prompt=True,
                idle_heal_s=0.60,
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
    print(f"\n[bench_v4] Complete in {results['total_bench_wall_s']}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
