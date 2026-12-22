"""Comprehensive 5-Prompt End-to-End Benchmark for `llm-at-home` v1 Unquantized BF16 Engine.

Benchmarks 5 diverse real prompts:
  1. `code_py_lru`       (coding -> auto routes en2ja)
  2. `math_combinatorics`(math   -> auto routes en2ja)
  3. `tech_hybrid_attn`  (tech   -> auto routes en2ja)
  4. `edit_rag_refactor` (edit   -> auto routes en2ja, triggers Zero-VRAM PLD!)
  5. `jp_sankin_kotai`   (JP hist-> auto routes native)

Compares:
  A. `sub1gb` (<1 GB VRAM) Baseline B=1 (`spec=off`, `native`)
  B. `sub1gb` (<1 GB VRAM) + MTP+PLD Tree (`K=8`) + `native`
  C. `sub1gb` (<1 GB VRAM) + MTP+PLD Tree (`K=8`) + `en2ja` (or `auto` for jp_sankin_kotai)
  D. `resident` (~4.6 GiB VRAM) + MTP+PLD Tree (`K=8`) + `en2ja` & `native`

Also verifies:
  - Exact < 1,024 MiB peak VRAM at 4,096-token KV context in `sub1gb` mode
    (both `torch.cuda.max_memory_allocated()` and `nvidia-smi`).
  - Warm-cache steady-state throughput vs cold-start throughput.
  - Real side-by-side EN -> JA translated outputs with preserved Markdown, code blocks, and LaTeX!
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

from src.cli import run_single_turn
from src.engine import Qwen4HybridEngine, Qwen4StateCache
from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier
from src.translator import CPUTranslatorBackend, resolve_lang_mode

EDIT_SNIPPET = """```python
import time
from collections import OrderedDict
from threading import RLock
from typing import Any, Optional

class DiskBackedCache:
    def __init__(self, max_items: int = 256, ttl_seconds: float = 60.0):
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._lock = RLock()
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            value, expires_at = entry
            if time.monotonic() > expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            expires_at = time.monotonic() + self.ttl_seconds
            self._store[key] = (value, expires_at)
            self._store.move_to_end(key)
            if len(self._store) > self.max_items:
                self._store.popitem(last=False)
```"""

BENCH_PROMPTS = [
    {
        "id": "code_py_lru",
        "domain": "coding",
        "prompt": (
            "Pythonで `collections.OrderedDict` と `threading.RLock` を使い、"
            "`get(key)` と `put(key, value)` を固定容量でサポートするスレッドセーフなLRUキャッシュクラスを実装し、簡潔に説明してください。"
        ),
    },
    {
        "id": "math_combinatorics",
        "domain": "math",
        "prompt": (
            "ステップバイステップで解いてください：10000から99999までの5桁の正の整数のうち、"
            "数字の7を少なくとも1回含むものは何個ありますか？余事象を使った計算を数式で明確に示してください。"
        ),
    },
    {
        "id": "tech_hybrid_attn",
        "domain": "technical",
        "prompt": (
            "Gated DeltaNetの線形アテンション層と周期的なスパースフルアテンション（QSA）層を組み合わせたハイブリッドアーキテクチャが、"
            "長文コンテキストでメモリ消費を抑えつつ正確な検索性能を維持できる理由を3つのポイントで説明してください。"
        ),
    },
    {
        "id": "edit_rag_refactor",
        "domain": "edit_rag",
        "prompt": (
            "以下のPythonクラスをリファクタリングし、(1) `put(key, value, ttl_seconds=None)` でキー単位のTTL上書き対応、"
            "(2) `stats()` メソッドで hits/misses/size を返す機能、(3) `put()` 時に容量チェック前に期限切れエントリを削除する処理を追加してください。\n\n"
            + EDIT_SNIPPET
        ),
    },
    {
        "id": "jp_sankin_kotai",
        "domain": "japanese_history",
        "prompt": (
            "江戸時代の参勤交代制度の目的と、それが日本の交通網や江戸の経済・文化の発展に"
            "与えた影響を、3つのポイントで簡潔に説明してください。"
        ),
    },
]


def verify_4k_context_vram(engine: Qwen4HybridEngine) -> dict[str, Any]:
    """Explicitly allocate a full 4,096-token QSA KV + 30-layer DeltaNet + PLE state cache in sub1gb mode."""
    torch.cuda.reset_peak_memory_stats(engine.device)
    st = Qwen4StateCache(engine.config, engine.device)
    st.ensure_kv_capacity(4096)
    for l in range(engine.num_layers):
        if engine.config.layer_types[l] == "linear_attention":
            st.rec_states[l] = torch.zeros((1, 32, 128, 128), dtype=torch.float32, device=engine.device)
            st.conv_states[l] = torch.zeros((1, 8192, 3), dtype=torch.bfloat16, device=engine.device)
    st.ple_conv_state = torch.zeros((1, 8192, 9), dtype=torch.bfloat16, device=engine.device)
    _ = st.get_tree_S_scratch(9)  # K=8 tree verification scratch
    torch.cuda.synchronize()
    tel = engine.get_vram_telemetry()
    del st
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[4K-ctx VRAM Audit | {engine.vram_mode}] "
        f"torch_alloc={tel['torch_alloc_mib']:.1f} MiB, "
        f"torch_max_alloc={tel['torch_max_alloc_mib']:.1f} MiB, "
        f"torch_reserved={tel['torch_reserved_mib']:.1f} MiB, "
        f"nvidia-smi delta={tel['nvidia_smi_delta_mib']} MiB (total={tel['nvidia_smi_total_mib']} MiB)"
    )
    return tel


def compact_record(res: dict[str, Any]) -> dict[str, Any]:
    g = res["generation"]
    tr = res["translation"]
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
        "pld_triggers": g.get("pld_triggers", 0),
        "mtp_triggers": g.get("mtp_triggers", 0),
        "vram": g["vram"],
        "cache": g["cache"],
        "timing": g["timing"],
        "translation_stats": (
            {k: v for k, v in tr.items() if k != "translated_text"} if tr is not None else None
        ),
        "english_text": res["english_text"],
        "output_text": res["output_text"],
        "footer": res["footer"],
    }


def summarize_regime(per_prompt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    vals = list(per_prompt.values())
    return {
        "mean_eng_decode_tok_s": round(float(np.mean([v["eng_decode_tok_s"] for v in vals])), 3),
        "mean_eff_jp_tok_s": round(float(np.mean([v["eff_jp_tok_s"] for v in vals])), 3),
        "mean_tau": round(float(np.mean([v["mean_tau"] for v in vals])), 3),
        "mean_ram_hit_rate": round(float(np.mean([v["cache"]["ram_hit_rate"] for v in vals])), 4),
        "mean_ssd_miss_rate": round(float(np.mean([v["cache"]["ssd_miss_rate"] for v in vals])), 4),
        "mean_ttft_s": round(float(np.mean([v["ttft_s"] for v in vals])), 3),
        "max_torch_alloc_mib": round(max(v["vram"]["torch_max_alloc_mib"] for v in vals), 2),
        "max_nvidia_smi_total_mib": max(
            (v["vram"]["nvidia_smi_total_mib"] or 0.0) for v in vals
        ),
        "max_process_rss_gib": round(max(v["vram"]["process_rss_gib"] for v in vals), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--ram-budget-gb", type=float, default=18.0)
    parser.add_argument("--tree-k", type=int, default=8)
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    translator = CPUTranslatorBackend(intra_threads=4)
    print(f"[bench_v1] Loaded CPU translator: {translator.model_name} (0 MiB GPU VRAM)")

    results: dict[str, Any] = {
        "config": {
            "max_new_tokens": args.max_new_tokens,
            "ram_budget_gb": args.ram_budget_gb,
            "tree_k": args.tree_k,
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
    }

    # =========================================================================
    # PHASE 1: `sub1gb` (< 1 GB VRAM) Mode
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHASE 1: `sub1gb` (< 1 GB VRAM) Mode")
    print("=" * 72)
    eng_sub = Qwen4HybridEngine(
        vram_mode="sub1gb",
        ram_budget_gb=args.ram_budget_gb,
        include_mtp_ram=True,
        reserve_translator_gb=0.3,
    )
    mtp_sub = Qwen4MTPDrafter(eng_sub)
    ver_sub = SpeculativeVerifier(eng_sub, mtp_sub, enable_pld=True, pld_min_n=4, pld_max_draft=16)

    results["vram_4k_audit"]["sub1gb"] = verify_4k_context_vram(eng_sub)

    try:
        # 1A: Baseline B=1 (spec=off, native) on 5 prompts
        reg_b1: dict[str, Any] = {}
        print("\n--- [1A] sub1gb Baseline B=1 (native, spec=off) ---")
        for item in BENCH_PROMPTS:
            pid = item["id"]
            res = run_single_turn(
                eng_sub,
                ver_sub,
                translator,
                item["prompt"],
                lang_mode="native",
                spec_mode="off",
                max_new_tokens=args.max_new_tokens,
                stream_stdout=False,
            )
            reg_b1[pid] = compact_record(res)
            print(f"  {pid:20s} | {res['footer']}")
        results["regimes"]["sub1gb_b1_native"] = {
            "summary": summarize_regime(reg_b1),
            "per_prompt": reg_b1,
        }

        # 1B: sub1gb + MTP+PLD Tree (K=8) + native
        reg_sub_nat: dict[str, Any] = {}
        print(f"\n--- [1B] sub1gb + MTP+PLD Tree(K={args.tree_k}) + native ---")
        for item in BENCH_PROMPTS:
            pid = item["id"]
            res = run_single_turn(
                eng_sub,
                ver_sub,
                translator,
                item["prompt"],
                lang_mode="native",
                spec_mode="tree",
                tree_k=args.tree_k,
                max_new_tokens=args.max_new_tokens,
                stream_stdout=False,
            )
            reg_sub_nat[pid] = compact_record(res)
            print(f"  {pid:20s} | {res['footer']}")
        results["regimes"]["sub1gb_tree_native"] = {
            "summary": summarize_regime(reg_sub_nat),
            "per_prompt": reg_sub_nat,
        }

        # 1C: sub1gb + MTP+PLD Tree (K=8) + auto (en2ja for tech/code/math/edit, native for jp_sankin_kotai)
        reg_sub_auto: dict[str, Any] = {}
        print(f"\n--- [1C] sub1gb + MTP+PLD Tree(K={args.tree_k}) + auto (en2ja/native) ---")
        for item in BENCH_PROMPTS:
            pid = item["id"]
            res = run_single_turn(
                eng_sub,
                ver_sub,
                translator,
                item["prompt"],
                lang_mode="auto",
                spec_mode="tree",
                tree_k=args.tree_k,
                max_new_tokens=args.max_new_tokens,
                stream_stdout=False,
            )
            reg_sub_auto[pid] = compact_record(res)
            print(f"  {pid:20s} | {res['footer']}")
        results["regimes"]["sub1gb_tree_auto_en2ja"] = {
            "summary": summarize_regime(reg_sub_auto),
            "per_prompt": reg_sub_auto,
        }

        # 1D: Warm-cache repeat check on code_py_lru (en2ja) to measure steady-state warm RAM speed in sub1gb!
        print("\n--- [1D] sub1gb Warm-Cache Repeat (code_py_lru, en2ja) ---")
        warm_sub = run_single_turn(
            eng_sub,
            ver_sub,
            translator,
            BENCH_PROMPTS[0]["prompt"],
            lang_mode="en2ja",
            spec_mode="tree",
            tree_k=args.tree_k,
            max_new_tokens=args.max_new_tokens,
            stream_stdout=False,
        )
        results["warm_repeat_sub1gb_code_py_lru"] = compact_record(warm_sub)
        print(f"  warm code_py_lru     | {warm_sub['footer']}")
    finally:
        del ver_sub, mtp_sub
        eng_sub.close()
        del eng_sub
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: `resident` (~4.5 GiB VRAM) Mode
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHASE 2: `resident` (~4.5 GiB VRAM) Mode")
    print("=" * 72)
    eng_res = Qwen4HybridEngine(
        vram_mode="resident",
        ram_budget_gb=args.ram_budget_gb,
        include_mtp_ram=True,
        reserve_translator_gb=0.3,
    )
    mtp_res = Qwen4MTPDrafter(eng_res)
    ver_res = SpeculativeVerifier(eng_res, mtp_res, enable_pld=True, pld_min_n=4, pld_max_draft=16)

    try:
        # 2A: resident + MTP+PLD Tree (K=8) + native
        reg_res_nat: dict[str, Any] = {}
        print(f"\n--- [2A] resident + MTP+PLD Tree(K={args.tree_k}) + native ---")
        for item in BENCH_PROMPTS:
            pid = item["id"]
            res = run_single_turn(
                eng_res,
                ver_res,
                translator,
                item["prompt"],
                lang_mode="native",
                spec_mode="tree",
                tree_k=args.tree_k,
                max_new_tokens=args.max_new_tokens,
                stream_stdout=False,
            )
            reg_res_nat[pid] = compact_record(res)
            print(f"  {pid:20s} | {res['footer']}")
        results["regimes"]["resident_tree_native"] = {
            "summary": summarize_regime(reg_res_nat),
            "per_prompt": reg_res_nat,
        }

        # 2B: resident + MTP+PLD Tree (K=8) + auto (en2ja/native)
        reg_res_auto: dict[str, Any] = {}
        print(f"\n--- [2B] resident + MTP+PLD Tree(K={args.tree_k}) + auto (en2ja/native) ---")
        for item in BENCH_PROMPTS:
            pid = item["id"]
            res = run_single_turn(
                eng_res,
                ver_res,
                translator,
                item["prompt"],
                lang_mode="auto",
                spec_mode="tree",
                tree_k=args.tree_k,
                max_new_tokens=args.max_new_tokens,
                stream_stdout=False,
            )
            reg_res_auto[pid] = compact_record(res)
            print(f"  {pid:20s} | {res['footer']}")
        results["regimes"]["resident_tree_auto_en2ja"] = {
            "summary": summarize_regime(reg_res_auto),
            "per_prompt": reg_res_auto,
        }

        # 2C: Warm-cache repeat on code_py_lru (en2ja) in resident mode
        print("\n--- [2C] resident Warm-Cache Repeat (code_py_lru, en2ja) ---")
        warm_res = run_single_turn(
            eng_res,
            ver_res,
            translator,
            BENCH_PROMPTS[0]["prompt"],
            lang_mode="en2ja",
            spec_mode="tree",
            tree_k=args.tree_k,
            max_new_tokens=args.max_new_tokens,
            stream_stdout=False,
        )
        results["warm_repeat_resident_code_py_lru"] = compact_record(warm_res)
        print(f"  warm code_py_lru     | {warm_res['footer']}")
    finally:
        del ver_res, mtp_res
        eng_res.close()
        del eng_res
        gc.collect()
        torch.cuda.empty_cache()

    results["total_bench_wall_s"] = round(time.perf_counter() - t_all0, 2)
    out_path = ROOT_DIR / "reports" / "v1_bench_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[bench_v1] Complete in {results['total_bench_wall_s']}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
