"""Experiment 1a: Collect exact unquantized BF16 routing traces across 12 diverse prompts.

Saves per-prompt traces to traces/exp1a_<id>.npz (gitignored) and metadata/text to
traces/exp1a_manifest.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_streaming import Qwen4StreamingEngine

TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"

PROMPTS = [
    # 3x Python / systems / CUDA coding
    {
        "id": "code_py_lru",
        "domain": "coding",
        "max_new_tokens": 96,
        "prompt": (
            "Write a clean, thread-safe LRU cache class in Python using `collections.OrderedDict` "
            "and `threading.RLock`, supporting `get(key)` and `put(key, value)` with fixed capacity."
        ),
    },
    {
        "id": "code_cuda_gemv",
        "domain": "coding",
        "max_new_tokens": 96,
        "prompt": (
            "Write a CUDA C++ kernel for matrix-vector multiplication `y = A * x` where each warp "
            "computes one output row using `__shfl_down_sync` warp reduction, and briefly explain coalescing."
        ),
    },
    {
        "id": "code_sys_mmap",
        "domain": "coding",
        "max_new_tokens": 96,
        "prompt": (
            "Write a Python class using `mmap` and `struct` to perform zero-copy random reads of "
            "fixed-size binary records (uint64 key, float32 score) from a read-only file."
        ),
    },
    # 3x Math / logical reasoning
    {
        "id": "math_trains",
        "domain": "math",
        "max_new_tokens": 96,
        "prompt": (
            "Solve step by step: Train A leaves Station X at 08:00 heading east at 90 km/h. "
            "Train B leaves Station Y (450 km east of X) at 09:00 heading west at 120 km/h. "
            "At what exact time do they meet, and how many kilometers from Station X?"
        ),
    },
    {
        "id": "math_combinatorics",
        "domain": "math",
        "max_new_tokens": 96,
        "prompt": (
            "Solve step by step: How many 5-digit positive integers (from 10000 to 99999) contain "
            "the digit 7 at least once? Show the complementary counting calculation clearly."
        ),
    },
    {
        "id": "math_boxes",
        "domain": "math",
        "max_new_tokens": 96,
        "prompt": (
            "Solve step by step: Three opaque boxes are labeled 'Apples', 'Oranges', and 'Mixed', "
            "and EVERY label is guaranteed to be wrong. You may pull out one single fruit from one box. "
            "Which box should you pick from, and how do you deduce all three correct labels?"
        ),
    },
    # 3x Japanese everyday / factual QA & writing
    {
        "id": "jp_sankin_kotai",
        "domain": "japanese",
        "max_new_tokens": 96,
        "prompt": (
            "江戸時代の参勤交代制度の目的と、それが日本の交通網や江戸の経済・文化の発展に"
            "与えた影響を、3つのポイントで簡潔に説明してください。"
        ),
    },
    {
        "id": "jp_recipe",
        "domain": "japanese",
        "max_new_tokens": 96,
        "prompt": (
            "忙しい平日の夜に15分で作れる、和風の豚肉とキャベツの生姜炒めレシピ（2人分）を、"
            "材料・手順・美味しく作るコツの順で簡潔に教えてください。"
        ),
    },
    {
        "id": "jp_business_email",
        "domain": "japanese",
        "max_new_tokens": 96,
        "prompt": (
            "取引先の担当者に向けて、来週予定していたオンライン打ち合わせの日程変更をお願いする"
            "丁寧なビジネスメールの文面を作成してください（候補日を2〜3つ提示してください）。"
        ),
    },
    # 2x Technical research / analysis
    {
        "id": "tech_hybrid_attn",
        "domain": "technical",
        "max_new_tokens": 96,
        "prompt": (
            "Compare the KV-cache footprint, memory bandwidth, and long-context recall trade-offs "
            "of hybrid Gated DeltaNet (linear recurrent attention) + Sparse Attention architectures "
            "in 1M-context MoE language models."
        ),
    },
    {
        "id": "tech_moe_cache",
        "domain": "technical",
        "max_new_tokens": 96,
        "prompt": (
            "Explain why a pure LRU cache thrashes during sequential layer-by-layer MoE inference "
            "when cache capacity is smaller than one token's active expert set, and propose two "
            "cache admission or eviction policies that prevent thrashing."
        ),
    },
    # 1x Explicit Topic-Shift / Pivot prompt (Japanese recipe -> CUDA memory coalescing)
    {
        "id": "pivot_jp_to_cuda",
        "domain": "pivot",
        "max_new_tokens": 128,
        "prompt": (
            "Part 1 (Japanese, ~40 characters): 豆腐とわかめの味噌汁の作り方を2行で書いてください。\n\n"
            "Immediately after Part 1, print `---PIVOT---` on its own line, then switch completely "
            "to Part 2 (English): Explain GPU global memory coalescing across 32 threads in a CUDA warp "
            "and why Structure-of-Arrays (SoA) outperforms Array-of-Structures (AoS)."
        ),
    },
]


def main():
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    engine = Qwen4StreamingEngine(gpu_cache_experts=240)
    manifest: list[dict] = []
    t_all = time.perf_counter()

    try:
        for idx, item in enumerate(PROMPTS):
            pid = item["id"]
            npz_path = TRACES_DIR / f"exp1a_{pid}.npz"
            print(f"\n[{idx+1}/{len(PROMPTS)}] Running {pid} (domain={item['domain']}, max_new={item['max_new_tokens']})...")

            input_ids = engine.format_chat(item["prompt"], reasoning_effort="off")
            engine.expert_store.reset_stats()
            res = engine.generate_greedy(
                input_ids,
                max_new_tokens=item["max_new_tokens"],
                record_traces=True,
                record_full_probs=True,
                return_logits=False,
            )

            tr = res["traces"]
            np.savez_compressed(
                npz_path,
                prompt_ids=input_ids[0].cpu().numpy().astype(np.int32),
                generated_ids=np.array(res["generated_ids"], dtype=np.int32),
                prompt_len=np.int32(res["prompt_len"]),
                top16_ids=tr["top16_ids"],          # (40, T, 16) uint8
                top16_probs=tr["top16_probs"],      # (40, T, 16) float32
                top8_mass=tr["top8_mass"],          # (40, T) float32
                router_entropy=tr["router_entropy"],# (40, T) float32
                full_probs=tr["full_probs"],        # (40, T, 256) float16
            )

            rec = {
                "id": pid,
                "domain": item["domain"],
                "prompt": item["prompt"],
                "prompt_len": res["prompt_len"],
                "gen_len": len(res["generated_ids"]),
                "generated_ids": res["generated_ids"],
                "generated_text": res["generated_text"],
                "prefill_s": round(res["prefill_s"], 3),
                "decode_s": round(res["decode_s"], 3),
                "decode_tok_s": round(res["decode_tok_s"], 3),
                "gpu_hits": engine.expert_store.gpu_hits,
                "cpu_hits": engine.expert_store.cpu_hits,
                "disk_misses": engine.expert_store.disk_misses,
                "npz_file": npz_path.name,
            }
            manifest.append(rec)
            # Save manifest incrementally so progress is never lost
            with open(TRACES_DIR / "exp1a_manifest.json", "w", encoding="utf-8") as mf:
                json.dump(manifest, mf, ensure_ascii=False, indent=2)

            preview = res["generated_text"].replace("\n", " ")[:140]
            print(
                f"  Done: prompt={res['prompt_len']} tok, gen={len(res['generated_ids'])} tok | "
                f"prefill={res['prefill_s']:.1f}s, decode={res['decode_s']:.1f}s ({res['decode_tok_s']:.2f} tok/s) | "
                f"hits(G/C/D)={rec['gpu_hits']}/{rec['cpu_hits']}/{rec['disk_misses']}"
            )
            print(f"  Preview: {preview}")

        print(f"\nAll {len(PROMPTS)} prompts completed in {time.perf_counter() - t_all:.1f}s!")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
