"""Offline Constellation Profile Builder for `llm-at-home` v5 Fast Startup Pre-Warming.

Runs real Qwen4-35B-A3B routing traces across 4 domain suites (`code`, `math`, `jp`, `general`)
using strictly read-only access to `D:\\Models\\Qwen4-35B-A3B`, ranks per-layer `(layer, expert_id)`
constellations by router probability mass, and writes:
    `D:\\Models\\Qwen4-35B-A3B-packed\\constellation_profiles.json`

Usage:
    python scripts/build_constellation_profiles.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.engine import Qwen4HybridEngine
from src.expert_cache import DEFAULT_PACK_DIR, DEFAULT_PROFILES_PATH
from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier
from src.translator import EN2JA_SYSTEM_PROMPT, EN2JA_USER_SUFFIX

PROFILE_PROMPTS: dict[str, list[dict[str, Any]]] = {
    "code": [
        {
            "id": "code_py_ds",
            "use_en2ja": True,
            "max_new_tokens": 64,
            "prompt": (
                "Python標準ライブラリのみでスレッドセーフなTTL付きLRUキャッシュ `class TTLLRUCache` を実装してください。"
                "余計な説明を省き ```python ... ``` ブロックで簡潔に出力してください。"
            ),
        },
        {
            "id": "code_cuda_sys",
            "use_en2ja": False,
            "max_new_tokens": 64,
            "prompt": (
                "Write a CUDA C++ kernel for warp-reduced matrix-vector multiplication `y = A * x` "
                "using `__shfl_down_sync`, and briefly explain global memory coalescing."
            ),
        },
        {
            "id": "code_algo_graph",
            "use_en2ja": True,
            "max_new_tokens": 64,
            "prompt": (
                "Pythonで `heapq` を用いたDijkstra最短経路関数 `shortest_path(graph, start, end)` と"
                "Kahn法トポロジカルソート `topological_sort(num_nodes, edges)` を簡潔に実装してください。"
            ),
        },
    ],
    "math": [
        {
            "id": "math_comb_mod",
            "use_en2ja": True,
            "max_new_tokens": 64,
            "prompt": (
                "10000から99999までの5桁の正の整数のうち、数字7を少なくとも1つ含む個数を余事象で求め、"
                "続けて 7^100 を 13 で割った余りをフェルマーの小定理で簡潔に求めてください。"
            ),
        },
        {
            "id": "math_prob_alg",
            "use_en2ja": False,
            "max_new_tokens": 64,
            "prompt": (
                "Two fair 6-sided dice are rolled. Find the probability that the sum is at least 9. "
                "Then solve: 24h + 11p = 768 and h + p = 45. Show concise algebraic steps."
            ),
        },
        {
            "id": "math_geom_bayes",
            "use_en2ja": True,
            "max_new_tokens": 64,
            "prompt": (
                "上底10、下底26、斜辺17の等脚台形の面積を求め、続けて有病率1%・感度90%・偽陽性率10%の"
                "検査で陽性となったときに実際に罹患している確率をベイズの定理で簡潔に計算してください。"
            ),
        },
    ],
    "jp": [
        {
            "id": "jp_keigo",
            "use_en2ja": False,
            "max_new_tokens": 64,
            "prompt": (
                "取引先の株式会社ABCの山田部長宛に、来週火曜日14時の打ち合わせを来週水曜日14時へ"
                "日程変更をお願いする丁寧なビジネスメールを敬語で作成してください。"
            ),
        },
        {
            "id": "jp_history",
            "use_en2ja": False,
            "max_new_tokens": 64,
            "prompt": (
                "江戸時代の参勤交代制度および明治維新の廃藩置県の目的と、日本の近代化・交通網・経済文化に"
                "与えた影響を、日本史の観点から3つの要点でわかりやすく解説してください。"
            ),
        },
        {
            "id": "jp_writing",
            "use_en2ja": False,
            "max_new_tokens": 64,
            "prompt": (
                "忙しい平日の夜に15分で作れる和風の豚肉とキャベツの生姜炒めのレシピを、"
                "自然な日本語で材料・手順・美味しく作るコツの順に簡潔に紹介してください。"
            ),
        },
    ],
    "general_extra": [
        {
            "id": "gen_tech_qa",
            "use_en2ja": True,
            "max_new_tokens": 64,
            "prompt": (
                "GPUのメモリ帯域幅がLLMのデコード速度のボトルネックになる理由と、"
                "Gitの `git reset --soft` と `git reset --hard` の違いを簡潔に説明してください。"
            ),
        },
        {
            "id": "gen_en_qa",
            "use_en2ja": False,
            "max_new_tokens": 64,
            "prompt": (
                "Compare the KV-cache memory footprint and long-context recall trade-offs of "
                "hybrid linear attention (Gated DeltaNet) and full attention in MoE transformers."
            ),
        },
    ],
}


def _normalize_layer_scores(scores: list[dict[int, float]]) -> list[dict[int, float]]:
    out: list[dict[int, float]] = []
    for d in scores:
        tot = sum(d.values())
        if tot <= 0.0:
            out.append({})
        else:
            out.append({eid: val / tot for eid, val in d.items()})
    return out


def _pack_profile(
    description: str,
    layer_scores: list[dict[int, float]],
    top_k: int = 80,
) -> dict[str, Any]:
    per_layer_ranked: list[list[int]] = []
    per_layer_weights: list[list[float]] = []
    l1_top_per_layer: list[list[int]] = []
    cov16_list: list[float] = []
    cov32_list: list[float] = []
    cov40_list: list[float] = []

    for d in layer_scores:
        ranked = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
        tot = sum(v for _, v in ranked) or 1.0
        cov16_list.append(sum(v for _, v in ranked[:16]) / tot)
        cov32_list.append(sum(v for _, v in ranked[:32]) / tot)
        cov40_list.append(sum(v for _, v in ranked[:40]) / tot)
        top = ranked[:top_k]
        max_v = top[0][1] if top and top[0][1] > 0 else 1.0
        # Ensure we always have a clean ordered list
        per_layer_ranked.append([int(e) for e, _ in top])
        per_layer_weights.append([round(float(v) / max_v, 4) for _, v in top])
        l1_top_per_layer.append([int(e) for e, _ in top[:8]])

    return {
        "description": description,
        "top_k_per_layer": top_k,
        "stats": {
            "mean_top16_mass": round(sum(cov16_list) / len(cov16_list), 4),
            "mean_top32_mass": round(sum(cov32_list) / len(cov32_list), 4),
            "mean_top40_mass": round(sum(cov40_list) / len(cov40_list), 4),
            "shallow_L0_9_top32_mass": round(sum(cov32_list[:10]) / 10.0, 4),
            "deep_L30_39_top32_mass": round(sum(cov32_list[30:]) / 10.0, 4),
        },
        "per_layer_ranked": per_layer_ranked,
        "per_layer_weights": per_layer_weights,
        "l1_top_per_layer": l1_top_per_layer,
    }


def main():
    parser = argparse.ArgumentParser(description="Build domain constellation warm-up profiles")
    parser.add_argument("--pack-dir", type=str, default=str(DEFAULT_PACK_DIR))
    parser.add_argument("--output", type=str, default=str(DEFAULT_PROFILES_PATH))
    parser.add_argument("--ram-budget-gb", type=float, default=18.0)
    parser.add_argument("--top-k", type=int, default=80)
    args = parser.parse_args()

    t_all = time.perf_counter()
    engine = Qwen4HybridEngine(
        pack_dir=args.pack_dir,
        vram_mode="resident",
        ram_budget_gb=args.ram_budget_gb,
        ssd_skip_cov=0.75,
        zero_stall_decode=False,
        neuron_top_m=512,
        gpu_l1_slots="auto",
        include_mtp_ram=True,
        verbose=True,
    )
    mtp = Qwen4MTPDrafter(engine, mtp_top_k=4, use_shortlist=True, gpu_mtp_slots="auto", verbose=True)
    verifier = SpeculativeVerifier(engine, mtp, enable_pld=True)

    domain_scores: dict[str, list[dict[int, float]]] = {}
    num_layers = engine.num_layers

    try:
        for domain, prompts in PROFILE_PROMPTS.items():
            acc: list[dict[int, float]] = [{} for _ in range(num_layers)]
            print(f"\n=== Tracing domain `{domain}` ({len(prompts)} prompts) ===", flush=True)
            for p_item in prompts:
                use_en2ja = bool(p_item["use_en2ja"])
                sys_p = EN2JA_SYSTEM_PROMPT if use_en2ja else None
                eff_p = (p_item["prompt"] + EN2JA_USER_SUFFIX) if use_en2ja else p_item["prompt"]
                inp = engine.format_chat(eff_p, reasoning_effort="off", system=sys_p)

                # Clear decode_freq before each prompt so each prompt contributes cleanly and equally!
                for l in range(num_layers):
                    engine.expert_cache._decode_freq[l].clear()

                t0 = time.perf_counter()
                res = verifier.generate(
                    inp,
                    max_new_tokens=int(p_item["max_new_tokens"]),
                    spec_mode="tree",
                    tree_k=8,
                )
                dt = time.perf_counter() - t0

                # Combine prefill (1.0x) + decode (2.0x), normalized per prompt so every prompt has equal weight!
                p_layer_scores: list[dict[int, float]] = []
                for l in range(num_layers):
                    d: dict[int, float] = {}
                    for eid, v in engine.expert_cache._prefill_freq[l].items():
                        d[eid] = d.get(eid, 0.0) + float(v)
                    for eid, v in engine.expert_cache._decode_freq[l].items():
                        d[eid] = d.get(eid, 0.0) + 2.0 * float(v)
                    p_layer_scores.append(d)
                p_norm = _normalize_layer_scores(p_layer_scores)
                for l in range(num_layers):
                    for eid, v in p_norm[l].items():
                        acc[l][eid] = acc[l].get(eid, 0.0) + v

                print(
                    f"  [{p_item['id']}] gen={res['n_generated']} tok | {res['decode_tok_s']:.1f} tok/s | "
                    f"cov={res['cache']['mean_token_cov']:.3f} | wall={dt:.1f}s",
                    flush=True,
                )
            domain_scores[domain] = _normalize_layer_scores(acc)
    finally:
        engine.close()

    # Build `general` as balanced universal merge: code(0.30) + math(0.25) + jp(0.30) + general_extra(0.15)
    general_acc: list[dict[int, float]] = [{} for _ in range(num_layers)]
    blend_weights = {"code": 0.30, "math": 0.25, "jp": 0.30, "general_extra": 0.15}
    for dom, bw in blend_weights.items():
        for l in range(num_layers):
            for eid, v in domain_scores[dom][l].items():
                general_acc[l][eid] = general_acc[l].get(eid, 0.0) + bw * v
    general_norm = _normalize_layer_scores(general_acc)

    profiles = {
        "general": _pack_profile(
            "Universal hot core + balanced EN/JP/code/math constellation",
            general_norm,
            top_k=args.top_k,
        ),
        "code": _pack_profile(
            "Python / CUDA / systems coding constellation",
            domain_scores["code"],
            top_k=args.top_k,
        ),
        "math": _pack_profile(
            "Math & logical reasoning constellation",
            domain_scores["math"],
            top_k=args.top_k,
        ),
        "jp": _pack_profile(
            "Japanese language & writing constellation (tighter L30-39 deep layers)",
            domain_scores["jp"],
            top_k=args.top_k,
        ),
    }

    # Compute cross-domain Jaccard of top-32 stars/layer for diagnostic sanity check
    jacc: dict[str, float] = {}
    pnames = ("general", "code", "math", "jp")
    for i in range(len(pnames)):
        for j in range(i + 1, len(pnames)):
            a, b = pnames[i], pnames[j]
            vals = []
            for l in range(num_layers):
                sa = set(profiles[a]["per_layer_ranked"][l][:32])
                sb = set(profiles[b]["per_layer_ranked"][l][:32])
                vals.append(len(sa & sb) / max(1, len(sa | sb)))
            jacc[f"{a}_vs_{b}"] = round(sum(vals) / len(vals), 4)

    payload = {
        "version": "v5_constellation_profiles_1",
        "model": "Qwen4-35B-A3B",
        "num_layers": num_layers,
        "experts_per_layer": 256,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build_wall_s": round(time.perf_counter() - t_all, 2),
        "top32_jaccard": jacc,
        "profiles": profiles,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved constellation profiles to {out_path} in {payload['build_wall_s']:.1f}s!")
    for name, pd in profiles.items():
        st = pd["stats"]
        print(
            f"  [{name:7s}] top16={st['mean_top16_mass']*100:.1f}% | top32={st['mean_top32_mass']*100:.1f}% | "
            f"top40={st['mean_top40_mass']*100:.1f}% | L0-9={st['shallow_L0_9_top32_mass']*100:.1f}% | "
            f"L30-39={st['deep_L30_39_top32_mass']*100:.1f}%"
        )
    print("  Top-32 Jaccard:", jacc)


if __name__ == "__main__":
    main()
