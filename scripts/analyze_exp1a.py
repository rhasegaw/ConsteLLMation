"""Experiment 1a Analyzer: Routing trajectories, constellation size, Zipf skew,
prefill->generation overlap, cache hit rate simulations, and cross-layer co-occurrence.

Reads traces/exp1a_manifest.json and traces/exp1a_*.npz.
Outputs reports/exp1a_analysis.json.
"""

from __future__ import annotations

import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = REPO_ROOT / "traces"
REPORTS_DIR = REPO_ROOT / "reports"

NUM_LAYERS = 40
NUM_EXPERTS = 256
TOTAL_EXPERTS = NUM_LAYERS * NUM_EXPERTS  # 10,240
TOP_K = 8

# Experiment 2 ground-truth physics constants
ACTIVE_MB_PER_TOK = 2013.26592  # 320 * 6 MiB in decimal MB (10^6)
SSD_D_MBS = 1846.5              # KOOTION X1 Max 6 MiB QD=4 unbuffered
NVME_GEN4_MBS = 5000.0          # Reference PCIe Gen4 NVMe
RHO_ROT_ZSTD1 = 0.682           # Exp 2 bit-exact rot_exp_only + zstd-1
T_NGRAM_D_MS = 0.60             # Exp 2 16-head QD=16 on D:
T_NGRAM_NVME_MS = 0.25

FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
LINEAR_ATTN_LAYERS = [l for l in range(NUM_LAYERS) if l not in FULL_ATTN_LAYERS]
FULL_ATTN_LIST = sorted(FULL_ATTN_LAYERS)


def project_tok_s(hit_rate: float, bw_mbs: float, rho: float, ngram_ms: float) -> float:
    t_ms = (ACTIVE_MB_PER_TOK * (1.0 - hit_rate) * rho) / bw_mbs * 1000.0 + ngram_ms
    return 1000.0 / max(t_ms, 1e-6)


def unique_experts_in_slice(top8_ids: np.ndarray, layers: list[int] | None = None) -> int:
    """top8_ids: (40, T, 8) uint8 -> count of unique (layer, expert) pairs."""
    if layers is None:
        layers = list(range(top8_ids.shape[0]))
    total = 0
    for l in layers:
        total += int(np.unique(top8_ids[l]).size)
    return total


def simulate_cache_trace(
    top8_seq: np.ndarray,
    capacity: int,
    policy: str,
    seed_experts: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Simulate exact expert cache hit rate on a token sequence.

    top8_seq: (40, T_eval, 8) uint8
    policy: 'lru', 'lfu', 'prefill_lru', 'two_hit_lru'
    """
    n_layers, t_eval, k = top8_seq.shape
    hits = 0
    total = n_layers * t_eval * k

    if policy in ("lru", "prefill_lru"):
        cache: OrderedDict[tuple[int, int], None] = OrderedDict()
        if policy == "prefill_lru" and seed_experts:
            for key in seed_experts[:capacity]:
                cache[key] = None
        for t in range(t_eval):
            for l in range(n_layers):
                row = top8_seq[l, t]
                for j in range(k):
                    key = (l, int(row[j]))
                    if key in cache:
                        hits += 1
                        cache.move_to_end(key)
                    else:
                        if capacity > 0:
                            if len(cache) >= capacity:
                                cache.popitem(last=False)
                            cache[key] = None

    elif policy == "lfu":
        # Exact frequency cache with recency tie-breaker (using global counts)
        counts: dict[tuple[int, int], int] = {}
        in_cache: set[tuple[int, int]] = set()
        # Use a dict of freq -> OrderedDict for O(1) LFU
        freq_buckets: dict[int, OrderedDict[tuple[int, int], None]] = {}
        min_freq = 0

        def touch_existing(key):
            nonlocal min_freq
            c = counts[key]
            counts[key] = c + 1
            del freq_buckets[c][key]
            if not freq_buckets[c]:
                del freq_buckets[c]
                if min_freq == c:
                    min_freq = c + 1
            freq_buckets.setdefault(c + 1, OrderedDict())[key] = None

        def insert_new(key):
            nonlocal min_freq
            c = counts.get(key, 0) + 1
            counts[key] = c
            if capacity <= 0:
                return
            if len(in_cache) >= capacity:
                # Evict lowest-frequency (LRU among ties)
                while min_freq not in freq_buckets:
                    min_freq += 1
                victim, _ = freq_buckets[min_freq].popitem(last=False)
                in_cache.remove(victim)
                if not freq_buckets[min_freq]:
                    del freq_buckets[min_freq]
            in_cache.add(key)
            freq_buckets.setdefault(c, OrderedDict())[key] = None
            min_freq = min(min_freq, c) if in_cache else c

        if seed_experts:
            for key in seed_experts[:capacity]:
                insert_new(key)

        for t in range(t_eval):
            for l in range(n_layers):
                row = top8_seq[l, t]
                for j in range(k):
                    key = (l, int(row[j]))
                    if key in in_cache:
                        hits += 1
                        touch_existing(key)
                    else:
                        insert_new(key)

    elif policy == "two_hit_lru":
        # 2Q / Probation-Protected SLRU: only admit into protected LRU on 2nd hit
        # Prevents sequential-scan thrashing when capacity < 320!
        probation: OrderedDict[tuple[int, int], None] = OrderedDict()
        protected: OrderedDict[tuple[int, int], None] = OrderedDict()
        prot_cap = max(1, int(capacity * 0.8)) if capacity > 0 else 0
        prob_cap = max(0, capacity - prot_cap)
        seen_once: set[tuple[int, int]] = set()
        if seed_experts:
            for key in seed_experts[:prot_cap]:
                protected[key] = None
                seen_once.add(key)
        for t in range(t_eval):
            for l in range(n_layers):
                row = top8_seq[l, t]
                for j in range(k):
                    key = (l, int(row[j]))
                    if key in protected:
                        hits += 1
                        protected.move_to_end(key)
                    elif key in probation:
                        hits += 1
                        del probation[key]
                        if len(protected) >= prot_cap and prot_cap > 0:
                            evk, _ = protected.popitem(last=False)
                            if prob_cap > 0:
                                if len(probation) >= prob_cap:
                                    probation.popitem(last=False)
                                probation[evk] = None
                        if prot_cap > 0:
                            protected[key] = None
                    else:
                        if key in seen_once:
                            # Promote directly to protected on 2nd lifetime access
                            if prot_cap > 0:
                                if len(protected) >= prot_cap:
                                    evk, _ = protected.popitem(last=False)
                                    if prob_cap > 0:
                                        if len(probation) >= prob_cap:
                                            probation.popitem(last=False)
                                        probation[evk] = None
                                protected[key] = None
                        else:
                            seen_once.add(key)
                            if prob_cap > 0:
                                if len(probation) >= prob_cap:
                                    probation.popitem(last=False)
                                probation[key] = None
    else:
        raise ValueError(f"Unknown policy: {policy}")

    h = hits / max(total, 1)
    return {
        "hit_rate": h,
        "hits": hits,
        "total": total,
        "tok_s_d_rot": project_tok_s(h, SSD_D_MBS, RHO_ROT_ZSTD1, T_NGRAM_D_MS),
        "tok_s_d_raw": project_tok_s(h, SSD_D_MBS, 1.0, T_NGRAM_D_MS),
        "tok_s_nvme_rot": project_tok_s(h, NVME_GEN4_MBS, RHO_ROT_ZSTD1, T_NGRAM_NVME_MS),
    }


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRACES_DIR / "exp1a_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    prompts_data = []
    for rec in manifest:
        npz = np.load(TRACES_DIR / rec["npz_file"])
        prompt_len = int(npz["prompt_len"])
        top16_ids = npz["top16_ids"]        # (40, T_total, 16)
        top16_probs = npz["top16_probs"]    # (40, T_total, 16)
        top8_mass = npz["top8_mass"]        # (40, T_total)
        entropy = npz["router_entropy"]     # (40, T_total)
        # Note: prefill has `prompt_len` tokens; decode calls add `gen_len - 1` tokens
        # (because last generated token isn't fed back in; prefill's last token predicts gen[0])
        prompts_data.append(
            {
                "rec": rec,
                "prompt_len": prompt_len,
                "top8_ids": top16_ids[:, :, :8],
                "top8_probs": top16_probs[:, :, :8],
                "top16_ids": top16_ids,
                "top16_probs": top16_probs,
                "top8_mass": top8_mass,
                "entropy": entropy,
                "gen_ids": npz["generated_ids"],
                "prompt_ids": npz["prompt_ids"],
            }
        )

    # 1. Constellation Size (full, prefill, gen, chunks 16/32/64, layer depth & type)
    constellation_rows = []
    for pd in prompts_data:
        rec = pd["rec"]
        p_len = pd["prompt_len"]
        t8 = pd["top8_ids"]
        t_total = t8.shape[1]
        t_gen = t_total - p_len
        t8_pre = t8[:, :p_len, :]
        t8_gen = t8[:, p_len:, :]

        chunk_stats = {}
        for cw in (16, 32, 64):
            if t_gen >= cw:
                # Non-overlapping + sliding stride 8
                vals = [
                    unique_experts_in_slice(t8_gen[:, s : s + cw, :])
                    for s in range(0, t_gen - cw + 1, max(1, cw // 2))
                ]
                chunk_stats[str(cw)] = {
                    "mean": float(np.mean(vals)),
                    "max": int(np.max(vals)),
                    "min": int(np.min(vals)),
                    "pct_of_total": float(np.mean(vals) / TOTAL_EXPERTS * 100.0),
                }
            else:
                u = unique_experts_in_slice(t8_gen)
                chunk_stats[str(cw)] = {
                    "mean": float(u),
                    "max": int(u),
                    "min": int(u),
                    "pct_of_total": float(u / TOTAL_EXPERTS * 100.0),
                }

        depth_full = {
            "L0_9_per_layer": unique_experts_in_slice(t8, list(range(0, 10))) / 10.0,
            "L10_29_per_layer": unique_experts_in_slice(t8, list(range(10, 30))) / 20.0,
            "L30_39_per_layer": unique_experts_in_slice(t8, list(range(30, 40))) / 10.0,
            "linear_attn_per_layer": unique_experts_in_slice(t8, LINEAR_ATTN_LAYERS) / len(LINEAR_ATTN_LAYERS),
            "full_attn_per_layer": unique_experts_in_slice(t8, FULL_ATTN_LIST) / len(FULL_ATTN_LIST),
        }
        depth_gen = {
            "L0_9_per_layer": unique_experts_in_slice(t8_gen, list(range(0, 10))) / 10.0,
            "L10_29_per_layer": unique_experts_in_slice(t8_gen, list(range(10, 30))) / 20.0,
            "L30_39_per_layer": unique_experts_in_slice(t8_gen, list(range(30, 40))) / 10.0,
            "linear_attn_per_layer": unique_experts_in_slice(t8_gen, LINEAR_ATTN_LAYERS) / len(LINEAR_ATTN_LAYERS),
            "full_attn_per_layer": unique_experts_in_slice(t8_gen, FULL_ATTN_LIST) / len(FULL_ATTN_LIST),
        }

        u_full = unique_experts_in_slice(t8)
        u_pre = unique_experts_in_slice(t8_pre)
        u_gen = unique_experts_in_slice(t8_gen)

        constellation_rows.append(
            {
                "id": rec["id"],
                "domain": rec["domain"],
                "prompt_len": p_len,
                "gen_traced_len": t_gen,
                "gen_total_len": rec["gen_len"],
                "unique_full": u_full,
                "unique_full_pct": round(u_full / TOTAL_EXPERTS * 100.0, 2),
                "unique_prefill": u_pre,
                "unique_prefill_pct": round(u_pre / TOTAL_EXPERTS * 100.0, 2),
                "unique_gen": u_gen,
                "unique_gen_pct": round(u_gen / TOTAL_EXPERTS * 100.0, 2),
                "chunks": chunk_stats,
                "depth_full": depth_full,
                "depth_gen": depth_gen,
                "mean_top8_mass": float(pd["top8_mass"].mean()),
                "mean_router_entropy": float(pd["entropy"].mean()),
            }
        )

    # 2. Zipf skew / concentration (top 5%, 10%, 15%, 20%, 30% of experts)
    fracs = [0.05, 0.10, 0.15, 0.20, 0.30]
    zipf_per_prompt = []
    for pd in prompts_data:
        p_len = pd["prompt_len"]
        t8_gen = pd["top8_ids"][:, p_len:, :]       # (40, T_gen, 8)
        p8_gen = pd["top8_probs"][:, p_len:, :]     # (40, T_gen, 8)
        t8_all = pd["top8_ids"]
        p8_all = pd["top8_probs"]

        # Compute per-layer counts & prob-mass over gen tokens, and globally over all 10,240 experts
        counts_gen = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
        mass_gen = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
        counts_all = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
        mass_all = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)

        for l in range(NUM_LAYERS):
            np.add.at(counts_gen[l], t8_gen[l].reshape(-1), 1)
            np.add.at(mass_gen[l], t8_gen[l].reshape(-1), p8_gen[l].reshape(-1))
            np.add.at(counts_all[l], t8_all[l].reshape(-1), 1)
            np.add.at(mass_all[l], t8_all[l].reshape(-1), p8_all[l].reshape(-1))

        # Normalize top8 prob mass per token so every token contributes equal weight 1.0
        p8_gen_norm = p8_gen / np.maximum(p8_gen.sum(axis=-1, keepdims=True), 1e-12)
        nmass_gen = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
        for l in range(NUM_LAYERS):
            np.add.at(nmass_gen[l], t8_gen[l].reshape(-1), p8_gen_norm[l].reshape(-1))

        flat_c_gen = np.sort(counts_gen.reshape(-1))[::-1]
        flat_m_gen = np.sort(nmass_gen.reshape(-1))[::-1]
        flat_c_all = np.sort(counts_all.reshape(-1))[::-1]
        flat_m_all = np.sort(mass_all.reshape(-1))[::-1]

        row = {"id": pd["rec"]["id"], "domain": pd["rec"]["domain"], "gen": {}, "full": {}}
        for fr in fracs:
            k_glob = int(round(TOTAL_EXPERTS * fr))
            k_per_layer = int(round(NUM_EXPERTS * fr))
            # Per-layer top-k_per_layer
            pl_c = sum(np.sort(counts_gen[l])[::-1][:k_per_layer].sum() for l in range(NUM_LAYERS))
            pl_m = sum(np.sort(nmass_gen[l])[::-1][:k_per_layer].sum() for l in range(NUM_LAYERS))
            row["gen"][f"{int(fr*100)}pct"] = {
                "global_act_share": float(flat_c_gen[:k_glob].sum() / max(flat_c_gen.sum(), 1)),
                "global_mass_share": float(flat_m_gen[:k_glob].sum() / max(flat_m_gen.sum(), 1e-12)),
                "per_layer_act_share": float(pl_c / max(counts_gen.sum(), 1)),
                "per_layer_mass_share": float(pl_m / max(nmass_gen.sum(), 1e-12)),
            }
            row["full"][f"{int(fr*100)}pct"] = {
                "global_act_share": float(flat_c_all[:k_glob].sum() / max(flat_c_all.sum(), 1)),
                "global_mass_share": float(flat_m_all[:k_glob].sum() / max(flat_m_all.sum(), 1e-12)),
            }
        zipf_per_prompt.append(row)

    # Global session Zipf (across ALL 12 prompts concatenated)
    global_counts = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
    global_mass = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
    for pd in prompts_data:
        t8 = pd["top8_ids"]
        p8 = pd["top8_probs"]
        p8n = p8 / np.maximum(p8.sum(axis=-1, keepdims=True), 1e-12)
        for l in range(NUM_LAYERS):
            np.add.at(global_counts[l], t8[l].reshape(-1), 1)
            np.add.at(global_mass[l], t8[l].reshape(-1), p8n[l].reshape(-1))
    gc_sorted = np.sort(global_counts.reshape(-1))[::-1]
    gm_sorted = np.sort(global_mass.reshape(-1))[::-1]
    zipf_global = {
        "total_unique_across_all_12": int((global_counts > 0).sum()),
        "total_unique_pct": round(float((global_counts > 0).sum() / TOTAL_EXPERTS * 100.0), 2),
        "shares": {
            f"{int(fr*100)}pct": {
                "global_act_share": float(gc_sorted[: int(round(TOTAL_EXPERTS * fr))].sum() / gc_sorted.sum()),
                "global_mass_share": float(gm_sorted[: int(round(TOTAL_EXPERTS * fr))].sum() / gm_sorted.sum()),
            }
            for fr in fracs
        },
    }

    # 3. Prefill -> Generation Overlap & Decay Curve + Leave-One-Out Global Boost
    prefill_overlap_rows = []
    # Precompute per-prompt expert frequency matrices for leave-one-out global top-M
    per_prompt_counts = []
    for pd in prompts_data:
        c = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
        for l in range(NUM_LAYERS):
            np.add.at(c[l], pd["top8_ids"][l].reshape(-1), 1)
        per_prompt_counts.append(c)

    bins = [(0, 16), (16, 32), (32, 48), (48, 64), (64, 96), (96, 128)]
    for idx, pd in enumerate(prompts_data):
        p_len = pd["prompt_len"]
        t8_pre = pd["top8_ids"][:, :p_len, :]
        t16_pre = pd["top16_ids"][:, :p_len, :]
        t8_gen = pd["top8_ids"][:, p_len:, :]
        p8_gen = pd["top8_probs"][:, p_len:, :]
        p8_gen_norm = p8_gen / np.maximum(p8_gen.sum(axis=-1, keepdims=True), 1e-12)
        t_gen = t8_gen.shape[1]

        # Pure prefill Top-8 mask
        mask_pre8 = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
        mask_pre16 = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
        for l in range(NUM_LAYERS):
            mask_pre8[l, np.unique(t8_pre[l])] = True
            mask_pre16[l, np.unique(t16_pre[l])] = True

        # Leave-one-out global top-M per layer (M=16, 32)
        loo_counts = sum(per_prompt_counts[j] for j in range(len(prompts_data)) if j != idx)
        mask_pre8_plus16 = mask_pre8.copy()
        mask_pre8_plus32 = mask_pre8.copy()
        for l in range(NUM_LAYERS):
            top_g = np.argsort(loo_counts[l])[::-1]
            mask_pre8_plus16[l, top_g[:16]] = True
            mask_pre8_plus32[l, top_g[:32]] = True

        def eval_mask_cov(mask: np.ndarray):
            # Per-token mean over 40 layers of Top-8 activation hit & Top-8 prob mass hit
            in_m = np.zeros((NUM_LAYERS, t_gen, 8), dtype=bool)
            for l in range(NUM_LAYERS):
                in_m[l] = mask[l][t8_gen[l]]
            act_cov_t = in_m.mean(axis=(0, 2))                              # (t_gen,)
            mass_cov_t = (in_m * p8_gen_norm).sum(axis=2).mean(axis=0)      # (t_gen,)
            by_bin = {}
            for b0, b1 in bins:
                if b0 < t_gen:
                    sl = slice(b0, min(b1, t_gen))
                    by_bin[f"{b0+1}_{min(b1, t_gen)}"] = {
                        "act_cov": float(act_cov_t[sl].mean()),
                        "mass_cov": float(mass_cov_t[sl].mean()),
                    }
            return {
                "mask_size": int(mask.sum()),
                "mask_pct": round(float(mask.sum() / TOTAL_EXPERTS * 100.0), 2),
                "mean_act_cov": float(act_cov_t.mean()),
                "mean_mass_cov": float(mass_cov_t.mean()),
                "by_bin": by_bin,
                "mass_cov_curve": [round(float(x), 4) for x in mass_cov_t],
            }

        prefill_overlap_rows.append(
            {
                "id": pd["rec"]["id"],
                "domain": pd["rec"]["domain"],
                "prefill_top8": eval_mask_cov(mask_pre8),
                "prefill_top16": eval_mask_cov(mask_pre16),
                "prefill_top8_plus_loo16": eval_mask_cov(mask_pre8_plus16),
                "prefill_top8_plus_loo32": eval_mask_cov(mask_pre8_plus32),
            }
        )

    # Special Pivot Analysis on pivot_jp_to_cuda
    pivot_analysis = {}
    for pd in prompts_data:
        if pd["rec"]["id"] == "pivot_jp_to_cuda":
            gen_text = pd["rec"]["generated_text"]
            gen_ids = pd["gen_ids"].tolist()
            p_len = pd["prompt_len"]
            t8_gen = pd["top8_ids"][:, p_len:, :]
            p8_gen = pd["top8_probs"][:, p_len:, :]
            p8_gen_norm = p8_gen / np.maximum(p8_gen.sum(axis=-1, keepdims=True), 1e-12)
            t_gen = t8_gen.shape[1]

            # Find approximate pivot token index by locating 'PIVOT' or '---'
            pivot_idx = None
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(r"D:\Models\Qwen4-35B-A3B", trust_remote_code=True)
            acc = ""
            for ti, tid in enumerate(gen_ids):
                acc += tok.decode([tid])
                if "---PIVOT---" in acc:
                    pivot_idx = min(ti, t_gen - 1)
                    break
            if pivot_idx is None:
                pivot_idx = t_gen // 2

            # Build Part-1-only constellation (from gen tokens [0 .. pivot_idx])
            mask_part1 = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
            for l in range(NUM_LAYERS):
                mask_part1[l, np.unique(t8_gen[l, :pivot_idx, :])] = True
            # Build Part-2-only constellation (from gen tokens [pivot_idx+1 ..])
            mask_part2 = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
            for l in range(NUM_LAYERS):
                mask_part2[l, np.unique(t8_gen[l, pivot_idx + 1 :, :])] = True

            # Compute rolling coverage of Part-1 constellation across all gen tokens
            in_p1 = np.zeros((NUM_LAYERS, t_gen, 8), dtype=bool)
            for l in range(NUM_LAYERS):
                in_p1[l] = mask_part1[l][t8_gen[l]]
            cov_p1_t = (in_p1 * p8_gen_norm).sum(axis=2).mean(axis=0)

            # Prefill constellation coverage before vs after pivot
            t8_pre = pd["top8_ids"][:, :p_len, :]
            mask_pre = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
            for l in range(NUM_LAYERS):
                mask_pre[l, np.unique(t8_pre[l])] = True
            in_pre = np.zeros((NUM_LAYERS, t_gen, 8), dtype=bool)
            for l in range(NUM_LAYERS):
                in_pre[l] = mask_pre[l][t8_gen[l]]
            cov_pre_t = (in_pre * p8_gen_norm).sum(axis=2).mean(axis=0)

            # Also Part-1 first half -> Part-1 second half vs Part-2
            p1_half = max(4, pivot_idx // 2)
            mask_p1_first = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
            for l in range(NUM_LAYERS):
                mask_p1_first[l, np.unique(t8_gen[l, :p1_half, :])] = True
            in_p1f = np.zeros((NUM_LAYERS, t_gen, 8), dtype=bool)
            for l in range(NUM_LAYERS):
                in_p1f[l] = mask_p1_first[l][t8_gen[l]]
            cov_p1f_t = (in_p1f * p8_gen_norm).sum(axis=2).mean(axis=0)

            jacc_p1_p2 = float((mask_part1 & mask_part2).sum() / max((mask_part1 | mask_part2).sum(), 1))
            pivot_analysis = {
                "pivot_token_idx": pivot_idx,
                "gen_traced_len": t_gen,
                "part1_unique_experts": int(mask_part1.sum()),
                "part2_unique_experts": int(mask_part2.sum()),
                "part1_part2_jaccard": round(jacc_p1_p2, 4),
                "part1_cov_on_part2_mean": float(cov_p1_t[pivot_idx + 1 :].mean()) if pivot_idx + 1 < t_gen else 0.0,
                "part1_first_half_size": int(mask_p1_first.sum()),
                "part1_first_half_cov_on_part1_second_half": float(cov_p1f_t[p1_half:pivot_idx].mean()),
                "part1_first_half_cov_on_part2": float(cov_p1f_t[pivot_idx + 1 :].mean()) if pivot_idx + 1 < t_gen else 0.0,
                "prefill_cov_before_pivot": float(cov_pre_t[:pivot_idx].mean()),
                "prefill_cov_after_pivot": float(cov_pre_t[pivot_idx + 1 :].mean()) if pivot_idx + 1 < t_gen else 0.0,
                "part1_cov_curve_by_8tok": [
                    round(float(cov_p1_t[s : min(s + 8, t_gen)].mean()), 4) for s in range(0, t_gen, 8)
                ],
                "part1_first_half_cov_curve_by_8tok": [
                    round(float(cov_p1f_t[s : min(s + 8, t_gen)].mean()), 4) for s in range(0, t_gen, 8)
                ],
                "generated_text": gen_text,
            }

    # 4. Simulated Cache Hit Rates (cold-start per prompt AND warm multi-prompt session)
    budgets = [256, 512, 768, 1024, 2048, 4096, 6000]
    policies = ["lru", "lfu", "prefill_lru", "two_hit_lru"]

    cold_cache_summary: dict[str, dict[str, Any]] = {pol: {} for pol in policies}
    warm_cache_summary: dict[str, dict[str, Any]] = {pol: {} for pol in policies}

    # Build warm session concatenated decode sequence (and full sequence)
    warm_gen_seq = np.concatenate([pd["top8_ids"][:, pd["prompt_len"] :, :] for pd in prompts_data], axis=1)
    warm_all_seq = np.concatenate([pd["top8_ids"] for pd in prompts_data], axis=1)

    for cap in budgets:
        for pol in policies:
            # Cold-start per prompt (evaluating decode tokens; prefill_lru seeds from prefill top-8 ordered by freq)
            per_p_h = []
            for pd in prompts_data:
                p_len = pd["prompt_len"]
                t8_pre = pd["top8_ids"][:, :p_len, :]
                t8_gen = pd["top8_ids"][:, p_len:, :]
                seed = None
                if pol in ("prefill_lru",):
                    # Rank prefill experts by frequency (and prob mass)
                    cnt = Counter()
                    for l in range(NUM_LAYERS):
                        vals, cts = np.unique(t8_pre[l], return_counts=True)
                        for v, c in zip(vals, cts):
                            cnt[(l, int(v))] = int(c)
                    seed = [k for k, _ in cnt.most_common()]
                r = simulate_cache_trace(t8_gen, cap, pol, seed_experts=seed)
                per_p_h.append(r["hit_rate"])

            mean_h = float(np.mean(per_p_h))
            cold_cache_summary[pol][str(cap)] = {
                "capacity_stars": cap,
                "compressed_gib": round(cap * 4.09 / 1024.0, 2),
                "mean_hit_rate": round(mean_h, 5),
                "min_hit_rate": round(float(np.min(per_p_h)), 5),
                "max_hit_rate": round(float(np.max(per_p_h)), 5),
                "tok_s_d_rot": round(project_tok_s(mean_h, SSD_D_MBS, RHO_ROT_ZSTD1, T_NGRAM_D_MS), 2),
                "tok_s_d_raw": round(project_tok_s(mean_h, SSD_D_MBS, 1.0, T_NGRAM_D_MS), 2),
                "tok_s_nvme_rot": round(project_tok_s(mean_h, NVME_GEN4_MBS, RHO_ROT_ZSTD1, T_NGRAM_NVME_MS), 2),
            }

            # Warm multi-prompt session (all 12 prompts sequentially: decode tokens after prefill warms cache)
            # For warm session, simulate over full concatenated sequence (prefill + gen) and measure on gen tokens!
            # Even cleaner: run on warm_all_seq for policies, and also warm_gen_seq
            if pol == "prefill_lru":
                # Seed with first prompt's prefill, then run over all tokens sequentially
                t8_pre0 = prompts_data[0]["top8_ids"][:, : prompts_data[0]["prompt_len"], :]
                cnt0 = Counter()
                for l in range(NUM_LAYERS):
                    vals, cts = np.unique(t8_pre0[l], return_counts=True)
                    for v, c in zip(vals, cts):
                        cnt0[(l, int(v))] = int(c)
                seed0 = [k for k, _ in cnt0.most_common()]
                rw = simulate_cache_trace(warm_all_seq, cap, "prefill_lru", seed_experts=seed0)
            else:
                rw = simulate_cache_trace(warm_all_seq, cap, pol)

            warm_cache_summary[pol][str(cap)] = {
                "capacity_stars": cap,
                "compressed_gib": round(cap * 4.09 / 1024.0, 2),
                "hit_rate": round(rw["hit_rate"], 5),
                "tok_s_d_rot": round(rw["tok_s_d_rot"], 2),
                "tok_s_d_raw": round(rw["tok_s_d_raw"], 2),
                "tok_s_nvme_rot": round(rw["tok_s_nvme_rot"], 2),
            }

    # 5. Cross-Layer Co-occurrence, Universal vs Domain-Specific Stars, & Prompt-Pair Jaccard
    # Prompt-level binary activation matrix: (12, 40, 256) on generation tokens
    n_p = len(prompts_data)
    prompt_sets_gen = np.zeros((n_p, NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    prompt_counts_gen = np.zeros((n_p, NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
    for i, pd in enumerate(prompts_data):
        t8g = pd["top8_ids"][:, pd["prompt_len"] :, :]
        for l in range(NUM_LAYERS):
            vals, cts = np.unique(t8g[l], return_counts=True)
            prompt_sets_gen[i, l, vals] = True
            prompt_counts_gen[i, l, vals] = cts

    # Universal vs specialist breakdown
    prompt_freq = prompt_sets_gen.sum(axis=0)  # (40, 256) in [0..12]
    total_gen_acts = prompt_counts_gen.sum()
    universal_10 = prompt_freq >= 10
    universal_12 = prompt_freq == n_p
    mid_shared = (prompt_freq >= 4) & (prompt_freq <= 9)
    specialist_1_3 = (prompt_freq >= 1) & (prompt_freq <= 3)
    never_used = prompt_freq == 0

    star_taxonomy = {
        "always_hot_12_of_12": {
            "count": int(universal_12.sum()),
            "pct_experts": round(float(universal_12.sum() / TOTAL_EXPERTS * 100.0), 2),
            "share_of_gen_activations": round(float(prompt_counts_gen[:, universal_12].sum() / total_gen_acts * 100.0), 2),
        },
        "universal_10plus_of_12": {
            "count": int(universal_10.sum()),
            "pct_experts": round(float(universal_10.sum() / TOTAL_EXPERTS * 100.0), 2),
            "share_of_gen_activations": round(float(prompt_counts_gen[:, universal_10].sum() / total_gen_acts * 100.0), 2),
        },
        "mid_shared_4_to_9": {
            "count": int(mid_shared.sum()),
            "pct_experts": round(float(mid_shared.sum() / TOTAL_EXPERTS * 100.0), 2),
            "share_of_gen_activations": round(float(prompt_counts_gen[:, mid_shared].sum() / total_gen_acts * 100.0), 2),
        },
        "specialist_1_to_3": {
            "count": int(specialist_1_3.sum()),
            "pct_experts": round(float(specialist_1_3.sum() / TOTAL_EXPERTS * 100.0), 2),
            "share_of_gen_activations": round(float(prompt_counts_gen[:, specialist_1_3].sum() / total_gen_acts * 100.0), 2),
        },
        "never_activated_0": {
            "count": int(never_used.sum()),
            "pct_experts": round(float(never_used.sum() / TOTAL_EXPERTS * 100.0), 2),
        },
    }

    # Pairwise Jaccard between prompts (within-domain vs cross-domain)
    jacc_mat = np.zeros((n_p, n_p), dtype=np.float64)
    within_vals, cross_vals = [], []
    domain_pair_vals: dict[str, list[float]] = {}
    for i in range(n_p):
        for j in range(n_p):
            inter = (prompt_sets_gen[i] & prompt_sets_gen[j]).sum()
            union = (prompt_sets_gen[i] | prompt_sets_gen[j]).sum()
            jv = float(inter / max(union, 1))
            jacc_mat[i, j] = jv
            if i < j:
                di, dj = prompts_data[i]["rec"]["domain"], prompts_data[j]["rec"]["domain"]
                if di != "pivot" and dj != "pivot":
                    if di == dj:
                        within_vals.append(jv)
                    else:
                        cross_vals.append(jv)
                    key = f"{min(di,dj)}_vs_{max(di,dj)}"
                    domain_pair_vals.setdefault(key, []).append(jv)

    # Also compute Jaccard EXCLUDING universal (>=10/12) stars to isolate pure domain constellations!
    non_univ = ~universal_10
    within_nonuniv, cross_nonuniv = [], []
    for i in range(n_p):
        for j in range(i + 1, n_p):
            di, dj = prompts_data[i]["rec"]["domain"], prompts_data[j]["rec"]["domain"]
            if di == "pivot" or dj == "pivot":
                continue
            si = prompt_sets_gen[i] & non_univ
            sj = prompt_sets_gen[j] & non_univ
            jv = float((si & sj).sum() / max((si | sj).sum(), 1))
            if di == dj:
                within_nonuniv.append(jv)
            else:
                cross_nonuniv.append(jv)

    # Cross-layer co-occurrence (PMI & conditional prob) across all tokens
    all_t8 = warm_all_seq  # (40, T_all, 8)
    t_all = all_t8.shape[1]
    # Build binary activation matrix per layer: (40, T_all, 256) float32
    layer_pairs = [(0, 1), (0, 10), (10, 20), (20, 30), (30, 39), (0, 39), (19, 20), (38, 39)]
    rng = np.random.default_rng(42)
    cross_layer_pmi = {}
    for la, lb in layer_pairs:
        A = np.zeros((t_all, NUM_EXPERTS), dtype=np.float32)
        B = np.zeros((t_all, NUM_EXPERTS), dtype=np.float32)
        rows = np.arange(t_all)[:, None]
        A[rows, all_t8[la]] = 1.0
        B[rows, all_t8[lb]] = 1.0

        p_a = A.mean(axis=0)  # (256,)
        p_b = B.mean(axis=0)  # (256,)
        p_ab = (A.T @ B) / t_all  # (256, 256)

        # Shuffled null baseline
        perm = rng.permutation(t_all)
        p_ab_null = (A.T @ B[perm]) / t_all

        # Compute PMI only on pairs with co-occurrence count >= 5 to avoid finite-sample noise
        co_count = A.T @ B
        valid = (co_count >= 5) & (p_a[:, None] > 0) & (p_b[None, :] > 0)
        pmi = np.zeros_like(p_ab)
        pmi[valid] = np.log2(p_ab[valid] / (p_a[:, None] * p_b[None, :])[valid])

        co_null = A.T @ B[perm]
        valid_n = (co_null >= 5) & (p_a[:, None] > 0) & (p_b[None, :] > 0)
        pmi_null = np.zeros_like(p_ab_null)
        pmi_null[valid_n] = np.log2(p_ab_null[valid_n] / (p_a[:, None] * p_b[None, :])[valid_n])

        # Expected mutual information (I(A;B) summed over active pairs)
        # Also max conditional lift P(b|a)/P(b) and top-99th percentile PMI
        v_pmi = pmi[valid]
        v_null = pmi_null[valid_n]
        cross_layer_pmi[f"L{la}_to_L{lb}"] = {
            "num_pairs_ge5": int(valid.sum()),
            "mean_pmi_bits": round(float(v_pmi.mean()), 4) if v_pmi.size else 0.0,
            "p95_pmi_bits": round(float(np.percentile(v_pmi, 95)), 4) if v_pmi.size else 0.0,
            "p99_pmi_bits": round(float(np.percentile(v_pmi, 99)), 4) if v_pmi.size else 0.0,
            "max_pmi_bits": round(float(v_pmi.max()), 4) if v_pmi.size else 0.0,
            "null_mean_pmi_bits": round(float(v_null.mean()), 4) if v_null.size else 0.0,
            "null_p99_pmi_bits": round(float(np.percentile(v_null, 99)), 4) if v_null.size else 0.0,
            "null_max_pmi_bits": round(float(v_null.max()), 4) if v_null.size else 0.0,
            "pairs_pmi_gt_2bits": int((v_pmi > 2.0).sum()),
            "null_pairs_pmi_gt_2bits": int((v_null > 2.0).sum()),
        }

    # Aggregate summary across all 12 prompts
    agg_constellation = {
        "mean_unique_full": round(float(np.mean([r["unique_full"] for r in constellation_rows])), 1),
        "mean_unique_full_pct": round(float(np.mean([r["unique_full_pct"] for r in constellation_rows])), 2),
        "mean_unique_prefill": round(float(np.mean([r["unique_prefill"] for r in constellation_rows])), 1),
        "mean_unique_gen": round(float(np.mean([r["unique_gen"] for r in constellation_rows])), 1),
        "mean_unique_gen_pct": round(float(np.mean([r["unique_gen_pct"] for r in constellation_rows])), 2),
        "mean_chunk_16": round(float(np.mean([r["chunks"]["16"]["mean"] for r in constellation_rows])), 1),
        "mean_chunk_32": round(float(np.mean([r["chunks"]["32"]["mean"] for r in constellation_rows])), 1),
        "mean_chunk_64": round(float(np.mean([r["chunks"]["64"]["mean"] for r in constellation_rows])), 1),
        "mean_top8_mass": round(float(np.mean([r["mean_top8_mass"] for r in constellation_rows])), 4),
        "mean_router_entropy": round(float(np.mean([r["mean_router_entropy"] for r in constellation_rows])), 4),
        "depth_gen_mean": {
            k: round(float(np.mean([r["depth_gen"][k] for r in constellation_rows])), 2)
            for k in constellation_rows[0]["depth_gen"]
        },
        "zipf_gen_mean": {
            f"{int(fr*100)}pct": {
                m: round(float(np.mean([z["gen"][f"{int(fr*100)}pct"][m] for z in zipf_per_prompt])), 4)
                for m in ("global_act_share", "global_mass_share", "per_layer_act_share", "per_layer_mass_share")
            }
            for fr in fracs
        },
        "prefill_overlap_mean": {
            mode: {
                "mean_mask_size": round(float(np.mean([r[mode]["mask_size"] for r in prefill_overlap_rows])), 1),
                "mean_act_cov": round(float(np.mean([r[mode]["mean_act_cov"] for r in prefill_overlap_rows])), 4),
                "mean_mass_cov": round(float(np.mean([r[mode]["mean_mass_cov"] for r in prefill_overlap_rows])), 4),
            }
            for mode in ("prefill_top8", "prefill_top16", "prefill_top8_plus_loo16", "prefill_top8_plus_loo32")
        },
    }

    result = {
        "num_prompts": n_p,
        "total_tokens_traced": int(t_all),
        "aggregate": agg_constellation,
        "per_prompt_constellation": constellation_rows,
        "zipf_per_prompt": zipf_per_prompt,
        "zipf_global_session": zipf_global,
        "prefill_overlap": prefill_overlap_rows,
        "pivot_analysis": pivot_analysis,
        "cache_cold_start": cold_cache_summary,
        "cache_warm_session": warm_cache_summary,
        "star_taxonomy": star_taxonomy,
        "prompt_jaccard": {
            "ids": [pd["rec"]["id"] for pd in prompts_data],
            "domains": [pd["rec"]["domain"] for pd in prompts_data],
            "within_domain_mean": round(float(np.mean(within_vals)), 4),
            "cross_domain_mean": round(float(np.mean(cross_vals)), 4),
            "within_domain_non_universal_mean": round(float(np.mean(within_nonuniv)), 4),
            "cross_domain_non_universal_mean": round(float(np.mean(cross_nonuniv)), 4),
            "by_domain_pair": {k: round(float(np.mean(v)), 4) for k, v in sorted(domain_pair_vals.items())},
            "matrix": [[round(float(x), 4) for x in row] for row in jacc_mat],
        },
        "cross_layer_cooccurrence": cross_layer_pmi,
    }

    out_path = REPORTS_DIR / "exp1a_analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Saved Experiment 1a analysis to {out_path}")
    print(json.dumps(agg_constellation, indent=2))
    print("\nCold-start LRU vs Prefill+LRU vs LFU vs 2-Hit-LRU (hit rate & D: rot tok/s):")
    for cap in budgets:
        parts = [f"cap={cap:4d} ({cap*4.09/1024:4.1f}GiB)"]
        for pol in policies:
            e = cold_cache_summary[pol][str(cap)]
            parts.append(f"{pol}={e['mean_hit_rate']*100:5.1f}% ({e['tok_s_d_rot']:4.1f}t/s)")
        print("  " + " | ".join(parts))
    print("\nWarm multi-prompt session:")
    for cap in budgets:
        parts = [f"cap={cap:4d} ({cap*4.09/1024:4.1f}GiB)"]
        for pol in policies:
            e = warm_cache_summary[pol][str(cap)]
            parts.append(f"{pol}={e['hit_rate']*100:5.1f}% ({e['tok_s_d_rot']:4.1f}t/s)")
        print("  " + " | ".join(parts))


if __name__ == "__main__":
    main()
