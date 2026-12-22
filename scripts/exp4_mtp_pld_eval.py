"""Experiment 4 - Parts 2 & 3: Built-in MTP Rollout, Speculative Trees, Ultra-Tiny Ablations,
Zero-VRAM Prompt Lookup Decoding (PLD), and Hybrid PLD+MTP Tree Evaluation.

Loads exact raw-BF16 traces saved by exp4_collect_traces.py (traces/exp4_<id>.pt) and runs
Qwen4MTPModule 100% resident on RTX 5060 (~2.6 GiB VRAM) for blazing-fast exact evaluation.
Also saves real generated MTP & Hybrid draft trees (including rejected branches) to
traces/exp4_trees.pt for Part 5's exact 40-layer router expert-union measurement.
"""

from __future__ import annotations

import heapq
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp4_mtp_module import Qwen4MTPModule

TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

PROMPT_IDS = [
    "code_py_lru",
    "code_cuda_gemv",
    "math_combinatorics",
    "jp_sankin_kotai",
    "pivot_jp_to_cuda",
    "edit_rag_refactor",
]

ROLLOUT_DEPTHS = [1, 2, 3, 4, 5, 6, 8]
TREE_BUDGETS = [4, 8, 16, 32, 64]
PLD_NS = [2, 3, 4, 5]
PLD_KS = [4, 8, 16]


def pld_find_span(context: list[int], max_draft: int, n_order: list[int]) -> tuple[list[int], int]:
    """Zero-VRAM Prompt Lookup Decoding: find most recent longest n-gram suffix match.

    context = [x_0, ..., x_{t+1}] (prompt + already-verified tokens ending at current root x_{t+1}).
    Returns (draft_tokens_list, matched_n). Empty list and 0 if no match.
    """
    L = len(context)
    for n in n_order:
        if L <= n:
            continue
        suffix = context[L - n : L]
        # Search backwards for most recent match ending at position j < L - 1 so j+1 exists
        for start in range(L - n - 1, -1, -1):
            if context[start : start + n] == suffix:
                # Candidate continuation starts at start + n
                cand = context[start + n : min(L, start + n + max_draft)]
                # If continuation runs right up to current suffix, allow cyclic copy up to max_draft
                if len(cand) < max_draft and len(cand) > 0:
                    # Copy iteratively as in standard PLD when repeating a pattern
                    ext = list(cand)
                    src_pos = start + n
                    while len(ext) < max_draft:
                        ext.append(context[src_pos] if src_pos < L else ext[src_pos - L])
                        src_pos += 1
                    cand = ext
                if cand:
                    return cand[:max_draft], n
    return [], 0


def eval_pld_on_prompt(full_ids: list[int], prompt_len: int) -> dict[str, Any]:
    """Evaluate standalone PLD across fixed n in {2,3,4,5} and adaptive longest-match (5->2)."""
    total_len = len(full_ids)
    gen_len = total_len - prompt_len
    # Verification starts after prompt produces gen[0] (index prompt_len).
    # At step s (0 <= s < gen_len - 1): context = full_ids[:prompt_len + s + 1] (ends with gen[s]),
    # ground-truth future tokens are full_ids[prompt_len + s + 1 :].
    configs = {
        "fixed_n2": [2],
        "fixed_n3": [3],
        "fixed_n4": [4],
        "fixed_n5": [5],
        "adaptive_5to2": [5, 4, 3, 2],
        "adaptive_5to3": [5, 4, 3],
    }
    out: dict[str, Any] = {}
    for cname, n_order in configs.items():
        # Position-averaged evaluation at every step s = 0 .. gen_len - 2
        per_k_pos = {K: [] for K in PLD_KS}
        triggers = 0
        n_steps = max(1, gen_len - 1)
        for s in range(gen_len - 1):
            ctx_end = prompt_len + s + 1
            ctx = full_ids[:ctx_end]
            future = full_ids[ctx_end:]
            draft16, matched_n = pld_find_span(ctx, max(PLD_KS), n_order)
            if matched_n > 0:
                triggers += 1
            for K in PLD_KS:
                d = draft16[:K]
                acc = 0
                for a, b in zip(d, future):
                    if a == b:
                        acc += 1
                    else:
                        break
                per_k_pos[K].append(acc + 1)

        # Exact sequential speculative decoding simulation (jumping by acc + 1!)
        sim_tau = {}
        for K in PLD_KS:
            s = 0
            passes = 0
            verified = 0
            while s < gen_len - 1:
                ctx_end = prompt_len + s + 1
                ctx = full_ids[:ctx_end]
                future = full_ids[ctx_end:]
                draft, _ = pld_find_span(ctx, K, n_order)
                acc = 0
                for a, b in zip(draft, future):
                    if a == b:
                        acc += 1
                    else:
                        break
                step_gain = min(acc + 1, (gen_len - 1) - s)
                verified += step_gain
                passes += 1
                s += acc + 1
            sim_tau[str(K)] = round(verified / max(passes, 1), 4)

        out[cname] = {
            "trigger_rate": round(triggers / n_steps, 4),
            "pos_avg_tau": {str(K): round(float(np.mean(per_k_pos[K])), 4) for K in PLD_KS},
            "sim_tau": sim_tau,
        }
    return out


@torch.inference_mode()
def expand_mtp_tree_at_pos(
    mtp: Qwen4MTPModule,
    t: int,
    prefix_k: torch.Tensor,   # (1, 2, t+1, 256) includes slot t!
    prefix_v: torch.Tensor,   # (1, 2, t+1, 256)
    h_mtp_root: torch.Tensor, # (1, 1, 8192) output of MTP at slot t
    root_logits: torch.Tensor,# (V,) float32 logits at slot t (predicting x_{t+2})
    max_K: int = 64,
    max_depth: int = 12,
    branch_width: int = 8,
) -> list[dict[str, Any]]:
    """Best-first cumulative-probability MTP speculative tree expansion up to max_K draft nodes.

    Returns ordered list of draft nodes (1-indexed by expansion order, so prefix [:K] is the exact K-node tree!).
    Each node dict: {
        "node_id": int (1..max_K; 0 is root),
        "parent_id": int (0..node_id-1),
        "depth": int (1..max_depth),
        "token_id": int,
        "cum_logp": float,
        "step_prob": float,
    }
    """
    logp0 = F.log_softmax(root_logits, dim=-1)
    top_lp, top_tok = torch.topk(logp0, branch_width)
    top_lp_list = top_lp.tolist()
    top_tok_list = top_tok.tolist()

    # Cache per expanded node_id: (h_out_4stream, anc_k_cat, anc_v_cat)
    # Node 0 = root: h_out = h_mtp_root, anc_k = empty, anc_v = empty
    node_state: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {
        0: (h_mtp_root, None, None)
    }

    # Max-heap using negative cum_logp: (-cum_logp, tie_breaker, depth, parent_id, token_id, step_prob)
    heap: list[tuple[float, int, int, int, int, float]] = []
    counter = 0
    for lp, tok in zip(top_lp_list, top_tok_list):
        heapq.heappush(heap, (-lp, counter, 1, 0, int(tok), float(np.exp(lp))))
        counter += 1

    tree_nodes: list[dict[str, Any]] = []

    while heap and len(tree_nodes) < max_K:
        neg_lp, _, depth, parent_id, token_id, step_prob = heapq.heappop(heap)
        cum_lp = -neg_lp
        node_id = len(tree_nodes) + 1
        tree_nodes.append(
            {
                "node_id": node_id,
                "parent_id": parent_id,
                "depth": depth,
                "token_id": token_id,
                "cum_logp": round(cum_lp, 5),
                "step_prob": round(step_prob, 5),
            }
        )

        # Expand this node if we still need more nodes and depth < max_depth
        if len(tree_nodes) < max_K and depth < max_depth:
            p_h, p_anc_k, p_anc_v = node_state[parent_id]
            if p_anc_k is not None:
                cur_past_k = torch.cat([prefix_k, p_anc_k], dim=2)
                cur_past_v = torch.cat([prefix_v, p_anc_v], dim=2)
            else:
                cur_past_k = prefix_k
                cur_past_v = prefix_v

            tok_t = torch.tensor([[token_id]], dtype=torch.long, device=mtp.device)
            pos_t = torch.tensor([[t + depth]], dtype=torch.long, device=mtp.device)
            out_h, logits, new_k, new_v = mtp.forward_step(
                p_h, tok_t, pos_t, past_k=cur_past_k, past_v=cur_past_v, return_logits=True
            )

            # Store ancestor K/V for children of this node
            if p_anc_k is not None:
                my_anc_k = torch.cat([p_anc_k, new_k], dim=2)
                my_anc_v = torch.cat([p_anc_v, new_v], dim=2)
            else:
                my_anc_k = new_k
                my_anc_v = new_v
            node_state[node_id] = (out_h, my_anc_k, my_anc_v)

            # Push top children (use smaller branch width at deep nodes for speed, still exact top-4/6)
            bw = branch_width if depth <= 2 else 4
            clp = F.log_softmax(logits[0, 0].float(), dim=-1)
            c_lp, c_tok = torch.topk(clp, bw)
            for lp_c, tok_c in zip(c_lp.tolist(), c_tok.tolist()):
                child_cum = cum_lp + lp_c
                heapq.heappush(heap, (-child_cum, counter, depth + 1, node_id, int(tok_c), float(np.exp(lp_c))))
                counter += 1

    return tree_nodes


def longest_accepted_in_tree(tree_nodes: list[dict[str, Any]], future_tokens: list[int]) -> int:
    """Exact longest greedy match path from root (node 0) inside tree_nodes against future_tokens."""
    if not future_tokens or not tree_nodes:
        return 0
    # Build child lookup: (parent_id, token_id) -> node_id
    children: dict[tuple[int, int], int] = {}
    for nd in tree_nodes:
        children[(nd["parent_id"], nd["token_id"])] = nd["node_id"]
    cur = 0
    accepted = 0
    for tgt in future_tokens:
        nxt = children.get((cur, tgt))
        if nxt is None:
            break
        cur = nxt
        accepted += 1
    return accepted


def merge_pld_and_mtp_tree(
    pld_span: list[int],
    mtp_nodes: list[dict[str, Any]],
    K: int,
    max_pld_share: int,
) -> list[dict[str, Any]]:
    """Unified PLD + MTP tree of exact budget K draft nodes (deduplicated prefix!).

    1. Insert up to min(len(pld_span), max_pld_share) chain nodes from PLD.
    2. Fill remaining slots up to K with highest-probability MTP tree nodes (skipping duplicates
       that already exist along the PLD chain, remapping parent pointers cleanly!).
    """
    # Map (parent_id, token_id) -> new_node_id in merged tree
    merged: list[dict[str, Any]] = []
    key_to_new: dict[tuple[int, int], int] = {}

    # Step 1: Insert PLD chain
    pld_len = min(len(pld_span), max_pld_share, K)
    cur_parent = 0
    for depth_idx in range(pld_len):
        tok = int(pld_span[depth_idx])
        nid = len(merged) + 1
        merged.append({"node_id": nid, "parent_id": cur_parent, "depth": depth_idx + 1, "token_id": tok, "source": "pld"})
        key_to_new[(cur_parent, tok)] = nid
        cur_parent = nid

    # Step 2: Insert MTP nodes in priority order until len(merged) == K
    mtp_old_to_new: dict[int, int] = {0: 0}
    for nd in mtp_nodes:
        if len(merged) >= K:
            break
        old_p = nd["parent_id"]
        if old_p not in mtp_old_to_new:
            continue
        new_p = mtp_old_to_new[old_p]
        tok = nd["token_id"]
        existing = key_to_new.get((new_p, tok))
        if existing is not None:
            mtp_old_to_new[nd["node_id"]] = existing
            continue
        nid = len(merged) + 1
        merged.append({"node_id": nid, "parent_id": new_p, "depth": nd["depth"], "token_id": tok, "source": "mtp"})
        key_to_new[(new_p, tok)] = nid
        mtp_old_to_new[nd["node_id"]] = nid

    return merged


@torch.inference_mode()
def evaluate_mtp_mode_on_prompt(
    mtp: Qwen4MTPModule,
    trace: dict[str, Any],
    do_trees: bool = True,
    do_hybrid: bool = True,
    save_sample_trees: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate 1-step accuracy, recursive linear rollout d=1..8, trees K=4..64, and Hybrid PLD+MTP."""
    prompt_ids: torch.Tensor = trace["prompt_ids"]
    gen_ids: torch.Tensor = trace["generated_ids"]
    h39_all: torch.Tensor = trace["h39_4stream"]  # (P+G-1, 8192) BF16
    full_ids_t = torch.cat([prompt_ids, gen_ids], dim=0)
    full_ids_list = full_ids_t.tolist()
    P = int(len(prompt_ids))
    G = int(len(gen_ids))
    N = P + G - 2  # positions 0 .. P+G-3 (each predicts full_ids[t+2])

    h_in = h39_all[:N].unsqueeze(0).to(mtp.device)          # (1, N, 8192)
    tok_in = full_ids_t[1 : N + 1].unsqueeze(0).to(mtp.device)
    pos_in = torch.arange(N, device=mtp.device).unsqueeze(0)

    # Single causal pass gives exact 1-step logits, h_mtp_1, and exact prefix KV for all slots 0..N-1!
    all_h_mtp1, all_logits, all_k, all_v = mtp.forward_step(
        h_in, tok_in, pos_in, past_k=None, past_v=None, return_logits=True
    )

    # 1. Exact 1-step accuracy on generation region t = P-1 .. N-1 (predicting gen[1..G-1])
    eval_start = P - 1
    eval_n = N - eval_start  # = G - 1
    gen_logits_1 = all_logits[0, eval_start:N].float()  # (G-1, V)
    tgt_1 = full_ids_t[eval_start + 2 : N + 2].to(mtp.device)
    top8_1 = torch.topk(gen_logits_1, 8, dim=-1).indices
    probs_1 = F.softmax(gen_logits_1, dim=-1)
    mean_tgt_p1 = float(probs_1.gather(-1, tgt_1.unsqueeze(-1)).squeeze(-1).mean().item())

    acc1 = {
        "n_eval": eval_n,
        "alpha1_top1": round(float((top8_1[:, 0] == tgt_1).float().mean().item()), 4),
        "top2_hit": round(float((top8_1[:, :2] == tgt_1.unsqueeze(-1)).any(dim=-1).float().mean().item()), 4),
        "top4_hit": round(float((top8_1[:, :4] == tgt_1.unsqueeze(-1)).any(dim=-1).float().mean().item()), 4),
        "top8_hit": round(float((top8_1 == tgt_1.unsqueeze(-1)).any(dim=-1).float().mean().item()), 4),
        "mean_target_prob": round(mean_tgt_p1, 4),
    }

    # 2. Recursive autoregressive linear MTP rollout d = 1..8 at every position t = P-1 .. N-1
    max_d = max(ROLLOUT_DEPTHS)
    # Track exact match prefix length at each position s in 0..eval_n-1
    # Also track per-depth conditional & unconditional survival on positions with >= max_d remaining
    prefix_matches = np.zeros(eval_n, dtype=np.int32)
    step_hit_counts = np.zeros(max_d, dtype=np.int64)
    step_eligible_counts = np.zeros(max_d, dtype=np.int64)
    cond_hit_counts = np.zeros(max_d, dtype=np.int64)
    cond_eligible_counts = np.zeros(max_d, dtype=np.int64)
    linear_draft_seqs: dict[int, list[int]] = {}  # saved for Part 5 comparison

    for s in range(eval_n):
        t = eval_start + s
        rem = (P + G) - (t + 2)  # number of ground truth future tokens available (full_ids[t+2:])
        d_lim = min(max_d, rem)
        # Step 1 already computed!
        pred = int(top8_1[s, 0].item())
        draft_seq = [pred]
        alive = (pred == full_ids_list[t + 2])
        step_eligible_counts[0] += 1
        cond_eligible_counts[0] += 1
        if alive:
            step_hit_counts[0] += 1
            cond_hit_counts[0] += 1
            prefix_matches[s] = 1

        # Roll forward d = 2 .. d_lim
        cur_h = all_h_mtp1[:, t : t + 1, :]
        cur_k = all_k[:, :, : t + 1, :]
        cur_v = all_v[:, :, : t + 1, :]
        cur_tok = pred

        for step_idx in range(1, d_lim):  # step_idx=1 -> depth 2 predicting full_ids[t+3]
            tok_t = torch.tensor([[cur_tok]], dtype=torch.long, device=mtp.device)
            pos_t = torch.tensor([[t + step_idx]], dtype=torch.long, device=mtp.device)
            cur_h, logits_d, nk, nv = mtp.forward_step(
                cur_h, tok_t, pos_t, past_k=cur_k, past_v=cur_v, return_logits=True
            )
            cur_k = torch.cat([cur_k, nk], dim=2)
            cur_v = torch.cat([cur_v, nv], dim=2)
            cur_tok = int(torch.argmax(logits_d[0, 0]).item())
            draft_seq.append(cur_tok)

            step_eligible_counts[step_idx] += 1
            if alive:
                cond_eligible_counts[step_idx] += 1
                if cur_tok == full_ids_list[t + 2 + step_idx]:
                    step_hit_counts[step_idx] += 1
                    cond_hit_counts[step_idx] += 1
                    prefix_matches[s] = step_idx + 1
                else:
                    alive = False

        if save_sample_trees:
            linear_draft_seqs[s] = draft_seq

    # Compute position-averaged tau_linear(d) AND sequential simulation tau_sim(d)
    # Note: for fair horizon averaging on depth d, evaluate on positions with rem >= d (0 .. eval_n - d)
    tau_linear_pos = {}
    tau_linear_sim = {}
    for d in ROLLOUT_DEPTHS:
        valid_n = max(1, eval_n - d + 1)
        accepted_d = np.minimum(prefix_matches[:valid_n], d)
        tau_linear_pos[str(d)] = round(float(np.mean(accepted_d + 1)), 4)

        # Sequential greedy simulation
        idx_s = 0
        passes = 0
        ver = 0
        while idx_s < eval_n:
            a = min(int(prefix_matches[idx_s]), d, eval_n - idx_s)
            gain = min(a + 1, eval_n - idx_s)
            ver += gain
            passes += 1
            idx_s += a + 1
        tau_linear_sim[str(d)] = round(ver / max(passes, 1), 4)

    alpha_survival = [round(float(step_hit_counts[i] / max(step_eligible_counts[i], 1)), 4) for i in range(max_d)]
    alpha_conditional = [round(float(cond_hit_counts[i] / max(cond_eligible_counts[i], 1)), 4) for i in range(max_d)]

    res: dict[str, Any] = {
        "one_step": acc1,
        "linear_rollout": {
            "depths": ROLLOUT_DEPTHS,
            "alpha_survival_d1_to_d8": alpha_survival,
            "alpha_conditional_d1_to_d8": alpha_conditional,
            "tau_linear_pos_avg": tau_linear_pos,
            "tau_linear_sim": tau_linear_sim,
        },
    }

    saved_trees: list[dict[str, Any]] = []

    # 3. Speculative Tree K in {4, 8, 16, 32, 64} + Hybrid PLD+MTP Tree
    if do_trees:
        max_K = max(TREE_BUDGETS)
        tree_acc = {K: np.zeros(eval_n, dtype=np.int32) for K in TREE_BUDGETS}
        hyb_fb_acc = {K: np.zeros(eval_n, dtype=np.int32) for K in TREE_BUDGETS}
        hyb_uni_acc = {K: np.zeros(eval_n, dtype=np.int32) for K in TREE_BUDGETS}

        # Pick 3 well-spaced sample positions for Part 5 real 40-layer expert union measurement!
        sample_positions = {eval_n // 5, eval_n // 2, (4 * eval_n) // 5}

        for s in range(eval_n):
            t = eval_start + s
            future = full_ids_list[t + 2 :]
            nodes64 = expand_mtp_tree_at_pos(
                mtp,
                t=t,
                prefix_k=all_k[:, :, : t + 1, :],
                prefix_v=all_v[:, :, : t + 1, :],
                h_mtp_root=all_h_mtp1[:, t : t + 1, :],
                root_logits=gen_logits_1[s],
                max_K=max_K,
                max_depth=12,
                branch_width=8,
            )

            for K in TREE_BUDGETS:
                tree_acc[K][s] = longest_accepted_in_tree(nodes64[:K], future)

            if do_hybrid:
                ctx = full_ids_list[: t + 2]  # ends with x_{t+1} (current verified root!)
                pld_span, pld_n = pld_find_span(ctx, max_K, [5, 4, 3, 2])
                for K in TREE_BUDGETS:
                    # Hybrid A (Fallback): if PLD matches with n >= 3 (high confidence), use PLD; else MTP tree
                    if pld_n >= 3:
                        acc_p = 0
                        for a, b in zip(pld_span[:K], future):
                            if a == b:
                                acc_p += 1
                            else:
                                break
                        hyb_fb_acc[K][s] = acc_p
                    else:
                        hyb_fb_acc[K][s] = tree_acc[K][s]

                    # Hybrid B (Unified PLD + MTP Tree):
                    # When PLD matches (n >= 2), insert PLD chain (up to min(K, 16) if n>=3 else min(K//2, 8))
                    # and spend remaining budget on deduplicated MTP tree branches!
                    if pld_n >= 2:
                        pld_budget = min(K, 16) if pld_n >= 3 else min(max(2, K // 2), 8)
                        merged = merge_pld_and_mtp_tree(pld_span, nodes64, K=K, max_pld_share=pld_budget)
                        hyb_uni_acc[K][s] = longest_accepted_in_tree(merged, future)
                    else:
                        hyb_uni_acc[K][s] = tree_acc[K][s]

            if save_sample_trees and s in sample_positions:
                saved_trees.append(
                    {
                        "prompt_id": trace["id"],
                        "step_s": s,
                        "seq_t": t,
                        "root_token_id": int(full_ids_list[t + 1]),
                        "prefix_ids": full_ids_list[: t + 1],  # x_0 .. x_t
                        "future_gt_ids": future[:64],
                        "tree_nodes_64": nodes64,
                        "linear_mtp_draft_8": linear_draft_seqs.get(s, []),
                    }
                )

        def summarize_tree_acc(acc_dict: dict[int, np.ndarray]) -> dict[str, Any]:
            pos_avg = {}
            sim_avg = {}
            for K in TREE_BUDGETS:
                # Exclude last 8 tokens near end-of-generation where horizon is truncated
                valid_n = max(1, eval_n - 8)
                pos_avg[str(K)] = round(float(np.mean(acc_dict[K][:valid_n] + 1)), 4)

                idx_s = 0
                passes = 0
                ver = 0
                while idx_s < eval_n:
                    a = min(int(acc_dict[K][idx_s]), eval_n - idx_s)
                    gain = min(a + 1, eval_n - idx_s)
                    ver += gain
                    passes += 1
                    idx_s += a + 1
                sim_avg[str(K)] = round(ver / max(passes, 1), 4)
            return {"tau_pos_avg": pos_avg, "tau_sim": sim_avg}

        res["mtp_tree"] = summarize_tree_acc(tree_acc)
        if do_hybrid:
            res["hybrid_pld_fallback_tree"] = summarize_tree_acc(hyb_fb_acc)
            res["hybrid_pld_unified_tree"] = summarize_tree_acc(hyb_uni_acc)

    return res, saved_trees


def main():
    t_start = time.perf_counter()
    traces: dict[str, dict[str, Any]] = {}
    for pid in PROMPT_IDS:
        p = TRACES_DIR / f"exp4_{pid}.pt"
        traces[pid] = torch.load(p, map_location="cpu", weights_only=False)
    print(f"Loaded {len(traces)} exact traces.")

    # Part 3a: Standalone Zero-VRAM PLD across all 6 prompts (pure Python, instant!)
    print("\n=== Part 3a: Standalone Zero-VRAM Prompt Lookup Decoding (PLD) ===")
    pld_results: dict[str, Any] = {"per_prompt": {}}
    for pid in PROMPT_IDS:
        tr = traces[pid]
        full_ids = torch.cat([tr["prompt_ids"], tr["generated_ids"]], dim=0).tolist()
        pld_r = eval_pld_on_prompt(full_ids, int(len(tr["prompt_ids"])))
        pld_results["per_prompt"][pid] = pld_r
        ad = pld_r["adaptive_5to2"]
        print(
            f"  PLD {pid:20s} | adaptive(5->2) trig={ad['trigger_rate']*100:5.1f}% | "
            f"tau(K=4/8/16) pos={ad['pos_avg_tau']['4']:.2f}/{ad['pos_avg_tau']['8']:.2f}/{ad['pos_avg_tau']['16']:.2f} "
            f"sim={ad['sim_tau']['4']:.2f}/{ad['sim_tau']['8']:.2f}/{ad['sim_tau']['16']:.2f}"
        )

    # Aggregate PLD
    pld_agg = {}
    for cname in ["fixed_n2", "fixed_n3", "fixed_n4", "fixed_n5", "adaptive_5to2", "adaptive_5to3"]:
        pld_agg[cname] = {
            "mean_trigger_rate": round(float(np.mean([pld_results["per_prompt"][p][cname]["trigger_rate"] for p in PROMPT_IDS])), 4),
            "mean_pos_avg_tau": {
                str(K): round(float(np.mean([pld_results["per_prompt"][p][cname]["pos_avg_tau"][str(K)] for p in PROMPT_IDS])), 4)
                for K in PLD_KS
            },
            "mean_sim_tau": {
                str(K): round(float(np.mean([pld_results["per_prompt"][p][cname]["sim_tau"][str(K)] for p in PROMPT_IDS])), 4)
                for K in PLD_KS
            },
        }
    pld_results["aggregate"] = pld_agg

    # Load Qwen4MTPModule on RTX 5060 (100% GPU resident: 1.60 GiB MTP + 0.95 GiB lm_head!)
    print("\n=== Loading Qwen4MTPModule on GPU ===")
    mtp = Qwen4MTPModule(device="cuda", load_shared_embed_and_lm_head=True, embed_on_gpu=False, fusion_norm_grouped=True)
    print(f"MTP VRAM allocated: {torch.cuda.memory_allocated()/1024**3:.3f} GiB")

    # Collect per-prompt MTP expert usage counts on prefill AND full sequence (for Hot-32 calibration!)
    prefill_expert_counts: dict[str, torch.Tensor] = {}
    full_expert_counts: dict[str, torch.Tensor] = {}
    mtp.set_ablation_mode("full_top8")
    mtp.mtp_experts.record_expert_counts = True
    for pid in PROMPT_IDS:
        tr = traces[pid]
        P = int(len(tr["prompt_ids"]))
        full_t = torch.cat([tr["prompt_ids"], tr["generated_ids"]], dim=0)
        h39 = tr["h39_4stream"]
        # Prefill-only calibration (strictly causal: positions 0 .. P-2)
        mtp.mtp_experts.reset_counts()
        with torch.inference_mode():
            mtp.forward_step(
                h39[: P - 1].unsqueeze(0).cuda(),
                full_t[1:P].unsqueeze(0).cuda(),
                torch.arange(P - 1, device="cuda").unsqueeze(0),
                return_logits=False,
            )
        prefill_expert_counts[pid] = mtp.mtp_experts.expert_counts.clone()

        # Full-sequence counts (for leave-one-prompt-out global Hot-32 calibration!)
        N = len(full_t) - 2
        mtp.mtp_experts.reset_counts()
        with torch.inference_mode():
            mtp.forward_step(
                h39[:N].unsqueeze(0).cuda(),
                full_t[1 : N + 1].unsqueeze(0).cuda(),
                torch.arange(N, device="cuda").unsqueeze(0),
                return_logits=False,
            )
        full_expert_counts[pid] = mtp.mtp_experts.expert_counts.clone()
    mtp.mtp_experts.record_expert_counts = False

    # Evaluate MTP ablations!
    ablation_names = [
        "mtp_full_top8",
        "mtp_top2",
        "mtp_shared_only",
        "mtp_hot32_loo_reroute",
        "mtp_hot32_prefill_reroute",
        "mtp_hot32_loo_drop",
    ]
    mtp_results: dict[str, Any] = {}
    all_saved_trees: list[dict[str, Any]] = []

    for mode_name in ablation_names:
        t_m = time.perf_counter()
        print(f"\n=== Evaluating MTP Mode: {mode_name} ===")
        per_prompt_out = {}
        do_trees = mode_name in ("mtp_full_top8", "mtp_top2", "mtp_shared_only", "mtp_hot32_loo_reroute", "mtp_hot32_prefill_reroute")
        do_hybrid = mode_name in ("mtp_full_top8", "mtp_shared_only")
        save_trees = mode_name == "mtp_full_top8"

        for pid in PROMPT_IDS:
            if mode_name == "mtp_full_top8":
                mtp.set_ablation_mode("full_top8")
            elif mode_name == "mtp_top2":
                mtp.set_ablation_mode("top2")
            elif mode_name == "mtp_shared_only":
                mtp.set_ablation_mode("shared_only")
            elif mode_name in ("mtp_hot32_loo_reroute", "mtp_hot32_loo_drop"):
                # Leave-one-prompt-out top-32 experts
                other_counts = sum(full_expert_counts[q] for q in PROMPT_IDS if q != pid)
                top32 = torch.topk(other_counts, 32).indices
                mask = torch.zeros(256, dtype=torch.bool)
                mask[top32] = True
                mtp.set_ablation_mode("hot_cache" if mode_name.endswith("reroute") else "hot_cache_drop", hot_mask=mask)
            elif mode_name == "mtp_hot32_prefill_reroute":
                # Strictly causal prefill-calibrated top-32 + global LOO tie-breaker
                other_counts = sum(full_expert_counts[q] for q in PROMPT_IDS if q != pid).float()
                score = prefill_expert_counts[pid].float() * 1000.0 + other_counts / (other_counts.max() + 1.0)
                top32 = torch.topk(score, 32).indices
                mask = torch.zeros(256, dtype=torch.bool)
                mask[top32] = True
                mtp.set_ablation_mode("hot_cache", hot_mask=mask)

            pr, trees_p = evaluate_mtp_mode_on_prompt(
                mtp, traces[pid], do_trees=do_trees, do_hybrid=do_hybrid, save_sample_trees=save_trees
            )
            per_prompt_out[pid] = pr
            all_saved_trees.extend(trees_p)

            s1 = pr["one_step"]
            lin = pr["linear_rollout"]
            msg = (
                f"  {pid:20s} | a1={s1['alpha1_top1']*100:5.1f}% (T2={s1['top2_hit']*100:5.1f}% T4={s1['top4_hit']*100:5.1f}% T8={s1['top8_hit']*100:5.1f}%) | "
                f"lin tau(d=1/4/8)={lin['tau_linear_pos_avg']['1']:.2f}/{lin['tau_linear_pos_avg']['4']:.2f}/{lin['tau_linear_pos_avg']['8']:.2f}"
            )
            if do_trees:
                tr_t = pr["mtp_tree"]["tau_pos_avg"]
                msg += f" | tree(4/16/64)={tr_t['4']:.2f}/{tr_t['16']:.2f}/{tr_t['64']:.2f}"
            if do_hybrid:
                hu = pr["hybrid_pld_unified_tree"]["tau_pos_avg"]
                msg += f" | hybU(4/16/64)={hu['4']:.2f}/{hu['16']:.2f}/{hu['64']:.2f}"
            print(msg)

        # Aggregate across all 6 prompts
        agg: dict[str, Any] = {
            "one_step": {
                k: round(float(np.mean([per_prompt_out[p]["one_step"][k] for p in PROMPT_IDS])), 4)
                for k in ["alpha1_top1", "top2_hit", "top4_hit", "top8_hit", "mean_target_prob"]
            },
            "linear_rollout": {
                "depths": ROLLOUT_DEPTHS,
                "alpha_survival_d1_to_d8": [
                    round(float(np.mean([per_prompt_out[p]["linear_rollout"]["alpha_survival_d1_to_d8"][i] for p in PROMPT_IDS])), 4)
                    for i in range(max(ROLLOUT_DEPTHS))
                ],
                "alpha_conditional_d1_to_d8": [
                    round(float(np.mean([per_prompt_out[p]["linear_rollout"]["alpha_conditional_d1_to_d8"][i] for p in PROMPT_IDS])), 4)
                    for i in range(max(ROLLOUT_DEPTHS))
                ],
                "tau_linear_pos_avg": {
                    str(d): round(float(np.mean([per_prompt_out[p]["linear_rollout"]["tau_linear_pos_avg"][str(d)] for p in PROMPT_IDS])), 4)
                    for d in ROLLOUT_DEPTHS
                },
                "tau_linear_sim": {
                    str(d): round(float(np.mean([per_prompt_out[p]["linear_rollout"]["tau_linear_sim"][str(d)] for p in PROMPT_IDS])), 4)
                    for d in ROLLOUT_DEPTHS
                },
            },
        }
        if do_trees:
            agg["mtp_tree"] = {
                "tau_pos_avg": {
                    str(K): round(float(np.mean([per_prompt_out[p]["mtp_tree"]["tau_pos_avg"][str(K)] for p in PROMPT_IDS])), 4)
                    for K in TREE_BUDGETS
                },
                "tau_sim": {
                    str(K): round(float(np.mean([per_prompt_out[p]["mtp_tree"]["tau_sim"][str(K)] for p in PROMPT_IDS])), 4)
                    for K in TREE_BUDGETS
                },
            }
        if do_hybrid:
            for hk in ["hybrid_pld_fallback_tree", "hybrid_pld_unified_tree"]:
                agg[hk] = {
                    "tau_pos_avg": {
                        str(K): round(float(np.mean([per_prompt_out[p][hk]["tau_pos_avg"][str(K)] for p in PROMPT_IDS])), 4)
                        for K in TREE_BUDGETS
                    },
                    "tau_sim": {
                        str(K): round(float(np.mean([per_prompt_out[p][hk]["tau_sim"][str(K)] for p in PROMPT_IDS])), 4)
                        for K in TREE_BUDGETS
                    },
                }

        mtp_results[mode_name] = {
            "elapsed_s": round(time.perf_counter() - t_m, 2),
            "aggregate": agg,
            "per_prompt": per_prompt_out,
        }
        print(
            f"  >> AGG {mode_name:26s}: a1={agg['one_step']['alpha1_top1']*100:.1f}% | "
            f"lin(4/8)={agg['linear_rollout']['tau_linear_pos_avg']['4']:.2f}/{agg['linear_rollout']['tau_linear_pos_avg']['8']:.2f}"
            + (
                f" | tree(4/8/16/32/64)="
                + "/".join(f"{agg['mtp_tree']['tau_pos_avg'][str(K)]:.2f}" for K in TREE_BUDGETS)
                if do_trees
                else ""
            )
            + f" [{mtp_results[mode_name]['elapsed_s']:.1f}s]"
        )

    # Save real sample trees for Part 5!
    torch.save(all_saved_trees, TRACES_DIR / "exp4_trees.pt")
    print(f"\nSaved {len(all_saved_trees)} real MTP draft trees to traces/exp4_trees.pt")

    out = {
        "prompts": PROMPT_IDS,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "pld_standalone": pld_results,
        "mtp_ablations": mtp_results,
    }
    out_path = REPORTS_DIR / "exp4_mtp_pld.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Part 2 & Part 3 results to {out_path} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
