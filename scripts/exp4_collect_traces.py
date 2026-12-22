"""Experiment 4 - Trace Collection & Part 4 Self-Speculative Drafting Evaluation.

Strictly read-only access to D:\\Models\\Qwen4-35B-A3B.
1. Runs exact greedy Full Top-8 unquantized BF16 generation across 6 diverse prompts (80 tokens each):
   - code_py_lru, code_cuda_gemv, math_combinatorics, jp_sankin_kotai, pivot_jp_to_cuda, edit_rag_refactor
   Saves per-prompt traces (gitignored under traces/exp4_<id>.pt) containing:
   - prompt_ids, generated_ids, h39_4stream (exact 4-stream pre-mixer hidden states),
   - routing top8_ids across all 40 layers, target_top5_ids, target_top1_probs.
2. While the main 40-layer model is loaded in VRAM, runs Part 4 Self-Speculative Drafting Check
   on 3 representative prompts (code_py_lru, math_combinatorics, jp_sankin_kotai):
   - Early-Exit Logit Lens at layers L in {12, 16, 20, 24, 28, 32} (using final hc_mixer + lm_head)
   - Shared-Experts-Only Draft (all 40 skeleton layers, ZERO routed experts!)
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
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_streaming import Qwen4StreamingEngine

TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

EARLY_EXIT_LAYERS = [12, 16, 20, 24, 28, 32]
SELF_SPEC_PROMPTS = {"code_py_lru", "math_combinatorics", "jp_sankin_kotai"}

EDIT_RAG_SNIPPET = """```python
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

PROMPTS = [
    {
        "id": "code_py_lru",
        "domain": "coding",
        "max_new_tokens": 80,
        "prompt": (
            "Write a clean, thread-safe LRU cache class in Python using `collections.OrderedDict` "
            "and `threading.RLock`, supporting `get(key)` and `put(key, value)` with fixed capacity."
        ),
    },
    {
        "id": "code_cuda_gemv",
        "domain": "coding",
        "max_new_tokens": 80,
        "prompt": (
            "Write a CUDA C++ kernel for matrix-vector multiplication `y = A * x` where each warp "
            "computes one output row using `__shfl_down_sync` warp reduction, and briefly explain coalescing."
        ),
    },
    {
        "id": "math_combinatorics",
        "domain": "math",
        "max_new_tokens": 80,
        "prompt": (
            "Solve step by step: How many 5-digit positive integers (from 10000 to 99999) contain "
            "the digit 7 at least once? Show the complementary counting calculation clearly."
        ),
    },
    {
        "id": "jp_sankin_kotai",
        "domain": "japanese",
        "max_new_tokens": 80,
        "prompt": (
            "江戸時代の参勤交代制度の目的と、それが日本の交通網や江戸の経済・文化の発展に"
            "与えた影響を、3つのポイントで簡潔に説明してください。"
        ),
    },
    {
        "id": "pivot_jp_to_cuda",
        "domain": "pivot",
        "max_new_tokens": 96,
        "prompt": (
            "Part 1 (Japanese, ~40 characters): 豆腐とわかめの味噌汁の作り方を2行で書いてください。\n\n"
            "Immediately after Part 1, print `---PIVOT---` on its own line, then switch completely "
            "to Part 2 (English): Explain GPU global memory coalescing across 32 threads in a CUDA warp "
            "and why Structure-of-Arrays (SoA) outperforms Array-of-Structures (AoS)."
        ),
    },
    {
        "id": "edit_rag_refactor",
        "domain": "edit_rag",
        "max_new_tokens": 96,
        "prompt": (
            "Refactor the Python class below to add (1) an optional per-key `ttl_seconds` override in "
            "`put(key, value, ttl_seconds=None)`, (2) a `stats()` method returning hits, misses, and "
            "current size, and (3) eager eviction of expired entries in `put()` before checking `max_items`. "
            "Return the complete updated class cleanly.\n\n" + EDIT_RAG_SNIPPET
        ),
    },
]


class ZeroMoEExperts(nn.Module):
    """Returns exact zeros — executes all 40 skeleton layers with ZERO routed experts."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return torch.zeros_like(hidden_states)


def kl_from_logits(target_logits_f32: torch.Tensor, draft_logits_f32: torch.Tensor) -> float:
    log_p = F.log_softmax(target_logits_f32, dim=-1)
    log_q = F.log_softmax(draft_logits_f32, dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1)
    return float(kl.mean().item())


def main():
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    engine = Qwen4StreamingEngine(gpu_cache_experts=240)

    manifest: list[dict[str, Any]] = []
    self_spec_results: dict[str, Any] = {
        "early_exit_layers": EARLY_EXIT_LAYERS,
        "prompts": {},
    }

    # Storage for self-spec exact target logits on the 3 representative prompts
    saved_for_shared: list[dict[str, Any]] = []

    try:
        for idx, item in enumerate(PROMPTS):
            pid = item["id"]
            pt_path = TRACES_DIR / f"exp4_{pid}.pt"
            print(f"\n[{idx+1}/{len(PROMPTS)}] Collecting exact BF16 trace for {pid} (max_new={item['max_new_tokens']})...")

            captured_h39: list[torch.Tensor] = []
            captured_ee: dict[int, list[torch.Tensor]] = {L: [] for L in EARLY_EXIT_LAYERS}
            do_self_spec = pid in SELF_SPEC_PROMPTS

            hooks = []

            def _make_h39_hook():
                def fn(mod, inp, out):
                    captured_h39.append(out.detach().cpu())
                return fn

            hooks.append(engine.model.model.layers[39].register_forward_hook(_make_h39_hook()))

            if do_self_spec:
                for L in EARLY_EXIT_LAYERS:
                    def _make_ee_hook(layer_id: int):
                        def fn(mod, inp, out):
                            # Only need the last token of prefill + every decode token (all G prediction slots!)
                            captured_ee[layer_id].append(out[:, -1:, :].detach().cpu())
                        return fn
                    hooks.append(engine.model.model.layers[L - 1].register_forward_hook(_make_ee_hook(L)))

            input_ids = engine.format_chat(item["prompt"], reasoning_effort="off")
            engine.expert_store.reset_stats()
            res = engine.generate_greedy(
                input_ids,
                max_new_tokens=item["max_new_tokens"],
                record_traces=True,
                record_full_probs=False,
                return_logits=True,
            )

            for h in hooks:
                h.remove()

            prompt_ids = input_ids[0].cpu()
            gen_ids = torch.tensor(res["generated_ids"], dtype=torch.long)
            h39_all = torch.cat(captured_h39, dim=1)[0]  # (P+G-1, 8192) BF16
            step_logits = res["step_logits"]             # (G, V) float32 on CPU
            top5_vals, top5_ids = torch.topk(step_logits, 5, dim=-1)
            probs_top1 = F.softmax(step_logits, dim=-1).gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)

            # Routing traces: top8_ids shape (40, P+G-1, 8) uint8
            top8_ids = res["traces"]["top16_ids"][:, :, :8].copy()

            torch.save(
                {
                    "id": pid,
                    "domain": item["domain"],
                    "prompt": item["prompt"],
                    "prompt_ids": prompt_ids,
                    "generated_ids": gen_ids,
                    "generated_text": res["generated_text"],
                    "h39_4stream": h39_all,
                    "top8_ids": torch.from_numpy(top8_ids),
                    "target_top5_ids": top5_ids.to(torch.int32),
                    "target_top1_probs": probs_top1.to(torch.float32),
                },
                pt_path,
            )

            # Evaluate Part 4a: Early-Exit Logit Lens right now using model's exact hc_mixer + lm_head!
            if do_self_spec:
                ee_metrics = {}
                with torch.inference_mode():
                    tgt_ids_gpu = gen_ids.cuda()
                    for L in EARLY_EXIT_LAYERS:
                        h_ee = torch.cat(captured_ee[L], dim=1).cuda()  # (1, G, 8192)
                        # Wait: generate_greedy stops after producing gen[G-1] (so prefill + G-1 steps = G outputs!)
                        assert h_ee.shape[1] == len(gen_ids), f"Expected {len(gen_ids)}, got {h_ee.shape[1]}"
                        mixed = engine.model.model.hyper_connection_mixer(h_ee)
                        ee_logits = engine.model.lm_head(mixed)[0].float()  # (G, V)
                        top5_ee = torch.topk(ee_logits, 5, dim=-1).indices
                        top1_match = float((top5_ee[:, 0] == tgt_ids_gpu).float().mean().item())
                        top5_match = float((top5_ee == tgt_ids_gpu.unsqueeze(-1)).any(dim=-1).float().mean().item())
                        kl_val = kl_from_logits(step_logits.cuda(), ee_logits)
                        ee_metrics[str(L)] = {
                            "top1_agreement": round(top1_match, 4),
                            "top5_hit_rate": round(top5_match, 4),
                            "mean_kl": round(kl_val, 4),
                        }
                        del h_ee, mixed, ee_logits
                    torch.cuda.empty_cache()

                self_spec_results["prompts"][pid] = {"early_exit": ee_metrics}
                saved_for_shared.append(
                    {
                        "id": pid,
                        "prompt_ids": input_ids.clone(),
                        "gen_ids": gen_ids.clone(),
                        "target_logits": step_logits.clone(),
                    }
                )
                ee_str = " | ".join(
                    f"L{L}:{ee_metrics[str(L)]['top1_agreement']*100:.1f}%" for L in EARLY_EXIT_LAYERS
                )
                print(f"  Early-Exit Top-1: {ee_str}")

            rec = {
                "id": pid,
                "domain": item["domain"],
                "prompt_len": int(len(prompt_ids)),
                "gen_len": int(len(gen_ids)),
                "prefill_s": round(res["prefill_s"], 2),
                "decode_s": round(res["decode_s"], 2),
                "decode_tok_s": round(res["decode_tok_s"], 2),
                "gpu_hits": engine.expert_store.gpu_hits,
                "cpu_hits": engine.expert_store.cpu_hits,
                "disk_misses": engine.expert_store.disk_misses,
                "mean_target_top1_prob": round(float(probs_top1.mean().item()), 4),
                "preview": res["generated_text"].replace("\n", " ")[:140],
            }
            manifest.append(rec)
            print(
                f"  Done {pid}: P={rec['prompt_len']}, G={rec['gen_len']} | "
                f"decode={rec['decode_tok_s']:.2f} tok/s | hits(G/C/D)={rec['gpu_hits']}/{rec['cpu_hits']}/{rec['disk_misses']}"
            )

        # Part 4b: Shared-Experts-Only Draft (ZERO routed experts across all 40 layers!)
        print("\n=== Part 4b: Running Shared-Experts-Only Draft (ZERO routed experts, all 40 layers) ===")
        orig_experts = []
        for l_idx in range(40):
            orig_experts.append(engine.model.model.layers[l_idx].mlp.experts)
            engine.model.model.layers[l_idx].mlp.experts = ZeroMoEExperts()

        for item_s in saved_for_shared:
            pid = item_s["id"]
            prompt_ids = item_s["prompt_ids"]
            gen_ids = item_s["gen_ids"]
            target_logits = item_s["target_logits"]

            t0 = time.perf_counter()
            shared_logits, _ = engine.teacher_forced_logits(prompt_ids, gen_ids.tolist(), record_traces=False)
            dt = time.perf_counter() - t0

            top5_sh = torch.topk(shared_logits, 5, dim=-1).indices
            top1_match = float((top5_sh[:, 0] == gen_ids).float().mean().item())
            top5_match = float((top5_sh == gen_ids.unsqueeze(-1)).any(dim=-1).float().mean().item())
            kl_val = kl_from_logits(target_logits, shared_logits)

            # Also compute exact 1-step greedy match under teacher forcing AND check expected tau if independent
            # Plus run a quick 32-token free autoregressive generation to see qualitative coherence!
            sh_gen = engine.generate_greedy(prompt_ids, max_new_tokens=32, record_traces=False)

            self_spec_results["prompts"][pid]["shared_experts_only"] = {
                "top1_agreement": round(top1_match, 4),
                "top5_hit_rate": round(top5_match, 4),
                "mean_kl": round(kl_val, 4),
                "teacher_forced_s": round(dt, 3),
                "free_gen_preview_32tok": sh_gen["generated_text"][:160],
            }
            print(
                f"  Shared-Only {pid:20s}: Top1={top1_match*100:5.1f}% Top5={top5_match*100:5.1f}% "
                f"KL={kl_val:.3f} ({dt:.2f}s) | preview={sh_gen['generated_text'].replace(chr(10), ' ')[:90]!r}"
            )

        # Restore experts cleanly
        for l_idx in range(40):
            engine.model.model.layers[l_idx].mlp.experts = orig_experts[l_idx]

        # Aggregate Part 4 self-spec results across the 3 prompts
        ee_agg = {}
        for L in EARLY_EXIT_LAYERS:
            vals = [self_spec_results["prompts"][p]["early_exit"][str(L)] for p in SELF_SPEC_PROMPTS]
            ee_agg[str(L)] = {
                "mean_top1_agreement": round(float(np.mean([v["top1_agreement"] for v in vals])), 4),
                "mean_top5_hit_rate": round(float(np.mean([v["top5_hit_rate"] for v in vals])), 4),
                "mean_kl": round(float(np.mean([v["mean_kl"] for v in vals])), 4),
            }
        sh_vals = [self_spec_results["prompts"][p]["shared_experts_only"] for p in SELF_SPEC_PROMPTS]
        self_spec_results["aggregate"] = {
            "early_exit": ee_agg,
            "shared_experts_only": {
                "mean_top1_agreement": round(float(np.mean([v["top1_agreement"] for v in sh_vals])), 4),
                "mean_top5_hit_rate": round(float(np.mean([v["top5_hit_rate"] for v in sh_vals])), 4),
                "mean_kl": round(float(np.mean([v["mean_kl"] for v in sh_vals])), 4),
            },
        }

        with open(TRACES_DIR / "exp4_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        with open(REPORTS_DIR / "exp4_self_spec.json", "w", encoding="utf-8") as f:
            json.dump(self_spec_results, f, ensure_ascii=False, indent=2)

        print(f"\nAll 6 traces + Part 4 self-speculation completed in {time.perf_counter() - t_all:.1f}s!")
        print("Aggregate Early-Exit Top-1:", {L: round(ee_agg[str(L)]["mean_top1_agreement"] * 100, 1) for L in EARLY_EXIT_LAYERS})
        print(
            "Aggregate Shared-Only:",
            f"Top1={self_spec_results['aggregate']['shared_experts_only']['mean_top1_agreement']*100:.1f}%",
            f"Top5={self_spec_results['aggregate']['shared_experts_only']['mean_top5_hit_rate']*100:.1f}%",
            f"KL={self_spec_results['aggregate']['shared_experts_only']['mean_kl']:.3f}",
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
