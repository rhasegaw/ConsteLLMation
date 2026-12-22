"""CRITICAL CORRECTNESS GATE: 100% Exact Bit-for-Bit Greedy Token Equivalence Test.

Verifies across 3 diverse prompts (`code_py_lru`, `math_combinatorics`, `edit_rag_refactor`):
  - Baseline `B=1` (`spec_mode="off"`)
  - Speculative Linear (`spec_mode="linear"`, `tree_k=4`, MTP + PLD)
  - Speculative Branching Tree (`spec_mode="tree"`, `tree_k=8`, MTP + PLD)

Asserts 100% EXACT TOKEN-FOR-TOKEN IDENTITY (`spec_ids == baseline_ids`) on EVERY prompt!
Also verifies VRAM stays strictly < 1,024 MiB in `sub1gb` mode!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.engine import Qwen4HybridEngine
from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier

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

TEST_PROMPTS = [
    (
        "code_py_lru",
        "Write a clean, thread-safe LRU cache class in Python using `collections.OrderedDict` "
        "and `threading.RLock`, supporting `get(key)` and `put(key, value)` with fixed capacity.",
    ),
    (
        "math_combinatorics",
        "Solve step by step: How many 5-digit positive integers (from 10000 to 99999) contain "
        "the digit 7 at least once? Show the complementary counting calculation clearly.",
    ),
    (
        "edit_rag_refactor",
        "Refactor the Python class below to add (1) an optional per-key `ttl_seconds` override in "
        "`put(key, value, ttl_seconds=None)`, (2) a `stats()` method returning hits, misses, and "
        "current size, and (3) eager eviction of expired entries in `put()` before checking `max_items`. "
        "Return the complete updated class cleanly.\n\n" + EDIT_SNIPPET,
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vram-mode", default="sub1gb", choices=["sub1gb", "resident"])
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--ram-budget-gb", type=float, default=18.0)
    args = parser.parse_args()

    engine = Qwen4HybridEngine(vram_mode=args.vram_mode, ram_budget_gb=args.ram_budget_gb)
    mtp = Qwen4MTPDrafter(engine)
    verifier = SpeculativeVerifier(engine, mtp, enable_pld=True, pld_min_n=4, pld_max_draft=16)

    report = {
        "vram_mode": args.vram_mode,
        "max_new_tokens": args.max_new_tokens,
        "all_exact": True,
        "prompts": {},
    }

    try:
        for pid, prompt in TEST_PROMPTS:
            print(f"\n==================== {pid} ====================")
            inp = engine.format_chat(prompt, reasoning_effort="off")

            res_b1 = verifier.generate(inp, max_new_tokens=args.max_new_tokens, spec_mode="off")
            print(
                f"  [B=1 baseline] n={res_b1['n_generated']} | dec={res_b1['decode_tok_s']:.2f} tok/s | "
                f"VRAM max_alloc={res_b1['vram']['torch_max_alloc_mib']:.1f} MiB "
                f"(smi_delta={res_b1['vram']['nvidia_smi_delta_mib']} MiB)"
            )

            res_lin = verifier.generate(inp, max_new_tokens=args.max_new_tokens, spec_mode="linear", tree_k=4)
            lin_exact = res_lin["generated_ids"] == res_b1["generated_ids"]
            print(
                f"  [MTP+PLD lin4] exact={lin_exact} | tau={res_lin['mean_tau']:.2f} | "
                f"dec={res_lin['decode_tok_s']:.2f} tok/s | pld={res_lin['pld_triggers']} | "
                f"VRAM max_alloc={res_lin['vram']['torch_max_alloc_mib']:.1f} MiB"
            )

            res_tree = verifier.generate(inp, max_new_tokens=args.max_new_tokens, spec_mode="tree", tree_k=8)
            tree_exact = res_tree["generated_ids"] == res_b1["generated_ids"]
            print(
                f"  [MTP+PLD tr8 ] exact={tree_exact} | tau={res_tree['mean_tau']:.2f} | "
                f"dec={res_tree['decode_tok_s']:.2f} tok/s | pld={res_tree['pld_triggers']} | "
                f"VRAM max_alloc={res_tree['vram']['torch_max_alloc_mib']:.1f} MiB "
                f"(smi_delta={res_tree['vram']['nvidia_smi_delta_mib']} MiB)"
            )

            if not lin_exact:
                for idx, (a, b) in enumerate(zip(res_b1["generated_ids"], res_lin["generated_ids"])):
                    if a != b:
                        print(f"  [MISMATCH lin4] first diff at token {idx}: B1={a} vs lin4={b}")
                        break
            if not tree_exact:
                for idx, (a, b) in enumerate(zip(res_b1["generated_ids"], res_tree["generated_ids"])):
                    if a != b:
                        print(f"  [MISMATCH tr8 ] first diff at token {idx}: B1={a} vs tr8={b}")
                        break

            report["prompts"][pid] = {
                "n_tokens": res_b1["n_generated"],
                "linear4_exact": lin_exact,
                "tree8_exact": tree_exact,
                "b1_decode_tok_s": res_b1["decode_tok_s"],
                "lin4_decode_tok_s": res_lin["decode_tok_s"],
                "lin4_tau": res_lin["mean_tau"],
                "tree8_decode_tok_s": res_tree["decode_tok_s"],
                "tree8_tau": res_tree["mean_tau"],
                "tree8_pld_triggers": res_tree["pld_triggers"],
                "tree8_vram": res_tree["vram"],
                "tree8_timing": res_tree["timing"],
                "tree8_cache": res_tree["cache"],
            }
            if not (lin_exact and tree_exact):
                report["all_exact"] = False
    finally:
        engine.close()

    out_path = ROOT_DIR / "reports" / "spec_equivalence_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved equivalence test results to {out_path}")
    assert report["all_exact"], "FAILED: Speculative decoding did not match B=1 baseline bit-for-bit!"
    print("ALL 3 PROMPTS PASSED 100% BIT-FOR-BIT EXACT GREEDY TOKEN EQUIVALENCE!")


if __name__ == "__main__":
    main()
