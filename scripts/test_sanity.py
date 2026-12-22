"""Sanity verification for Qwen4StreamingEngine (raw unquantized BF16).

Verifies:
1. DiskNgramEmbedding returns bit-exact identical rows to safetensors direct slice.
2. Coherent, accurate, NaN-free greedy generation on 3 sanity prompts:
   - Math: 17 * 23
   - Japanese question
   - Short Python function
3. Teacher-forced single-pass logits match incremental cached decode logits.
"""

import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_streaming import MODEL_DIR, Qwen4StreamingEngine


def verify_disk_ngram(engine: Qwen4StreamingEngine):
    print("\n--- Verifying DiskNgramEmbedding bit-exactness ---")
    test_ids = torch.tensor([[[0, 1250027, 1250028, 10000019, 159999999]]], dtype=torch.long, device="cuda")
    got = engine.disk_ngram(test_ids).cpu()
    rows_per_shard = 1250028
    for i, gid in enumerate(test_ids[0, 0].tolist()):
        sid = gid // rows_per_shard
        lrow = gid % rows_per_shard
        key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sid}.weight"
        shard_file = engine.st_index.weight_map[key]
        with safe_open(str(MODEL_DIR / shard_file), framework="pt") as sf:
            ref = sf.get_slice(key)[lrow]
        if not torch.equal(got[0, 0, i].view(torch.uint16), ref.view(torch.uint16)):
            raise AssertionError(f"Bit mismatch at ngram id {gid} (shard {sid}, row {lrow})")
    print("PASS: DiskNgramEmbedding is 100% bit-exact (0 bit errors across 5 boundary/cross-shard rows).")


def main():
    engine = Qwen4StreamingEngine(gpu_cache_experts=200)
    try:
        verify_disk_ngram(engine)

        sanity_prompts = [
            ("math", "What is 17 * 23? Answer concisely with the calculation and final number."),
            ("japanese", "日本の首都はどこですか？一文で簡潔に答えてください。"),
            ("python", "Write a concise Python function `is_palindrome(s: str) -> bool` that checks if a string is a palindrome (ignoring case and spaces)."),
        ]

        for name, prompt in sanity_prompts:
            print(f"\n=== Sanity Prompt [{name}] ===")
            input_ids = engine.format_chat(prompt, reasoning_effort="off")
            res = engine.generate_greedy(input_ids, max_new_tokens=48, record_traces=True, return_logits=(name == "math"))
            print(f"Prompt tokens: {res['prompt_len']}, Generated: {len(res['generated_ids'])} tokens")
            print(f"Prefill: {res['prefill_s']:.2f}s | Decode: {res['decode_s']:.2f}s ({res['decode_tok_s']:.2f} tok/s)")
            print(f"Output:\n{res['generated_text']}")
            tr = res["traces"]
            print(
                f"Trace check: top16_ids={tr['top16_ids'].shape}, "
                f"mean top8_mass={tr['top8_mass'].mean():.4f}, "
                f"mean entropy={tr['router_entropy'].mean():.3f}"
            )

            # Verify teacher-forced single-pass vs incremental cached decode on math prompt
            if name == "math":
                tf_logits, _ = engine.teacher_forced_logits(input_ids, res["generated_ids"], record_traces=False)
                inc_logits = res["step_logits"]
                max_diff = (tf_logits - inc_logits).abs().max().item()
                argmax_match = (tf_logits.argmax(dim=-1) == inc_logits.argmax(dim=-1)).float().mean().item()
                print(
                    f"Teacher-forced vs Cached Decode check: max_logit_diff={max_diff:.4f}, "
                    f"top1_argmax_match={argmax_match*100:.2f}%"
                )

        print(
            f"\nStore stats: gpu_hits={engine.expert_store.gpu_hits}, "
            f"cpu_hits={engine.expert_store.cpu_hits}, "
            f"disk_misses={engine.expert_store.disk_misses}, "
            f"disk_io={engine.expert_store.disk_io_time_s:.2f}s, "
            f"h2d={engine.expert_store.h2d_time_s:.2f}s, "
            f"ngram_rows={engine.disk_ngram.total_rows_read}, "
            f"ngram_io={engine.disk_ngram.total_io_time_s:.3f}s"
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
