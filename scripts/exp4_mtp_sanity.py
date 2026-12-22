"""Experiment 4 - Part 2 Sanity Check: Verify exact built-in Qwen4-35B-A3B MTP forward math.

Runs a quick 32-token greedy generation on `code_py_lru` with the exact 40-layer raw-BF16 model,
captures the exact 4-stream pre-mixer hidden states (output of layer 39) AND post-mixer 1-stream
hidden states, unloads the main model, loads `Qwen4MTPModule`, and tests candidate fusion/norm/RoPE
conventions to verify 1-step next-next-token accuracy (>50-80% expected for trained MTP!).
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_streaming import Qwen4StreamingEngine
from exp4_mtp_module import Qwen4MTPModule


def main():
    prompt = (
        "Write a clean, thread-safe LRU cache class in Python using `collections.OrderedDict` "
        "and `threading.RLock`, supporting `get(key)` and `put(key, value)` with fixed capacity."
    )

    print("=== Step 1: Collect exact 32-token trace + Layer 39 4-stream hidden states ===")
    engine = Qwen4StreamingEngine(gpu_cache_experts=240)
    captured_h39: list[torch.Tensor] = []
    captured_mixed: list[torch.Tensor] = []

    def hook_l39(mod, inp, out):
        captured_h39.append(out.detach().cpu())

    def hook_mixer(mod, inp, out):
        captured_mixed.append(out.detach().cpu())

    h1 = engine.model.model.layers[39].register_forward_hook(hook_l39)
    h2 = engine.model.model.hyper_connection_mixer.register_forward_hook(hook_mixer)

    input_ids = engine.format_chat(prompt, reasoning_effort="off")
    res = engine.generate_greedy(input_ids, max_new_tokens=32, record_traces=False)
    h1.remove()
    h2.remove()

    prompt_ids = input_ids[0].cpu()  # (P,)
    gen_ids = torch.tensor(res["generated_ids"], dtype=torch.long)  # (G,)
    full_ids = torch.cat([prompt_ids, gen_ids], dim=0)  # (P+G,)
    # Note: generate_greedy runs prefill on P tokens (producing h[0..P-1], predicting gen[0])
    # and G-1 decode steps on gen[0..G-2] (producing h[P..P+G-2], predicting gen[1..G-1])
    h39_all = torch.cat(captured_h39, dim=1)[0]      # (P+G-1, 8192)
    mixed_all = torch.cat(captured_mixed, dim=1)[0]  # (P+G-1, 2048)

    P = len(prompt_ids)
    G = len(gen_ids)
    print(f"Prompt len={P}, Gen len={G}, h39 shape={tuple(h39_all.shape)}")
    print(f"Generated text preview: {res['generated_text'][:160]!r}")

    # Release main model VRAM before loading MTP
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Step 2: Test MTP forward variants on exact 1-step prediction ===")
    # At sequence index t (for t = 0 .. P+G-3):
    #   main model input token was full_ids[t] -> produced h39_all[t] -> main model predicted full_ids[t+1]
    #   MTP takes (h39_all[t], embed(full_ids[t+1])) -> predicts full_ids[t+2]!
    # Evaluate on generation region: t = P-1 .. P+G-3
    #   t = P-1: h is last prompt hidden state, next token is gen[0], MTP predicts gen[1]!
    #   ...
    #   t = P+G-3: h is gen[G-3] hidden state, next token is gen[G-2], MTP predicts gen[G-1]!
    N = P + G - 2  # positions 0 .. P+G-3
    h_in_4s = h39_all[:N].unsqueeze(0).cuda()                     # (1, N, 8192)
    h_in_mix4 = mixed_all[:N].unsqueeze(0).repeat(1, 1, 4).cuda() # (1, N, 8192)
    tok_in = full_ids[1 : N + 1].unsqueeze(0).cuda()              # (1, N) = shifted by +1
    target_next2 = full_ids[2 : N + 2].cuda()                     # (N,)   = shifted by +2

    eval_slice = slice(P - 1, N)  # G-1 = 31 predictions of gen[1..G-1]
    tgt_gen = target_next2[eval_slice]

    variants = [
        ("pre_mixer_4s + grouped_norm + broadcast_add + pos=t", h_in_4s, True, "broadcast_add", 0),
        ("pre_mixer_4s + grouped_norm + broadcast_add + pos=t+1", h_in_4s, True, "broadcast_add", 1),
        ("pre_mixer_4s + global_norm  + broadcast_add + pos=t", h_in_4s, False, "broadcast_add", 0),
        ("pre_mixer_4s + grouped_norm + half_add      + pos=t", h_in_4s, True, "half_add", 0),
        ("post_mixer_r4 + grouped_norm + broadcast_add + pos=t", h_in_mix4, True, "broadcast_add", 0),
        ("post_mixer_r4 + grouped_norm + broadcast_add + pos=t+1", h_in_mix4, True, "broadcast_add", 1),
    ]

    mtp = Qwen4MTPModule(device="cuda", load_shared_embed_and_lm_head=True, embed_on_gpu=False, fusion_norm_grouped=True)

    for name, h_src, grouped, fvar, pos_off in variants:
        mtp.pre_fc_norm_hidden.group_size = 2048 if grouped else None
        pos = torch.arange(N, device="cuda").unsqueeze(0) + pos_off
        _, logits, _, _ = mtp.forward_step(
            h_src, tok_in, pos, past_k=None, past_v=None, fusion_variant=fvar, return_logits=True
        )
        gen_logits = logits[0, eval_slice].float()  # (G-1, V)
        top8 = torch.topk(gen_logits, 8, dim=-1).indices
        top1_acc = (top8[:, 0] == tgt_gen).float().mean().item()
        top2_acc = (top8[:, :2] == tgt_gen.unsqueeze(-1)).any(dim=-1).float().mean().item()
        top4_acc = (top8[:, :4] == tgt_gen.unsqueeze(-1)).any(dim=-1).float().mean().item()
        top8_acc = (top8 == tgt_gen.unsqueeze(-1)).any(dim=-1).float().mean().item()
        probs = torch.softmax(gen_logits, dim=-1)
        tgt_p = probs.gather(-1, tgt_gen.unsqueeze(-1)).squeeze(-1).mean().item()
        print(
            f"  {name:56s} | Top1={top1_acc*100:5.1f}% Top2={top2_acc*100:5.1f}% "
            f"Top4={top4_acc*100:5.1f}% Top8={top8_acc*100:5.1f}% | mean_p={tgt_p:.3f}"
        )


if __name__ == "__main__":
    main()
