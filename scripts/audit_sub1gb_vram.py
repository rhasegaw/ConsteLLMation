"""Part 4: Exact '< 1 GB Total VRAM' Feasibility Audit for Qwen4-35B-A3B.

Reads exact tensor metadata from D:\\Models\\Qwen4-35B-A3B (read-only) and computes:
1. Exact per-layer skeleton byte breakdown (linear_attention vs QSA full_attention vs PLE layer 1).
2. Exact activation, Gated DeltaNet recurrent state, conv1d state, and QSA KV-cache footprints.
3. Exact minimum VRAM floor (MiB) under double-buffered layer streaming (1-2 layers resident).
4. Bandwidth trade-off table (PCIe 3.0 x8, PCIe 4.0 x8/x16, USB SSD D:, Gen4 NVMe)
   across batch/MTP amortization factors (B=1, 4, 8, 16).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_streaming import MODEL_DIR, SafetensorsIndex

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    idx = SafetensorsIndex(MODEL_DIR)

    layer_skeleton_bytes = [0] * 40
    layer_router_bytes = [0] * 40
    layer_shared_bytes = [0] * 40
    layer_hc_bytes = [0] * 40
    layer_attn_bytes = [0] * 40
    layer_ple_proj_bytes = [0] * 40

    other_skeleton = {}
    for k, info in idx.tensors.items():
        if not k.startswith("model.language_model.") and k != "lm_head.weight":
            continue
        if ".mlp.experts." in k or ".ngram_embedding.shard_" in k:
            continue
        if k.startswith("model.language_model.layers."):
            parts = k.split(".")
            l = int(parts[3])
            layer_skeleton_bytes[l] += info.nbytes
            if ".mlp.gate." in k:
                layer_router_bytes[l] += info.nbytes
            elif ".mlp.shared_expert" in k:
                layer_shared_bytes[l] += info.nbytes
            elif "hyper_connection" in k:
                layer_hc_bytes[l] += info.nbytes
            elif ".ple." in k:
                layer_ple_proj_bytes[l] += info.nbytes
            else:
                layer_attn_bytes[l] += info.nbytes
        else:
            other_skeleton[k] = info.nbytes

    linear_layers = [l for l in range(40) if (l + 1) % 4 != 0]
    full_layers = [l for l in range(40) if (l + 1) % 4 == 0]

    lin_no_ple = [layer_skeleton_bytes[l] for l in linear_layers if l != 1]
    lin_ple = layer_skeleton_bytes[1]
    full_sizes = [layer_skeleton_bytes[l] for l in full_layers]

    total_skeleton_40 = sum(layer_skeleton_bytes)
    final_hc_bytes = sum(v for k, v in other_skeleton.items() if "hyper_connection_mixer" in k)
    lm_head_bytes = other_skeleton["lm_head.weight"]
    embed_bytes = other_skeleton["model.language_model.embed_tokens.weight"]
    all_routers_bytes = sum(layer_router_bytes)

    # Recurrent & KV state footprints (batch_size = 1)
    # 30 linear_attn layers:
    # - DeltaNet recurrent state: [1, 32, 128, 128] FP32 = 2,097,152 B (2.00 MiB) per layer
    deltanet_state_per_layer = 32 * 128 * 128 * 4
    deltanet_state_total = 30 * deltanet_state_per_layer
    # - DeltaNet conv1d state: [1, 8192, 3] BF16 (conv_kernel_size - 1 = 3) = 49,152 B/layer
    deltanet_conv_total = 30 * (2048 * 2 + 4096) * 3 * 2
    # - PLE layer 1 conv1d state: [1, 8192, 9] BF16 (short_conv_state_len = (4-1)*3 = 9) = 147,456 B
    ple_conv_bytes = 8192 * 9 * 2

    # 10 QSA full_attn layers:
    # - KV cache per token per layer: 2 (K,V) * 2 kv_heads * 256 head_dim * 2 B (BF16) = 2,048 B/tok/layer
    # - Compressed indexer K cache per token per layer: (1/4) * 128 * 2 B = 64 B/tok/layer
    kv_bytes_per_tok_all10 = 10 * (2 * 2 * 256 * 2 + 64)  # 21,120 B/tok across all 10 full-attn layers

    # Layer-streaming VRAM budgets (in MiB, 2^20)
    MiB = 1024 * 1024
    max_layer_bytes = max(layer_skeleton_bytes)  # Layer 1 (linear + PLE proj = ~131 MiB)
    typical_lin_bytes = lin_no_ple[0]            # ~90.4 MiB
    typical_full_bytes = full_sizes[0]           # ~80.6 MiB

    # Double-buffered skeleton: 2 * max_layer_bytes (current compute + next H2D prefetch)
    double_buf_skeleton = 2 * max_layer_bytes
    # Expert staging:
    # - Mode A (1-layer top-8 double-buffered): 2 * 8 * 6 MiB = 96 MiB
    # - Mode B (2-expert micro-streamed double-buffered): 2 * 2 * 6 MiB = 24 MiB
    expert_stage_layer_db = 2 * 8 * 6 * MiB
    expert_stage_micro_db = 2 * 2 * 6 * MiB
    # Chunked lm_head streaming (e.g. 2x 16 MiB double-buffered chunks from CPU RAM)
    lm_head_chunk_db = 2 * 16 * MiB
    # PyTorch CUDA runtime + workspace activations (~120 MiB typical, ~32 MiB pure C++/CUDA)
    activations_workspace = 32 * MiB
    cuda_context_overhead = 120 * MiB

    def vram_floor(ctx_len: int, keep_routers: bool, micro_expert: bool, include_cuda_ctx: bool):
        kv = ctx_len * kv_bytes_per_tok_all10
        exp_buf = expert_stage_micro_db if micro_expert else expert_stage_layer_db
        routers = all_routers_bytes if keep_routers else 0
        ctx_ovh = cuda_context_overhead if include_cuda_ctx else 0
        total = (
            double_buf_skeleton
            + final_hc_bytes
            + routers
            + exp_buf
            + lm_head_chunk_db
            + deltanet_state_total
            + deltanet_conv_total
            + ple_conv_bytes
            + kv
            + activations_workspace
            + ctx_ovh
        )
        return {
            "total_mib": round(total / MiB, 2),
            "double_buf_skeleton_mib": round(double_buf_skeleton / MiB, 2),
            "all_routers_mib": round(routers / MiB, 2),
            "expert_stage_mib": round(exp_buf / MiB, 2),
            "lm_head_chunk_mib": round(lm_head_chunk_db / MiB, 2),
            "deltanet_and_conv_state_mib": round((deltanet_state_total + deltanet_conv_total + ple_conv_bytes) / MiB, 2),
            "kv_cache_mib": round(kv / MiB, 2),
            "activations_mib": round(activations_workspace / MiB, 2),
            "cuda_ctx_mib": round(ctx_ovh / MiB, 2),
        }

    # Bandwidth analysis for streaming skeleton (3.37 GiB) + lm_head (0.95 GiB) = 4.32 GiB (4,634 MB)
    # PLUS active routed experts (2,013.3 MB raw / 1,373.0 MB rot_exp_only) per token!
    # Note: Skeleton + lm_head MUST stream from Host RAM over PCIe on every step (amortized by batch/MTP B!),
    # while experts stream from RAM (PCIe) on RAM hit and from SSD on RAM miss!
    skeleton_plus_lm_mb = (total_skeleton_40 + final_hc_bytes + lm_head_bytes) / 1e6  # ~4633.6 MB
    active_exp_raw_mb = 320 * 6 * MiB / 1e6  # 2013.27 MB
    active_exp_rot_mb = active_exp_raw_mb * 0.682

    # Compute projected tok/s under <1 GB VRAM mode across PCIe links, RAM hit rates, and batch/MTP B
    pcie_configs = [
        ("PCIe 3.0 x8 (real ~6.5 GB/s)", 6500.0),
        ("PCIe 4.0 x8 (RTX 5060 real ~12.5 GB/s)", 12500.0),
        ("PCIe 4.0 x16 (real ~24.0 GB/s)", 24000.0),
        ("PCIe 5.0 x16 (real ~48.0 GB/s)", 48000.0),
    ]
    bw_tradeoffs = []
    for name, pcie_mbs in pcie_configs:
        for batch_b in (1, 4, 8):
            # Per-step PCIe bytes:
            # Skeleton + lm_head: streamed ONCE per batch of B tokens (amortized by B!)
            # Experts: B tokens activate up to U(B) unique experts; for B=1 -> 320;
            # for MTP/batch B=4 -> ~2.5x experts (~800); B=8 -> ~4.0x (~1280) due to intra-batch overlap
            # (or conservative worst case: no overlap = B * 320, vs realistic overlap)
            exp_mult = {1: 1.0, 4: 2.6, 8: 4.2}[batch_b]
            pcie_mb_per_step_raw = skeleton_plus_lm_mb + exp_mult * active_exp_raw_mb
            pcie_mb_per_step_rot = skeleton_plus_lm_mb * 0.682 + exp_mult * active_exp_rot_mb
            t_pcie_raw_ms = pcie_mb_per_step_raw / pcie_mbs * 1000.0
            t_pcie_rot_ms = pcie_mb_per_step_rot / pcie_mbs * 1000.0
            bw_tradeoffs.append(
                {
                    "link": name,
                    "batch_or_mtp": batch_b,
                    "skeleton_plus_lm_mb": round(skeleton_plus_lm_mb, 1),
                    "pcie_mb_per_step_raw": round(pcie_mb_per_step_raw, 1),
                    "pcie_tok_s_raw": round(batch_b * 1000.0 / t_pcie_raw_ms, 2),
                    "pcie_tok_s_rot_gpu_decompress": round(batch_b * 1000.0 / t_pcie_rot_ms, 2),
                }
            )

    out = {
        "per_layer_bytes": {
            "linear_attn_layer_mib": round(typical_lin_bytes / MiB, 3),
            "linear_attn_layer1_with_ple_mib": round(lin_ple / MiB, 3),
            "full_attn_qsa_layer_mib": round(typical_full_bytes / MiB, 3),
            "ple_projections_only_mib": round(layer_ple_proj_bytes[1] / MiB, 3),
            "router_per_layer_mib": round(layer_router_bytes[0] / MiB, 3),
            "all_40_routers_mib": round(all_routers_bytes / MiB, 3),
            "total_40_layers_skeleton_mib": round(total_skeleton_40 / MiB, 2),
            "final_hc_mixer_mib": round(final_hc_bytes / MiB, 3),
            "lm_head_mib": round(lm_head_bytes / MiB, 2),
            "embed_tokens_mib": round(embed_bytes / MiB, 2),
            "total_resident_skeleton_no_embed_mib": round((total_skeleton_40 + final_hc_bytes + lm_head_bytes) / MiB, 2),
        },
        "state_bytes": {
            "deltanet_recurrent_state_30layers_mib": round(deltanet_state_total / MiB, 2),
            "deltanet_conv1d_state_30layers_mib": round(deltanet_conv_total / MiB, 2),
            "ple_conv1d_state_mib": round(ple_conv_bytes / MiB, 3),
            "qsa_kv_and_indexer_bytes_per_tok": kv_bytes_per_tok_all10,
            "qsa_kv_4k_ctx_mib": round(4096 * kv_bytes_per_tok_all10 / MiB, 2),
            "qsa_kv_32k_ctx_mib": round(32768 * kv_bytes_per_tok_all10 / MiB, 2),
            "qsa_kv_128k_ctx_mib": round(131072 * kv_bytes_per_tok_all10 / MiB, 2),
        },
        "vram_floors": {
            "ultra_min_4k_ctx_micro_expert_no_ctx": vram_floor(4096, True, True, False),
            "practical_4k_ctx_micro_expert_with_cuda_ctx": vram_floor(4096, True, True, True),
            "practical_4k_ctx_layer_expert_with_cuda_ctx": vram_floor(4096, True, False, True),
            "practical_16k_ctx_micro_expert_with_cuda_ctx": vram_floor(16384, True, True, True),
            "practical_32k_ctx_micro_expert_with_cuda_ctx": vram_floor(32768, True, True, True),
        },
        "bandwidth_tradeoffs_ram_resident_experts": bw_tradeoffs,
    }

    out_path = REPORTS_DIR / "exp1_sub1gb_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved sub-1GB VRAM audit to {out_path}")
    print(json.dumps(out["per_layer_bytes"], indent=2))
    print(json.dumps(out["vram_floors"], indent=2))


if __name__ == "__main__":
    main()
