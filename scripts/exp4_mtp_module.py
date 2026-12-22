"""Exact built-in Qwen4-35B-A3B Multi-Token Prediction (MTP) Module.

Strictly read-only access to D:\\Models\\Qwen4-35B-A3B.
Implements all 31 `mtp.*` tensors:
  - mtp.pre_fc_norm_embedding.weight  (2048,)
  - mtp.pre_fc_norm_hidden.weight     (8192,)
  - mtp.fc_embedding.weight           (2048, 2048)
  - mtp.fc_hidden.weight              (2048, 2048)
  - mtp.layers.0.*                    (full_attention QSA + 4-stream HC + 256-expert MoE + shared expert)
  - mtp.hyper_connection_mixer.*      (4-stream HC mixer -> 2048)
Shared with main model (zero extra weights):
  - model.language_model.embed_tokens.weight
  - lm_head.weight

Supports ablation modes for ultra-tiny VRAM drafting:
  - "full_top8"      : exact all 256 routed experts, top-8 + shared expert
  - "top2"           : exact top-2 routed experts + shared expert
  - "shared_only"    : ZERO routed experts! (101.7 MiB total MTP weights)
  - "hot_cache_k"    : only a fixed subset of C hot MTP experts allowed (e.g. C=32 -> 131 MiB comp + 102 MiB skel)
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRMSNorm,
    Qwen4MoeTextRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)

from qwen4_streaming import MODEL_DIR, SafetensorsIndex


class AblatedMTPMoEExperts(nn.Module):
    """Exact BF16 MTP MoE experts supporting Full Top-8, Top-2, Shared-Only, and Hot-Cache ablations."""

    def __init__(self, gate_up_proj: torch.Tensor, down_proj: torch.Tensor):
        super().__init__()
        self.register_buffer("gate_up_proj", gate_up_proj, persistent=False)  # [256, 1024, 2048]
        self.register_buffer("down_proj", down_proj, persistent=False)        # [256, 2048, 512]
        self.num_experts = gate_up_proj.shape[0]
        self.mode: str = "full_top8"  # "full_top8", "top2", "shared_only", "hot_cache"
        self.hot_mask: torch.Tensor | None = None  # [256] bool on device
        self.record_expert_counts: bool = False
        self.expert_counts: torch.Tensor = torch.zeros(self.num_experts, dtype=torch.int64)

    def reset_counts(self):
        self.expert_counts.zero_()

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "shared_only":
            return torch.zeros_like(hidden_states)

        if self.record_expert_counts:
            ids_cpu = top_k_index.detach().reshape(-1).cpu()
            self.expert_counts.index_add_(0, ids_cpu, torch.ones_like(ids_cpu, dtype=torch.int64))

        n_tokens = hidden_states.shape[0]
        if n_tokens <= 4:
            # Vectorized fast path for 1..4 tokens (zero Python loop!)
            # top_k_index: (N, K), top_k_weights: (N, K), hidden_states: (N, H)
            gu = self.gate_up_proj[top_k_index]  # (N, K, 1024, 2048)
            dn = self.down_proj[top_k_index]     # (N, K, 2048, 512)
            # (N, K, 1024, 2048) @ (N, 1, 2048, 1) -> (N, K, 1024)
            gu_out = torch.matmul(gu, hidden_states[:, None, :, None]).squeeze(-1)
            gate, up = gu_out.chunk(2, dim=-1)
            h = F.silu(gate) * up                # (N, K, 512)
            y = torch.matmul(dn, h.unsqueeze(-1)).squeeze(-1)  # (N, K, 2048)
            y = (y * top_k_weights.unsqueeze(-1)).sum(dim=1)
            return y.to(hidden_states.dtype)

        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for eid_t in expert_hit[:, 0]:
            eid = int(eid_t.item())
            top_k_pos, token_idx = torch.where(expert_mask[eid])
            x = hidden_states[token_idx]
            gu = self.gate_up_proj[eid]
            dn = self.down_proj[eid]
            gate, up = F.linear(x, gu).chunk(2, dim=-1)
            h = F.silu(gate) * up
            y = F.linear(h, dn) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, y.to(final_hidden_states.dtype))
        return final_hidden_states


class AblatedMTPRouter(nn.Module):
    """Exact Qwen4MoeTextTopKRouter with mode overrides for MTP ablations."""

    def __init__(self, orig_router: nn.Module, experts_ref: AblatedMTPMoEExperts):
        super().__init__()
        self.top_k = orig_router.top_k
        self.num_experts = orig_router.num_experts
        self.norm_topk_prob = orig_router.norm_topk_prob
        self.hidden_dim = orig_router.hidden_dim
        self.weight = orig_router.weight
        self.experts_ref = experts_ref

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)

        mode = self.experts_ref.mode
        if mode == "shared_only":
            sel_val = torch.zeros((hidden_states.shape[0], 1), dtype=router_logits.dtype, device=hidden_states.device)
            sel_idx = torch.zeros((hidden_states.shape[0], 1), dtype=torch.long, device=hidden_states.device)
            return router_logits, sel_val, sel_idx
        elif mode == "top2":
            sel_val, sel_idx = torch.topk(router_probs, 2, dim=-1)
        elif mode == "hot_cache":
            assert self.experts_ref.hot_mask is not None
            mask = self.experts_ref.hot_mask
            k = min(self.top_k, int(mask.sum().item()))
            masked_probs = router_probs.masked_fill(~mask.unsqueeze(0), -1.0)
            sel_val, sel_idx = torch.topk(masked_probs, k, dim=-1)
            sel_val = sel_val.clamp_min(1e-12)
        elif mode == "hot_cache_drop":
            # Exact top-8 routing, but drop misses (zero weight for non-cached experts, renormalize or keep)
            top_val, top_idx = torch.topk(router_probs, self.top_k, dim=-1)
            assert self.experts_ref.hot_mask is not None
            in_hot = self.experts_ref.hot_mask[top_idx]
            sel_val = torch.where(in_hot, top_val, torch.zeros_like(top_val))
            sel_idx = top_idx
            denom = sel_val.sum(dim=-1, keepdim=True)
            sel_val = torch.where(denom > 0, sel_val / denom.clamp_min(1e-12), sel_val)
            return router_logits, sel_val.to(router_logits.dtype), sel_idx
        else:  # full_top8
            sel_val, sel_idx = torch.topk(router_probs, self.top_k, dim=-1)

        if self.norm_topk_prob:
            sel_val = sel_val / sel_val.sum(dim=-1, keepdim=True)
        return router_logits, sel_val.to(router_logits.dtype), sel_idx


class TreeCapableSelfAttn(nn.Module):
    """Exact Qwen4MoeTextAttention with explicit KV cache and arbitrary tree causal mask support.

    For short contexts (<= 2048 = QSA indexer_budget), QSA indexer selects ALL causal positions,
    so standard causal/tree SDPA is 100% mathematically identical to QSA indexed attention!
    """

    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self.head_dim = orig_attn.head_dim
        self.num_key_value_groups = orig_attn.num_key_value_groups
        self.scaling = orig_attn.scaling
        self.q_proj = orig_attn.q_proj
        self.k_proj = orig_attn.k_proj
        self.v_proj = orig_attn.v_proj
        self.o_proj = orig_attn.o_proj
        self.q_norm = orig_attn.q_norm
        self.k_norm = orig_attn.k_norm
        self.indexer = orig_attn.indexer  # kept for weight completeness

    def forward_with_kv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_k: torch.Tensor | None = None,
        past_v: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run exact attention and return (attn_out, new_k, new_v).

        past_k/past_v: (B, n_kv_heads, past_len, head_dim)
        attn_mask: (B, 1, q_len, total_kv_len) bool where True = allowed to attend, or None for standard causal.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_k is not None:
            full_k = torch.cat([past_k, key_states], dim=2)
            full_v = torch.cat([past_v, value_states], dim=2)
        else:
            full_k = key_states
            full_v = value_states

        k_rep = repeat_kv(full_k, self.num_key_value_groups)
        v_rep = repeat_kv(full_v, self.num_key_value_groups)

        if attn_mask is not None:
            attn_output = F.scaled_dot_product_attention(
                query_states, k_rep, v_rep, attn_mask=attn_mask, scale=self.scaling
            )
        else:
            is_causal = query_states.shape[2] > 1 and past_k is None
            if query_states.shape[2] > 1 and past_k is not None:
                # Causal mask for appended block over past_len + q_len
                q_len = query_states.shape[2]
                p_len = past_k.shape[2]
                mask = torch.ones((q_len, p_len + q_len), dtype=torch.bool, device=query_states.device)
                mask[:, p_len:] = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=query_states.device))
                attn_output = F.scaled_dot_product_attention(
                    query_states, k_rep, v_rep, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=self.scaling
                )
            else:
                attn_output = F.scaled_dot_product_attention(
                    query_states, k_rep, v_rep, is_causal=is_causal, scale=self.scaling
                )

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, key_states, value_states


class Qwen4MTPModule(nn.Module):
    """Exact standalone Qwen4-35B-A3B Multi-Token Prediction (MTP) drafter."""

    def __init__(
        self,
        st_index: SafetensorsIndex | None = None,
        model_dir=MODEL_DIR,
        device: str = "cuda",
        load_shared_embed_and_lm_head: bool = True,
        embed_on_gpu: bool = False,
        fusion_norm_grouped: bool = True,
    ):
        super().__init__()
        self.device = torch.device(device)
        if st_index is None:
            st_index = SafetensorsIndex(model_dir)
        self.st_index = st_index

        full_cfg = AutoConfig.from_pretrained(str(model_dir))
        self.text_config = copy.deepcopy(full_cfg.text_config)
        self.mtp_config = copy.deepcopy(full_cfg.text_config)
        self.mtp_config.num_hidden_layers = 1
        self.mtp_config.layer_types = ["full_attention"]
        self.mtp_config.ple_layer_ids = []
        self.mtp_config._attn_implementation = "sdpa"
        if hasattr(self.text_config, "mtp") and isinstance(self.text_config.mtp, dict):
            if "rope_theta" in self.text_config.mtp:
                self.mtp_config.rope_parameters["rope_theta"] = self.text_config.mtp["rope_theta"]

        self.hc_count = self.mtp_config.hc_count
        self.hidden_size = self.mtp_config.hidden_size

        self.pre_fc_norm_embedding = Qwen4MoeTextRMSNorm(
            self.hidden_size, eps=self.mtp_config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = Qwen4MoeTextRMSNorm(
            self.hc_count * self.hidden_size,
            group_size=self.hidden_size if fusion_norm_grouped else None,
            eps=self.mtp_config.rms_norm_eps,
        )
        self.fc_embedding = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        with torch.device("meta"):
            dec_layer = Qwen4MoeTextDecoderLayer(self.mtp_config, layer_idx=0)
            hc_mixer = Qwen4MoeTextGatedResidual(self.mtp_config, use_combine=False)

        self.layer = dec_layer
        self.hyper_connection_mixer = hc_mixer
        self.rotary_emb = Qwen4MoeTextRotaryEmbedding(self.mtp_config).to(self.device)

        # Load all 31 MTP tensors cleanly
        self._load_mtp_weights(st_index)

        # Wrap attention & MoE for fast tree decoding and ablations
        self.tree_attn = TreeCapableSelfAttn(self.layer.self_attn)
        self.layer.mlp.gate = AblatedMTPRouter(self.layer.mlp.gate, self.mtp_experts)

        self.embed_weight: torch.Tensor | None = None
        self.lm_head_weight: torch.Tensor | None = None
        if load_shared_embed_and_lm_head:
            emb = st_index.read_tensor("model.language_model.embed_tokens.weight")
            self.embed_weight = emb.to(self.device) if embed_on_gpu else emb
            self.lm_head_weight = st_index.read_tensor("lm_head.weight").to(self.device)

        self.eval()

    def _set_nested(self, root: nn.Module, path: str, tensor: torch.Tensor):
        parts = path.split(".")
        sub = root
        for p in parts[:-1]:
            sub = getattr(sub, p)
        setattr(sub, parts[-1], nn.Parameter(tensor, requires_grad=False))

    def _load_mtp_weights(self, st_index: SafetensorsIndex):
        gu = st_index.read_tensor("mtp.layers.0.mlp.experts.gate_up_proj").to(self.device)
        dn = st_index.read_tensor("mtp.layers.0.mlp.experts.down_proj").to(self.device)
        self.mtp_experts = AblatedMTPMoEExperts(gu, dn)
        self.layer.mlp.experts = self.mtp_experts

        loaded = 2
        for k in sorted(st_index.tensors.keys()):
            if not k.startswith("mtp."):
                continue
            if k in ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"):
                continue
            t = st_index.read_tensor(k).to(self.device)
            sub_k = k[len("mtp.") :]
            if sub_k.startswith("layers.0."):
                self._set_nested(self.layer, sub_k[len("layers.0.") :], t)
            else:
                self._set_nested(self, sub_k, t)
            loaded += 1
        assert loaded == 31, f"Expected 31 MTP tensors, loaded {loaded}"

    def set_ablation_mode(self, mode: str, hot_mask: torch.Tensor | None = None):
        self.mtp_experts.mode = mode
        self.mtp_experts.hot_mask = hot_mask.to(self.device) if hot_mask is not None else None

    def embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_weight is not None
        if self.embed_weight.device.type == "cpu":
            return F.embedding(input_ids.to("cpu"), self.embed_weight).to(self.device)
        return F.embedding(input_ids.to(self.device), self.embed_weight)

    @torch.inference_mode()
    def fuse_inputs(
        self,
        hidden_4stream: torch.Tensor,
        token_embeds: torch.Tensor,
        fusion_variant: str = "broadcast_add",
    ) -> torch.Tensor:
        """Fuse (B, S, 8192) pre-mixer hidden state + (B, S, 2048) next-token embedding -> (B, S, 8192)."""
        e_norm = self.pre_fc_norm_embedding(token_embeds)
        h_norm = self.pre_fc_norm_hidden(hidden_4stream)
        e_proj = self.fc_embedding(e_norm)  # (B, S, 2048)
        h_streams = h_norm.unflatten(-1, (self.hc_count, self.hidden_size))  # (B, S, 4, 2048)
        h_proj = self.fc_hidden(h_streams)  # (B, S, 4, 2048)
        if fusion_variant == "broadcast_add":
            fused = (h_proj + e_proj.unsqueeze(-2)).flatten(-2)
        elif fusion_variant == "half_add":
            fused = (0.5 * (h_proj + e_proj.unsqueeze(-2))).flatten(-2)
        elif fusion_variant == "stream0_only":
            h_proj = h_proj.clone()
            h_proj[..., 0, :] = h_proj[..., 0, :] + e_proj
            fused = h_proj.flatten(-2)
        else:
            raise ValueError(f"Unknown fusion_variant: {fusion_variant}")
        return fused

    @torch.inference_mode()
    def forward_step(
        self,
        hidden_4stream: torch.Tensor,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_k: torch.Tensor | None = None,
        past_v: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        fusion_variant: str = "broadcast_add",
        return_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Run MTP layer on (B, S) inputs.

        Returns:
          - out_4stream: (B, S, 8192) pre-mixer hidden state (for recursive next MTP step!)
          - logits:      (B, S, vocab_size) BF16 if return_logits else None
          - new_k:       (B, n_kv_heads, S, head_dim)
          - new_v:       (B, n_kv_heads, S, head_dim)
        """
        embeds = self.embed_ids(input_ids)
        x = self.fuse_inputs(hidden_4stream, embeds, fusion_variant=fusion_variant)

        # Position embeddings: expand 2D (B, S) -> (3, B, S)
        if position_ids.ndim == 2:
            pos3 = position_ids.unsqueeze(0).expand(3, -1, -1)
        else:
            pos3 = position_ids
        position_embeddings = self.rotary_emb(embeds, pos3)

        # Attn HC + Self-Attn
        attn_in, hyper_input, inj_w = self.layer.attn_hyper_connection(x)
        attn_out, new_k, new_v = self.tree_attn.forward_with_kv(
            attn_in, position_embeddings, past_k=past_k, past_v=past_v, attn_mask=attn_mask
        )
        x = hyper_input + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        # MLP HC + Sparse MoE + Shared Expert
        mlp_in, hyper_input, inj_w = self.layer.mlp_hyper_connection(x)
        mlp_out = self.layer.mlp(mlp_in)
        out_4stream = hyper_input + (mlp_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        logits = None
        if return_logits:
            mixed = self.hyper_connection_mixer(out_4stream)
            logits = F.linear(mixed, self.lm_head_weight)

        return out_4stream, logits, new_k, new_v
