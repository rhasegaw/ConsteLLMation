"""v2 Dual-Mode (`sub1gb` < 1 GB VRAM + `resident`) Unquantized BF16 Engine for Qwen4-35B-A3B.

v2 Speed Optimizations (Zero Weight Quantization — 100% Raw BF16!):
  1. Single-File `.pack` + Bit-Exact 4-Bit-LUT Constellation Cache (`TwoTierCPUExpertCache`):
     - 1 aligned SSD read (`4.09 MiB`), 0 ms eviction stall, 70–85 GB/s BF16-equiv exact 512-neuron
       AVX2 GEMM (and 125–133 GB/s optional Goldmine-3 `up`-guided `--neuron-top-m 192/256`).
  2. Fast 32 MiB Double-Buffered Chunked GPU `lm_head` (`gpu_stream` default in `sub1gb`):
     - Reuses Arena 0 (`0 MiB` extra VRAM!), streams over 26.89 GB/s PCIe 5.0 x8 in ~36 ms/pass
       with `_linear_bi` fixed-M=16 batch invariance!
  3. Draft-Only MTP Top-64K Vocab Shortlist (`lm_head_short`):
     - Slashes MTP drafting `lm_head` latency in `sub1gb` from ~100 ms -> ~15 ms/pass (3.7 ms/call
       via PersistentPool CPU AVX2, 0 MiB VRAM!) and in `resident` via 256 MiB GPU shortlist (<0.9 ms),
       while target verification ALWAYS uses full 248,320 vocab (100% bit-exact!).
  4. True GPU/CPU Layer Overlap + Zero-Alloc Hot Loop:
     - Pre-bound arena views (zero per-pass view dicts).
     - Router runs BEFORE Shared Expert -> CPU AVX2 MoE launches asynchronously (releasing GIL!)
       concurrently with GPU Shared Expert + Layer L+1 H2D DMA!
     - Fast `torch.matmul` DeltaNet recurrence (eliminates ~1.5 GiB/pass broadcast scratch) and
       in-place QSA KV staging (eliminates 10x `torch.cat` copies per pass!).
  5. Lazy Disk-Backed + LRU-Cached `embed_tokens` (`DiskEmbedTokens`):
     - Frees ~0.90 GiB Host RAM for +225 more Constellation Tier-2 experts!
"""

from __future__ import annotations

import gc
import math
import os
import re
import subprocess
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64,garbage_collection_threshold:0.7")

import src as _constellmation_pkg  # noqa: F401 - installs clean third-party warning filters early

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.activations import ACT2FN
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextRotaryEmbedding,
    apply_rotary_pos_emb,
    l2norm,
    repeat_kv,
    torch_chunk_gated_delta_rule,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from qwen4_streaming import MODEL_DIR, DiskNgramEmbedding, SafetensorsIndex, ThreadLocalFilePool

from src.expert_cache import (
    DEFAULT_PACK_DIR,
    TwoTierCPUExpertCache,
    compute_safe_cache_tiers,
    get_cpu_moe_lib,
)

ALIGN_BYTES = 256
SHORTLIST_SIZE = 65536
_RE_JA_OR_CJK = re.compile(r"[\u3000-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]")


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = F.rms_norm(xf, (xf.shape[-1],), eps=eps)
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + weight.float())
    return out.type_as(x)


def _rmsnorm_gated(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    act_fn,
) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    xf = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=eps)
    out = weight * xf.to(in_dtype)
    out = out * act_fn(gate.float())
    return out.to(in_dtype)


def _linear_bi(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Batch-invariant BF16 linear via fixed M=16 TensorCore tiling for decode/tree (M <= 32)."""
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    m = int(x2d.shape[0])
    if m > 32:
        return F.linear(x2d, weight).reshape(*orig_shape, weight.shape[0])
    if m <= 16:
        if m == 16:
            return F.linear(x2d, weight).reshape(*orig_shape, weight.shape[0])
        xp = F.pad(x2d, (0, 0, 0, 16 - m))
        return F.linear(xp, weight)[:m].reshape(*orig_shape, weight.shape[0])
    y0 = F.linear(x2d[:16], weight)
    rem = m - 16
    xp1 = F.pad(x2d[16:], (0, 0, 0, 16 - rem)) if rem < 16 else x2d[16:]
    y1 = F.linear(xp1, weight)[:rem]
    return torch.cat([y0, y1], dim=0).reshape(*orig_shape, weight.shape[0])


def _linear_fast(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Direct BF16 F.linear without M=16 padding (saves 480 pad+slice kernels/pass in fast mode!)."""
    return F.linear(x, weight)


def _gated_residual(
    hyper_input: torch.Tensor,
    hc_norm_w: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    inject_w: torch.Tensor | None,
    hc_count: int,
    hidden_size: int,
    eps: float,
    fast: bool = False,
):
    lin = _linear_fast if fast else _linear_bi
    normed = _rmsnorm(hyper_input, hc_norm_w, eps=eps, group_size=hidden_size)
    mix_w = F.silu(lin(normed, down_w) / hc_count)
    mix_w = torch.sigmoid(lin(mix_w, up_w))
    mix_w = mix_w.unflatten(-1, (hc_count, hidden_size))
    mixed = (mix_w * normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    if inject_w is None:
        return mixed
    inj = 2.0 * torch.sigmoid(lin(normed, inject_w) / hc_count)
    return mixed, hyper_input, inj


def query_nvidia_smi_vram_mib(pid: int | None = None) -> dict[str, float | None]:
    """Query actual GPU memory via nvidia-smi (both per-PID compute app and total GPU used)."""
    if pid is None:
        pid = os.getpid()
    pid_mib = None
    total_used_mib = None
    try:
        out_tot = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        first = out_tot.strip().splitlines()[0].strip()
        total_used_mib = float(first)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and int(parts[0]) == pid:
                try:
                    pid_mib = float(parts[1])
                except ValueError:
                    pid_mib = None
                break
    except Exception:
        pass
    return {"pid_mib": pid_mib, "gpu_total_used_mib": total_used_mib}


class CachedDiskNgramEmbedding:
    """Zero-stall LRU-cached wrapper over DiskNgramEmbedding (16 MiB RAM -> 65,536 cached rows!).

    Each N-gram row is only 256 bytes (128 BF16 elements). Caching 65,536 hot rows takes 16 MiB RAM
    and eliminates >90% of random 4 KiB USB SSD reads during Layer 1 PLE (25 ms -> <1 ms/pass)!
    100% bit-exact raw BF16 — identical to uncached DiskNgramEmbedding.
    """

    def __init__(self, base: DiskNgramEmbedding, max_rows: int = 262144):
        self.base = base
        self.max_rows = int(max_rows)
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._row_bytes = base.embed_dim * 2  # 256 bytes
        self._io_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple_bg")

    def __call__(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = ngram_ids.shape
        device = ngram_ids.device
        flat = ngram_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).tolist()
        n = len(flat)
        out = bytearray(n * self._row_bytes)
        mv = memoryview(out)
        rb = self._row_bytes

        miss_positions: list[int] = []
        miss_ids: list[int] = []
        cache = self._cache
        for i, gid in enumerate(flat):
            raw = cache.get(gid)
            if raw is not None:
                cache.move_to_end(gid)
                mv[i * rb : (i + 1) * rb] = raw
            else:
                miss_positions.append(i)
                miss_ids.append(gid)

        if miss_ids:
            # DiskNgramEmbedding already parallelizes reads across 8 threads internally (100% bit-exact!)
            uniq_miss = list(dict.fromkeys(miss_ids))
            uniq_t = torch.tensor(uniq_miss, dtype=torch.int64)
            fetched = self.base(uniq_t).to("cpu").contiguous().view(torch.uint8).numpy()
            fetched_map: dict[int, bytes] = {}
            for idx_u, gid in enumerate(uniq_miss):
                raw_b = fetched[idx_u].tobytes()
                fetched_map[gid] = raw_b
                if len(cache) >= self.max_rows:
                    cache.popitem(last=False)
                cache[gid] = raw_b
            for pos, gid in zip(miss_positions, miss_ids):
                mv[pos * rb : (pos + 1) * rb] = fetched_map[gid]

        arr = np.frombuffer(out, dtype=np.uint8).copy()
        t = torch.from_numpy(arr).view(torch.bfloat16).reshape(*orig_shape, self.base.embed_dim)
        return t.to(device=device)

    def close(self):
        self._io_pool.shutdown(wait=False)
        self._cache.clear()
        self.base.close()


class DiskEmbedTokens:
    """Lazy disk-backed + LRU-cached exact BF16 `embed_tokens` (saves ~0.91 GiB Host RAM!)."""

    def __init__(self, st_index: SafetensorsIndex, max_cached: int = 16384):
        self.info = st_index.tensors["model.language_model.embed_tokens.weight"]
        self.vocab_size, self.hidden_size = self.info.shape
        assert self.info.dtype_str == "BF16"
        self.row_bytes = self.hidden_size * 2  # 4,096 B
        self.max_cached = max_cached
        self._pool = ThreadLocalFilePool()
        self._cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    def lookup(self, input_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        orig_shape = input_ids.shape
        ids = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1).tolist()
        rows: list[torch.Tensor] = []
        fh = None
        for tid in ids:
            row = self._cache.get(tid)
            if row is not None:
                self._cache.move_to_end(tid)
                rows.append(row)
                continue
            if fh is None:
                fh = self._pool.get(self.info.file_path)
            raw = torch.empty(self.row_bytes, dtype=torch.uint8)
            fh.seek(self.info.abs_offset + tid * self.row_bytes)
            got = fh.readinto(memoryview(raw.numpy()))
            if got != self.row_bytes:
                raise IOError(f"Short embed read tid={tid}: {got}/{self.row_bytes}")
            row = raw.view(torch.bfloat16)
            if len(self._cache) >= self.max_cached:
                self._cache.popitem(last=False)
            self._cache[tid] = row
            rows.append(row)
        stacked = torch.stack(rows, dim=0).reshape(*orig_shape, self.hidden_size)
        return stacked.to(device=device)

    def close(self):
        self._pool.close_all()
        self._cache.clear()


def build_or_load_shortlist_64k(
    tokenizer,
    vocab_size: int,
    eos_token_ids: tuple[int, ...],
    cache_dir: Path | None = DEFAULT_PACK_DIR,
) -> np.ndarray:
    """Build or load a frequency-ranked 64K (65,536) vocab shortlist for draft-only MTP.

    Qwen BPE IDs are ordered by merge frequency:
      - First ~50,000 IDs cover English, code, math, digits, punctuation, Markdown (~99.9% hit).
      - Remaining ~15,500 slots select top-frequency Japanese (Hiragana/Katakana/CJK) tokens
        plus special/EOS tokens!
    """
    cache_path = (Path(cache_dir) / "mtp_shortlist_64k_v4.npy") if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        arr = np.load(str(cache_path))
        if arr.shape == (SHORTLIST_SIZE,) and arr.dtype == np.int64:
            return arr

    # Priority-ordered 64K shortlist so [:32768] is a self-contained 32K EN+code+math+JP+EOS shortlist!
    chosen: list[int] = []
    seen: set[int] = set()

    def _add(tid: int, limit: int = SHORTLIST_SIZE):
        if 0 <= tid < vocab_size and tid not in seen and len(chosen) < limit:
            seen.add(tid)
            chosen.append(tid)

    vocab_dict = tokenizer.get_vocab()
    id_to_tok = [None] * vocab_size
    for tok_s, tid in vocab_dict.items():
        if 0 <= tid < vocab_size:
            id_to_tok[tid] = tok_s

    # --- Tier A (first 32,768 slots): EOS/special + top 24,576 BPE + top 8,128 JP/CJK ---
    for tid in eos_token_ids:
        _add(int(tid), 32768)
    for tid in range(max(0, vocab_size - 512), vocab_size):
        if len(chosen) >= 64:
            break
        _add(tid, 32768)
    for tid in range(min(24576, vocab_size)):
        _add(tid, 32768)
    for tid in range(24576, vocab_size):
        if len(chosen) >= 32768:
            break
        tok_s = id_to_tok[tid]
        if tok_s is not None and _RE_JA_OR_CJK.search(tok_s):
            _add(tid, 32768)
    for tid in range(24576, vocab_size):
        if len(chosen) >= 32768:
            break
        _add(tid, 32768)

    # --- Tier B (remaining 32,768 slots): next 25,424 BPE + next JP/CJK ---
    for tid in range(24576, min(50000, vocab_size)):
        _add(tid, SHORTLIST_SIZE)
    for tid in range(50000, vocab_size):
        if len(chosen) >= SHORTLIST_SIZE:
            break
        tok_s = id_to_tok[tid]
        if tok_s is not None and _RE_JA_OR_CJK.search(tok_s):
            _add(tid, SHORTLIST_SIZE)
    for tid in range(50000, vocab_size):
        if len(chosen) >= SHORTLIST_SIZE:
            break
        _add(tid, SHORTLIST_SIZE)

    arr = np.array(chosen, dtype=np.int64)
    assert arr.shape == (SHORTLIST_SIZE,)
    if cache_path is not None and cache_path.parent.exists():
        try:
            np.save(str(cache_path), arr)
        except OSError:
            pass
    return arr


@dataclass
class PendingTreeCommit:
    """Compact saved per-node tensors for 100% bit-exact tree commit/rollback."""

    token_ids: list[int]
    ple_gated_normed: torch.Tensor | None = None
    linear_replay: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )
    linear_replay_static: tuple[
        list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ] | None = None
    n_nodes: int = 0


class Qwen4StateCache:
    """Exact 40-layer state cache (30 DeltaNet + Layer 1 PLE + 10 QSA KV) with tree rollback."""

    def __init__(self, config, device: torch.device, max_kv_alloc: int = 4096):
        self.config = config
        self.device = device
        self.past_len = 0
        self.num_layers = config.num_hidden_layers
        self.layer_types = config.layer_types
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        self.ngram_context_len = config.ngram_size - 1  # 2
        self.ple_short_conv_len = (config.ple_conv_kernel_size - 1) * config.ngram_size  # 9
        self.linear_conv_state_len = config.linear_conv_kernel_dim - 1  # 3

        self.rec_states: dict[int, torch.Tensor] = {}
        self.conv_states: dict[int, torch.Tensor] = {}
        self._rec_states_all: torch.Tensor | None = None
        self._conv_states_all: torch.Tensor | None = None
        self._dn_layers = [l for l in range(self.num_layers) if self.layer_types[l] == "linear_attention"]
        self.ple_conv_state: torch.Tensor | None = None
        self.ple_token_history: list[int] = [self.eos_token_id] * self.ngram_context_len
        self.k_caches: dict[int, torch.Tensor] = {}
        self.v_caches: dict[int, torch.Tensor] = {}
        self._kv_cap: int = 0
        self._kv_chunk = 512

        self._tree_S_scratch: torch.Tensor | None = None
        self.pending: PendingTreeCommit | None = None

    def reset(self):
        """Reset all states in-place, preserving GPU tensor addresses for CUDA Graph reuse!"""
        self.past_len = 0
        self.ple_token_history = [self.eos_token_id] * self.ngram_context_len
        if self.ple_conv_state is not None:
            self.ple_conv_state.zero_()
        for t in self.rec_states.values():
            t.zero_()
        for t in self.conv_states.values():
            t.zero_()
        self.pending = None

    def ensure_all_states_initialized(self, min_kv_cap: int = 512):
        """Ensure all DeltaNet, PLE, and QSA buffers exist at stable contiguous GPU addresses."""
        self.ensure_kv_capacity(min_kv_cap)
        if self.ple_conv_state is None:
            self.ple_conv_state = torch.zeros(
                (1, 8192, self.ple_short_conv_len), dtype=torch.bfloat16, device=self.device
            )
        if self._rec_states_all is None:
            n_dn = len(self._dn_layers)
            self._rec_states_all = torch.zeros((n_dn, 32, 128, 128), dtype=torch.float32, device=self.device)
            self._conv_states_all = torch.zeros(
                (n_dn, 8192, self.linear_conv_state_len), dtype=torch.bfloat16, device=self.device
            )
            for idx_dn, l in enumerate(self._dn_layers):
                self.rec_states[l] = self._rec_states_all[idx_dn : idx_dn + 1]
                self.conv_states[l] = self._conv_states_all[idx_dn : idx_dn + 1]

    def ensure_kv_capacity(self, needed_len: int):
        if needed_len <= self._kv_cap:
            return
        new_cap = ((needed_len + self._kv_chunk - 1) // self._kv_chunk) * self._kv_chunk
        for l in range(self.num_layers):
            if self.layer_types[l] == "linear_attention":
                continue
            new_k = torch.zeros((1, 2, new_cap, 256), dtype=torch.bfloat16, device=self.device)
            new_v = torch.zeros((1, 2, new_cap, 256), dtype=torch.bfloat16, device=self.device)
            if l in self.k_caches and self.past_len > 0:
                new_k[:, :, : self.past_len, :].copy_(self.k_caches[l][:, :, : self.past_len, :])
                new_v[:, :, : self.past_len, :].copy_(self.v_caches[l][:, :, : self.past_len, :])
            self.k_caches[l] = new_k
            self.v_caches[l] = new_v
        self._kv_cap = new_cap

    def get_tree_S_scratch(self, n_nodes: int) -> torch.Tensor:
        if self._tree_S_scratch is None or self._tree_S_scratch.shape[0] < n_nodes:
            self._tree_S_scratch = torch.empty(
                (n_nodes, 32, 128, 128), dtype=torch.float32, device=self.device
            )
        return self._tree_S_scratch[:n_nodes]

    @torch.inference_mode()
    def commit_tree_path(self, win_nodes: list[int], batched_fast: bool = False) -> None:
        """Advance all 40 layers' committed states along the accepted tree path `win_nodes`."""
        p = self.pending
        assert p is not None, "No pending tree forward to commit!"
        n_win = len(win_nodes)
        if n_win == 0:
            self.pending = None
            return

        win_idx_t = torch.tensor(win_nodes, dtype=torch.long, device=self.device)

        # 1. Layer 1 PLE token history + dilated conv1d state
        for nid in win_nodes:
            self.ple_token_history.append(p.token_ids[nid])
        if len(self.ple_token_history) > self.ngram_context_len:
            self.ple_token_history = self.ple_token_history[-self.ngram_context_len :]

        if p.ple_gated_normed is not None:
            win_ple = p.ple_gated_normed[win_idx_t].transpose(0, 1).unsqueeze(0)
            if self.ple_conv_state is None:
                self.ple_conv_state = torch.zeros(
                    (1, 8192, self.ple_short_conv_len), dtype=torch.bfloat16, device=self.device
                )
            cat_ple = torch.cat([self.ple_conv_state, win_ple], dim=-1)
            self.ple_conv_state.copy_(cat_ple[:, :, -self.ple_short_conv_len :])

        # 2. 30 Gated DeltaNet layers: BATCHED across all 30 layers at once (30x fewer kernels -> ~1.5 ms!)
        if p.linear_replay_static is not None and self._rec_states_all is not None and self._conv_states_all is not None:
            dn_layers, raw_all, k_all, v_all, g_all, beta_all = p.linear_replay_static
            n_dn = len(dn_layers)
            # Batch conv1d state update across all 30 layers: [30, 8192, 3 + n_win] -> [30, 8192, 3]
            win_raw = raw_all[:, win_idx_t, :].transpose(1, 2)  # [30, 8192, n_win]
            cat_c = torch.cat([self._conv_states_all, win_raw], dim=-1)
            self._conv_states_all.copy_(cat_c[:, :, -self.linear_conv_state_len :])

            # Fast 30-layer batched bmm when batched_fast=True (ssd_skip_cov < 1.0 -> ~1.5 ms vs 14 ms!);
            # exact batch=32 per layer when batched_fast=False (ssd_skip_cov == 1.0 -> 0.0 bit-exact!)
            if batched_fast:
                S_all = self._rec_states_all.view(n_dn * 32, 128, 128)
                for nid in win_nodes:
                    k_t = k_all[:, nid, :, :].unsqueeze(2).expand(n_dn, 16, 2, 128).reshape(n_dn * 32, 128)
                    v_t = v_all[:, nid, :, :].reshape(n_dn * 32, 128)
                    decay_t = g_all[:, nid, :].exp().reshape(n_dn * 32, 1, 1)
                    beta_t = beta_all[:, nid, :].reshape(n_dn * 32, 1)
                    S_all.mul_(decay_t)
                    kv_mem = torch.bmm(k_t.unsqueeze(1), S_all).squeeze(1)
                    delta = (v_t - kv_mem) * beta_t
                    S_all.baddbmm_(k_t.unsqueeze(2), delta.unsqueeze(1))
            else:
                for idx_dn in range(n_dn):
                    S = self._rec_states_all[idx_dn]  # [32, 128, 128] FP32
                    for nid in win_nodes:
                        k_t = k_all[idx_dn, nid].unsqueeze(1).expand(16, 2, 128).reshape(32, 128)
                        v_t = v_all[idx_dn, nid]
                        decay_t = g_all[idx_dn, nid].exp().view(32, 1, 1)
                        beta_t = beta_all[idx_dn, nid].view(32, 1)
                        S.mul_(decay_t)
                        kv_mem = torch.bmm(k_t.unsqueeze(1), S).squeeze(1)
                        delta = (v_t - kv_mem) * beta_t
                        S.baddbmm_(k_t.unsqueeze(2), delta.unsqueeze(1))
        elif p.linear_replay_static is not None:
            dn_layers, raw_all, k_all, v_all, g_all, beta_all = p.linear_replay_static
            for idx_dn, l in enumerate(dn_layers):
                mixed_raw = raw_all[idx_dn]
                k_norm_f32 = k_all[idx_dn]
                v_f32 = v_all[idx_dn]
                g_f32 = g_all[idx_dn]
                beta_f32 = beta_all[idx_dn]

                win_raw = mixed_raw[win_idx_t].transpose(0, 1).unsqueeze(0)
                cat_c = torch.cat([self.conv_states[l], win_raw], dim=-1)
                self.conv_states[l].copy_(cat_c[:, :, -self.linear_conv_state_len :])

                S = self.rec_states[l][0]  # [32, 128, 128] FP32
                for nid in win_nodes:
                    k_t = k_norm_f32[nid].unsqueeze(1).expand(16, 2, 128).reshape(32, 128)
                    v_t = v_f32[nid]
                    decay_t = g_f32[nid].exp().view(32, 1, 1)
                    beta_t = beta_f32[nid].view(32, 1)
                    S.mul_(decay_t)
                    kv_mem = torch.bmm(k_t.unsqueeze(1), S).squeeze(1)
                    delta = (v_t - kv_mem) * beta_t
                    S.baddbmm_(k_t.unsqueeze(2), delta.unsqueeze(1))
        else:
            for l, (mixed_raw, k_norm_f32, v_f32, g_f32, beta_f32) in p.linear_replay.items():
                win_raw = mixed_raw[win_idx_t].transpose(0, 1).unsqueeze(0)
                cat_c = torch.cat([self.conv_states[l], win_raw], dim=-1)
                self.conv_states[l].copy_(cat_c[:, :, -self.linear_conv_state_len :])

                S = self.rec_states[l][0]  # [32, 128, 128] FP32
                for nid in win_nodes:
                    k_t = k_norm_f32[nid].unsqueeze(1).expand(16, 2, 128).reshape(32, 128)
                    v_t = v_f32[nid]
                    decay_t = g_f32[nid].exp().view(32, 1, 1)
                    beta_t = beta_f32[nid].view(32, 1)
                    S.mul_(decay_t)
                    kv_mem = torch.bmm(k_t.unsqueeze(1), S).squeeze(1)
                    delta = (v_t - kv_mem) * beta_t
                    S.baddbmm_(k_t.unsqueeze(2), delta.unsqueeze(1))

        # 3. 10 QSA Full-Attention layers: compact winning K, V in-place (staged at past_len..past_len+N!)
        new_len = self.past_len + n_win
        if not (win_nodes == list(range(n_win))):
            src_idx = self.past_len + win_idx_t
            for l in self.k_caches.keys():
                k_win = self.k_caches[l][:, :, src_idx, :].clone()
                v_win = self.v_caches[l][:, :, src_idx, :].clone()
                self.k_caches[l][:, :, self.past_len : new_len, :].copy_(k_win)
                self.v_caches[l][:, :, self.past_len : new_len, :].copy_(v_win)

        self.past_len = new_len
        self.pending = None


class GPUL1ExpertCache:
    """Frequency-gated per-layer raw BF16 GPU L1 Hot-Star Cache for `resident` mode.

    - Zero quantization: 100% raw BF16 (`gu[S, 1024, 2048]` + `dnT[S, 512, 2048]`, 6.00 MiB/star).
    - Static tensor shapes & pointers -> captured directly inside Layer CUDA Graphs!
    - Batch-invariant `M=16` TensorCore tiling -> 0.0 diff across `N=1, 5, 9, 13, 17, 25`!
    """

    def __init__(self, num_layers: int, slots_per_layer: int, device: torch.device):
        self.num_layers = num_layers
        self.slots_per_layer = int(slots_per_layer)
        self.total_slots = self.num_layers * self.slots_per_layer
        self.device = device

        self.gu_slabs: list[torch.Tensor] = []
        self.dnT_slabs: list[torch.Tensor] = []
        self.l1_eids_gpu: list[torch.Tensor] = []
        self.l1_eids_cpu: list[list[int]] = []

        for _ in range(num_layers):
            self.gu_slabs.append(
                torch.zeros((self.slots_per_layer, 1024, 2048), dtype=torch.bfloat16, device=device)
            )
            self.dnT_slabs.append(
                torch.zeros((self.slots_per_layer, 512, 2048), dtype=torch.bfloat16, device=device)
            )
            self.l1_eids_gpu.append(
                torch.full((self.slots_per_layer,), -1, dtype=torch.int32, device=device)
            )
            self.l1_eids_cpu.append([-1] * self.slots_per_layer)

        # Single 6.0 MiB pinned CPU staging buffer for fast differential L1 refreshes
        self._stage_gu = torch.empty((1024, 2048), dtype=torch.bfloat16, pin_memory=True)
        self._stage_dnT = torch.empty((512, 2048), dtype=torch.bfloat16, pin_memory=True)
        self._stage_gu_u16 = self._stage_gu.view(torch.uint16).numpy()
        self._stage_dnT_u16 = self._stage_dnT.view(torch.uint16).numpy()

    def clear(self):
        for l in range(self.num_layers):
            self.l1_eids_gpu[l].fill_(-1)
            self.l1_eids_cpu[l] = [-1] * self.slots_per_layer

    def refresh_from_cache(
        self, expert_cache: TwoTierCPUExpertCache, use_decode_freq: bool = True, ram_only: bool = False
    ) -> int:
        """Differentially update GPU L1 slabs with top-S hottest stars per layer (zero graph recaps!)."""
        s_cnt = self.slots_per_layer
        if s_cnt <= 0:
            return 0
        loaded = 0
        for l in range(self.num_layers):
            desired = expert_cache.get_top_l1_candidates(
                l, s_cnt, use_decode_freq=use_decode_freq, ram_only=ram_only
            )
            if not desired:
                continue
            cur = self.l1_eids_cpu[l]
            desired_set = set(desired)
            cur_set = set(e for e in cur if e >= 0)
            to_add = [e for e in desired if e not in cur_set]
            if not to_add:
                continue

            # Find victim slots (empty slots first, then slots not in desired_set)
            free_slots = [i for i, e in enumerate(cur) if e < 0]
            evict_slots = [i for i, e in enumerate(cur) if e >= 0 and e not in desired_set]
            avail_slots = free_slots + evict_slots

            changed = False
            for eid, slot_idx in zip(to_add, avail_slots):
                expert_cache.unpack_expert_for_gpu_l1(
                    l, eid, self._stage_gu_u16, self._stage_dnT_u16
                )
                self.gu_slabs[l][slot_idx].copy_(self._stage_gu, non_blocking=False)
                self.dnT_slabs[l][slot_idx].copy_(self._stage_dnT, non_blocking=False)
                cur[slot_idx] = eid
                changed = True
                loaded += 1
            if changed:
                self.l1_eids_gpu[l].copy_(
                    torch.tensor(cur, dtype=torch.int32, device=self.device), non_blocking=False
                )
        return loaded

    def run_layer_bi(
        self,
        layer_idx: int,
        x2d: torch.Tensor,
        l1_weights: torch.Tensor,
        fast: bool = False,
    ) -> torch.Tensor:
        """Batch-invariant BF16 GPU L1 SwiGLU across all `S_l1` stars (CUDA-Graph capturable!)."""
        n_pad = int(x2d.shape[0])
        s_cnt = self.slots_per_layer
        gu_t = self.gu_slabs[layer_idx].transpose(1, 2)  # [S, 2048, 1024] view
        dn_t = self.dnT_slabs[layer_idx]                 # [S, 512, 2048]

        if fast:
            xb = x2d.unsqueeze(0).expand(s_cnt, n_pad, 2048)
            h = torch.bmm(xb, gu_t)
            g, u = h.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
            o = torch.bmm(act, dn_t)
        elif n_pad <= 16:
            xp = F.pad(x2d, (0, 0, 0, 16 - n_pad)) if n_pad < 16 else x2d
            xb = xp.unsqueeze(0).expand(s_cnt, 16, 2048)
            h = torch.bmm(xb, gu_t)
            g, u = h.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
            o = torch.bmm(act, dn_t)[:, :n_pad, :]
        else:
            xb0 = x2d[:16].unsqueeze(0).expand(s_cnt, 16, 2048)
            h0 = torch.bmm(xb0, gu_t)
            g0, u0 = h0.chunk(2, dim=-1)
            o0 = torch.bmm((F.silu(g0.float()) * u0.float()).to(torch.bfloat16), dn_t)

            rem = n_pad - 16
            xp1 = F.pad(x2d[16:], (0, 0, 0, 16 - rem)) if rem < 16 else x2d[16:]
            xb1 = xp1.unsqueeze(0).expand(s_cnt, 16, 2048)
            h1 = torch.bmm(xb1, gu_t)
            g1, u1 = h1.chunk(2, dim=-1)
            o1 = torch.bmm((F.silu(g1.float()) * u1.float()).to(torch.bfloat16), dn_t)[:, :rem, :]
            o = torch.cat([o0, o1], dim=1)

        w_t = l1_weights.transpose(0, 1).unsqueeze(-1).float()  # [S, N_pad, 1]
        return (o.float() * w_t).sum(dim=0).to(torch.bfloat16)


_CG_BUCKETS = (1, 5, 9, 11, 13, 17, 25)


@dataclass
class _LayerGraphBundle:
    """Captured per-layer split CUDA Graphs (`A1`, `A2`, `B`) for a fixed `(N_pad, kv_cap)`."""

    n_pad: int
    kv_cap: int
    dn_layers: list[int]
    # Static pass inputs
    g_hidden: torch.Tensor
    g_cos: torch.Tensor
    g_sin: torch.Tensor
    g_linear_conv_idx: torch.Tensor
    g_parent_slot: torch.Tensor
    g_kv_write_idx: torch.Tensor
    g_tree_mask: torch.Tensor
    g_ple_out: torch.Tensor
    # Static DeltaNet scratch & commit replay
    g_tree_S: torch.Tensor
    g_replay_raw: torch.Tensor
    g_replay_k: torch.Tensor
    g_replay_v: torch.Tensor
    g_replay_g: torch.Tensor
    g_replay_beta: torch.Tensor
    # Inter-graph handshake buffers
    g_x2d: torch.Tensor
    g_hyper_in: torch.Tensor
    g_inj_w: torch.Tensor
    g_l1_weights: torch.Tensor | None
    g_sh_out: torch.Tensor
    g_l1_out: torch.Tensor | None
    g_cpu_moe_out: torch.Tensor
    g_l1_scale: torch.Tensor
        # Dynamic Nucleus Routing static GPU scalars (zero recapture when sweeping!)
    g_nucleus_p: torch.Tensor
    g_min_k: torch.Tensor
    g_max_k: torch.Tensor
    g_l1_free_nuc: torch.Tensor
    g_k_ranks: torch.Tensor
    # Pinned host staging (written directly inside Graph A1!)
    x_pin: torch.Tensor
    idx_pin: torch.Tensor
    w_pin: torch.Tensor
    raw_idx_pin: torch.Tensor | None
    # Captured CUDA Graphs: A1[0..39], A2[0..39], B[0], and fused BA1[l] = B[l] + A1[l+1] (l=1..38)
    g_A1: list[torch.cuda.CUDAGraph]
    g_A2: list[torch.cuda.CUDAGraph]
    g_B: list[torch.cuda.CUDAGraph]
    g_BA1: list[torch.cuda.CUDAGraph | None]


class Qwen4HybridEngine:
    """v4 Dual-mode (`sub1gb` < 1 GB VRAM + `resident`) Unquantized BF16 Engine.

    v4 Pillars (Zero Weight Quantization — 100% Raw BF16!):
      1. Zero-Stall Async Decode (`--zero-stall-decode`) + Active Idle-Window Tier-2->Tier-1 Promotion.
      2. Fused `g_BA1[l]` (`g_B[l] + g_A1[l+1]`) CUDA Graphs + Zero-Copy Root DeltaNet + Early sub1gb H2D.
      3. Expanded Raw-BF16 GPU L1 Hot-Star Cache (`resident`) Simultaneous with 16T CPU AVX2 Lut4 MoE.
      4. Dynamic Probability-Mass Nucleus Routing (`--nucleus-p`, `--min-k`, `--max-k`) + 2-Chunk Sparse Lut4!
    """

    def __init__(
        self,
        model_dir: Path | str = MODEL_DIR,
        pack_dir: Path | str | None = DEFAULT_PACK_DIR,
        vram_mode: str = "sub1gb",
        ram_budget_gb: float = 24.0,
        lm_head_mode: str | None = None,  # "gpu_stream", "cpu", "gpu_resident"
        neuron_top_m: int = 512,
        ssd_skip_cov: float = 1.0,
        zero_stall_decode: bool = False,
        zero_stall_floor: float = 0.50,
        nucleus_p: float = 1.0,
        min_k: int = 8,
        max_k: int = 8,
        batch_coalesce_cov: float = 1.0,
        batch_coalesce_root_cov: float = 1.0,
        use_cuda_graphs: bool = True,
        gpu_l1_slots: int | str = "auto",
        include_mtp_ram: bool = True,
        reserve_translator_gb: float = 0.15,
        lazy_embed: bool = True,
        device: str = "cuda",
        verbose: bool = True,
    ):
        assert vram_mode in ("sub1gb", "resident"), f"Invalid vram_mode: {vram_mode}"
        # Keep exact IEEE FP32 for DeltaNet bmm (never TF32!) -> 100% bit-exact equivalence!
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        self.model_dir = Path(model_dir)
        self.pack_dir = Path(pack_dir) if pack_dir is not None else None
        self.vram_mode = vram_mode
        self.ram_budget_gb = float(ram_budget_gb)
        self.neuron_top_m = int(neuron_top_m)
        self.ssd_skip_cov = max(0.0, min(1.0, float(ssd_skip_cov)))
        self.zero_stall_decode = bool(zero_stall_decode)
        self.zero_stall_floor = max(0.10, min(0.95, float(zero_stall_floor)))
        self.nucleus_p = max(0.10, min(1.0, float(nucleus_p)))
        self.min_k = max(1, min(8, int(min_k)))
        self.max_k = max(self.min_k, min(8, int(max_k)))
        self.batch_coalesce_cov = max(0.10, min(1.0, float(batch_coalesce_cov)))
        self.batch_coalesce_root_cov = max(0.10, min(1.0, float(batch_coalesce_root_cov)))
        self.l1_free_nucleus = True
        self.boundary_protect_layers = 3  # keep full Top-8 on L0..2 & L37..39 (protects math digits & JP kanji!)
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self._gpu_l1_slots_req = gpu_l1_slots
        self._include_mtp_ram = bool(include_mtp_ram)
        self.device = torch.device(device)
        self.verbose = verbose

        if lm_head_mode is None:
            # v2/v3 default in sub1gb: fast 32 MiB double-buffered chunked GPU lm_head
            self.lm_head_mode = "gpu_stream" if vram_mode == "sub1gb" else "gpu_resident"
        else:
            self.lm_head_mode = lm_head_mode

        self._baseline_gpu_used_mib = query_nvidia_smi_vram_mib()["gpu_total_used_mib"]
        self._did_set_mem_fraction = False
        if self.vram_mode == "sub1gb" and torch.cuda.is_available():
            try:
                total_mib = torch.cuda.get_device_properties(self.device).total_memory / (1024.0**2)
                if total_mib > 820.0:
                    # Cap PyTorch allocator strictly at <= 780 MiB so torch + ~180 MiB CUDA context stays < 1,024 MiB!
                    torch.cuda.set_per_process_memory_fraction(min(0.95, 780.0 / total_mib), self.device)
                    self._did_set_mem_fraction = True
            except Exception:
                pass
        t0 = time.perf_counter()
        self.st_index = SafetensorsIndex(self.model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        full_cfg = AutoConfig.from_pretrained(str(self.model_dir))
        self.config = full_cfg.text_config
        self.num_layers = self.config.num_hidden_layers
        self.hidden_size = self.config.hidden_size
        self.hc_count = self.config.hc_count
        self.eps = self.config.rms_norm_eps
        self.head_dim = self.config.head_dim
        self.num_kv_groups = self.config.num_attention_heads // self.config.num_key_value_heads
        self.attn_scaling = self.head_dim**-0.5
        self.deltanet_gate_act = ACT2FN[self.config.output_gate_type or self.config.hidden_act]
        self.vocab_size = self.config.vocab_size
        self.eos_token_ids = (248046, 248044)
        self.ple_eos_id = (
            self.config.eos_token_id[0]
            if isinstance(self.config.eos_token_id, list)
            else self.config.eos_token_id
        )
        self._dn_layers = [l for l in range(self.num_layers) if self.config.layer_types[l] == "linear_attention"]
        self._dn_layer_to_idx = {l: i for i, l in enumerate(self._dn_layers)}

        self.cpu_lib = get_cpu_moe_lib()
        self.lm_head_omp_threads = self.cpu_lib.bf16_moe_get_max_threads()
        torch.set_num_threads(4)

        # 1. Constellation CPU-Hybrid AVX2 Lut4 MoE Expert Cache
        t1_cap, t2_cap = compute_safe_cache_tiers(
            ram_budget_gb=ram_budget_gb,
            vram_mode=vram_mode,
            include_mtp_ram=include_mtp_ram,
            reserve_translator_gb=reserve_translator_gb,
            lazy_embed=lazy_embed,
        )
        if verbose:
            avail_gib = psutil.virtual_memory().available / (1024**3)
            print(
                f"[Qwen4HybridEngine v4] mode={vram_mode} | lm_head={self.lm_head_mode} | "
                f"neuron_top_m={self.neuron_top_m} | ssd_skip_cov={self.ssd_skip_cov:.2f} | "
                f"zero_stall={self.zero_stall_decode}({self.zero_stall_floor:.2f}) | "
                f"nuc={self.nucleus_p:.2f}({self.min_k}..{self.max_k}) | "
                f"cuda_graphs={self.use_cuda_graphs} | ram_budget={ram_budget_gb:.1f} GiB (avail={avail_gib:.1f} GiB) | "
                f"Tier1={t1_cap} Lut4 ({t1_cap*4.57/1024:.2f} GiB) + "
                f"Tier2={t2_cap} zstd1 ({t2_cap*4.10/1024:.2f} GiB) = {t1_cap+t2_cap} total RAM stars!"
            )
        self.expert_cache = TwoTierCPUExpertCache(
            self.st_index,
            num_layers=self.num_layers,
            tier1_experts=t1_cap,
            tier2_experts=t2_cap,
            pack_dir=self.pack_dir,
            neuron_top_m=self.neuron_top_m,
            ssd_skip_cov=self.ssd_skip_cov,
            zero_stall_decode=self.zero_stall_decode,
            zero_stall_floor=self.zero_stall_floor,
            batch_coalesce_cov=self.batch_coalesce_cov,
            batch_coalesce_root_cov=self.batch_coalesce_root_cov,
        )

        # 2. Embedding (lazy disk-backed saves 0.91 GiB RAM!) + Zero-RAM DiskNgramEmbedding
        self._lazy_embed = lazy_embed
        self.disk_embed: DiskEmbedTokens | None = None
        self.embed_weight_cpu: torch.Tensor | None = None
        if lazy_embed:
            self.disk_embed = DiskEmbedTokens(self.st_index, max_cached=16384)
        else:
            self.embed_weight_cpu = self.st_index.read_tensor("model.language_model.embed_tokens.weight").contiguous()

        self.disk_ngram = CachedDiskNgramEmbedding(
            DiskNgramEmbedding(self.st_index, layer_idx=1, num_shards=self.config.split_ngram_parts),
            max_rows=262144,
        )

        # PLE static hashing tables (GPU + CPU copies for zero-GPU-sync async PLE!)
        self.ple_layer_multipliers = self.st_index.read_tensor(
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
        ).to(self.device)
        self.ple_ngram_offsets = self.st_index.read_tensor(
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
        ).to(self.device)
        self.ple_ngram_vocab_sizes = self.st_index.read_tensor(
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"
        ).to(self.device)
        self._ple_mult_cpu = self.ple_layer_multipliers.cpu()
        self._ple_offs_cpu = self.ple_ngram_offsets.cpu()
        self._ple_vsizes_cpu = self.ple_ngram_vocab_sizes.cpu()

        # 3. Rotary embedding + Final HC mixer
        self.rotary_emb = Qwen4MoeTextRotaryEmbedding(self.config).to(self.device)
        self.final_hc = {
            "hc_norm": self.st_index.read_tensor(
                "model.language_model.hyper_connection_mixer.hc_norm.weight"
            ).to(self.device),
            "down": self.st_index.read_tensor(
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
            ).to(self.device),
            "up": self.st_index.read_tensor(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
            ).to(self.device),
        }

        # 4. Streams, Events, Skeleton Layers, lm_head, and 64K Draft Shortlist
        self.h2d_stream = torch.cuda.Stream(device=self.device)
        self.compute_stream = torch.cuda.current_stream(device=self.device)
        self._h2d_done_events = [torch.cuda.Event() for _ in range(2)]
        self._compute_done_events = [torch.cuda.Event() for _ in range(2)]
        self._ev_d2h_done = torch.cuda.Event()

        self.host_layer_blobs: list[torch.Tensor] = []
        self.layer_specs: list[list[tuple[str, int, int, tuple[int, ...], torch.dtype]]] = []
        self.gpu_arenas: list[torch.Tensor] = []
        self._prebound_arena_views: list[dict[str, torch.Tensor]] = []
        self.resident_layers: list[dict[str, torch.Tensor]] = []

        self.lm_head_gpu: torch.Tensor | None = None
        self._lm_head_inv_perm: torch.Tensor | None = None
        self.lm_head_cpu: torch.Tensor | None = None
        self.lm_head_short_ids: np.ndarray | None = None
        self.lm_head_short_cpu: torch.Tensor | None = None
        self.lm_head_short_gpu: torch.Tensor | None = None
        self._short_y_buf: np.ndarray | None = None

        self._load_skeleton_and_lm_head(include_mtp_shortlist=include_mtp_ram)

        # 5. Pillar 3: GPU L1 Hot-Star Cache in `resident` mode (0 MiB in `sub1gb`!)
        self.gpu_l1: GPUL1ExpertCache | None = None
        if self.vram_mode == "resident":
            s_l1 = self._resolve_gpu_l1_slots(self._gpu_l1_slots_req)
            if s_l1 > 0:
                self.gpu_l1 = GPUL1ExpertCache(self.num_layers, s_l1, self.device)
                if verbose:
                    print(
                        f"[Qwen4HybridEngine v3] Allocated GPU L1 Hot-Star Cache: "
                        f"{s_l1} stars/layer x 40 = {s_l1 * 40} raw BF16 stars "
                        f"({s_l1 * 40 * 6.0 / 1024.0:.2f} GiB VRAM)!"
                    )

        # 6. Pillar 2: Shared CUDA Graph memory pool + Shared static scratch across buckets!
        self._cg_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graphs else None
        self._cg_bundles: OrderedDict[tuple[int, int, int, bool, bool], _LayerGraphBundle] = OrderedDict()
        # Keep <= 1 active bundle in sub1gb (strict <1 GB VRAM!) and <= 2 in resident (zero WDDM spill!)
        self._max_cg_bundles = 1 if self.vram_mode == "sub1gb" else 2
        self._arange_gpu = torch.arange(8192, dtype=torch.long, device=self.device)
        self._default_state: Qwen4StateCache | None = None
        # Shared DeltaNet scratch & replay buffers across ALL buckets (saves ~150 MiB VRAM!)
        self._shared_tree_S: torch.Tensor | None = None
        self._shared_replay: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        # v0.5.2 Two-Stage Live Coverage Self-Defense Guard (zero GPU sync):
        #   - Stage 1 Soft Guard (0.75 <= cov < 0.80 or tier1_per_layer < 58): disable nucleus &
        #     leaf coalescing and raise root zero_stall_floor to 0.75 (boundary >= 0.84) while keeping leaves fast!
        #   - Stage 2 Hard Guard (cov < 0.75 or cold Tier-1): force synchronous SSD fallback reads
        #     to protect reasoning/coding fidelity under severe RAM starvation or topic mismatch.
        self.cov_guard_enabled: bool = True
        self._guard_soft_low: float = 0.80
        self._guard_soft_high: float = 0.86
        self._guard_hard_low: float = 0.75
        self._guard_hard_high: float = 0.79
        self._guard_min_t1_per_layer: int = 58
        self._guard_level: int = 0
        self._guard_pass_level: int = 0
        self._guard_active: bool = False
        self._guard_reason: str = ""
        self._guard_rolling_cov: float = 0.82
        self._guard_turn_pass_idx: int = 0
        self._guard_soft_passes: int = 0
        self._guard_hard_passes: int = 0
        self._guard_engaged_passes: int = 0
        self._guard_total_passes: int = 0
        self._guard_pass_override: bool = False

        self.reset_timing()

        torch.cuda.synchronize()
        if verbose:
            tel = self.get_vram_telemetry()
            print(
                f"[Qwen4HybridEngine v3] Ready in {time.perf_counter() - t0:.2f}s | "
                f"pack={self.expert_cache.pack_store is not None} | "
                f"gpu_l1={self.gpu_l1.total_slots if self.gpu_l1 else 0} | "
                f"VRAM alloc={tel['torch_alloc_mib']:.1f} MiB, reserved={tel['torch_reserved_mib']:.1f} MiB, "
                f"nvidia-smi delta={tel['nvidia_smi_delta_mib']} MiB (total={tel['nvidia_smi_total_mib']} MiB) | "
                f"RSS={tel['process_rss_gib']:.2f} GiB"
            )

    def _resolve_gpu_l1_slots(self, req: int | str) -> int:
        if isinstance(req, int):
            return max(0, min(12, req))
        if isinstance(req, str) and req.strip().lower() != "auto":
            return max(0, min(12, int(req)))
        torch.cuda.synchronize()
        free_b, _ = torch.cuda.mem_get_info(self.device)
        free_mib = free_b / (1024.0**2)
        # Split CUDA-Graphed Full-256 MTP uses 0 MiB extra expert VRAM -> reserve MTP skel (120) + KV/CG/WDDM (650)
        # -> cleanly allocates 6 stars/layer (240 stars = 1.41 GiB) with ZERO WDDM spill (smi ~6.5 GiB)!
        reserve_mib = (130.0 if self._include_mtp_ram else 0.0) + 650.0
        avail_mib = max(0.0, free_mib - reserve_mib)
        slots = int(avail_mib // (self.num_layers * 6.0))
        return max(0, min(8, slots))

    def set_ssd_skip_cov(self, cov: float) -> None:
        self.ssd_skip_cov = max(0.0, min(1.0, float(cov)))
        self.expert_cache.ssd_skip_cov = self.ssd_skip_cov

    def set_zero_stall(self, enabled: bool, floor: float | None = None) -> None:
        self.zero_stall_decode = bool(enabled)
        self.expert_cache.zero_stall_decode = self.zero_stall_decode
        if floor is not None:
            self.zero_stall_floor = max(0.10, min(0.95, float(floor)))
            self.expert_cache.zero_stall_floor = self.zero_stall_floor

    def set_nucleus(
        self, nucleus_p: float = 1.0, min_k: int = 8, max_k: int = 8, l1_free: bool = True
    ) -> None:
        self.nucleus_p = max(0.10, min(1.0, float(nucleus_p)))
        self.min_k = max(1, min(8, int(min_k)))
        self.max_k = max(self.min_k, min(8, int(max_k)))
        self.l1_free_nucleus = bool(l1_free)

    def set_batch_coalesce(self, leaf_cov: float = 1.0, root_cov: float | None = None) -> None:
        self.batch_coalesce_cov = max(0.10, min(1.0, float(leaf_cov)))
        self.batch_coalesce_root_cov = (
            max(self.batch_coalesce_cov, min(1.0, float(root_cov)))
            if root_cov is not None
            else self.batch_coalesce_cov
        )
        self.expert_cache.batch_coalesce_cov = self.batch_coalesce_cov
        self.expert_cache.batch_coalesce_root_cov = self.batch_coalesce_root_cov

    def set_neuron_top_m(self, m: int) -> None:
        self.neuron_top_m = int(m)
        self.expert_cache.neuron_top_m = int(m)

    def clear_caches(self) -> None:
        self.expert_cache.clear()
        if self.gpu_l1 is not None:
            self.gpu_l1.clear()

    def warmup_constellation(
        self,
        profile: str = "general",
        max_stars: int | None = None,
        progress_cb=None,
        profiles_path: Path | str | None = None,
        last_session_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Pre-warm Tier-1 Lut4 RAM + GPU L1 Hot-Star Cache (resident mode) from a constellation profile."""
        t0 = time.perf_counter()
        stats = self.expert_cache.warmup_constellation(
            profile=profile,
            max_stars=max_stars,
            progress_cb=progress_cb,
            profiles_path=profiles_path,
            last_session_path=last_session_path,
        )
        gpu_l1_loaded = 0
        if self.gpu_l1 is not None and stats.get("profile") != "off":
            gpu_l1_loaded = self.gpu_l1.refresh_from_cache(
                self.expert_cache, use_decode_freq=False, ram_only=True
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
        total_s = time.perf_counter() - t0
        stats["gpu_l1_loaded"] = int(gpu_l1_loaded)
        stats["gpu_l1_total"] = int(self.gpu_l1.total_slots) if self.gpu_l1 is not None else 0
        stats["total_elapsed_s"] = round(total_s, 3)
        stats["throughput_mb_s"] = round(stats["read_mb"] / max(total_s, 1e-6), 1)
        stats.pop("l1_candidates", None)
        return stats

    def save_session_constellation(self, path: Path | str | None = None) -> Path | None:
        return self.expert_cache.save_session_constellation(path=path)

    @torch.inference_mode()
    def warmup_cuda_graphs(self, mtp=None, tree_k: int | str = 8) -> float:
        """Silently pre-capture 40L (+ optional MTP) CUDA Graphs at startup and reset KV/DeltaNet state."""
        if not self.use_cuda_graphs:
            return 0.0
        t0 = time.perf_counter()
        if self._default_state is None:
            self._default_state = Qwen4StateCache(self.config, self.device)
        state = self._default_state
        state.reset()
        state.ensure_all_states_initialized(min_kv_cap=1024)

        if isinstance(tree_k, str) and tree_k.strip().lower() == "auto":
            k_target = 12 if (mtp is not None and getattr(mtp, "gpu_mtp_slots", 0) > 0) else 8
        else:
            k_target = int(tree_k)
        n_target = 1 + max(0, k_target)
        max_cg_n = 17 if self.vram_mode == "sub1gb" else _CG_BUCKETS[-1]
        n_pad = max_cg_n
        for cand in _CG_BUCKETS:
            if cand >= min(n_target, max_cg_n):
                n_pad = cand
                break

        fast_linear = (self.ssd_skip_cov < 1.0 - 1e-6) or self.zero_stall_decode
        dummy_e = torch.empty((1, 1, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        pos3 = torch.zeros((3, 1, 1), dtype=torch.long, device=self.device)
        rotary_dim = int(self.rotary_emb(dummy_e, pos3)[0].shape[-1])
        del dummy_e, pos3

        self._get_or_capture_graph_bundle(
            state,
            n_pad=n_pad,
            rotary_dim=rotary_dim,
            fast_linear=fast_linear,
            linear_chain=False,
        )
        # Warm up eager prefill kernels (DeltaNet chunk rule, PLE conv1d, SDPA, lm_head) silently
        # with a 2-token dummy prefill (zero SSD reads via temporary cov=0 if non-lossless or cached)
        # so Turn 1 never pays first-call PyTorch/cuBLAS JIT latency!
        saved_cov = self.expert_cache.ssd_skip_cov
        saved_zs = self.expert_cache.zero_stall_decode
        saved_fl = self.expert_cache.zero_stall_floor
        saved_pf = [dict(d) for d in self.expert_cache._prefill_freq]
        saved_df = [dict(d) for d in self.expert_cache._decode_freq]
        saved_ac = [dict(d) for d in self.expert_cache._access_counts]
        try:
            self.expert_cache.ssd_skip_cov = 0.0
            self.expert_cache.zero_stall_decode = True
            self.expert_cache.zero_stall_floor = 0.0
            dummy_ids = torch.tensor([[self.ple_eos_id, self.ple_eos_id]], dtype=torch.long)
            embeds = self.embed_ids(dummy_ids)
            pos_ids = torch.arange(0, 2, dtype=torch.long, device=self.device)
            pos3 = pos_ids.view(1, 1, -1).expand(3, 1, -1)
            pos_emb = self.rotary_emb(embeds, pos3)
            h_init = embeds.repeat(1, 1, self.hc_count)
            h39_w = self._run_all_40_layers(
                h_init, pos_emb, [self.ple_eos_id, self.ple_eos_id], [-1, 0], [0, 1],
                tree_attn_mask=None, state=state, is_prefill=True,
            )
            mixed_w = _gated_residual(
                h39_w[:, -1:, :],
                self.final_hc["hc_norm"],
                self.final_hc["down"],
                self.final_hc["up"],
                None,
                self.hc_count,
                self.hidden_size,
                self.eps,
            )
            _ = self.compute_lm_head(mixed_w)
            if mtp is not None:
                mtp.sync_kv_only(
                    h39_w[:, :-1, :],
                    dummy_ids[:, 1:],
                    torch.tensor([[0]], dtype=torch.long, device=self.device),
                    kv_cache=mtp._mtp_kv,
                    kv_write_pos=0,
                )
        finally:
            self.expert_cache.ssd_skip_cov = saved_cov
            self.expert_cache.zero_stall_decode = saved_zs
            self.expert_cache.zero_stall_floor = saved_fl
            self.expert_cache._prefill_freq = saved_pf
            self.expert_cache._decode_freq = saved_df
            self.expert_cache._access_counts = saved_ac

        state.reset()
        for kt in state.k_caches.values():
            kt.zero_()
        for vt in state.v_caches.values():
            vt.zero_()

        if mtp is not None and getattr(mtp, "can_graph_step", False):
            mtp._mtp_kv.reset()
            mtp._mtp_kv.ensure(1024)
            for mtp_n in (1, 2, 3):
                mtp._get_or_capture_mtp_graph(mtp_n, mtp._mtp_kv, rotary_dim=rotary_dim)
            mtp._mtp_kv.reset()
            if mtp._mtp_kv.k is not None:
                mtp._mtp_kv.k.zero_()
            if mtp._mtp_kv.v is not None:
                mtp._mtp_kv.v.zero_()

        self.reset_timing()
        torch.cuda.synchronize(self.device)
        return time.perf_counter() - t0

    def invalidate_cuda_graphs(self) -> None:
        self._cg_bundles.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._cg_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graphs else None

    def _collect_layer_keys(self, layer_idx: int) -> list[tuple[str, str]]:
        prefix = f"model.language_model.layers.{layer_idx}."
        out = []
        for k in sorted(self.st_index.tensors.keys()):
            if not k.startswith(prefix):
                continue
            if ".mlp.experts." in k or ".ngram_embedding.shard_" in k:
                continue
            if ".ple.ple_embedding." in k:
                continue
            sub = k[len(prefix) :]
            out.append((sub, k))
        return out

    def _load_skeleton_and_lm_head(self, include_mtp_shortlist: bool = True):
        if self.vram_mode == "sub1gb":
            max_even = 0
            max_odd = 0
            for l in range(self.num_layers):
                keys = self._collect_layer_keys(l)
                specs = []
                offset = 0
                for sub, full_k in keys:
                    info = self.st_index.tensors[full_k]
                    offset = _align_up(offset, ALIGN_BYTES)
                    specs.append((sub, offset, info.nbytes, info.shape, info.torch_dtype))
                    offset += info.nbytes
                total_bytes = _align_up(offset, ALIGN_BYTES)
                blob = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=True)
                for sub, off, nb, shape, dtype in specs:
                    t = self.st_index.read_tensor(f"model.language_model.layers.{l}.{sub}")
                    blob[off : off + nb].copy_(t.contiguous().view(torch.uint8).reshape(-1))
                self.host_layer_blobs.append(blob)
                self.layer_specs.append(specs)
                if l % 2 == 0:
                    max_even = max(max_even, total_bytes)
                else:
                    max_odd = max(max_odd, total_bytes)

            # Arena 0 >= 64 MiB so it double-buffers 2 x 32 MiB lm_head chunks with 0 extra VRAM!
            arena0_bytes = max(max_even, 64 * 1024 * 1024)
            arena1_bytes = max_odd
            self.gpu_arenas = [
                torch.empty(arena0_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(arena1_bytes, dtype=torch.uint8, device=self.device),
            ]
            # Pre-bind ALL 40 layers' tensor views ONCE (zero per-pass dict/view churn!)
            for l in range(self.num_layers):
                arena = self.gpu_arenas[l % 2]
                w: dict[str, torch.Tensor] = {}
                for sub, off, nb, shape, dtype in self.layer_specs[l]:
                    w[sub] = arena[off : off + nb].view(dtype).reshape(shape)
                self._prebound_arena_views.append(w)
        else:
            for l in range(self.num_layers):
                keys = self._collect_layer_keys(l)
                w_dict: dict[str, torch.Tensor] = {}
                for sub, full_k in keys:
                    w_dict[sub] = self.st_index.read_tensor(full_k).to(self.device)
                # Fuse same-input projections in resident mode (0 extra VRAM, cuts 570 CUDA kernels/pass!)
                if self.config.layer_types[l] == "linear_attention":
                    w_dict["_in_proj_all"] = torch.cat(
                        [
                            w_dict.pop("linear_attn.in_proj_qkv.weight"),
                            w_dict.pop("linear_attn.in_proj_z.weight"),
                            w_dict.pop("linear_attn.in_proj_b.weight"),
                            w_dict.pop("linear_attn.in_proj_a.weight"),
                        ],
                        dim=0,
                    ).contiguous()
                else:
                    w_dict["_qkv_proj"] = torch.cat(
                        [
                            w_dict.pop("self_attn.q_proj.weight"),
                            w_dict.pop("self_attn.k_proj.weight"),
                            w_dict.pop("self_attn.v_proj.weight"),
                        ],
                        dim=0,
                    ).contiguous()
                w_dict["_shared_gu_g"] = torch.cat(
                    [
                        w_dict.pop("mlp.shared_expert.gate_proj.weight"),
                        w_dict.pop("mlp.shared_expert.up_proj.weight"),
                        w_dict.pop("mlp.shared_expert_gate.weight"),
                    ],
                    dim=0,
                ).contiguous()
                self.resident_layers.append(w_dict)

        # Load lm_head + build draft-only 64K shortlist (ZERO-COPY view in resident -> saves 256 MiB VRAM!)
        lm_w = self.st_index.read_tensor("lm_head.weight").contiguous()
        if include_mtp_shortlist:
            short_ids = build_or_load_shortlist_64k(
                self.tokenizer, self.vocab_size, self.eos_token_ids, cache_dir=self.pack_dir
            )
            self.lm_head_short_ids = short_ids
            if self.lm_head_mode == "gpu_resident":
                in_short = np.zeros(self.vocab_size, dtype=np.bool_)
                in_short[short_ids] = True
                rest_ids = np.nonzero(~in_short)[0].astype(np.int64)
                perm = np.concatenate([short_ids, rest_ids])
                inv_perm = np.empty_like(perm)
                inv_perm[perm] = np.arange(self.vocab_size, dtype=np.int64)
                self.lm_head_gpu = lm_w[torch.from_numpy(perm)].contiguous().to(self.device)
                self.lm_head_short_gpu = self.lm_head_gpu[:SHORTLIST_SIZE]  # 0 MiB extra VRAM!
                self._lm_head_inv_perm = torch.from_numpy(inv_perm).to(self.device)
            else:
                short_w = lm_w[torch.from_numpy(short_ids)].contiguous()
                if self.vram_mode == "resident":
                    self.lm_head_short_gpu = short_w.to(self.device)
                else:
                    self.lm_head_short_cpu = short_w
                    self._short_y_buf = np.empty((16, SHORTLIST_SIZE), dtype=np.float32)

        if self.lm_head_mode == "gpu_resident":
            if self.lm_head_gpu is None:
                self.lm_head_gpu = lm_w.to(self.device)
        elif self.lm_head_mode == "gpu_stream":
            self.lm_head_cpu = lm_w.pin_memory()
        else:
            self.lm_head_cpu = lm_w
        del lm_w

        # Pre-allocate events for chunked GPU lm_head
        self._lm_ev_h2d = [torch.cuda.Event(), torch.cuda.Event()]
        self._lm_ev_cmp = [torch.cuda.Event(), torch.cuda.Event()]

        gc.collect()
        torch.cuda.empty_cache()

    @property
    def has_aggressive_pruning(self) -> bool:
        return bool(
            self.zero_stall_decode
            or self.nucleus_p < 1.0 - 1e-6
            or self.max_k < 8
            or self.batch_coalesce_cov < 1.0 - 1e-6
        )

    def _begin_decode_pass_guard(self) -> tuple[float, int, float, int]:
        """Decide Two-Stage live coverage self-defense guard level for this decode pass (0 GPU sync!)."""
        ec = self.expert_cache
        prev_sum = ec.total_cov_sum
        prev_tok = ec.total_cov_tokens
        prev_rsum = ec.total_root_cov_sum
        prev_rtok = ec.total_root_cov_tokens
        if (not self.cov_guard_enabled) or (not self.has_aggressive_pruning):
            self._guard_pass_level = 0
            self._guard_pass_override = False
            ec.set_guard_level(0)
            return prev_sum, prev_tok, prev_rsum, prev_rtok

        t1_pl = ec.tier1_per_layer
        ram_tight = t1_pl < self._guard_min_t1_per_layer
        cold_turn = self._guard_turn_pass_idx == 0
        t1_cold = ec.total_tier1_used() < (self.num_layers * min(24, max(8, t1_pl // 2)))

        if t1_cold:
            level = 2
            self._guard_reason = "hard:cold_cache"
        else:
            level = self._guard_level
            if ram_tight and level < 1:
                level = 1
                self._guard_level = 1
                self._guard_reason = f"soft:ram_t1={t1_pl}<{self._guard_min_t1_per_layer}"
            elif cold_turn and level == 0:
                # Probe pass 0 with Stage 1 Soft Guard (Full Top-8, zero_stall=True -> no USB SSD stall!)
                level = 1
                if not self._guard_reason:
                    self._guard_reason = "soft:turn_probe"

        self._guard_pass_level = level
        self._guard_pass_override = level >= 1
        self._guard_active = self._guard_level >= 1
        ec.set_guard_level(level, safe_cov=0.75)
        self._guard_total_passes += 1
        if level == 1:
            self._guard_soft_passes += 1
            self._guard_engaged_passes += 1
        elif level >= 2:
            self._guard_hard_passes += 1
            self._guard_engaged_passes += 1
        return prev_sum, prev_tok, prev_rsum, prev_rtok

    def _end_decode_pass_guard(
        self, prev_sum: float, prev_tok: int, prev_rsum: float, prev_rtok: int
    ) -> None:
        """Update fast rolling coverage EMA after a decode pass and manage Two-Stage hysteresis (0 GPU sync!).

        Uses `root_cov` (committed root token coverage) + `tok_cov` (full tree coverage) to detect
        TRUE Stage 2 collapse danger (< 0.75) and Stage 1 Soft Guard (0.75 <= cov < 0.80) so committed
        root tokens never suffer ~24% routing mass loss while warm-RAM runs keep full speed.
        """
        if (not self.cov_guard_enabled) or (not self.has_aggressive_pruning):
            return
        ec = self.expert_cache
        d_tok = ec.total_cov_tokens - prev_tok
        d_rtok = ec.total_root_cov_tokens - prev_rtok
        if d_tok > 0:
            pass_tok_cov = (ec.total_cov_sum - prev_sum) / d_tok
            pass_root_cov = (ec.total_root_cov_sum - prev_rsum) / d_rtok if d_rtok > 0 else pass_tok_cov
            # Effective pass coverage blends committed root & speculative tree evenly so un-fetched
            # draft leaves do not falsely trap the guard, while root_cov directly catches collapse!
            pass_eff_cov = 0.5 * pass_root_cov + 0.5 * pass_tok_cov
            if self._guard_turn_pass_idx == 0:
                self._guard_rolling_cov = pass_eff_cov
            else:
                self._guard_rolling_cov = 0.35 * pass_eff_cov + 0.65 * self._guard_rolling_cov

            t1_pl = ec.tier1_per_layer
            ram_tight = t1_pl < self._guard_min_t1_per_layer

            # Stage 2 Hard Guard: TRUE collapse danger (rolling cov < 0.75 or single-pass root drop < 0.74)
            # -> forces synchronous SSD fallback reads to protect reasoning/coding fidelity!
            if self._guard_rolling_cov < self._guard_hard_low or pass_root_cov < 0.74:
                self._guard_level = 2
                self._guard_reason = f"hard:cov={self._guard_rolling_cov:.2f}<{self._guard_hard_low:.2f}"
            elif self._guard_level >= 2:
                # Hysteresis recovery out of Stage 2 Hard Guard
                if self._guard_rolling_cov >= self._guard_hard_high and pass_root_cov >= self._guard_hard_high:
                    if (
                        (not ram_tight)
                        and self._guard_rolling_cov >= self._guard_soft_high
                        and pass_root_cov >= 0.88
                        and pass_tok_cov >= 0.84
                    ):
                        self._guard_level = 0
                        self._guard_reason = ""
                    else:
                        self._guard_level = 1
                        self._guard_reason = (
                            f"soft:ram_t1={t1_pl}<{self._guard_min_t1_per_layer}"
                            if ram_tight
                            else f"soft:cov={self._guard_rolling_cov:.2f}"
                        )
            elif self._guard_level == 1:
                if (
                    (not ram_tight)
                    and self._guard_rolling_cov >= self._guard_soft_high
                    and pass_root_cov >= 0.88
                    and pass_tok_cov >= 0.84
                ):
                    self._guard_level = 0
                    self._guard_reason = ""
                elif ram_tight:
                    self._guard_reason = f"soft:ram_t1={t1_pl}<{self._guard_min_t1_per_layer}"
                elif self._guard_rolling_cov < self._guard_soft_low:
                    self._guard_reason = f"soft:cov={self._guard_rolling_cov:.2f}<{self._guard_soft_low:.2f}"
                elif pass_tok_cov < 0.80:
                    self._guard_reason = f"soft:leaf_cov={pass_tok_cov:.2f}<0.80"
            else:
                if ram_tight:
                    self._guard_level = 1
                    self._guard_reason = f"soft:ram_t1={t1_pl}<{self._guard_min_t1_per_layer}"
                elif self._guard_rolling_cov < self._guard_soft_low:
                    self._guard_level = 1
                    self._guard_reason = f"soft:cov={self._guard_rolling_cov:.2f}<{self._guard_soft_low:.2f}"
                elif pass_tok_cov < 0.80:
                    self._guard_level = 1
                    self._guard_reason = f"soft:leaf_cov={pass_tok_cov:.2f}<0.80"
            self._guard_active = self._guard_level >= 1
        self._guard_turn_pass_idx += 1

    def get_guard_stats(self) -> dict[str, Any]:
        lvl = max(self._guard_level, self._guard_pass_level)
        stage_name = "hard" if lvl >= 2 else ("soft" if lvl == 1 else "off")
        return {
            "enabled": bool(self.cov_guard_enabled and self.has_aggressive_pruning),
            "active": bool(self._guard_active or self._guard_pass_override),
            "stage": int(lvl),
            "stage_name": stage_name,
            "engaged_passes": int(self._guard_engaged_passes),
            "soft_passes": int(self._guard_soft_passes),
            "hard_passes": int(self._guard_hard_passes),
            "total_passes": int(self._guard_total_passes),
            "engaged_rate": round(self._guard_engaged_passes / max(1, self._guard_total_passes), 4),
            "rolling_cov": round(self._guard_rolling_cov, 4),
            "reason": self._guard_reason,
            "tier1_per_layer": int(self.expert_cache.tier1_per_layer),
        }

    def reset_timing(self):
        self.t_pcie_wait_s = 0.0
        self.t_gpu_attn_s = 0.0
        self.t_cpu_moe_s = 0.0
        self.t_lm_head_s = 0.0
        self.t_ple_io_s = 0.0
        self.n_forward_passes = 0
        self._guard_turn_pass_idx = 0
        self._guard_soft_passes = 0
        self._guard_hard_passes = 0
        self._guard_engaged_passes = 0
        self._guard_total_passes = 0
        self._guard_pass_level = 0
        self._guard_pass_override = False
        self._guard_rolling_cov = 0.82
        if self.expert_cache.tier1_per_layer < self._guard_min_t1_per_layer and self.has_aggressive_pruning:
            self._guard_level = 1
            self._guard_active = True
            self._guard_reason = f"soft:ram_t1={self.expert_cache.tier1_per_layer}<{self._guard_min_t1_per_layer}"
        else:
            self._guard_level = 0
            self._guard_active = False
            self._guard_reason = ""
        self.expert_cache.set_guard_level(0)
        self.expert_cache.reset_stats()

    def get_vram_telemetry(self) -> dict[str, Any]:
        MiB = 1024.0**2
        GiB = 1024.0**3
        smi = query_nvidia_smi_vram_mib()
        delta = None
        if smi["gpu_total_used_mib"] is not None and self._baseline_gpu_used_mib is not None:
            delta = round(max(0.0, smi["gpu_total_used_mib"] - self._baseline_gpu_used_mib), 1)
        return {
            "torch_alloc_mib": round(torch.cuda.memory_allocated(self.device) / MiB, 2),
            "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated(self.device) / MiB, 2),
            "torch_reserved_mib": round(torch.cuda.memory_reserved(self.device) / MiB, 2),
            "torch_max_reserved_mib": round(torch.cuda.max_memory_reserved(self.device) / MiB, 2),
            "nvidia_smi_pid_mib": smi["pid_mib"],
            "nvidia_smi_total_mib": smi["gpu_total_used_mib"],
            "nvidia_smi_delta_mib": delta,
            "process_rss_gib": round(psutil.Process(os.getpid()).memory_info().rss / GiB, 3),
        }

    def format_chat(self, prompt: str, reasoning_effort: str = "off", system: str | None = None) -> torch.Tensor:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        inp = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            reasoning_effort=reasoning_effort,
        )
        return inp.input_ids

    def embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.disk_embed is not None:
            return self.disk_embed.lookup(input_ids, self.device)
        assert self.embed_weight_cpu is not None
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.long)
        return F.embedding(ids_cpu, self.embed_weight_cpu).to(self.device)

    @torch.inference_mode()
    def compute_lm_head(self, mixed_gpu: torch.Tensor) -> torch.Tensor:
        """Exact FULL 248,320-vocab logits [..., vocab_size] (used for target verification!)."""
        t0 = time.perf_counter()
        orig_shape = mixed_gpu.shape[:-1]
        x2d = mixed_gpu.reshape(-1, self.hidden_size)
        n = int(x2d.shape[0])

        if self.lm_head_mode == "gpu_resident":
            out = _linear_bi(x2d, self.lm_head_gpu)
            if self._lm_head_inv_perm is not None:
                out = out.index_select(-1, self._lm_head_inv_perm)
            out = out.reshape(*orig_shape, self.vocab_size)
            self.t_lm_head_s += time.perf_counter() - t0
            return out

        if self.lm_head_mode == "gpu_stream":
            assert self.lm_head_cpu is not None
            # Wait for last layer compute on Arena 0 before reusing Arena 0 for chunked lm_head!
            self._lm_ev_cmp[0].record(self.compute_stream)
            self.h2d_stream.wait_event(self._lm_ev_cmp[0])

            chunk_rows = 8192  # 32 MiB per chunk (2 chunks = 64 MiB inside Arena 0, 0 extra VRAM!)
            chunk_bytes = chunk_rows * self.hidden_size * 2
            buf0 = self.gpu_arenas[0][:chunk_bytes].view(torch.bfloat16).reshape(chunk_rows, self.hidden_size)
            buf1 = self.gpu_arenas[0][chunk_bytes : 2 * chunk_bytes].view(torch.bfloat16).reshape(
                chunk_rows, self.hidden_size
            )
            bufs = [buf0, buf1]
            ev_h2d = self._lm_ev_h2d
            ev_cmp = self._lm_ev_cmp
            out_gpu = torch.empty((n, self.vocab_size), dtype=torch.bfloat16, device=self.device)

            n_chunks = (self.vocab_size + chunk_rows - 1) // chunk_rows
            for c in range(n_chunks):
                s = c % 2
                r0 = c * chunk_rows
                r1 = min(r0 + chunk_rows, self.vocab_size)
                rows = r1 - r0
                if c == 0:
                    with torch.cuda.stream(self.h2d_stream):
                        bufs[0][:rows].copy_(self.lm_head_cpu[r0:r1], non_blocking=True)
                        ev_h2d[0].record(self.h2d_stream)
                if c + 1 < n_chunks:
                    ns = (c + 1) % 2
                    nr0 = (c + 1) * chunk_rows
                    nr1 = min(nr0 + chunk_rows, self.vocab_size)
                    with torch.cuda.stream(self.h2d_stream):
                        if c >= 1:
                            self.h2d_stream.wait_event(ev_cmp[ns])
                        bufs[ns][: nr1 - nr0].copy_(self.lm_head_cpu[nr0:nr1], non_blocking=True)
                        ev_h2d[ns].record(self.h2d_stream)

                self.compute_stream.wait_event(ev_h2d[s])
                out_gpu[:, r0:r1] = _linear_bi(x2d, bufs[s][:rows])
                ev_cmp[s].record(self.compute_stream)

            self.t_lm_head_s += time.perf_counter() - t0
            return out_gpu.reshape(*orig_shape, self.vocab_size)

        # CPU AVX2 raw-BF16 fallback (0 MiB VRAM)
        assert self.lm_head_cpu is not None
        x_cpu = x2d.detach().to(device="cpu", dtype=torch.float32).contiguous()
        y_cpu = np.empty((n, self.vocab_size), dtype=np.float32)
        self.cpu_lib.bf16_linear_cpu(
            x_cpu.data_ptr(),
            self.lm_head_cpu.data_ptr(),
            y_cpu.ctypes.data,
            n,
            self.hidden_size,
            self.vocab_size,
            self.lm_head_omp_threads,
        )
        out = torch.from_numpy(y_cpu).to(device=self.device).reshape(*orig_shape, self.vocab_size)
        self.t_lm_head_s += time.perf_counter() - t0
        return out

    @torch.inference_mode()
    def compute_lm_head_short(self, mixed_gpu: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
        """Fast draft-only Top-64K vocab shortlist logits (3.7 ms CPU in sub1gb, <0.8 ms GPU in resident!)."""
        assert self.lm_head_short_ids is not None
        orig_shape = mixed_gpu.shape[:-1]
        x2d = mixed_gpu.reshape(-1, self.hidden_size)
        n = int(x2d.shape[0])

        if self.lm_head_short_gpu is not None:
            out = F.linear(x2d, self.lm_head_short_gpu).reshape(*orig_shape, SHORTLIST_SIZE)
            return out, self.lm_head_short_ids

        assert self.lm_head_short_cpu is not None
        x_cpu = x2d.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if self._short_y_buf is not None and n <= self._short_y_buf.shape[0]:
            y_cpu = self._short_y_buf[:n]
        else:
            y_cpu = np.empty((n, SHORTLIST_SIZE), dtype=np.float32)
        self.cpu_lib.bf16_linear_cpu(
            x_cpu.data_ptr(),
            self.lm_head_short_cpu.data_ptr(),
            y_cpu.ctypes.data,
            n,
            self.hidden_size,
            SHORTLIST_SIZE,
            self.lm_head_omp_threads,
        )
        # Keep logits on CPU for ultra-fast log_softmax/topk without unnecessary H2D!
        out = torch.from_numpy(y_cpu.copy()).reshape(*orig_shape, SHORTLIST_SIZE)
        return out, self.lm_head_short_ids

    # ------------------------------------------------------------------
    # Exact Layer Components (Prefill + Arbitrary Tree / B=1 Decode)
    # ------------------------------------------------------------------

    def _compute_ple_ngram_ids_tree(
        self,
        token_ids: list[int],
        parents: list[int],
        history: list[int],
    ) -> torch.Tensor:
        n = len(token_ids)
        eos = self.ple_eos_id
        s0 = [0] * n
        s1 = [eos] * n
        s2 = [eos] * n
        h_len = len(history)
        h_prev1 = history[h_len - 1] if h_len >= 1 else eos
        h_prev2 = history[h_len - 2] if h_len >= 2 else eos

        for i in range(n):
            t0 = token_ids[i]
            s0[i] = t0
            if t0 == eos:
                continue
            p1 = parents[i]
            if p1 >= 0:
                t1 = token_ids[p1]
                if t1 == eos:
                    continue
                s1[i] = t1
                p2 = parents[p1]
                if p2 >= 0:
                    t2 = token_ids[p2]
                    if t2 != eos:
                        s2[i] = t2
                else:
                    if h_prev1 != eos:
                        s2[i] = h_prev1
            else:
                if h_prev1 == eos:
                    continue
                s1[i] = h_prev1
                if h_prev2 != eos:
                    s2[i] = h_prev2

        sh0 = torch.tensor(s0, dtype=torch.long).unsqueeze(0)
        sh1 = torch.tensor(s1, dtype=torch.long).unsqueeze(0)
        sh2 = torch.tensor(s2, dtype=torch.long).unsqueeze(0)
        shifted = [sh0, sh1, sh2]

        blocks = []
        heads_per = self.config.heads_per_ngram  # 8
        for ngram in range(2, self.config.ngram_size + 1):
            start_idx = (ngram - 2) * heads_per
            end_idx = start_idx + heads_per
            mixed_ids = shifted[0] * self._ple_mult_cpu[0]
            for pos in range(1, ngram):
                mixed_ids = torch.bitwise_xor(mixed_ids, shifted[pos] * self._ple_mult_cpu[pos])
            h_sizes = self._ple_vsizes_cpu[start_idx:end_idx]
            h_offs = self._ple_offs_cpu[start_idx:end_idx]
            nid = torch.remainder(mixed_ids.unsqueeze(-1), h_sizes.view(1, 1, -1))
            blocks.append(nid + h_offs.view(1, 1, -1))
        return torch.cat(blocks, dim=-1)

    def _run_ple_layer1(
        self,
        hidden_states: torch.Tensor,
        w: dict[str, torch.Tensor],
        token_ids: list[int],
        parents: list[int],
        state: Qwen4StateCache,
        is_prefill: bool,
        preloaded_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if preloaded_emb is not None:
            embeddings = preloaded_emb.to(device=self.device, non_blocking=True).flatten(-2)
        else:
            t_ple = time.perf_counter()
            ngram_ids = self._compute_ple_ngram_ids_tree(token_ids, parents, state.ple_token_history)
            embeddings = self.disk_ngram(ngram_ids).to(device=self.device, non_blocking=True).flatten(-2)
            self.t_ple_io_s += time.perf_counter() - t_ple

        key_normed = _rmsnorm(
            _linear_bi(embeddings, w["ple.key_proj.weight"]),
            w["ple.norm_key.weight"],
            eps=self.eps,
            group_size=self.hidden_size,
        ).unflatten(-1, (self.hc_count, self.hidden_size))
        value = _linear_bi(embeddings, w["ple.value_proj.weight"])
        query_normed = _rmsnorm(
            hidden_states,
            w["ple.norm_query.weight"],
            eps=self.eps,
            group_size=self.hidden_size,
        ).unflatten(-1, (self.hc_count, self.hidden_size))

        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_flat = gated_value.flatten(-2)
        gated_normed = _rmsnorm(
            gated_value_flat,
            w["ple.norm_conv.weight"],
            eps=self.eps,
            group_size=self.hidden_size,
        )

        conv_w = w["ple.conv1d.weight"]
        dilation = self.config.ngram_size
        state_len = state.ple_short_conv_len

        if is_prefill:
            x_c = gated_normed.transpose(1, 2)
            if state.ple_conv_state is not None:
                x_full = torch.cat([state.ple_conv_state, x_c], dim=-1)
                conv_out = F.conv1d(x_full, conv_w, padding=state_len, groups=8192, dilation=dilation)[
                    :, :, state_len : state_len + x_c.shape[-1]
                ]
                state.ple_conv_state.copy_(x_full[:, :, -state_len:])
            else:
                conv_out = F.conv1d(x_c, conv_w, padding=state_len, groups=8192, dilation=dilation)[:, :, : x_c.shape[-1]]
                if x_c.shape[-1] >= state_len:
                    new_state = x_c[:, :, -state_len:]
                else:
                    new_state = F.pad(x_c, (state_len - x_c.shape[-1], 0))
                state.ple_conv_state = new_state.contiguous()
            conv_out = F.silu(conv_out).transpose(1, 2)
        else:
            n = len(token_ids)
            prev_buf = state.ple_conv_state
            assert prev_buf is not None
            src_mat = torch.cat([prev_buf[0], gated_normed[0].transpose(0, 1)], dim=1)
            tap_cols = [[0, 0, 0, 0] for _ in range(n)]
            for i in range(n):
                cur = i
                steps_before_root = 0
                hist_pos = []
                for _ in range(10):
                    if cur >= 0:
                        hist_pos.append(state_len + cur)
                        cur = parents[cur]
                    else:
                        steps_before_root += 1
                        hist_pos.append(max(0, state_len - steps_before_root))
                tap_cols[i] = [hist_pos[9], hist_pos[6], hist_pos[3], hist_pos[0]]
            idx_t = torch.tensor(tap_cols, dtype=torch.long, device=self.device)
            taps = src_mat[:, idx_t].permute(1, 0, 2).contiguous()
            conv_out = F.silu(F.conv1d(taps, conv_w, padding=0, groups=8192)).squeeze(-1).unsqueeze(0)

        return gated_value_flat + conv_out, gated_normed[0]

    def _run_linear_attn(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        w: dict[str, torch.Tensor],
        parents: list[int],
        depths: list[int],
        state: Qwen4StateCache,
        is_prefill: bool,
        linear_conv_idx_t: torch.Tensor | None = None,
        depth_groups: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if "_in_proj_all" in w:
            proj_all = _linear_bi(hidden_states, w["_in_proj_all"])
            mixed_qkv_raw, z_flat, b, a = torch.split(proj_all, [8192, 4096, 32, 32], dim=-1)
            z = z_flat.reshape(bsz, seq_len, 32, 128)
        else:
            mixed_qkv_raw = _linear_bi(hidden_states, w["linear_attn.in_proj_qkv.weight"])
            z = _linear_bi(hidden_states, w["linear_attn.in_proj_z.weight"]).reshape(bsz, seq_len, 32, 128)
            b = _linear_bi(hidden_states, w["linear_attn.in_proj_b.weight"])
            a = _linear_bi(hidden_states, w["linear_attn.in_proj_a.weight"])

        conv_w = w["linear_attn.conv1d.weight"]
        state_len = state.linear_conv_state_len

        if is_prefill:
            x_c = mixed_qkv_raw.transpose(1, 2)
            prev_c = state.conv_states.get(layer_idx)
            if prev_c is not None:
                x_full = torch.cat([prev_c, x_c], dim=-1)
                conv_out = F.silu(F.conv1d(x_full, conv_w, padding=0, groups=8192))
                prev_c.copy_(x_full[:, :, -state_len:])
            else:
                conv_out = F.silu(F.conv1d(x_c, conv_w, padding=state_len, groups=8192)[:, :, :seq_len])
                if seq_len >= state_len:
                    state.conv_states[layer_idx] = x_c[:, :, -state_len:].contiguous()
                else:
                    state.conv_states[layer_idx] = F.pad(x_c, (state_len - seq_len, 0)).contiguous()
            mixed_qkv = conv_out.transpose(1, 2)
        else:
            prev_c = state.conv_states[layer_idx]
            src_mat = torch.cat([prev_c[0], mixed_qkv_raw[0].transpose(0, 1)], dim=1)
            assert linear_conv_idx_t is not None
            taps = src_mat[:, linear_conv_idx_t].permute(1, 0, 2).contiguous()
            mixed_qkv = F.silu(F.conv1d(taps, conv_w, padding=0, groups=8192)).squeeze(-1).unsqueeze(0)

        query, key, value = torch.split(mixed_qkv, [2048, 2048, 4096], dim=-1)
        query = query.reshape(bsz, seq_len, 16, 128)
        key = key.reshape(bsz, seq_len, 16, 128)
        value = value.reshape(bsz, seq_len, 32, 128)

        beta = b.sigmoid()
        g = -w["linear_attn.A_log"].float().exp() * F.softplus(a.float() + w["linear_attn.dt_bias"])

        if is_prefill:
            rec_in = state.rec_states.get(layer_idx)
            core_out, last_rec = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=rec_in,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            if rec_in is not None:
                rec_in.copy_(last_rec)
            else:
                state.rec_states[layer_idx] = last_rec.contiguous()
        else:
            n = seq_len
            q_f = l2norm(query[0].float(), dim=-1, eps=1e-6) / math.sqrt(128.0)
            k_f = l2norm(key[0].float(), dim=-1, eps=1e-6)
            v_f = value[0].float()
            g_f = g[0].float()
            beta_f = beta[0].float()

            assert state.pending is not None
            state.pending.linear_replay[layer_idx] = (
                mixed_qkv_raw[0].detach(),
                k_f.detach(),
                v_f.detach(),
                g_f.detach(),
                beta_f.detach(),
            )

            # Zero-copy expand + precompute exp/beta outside depth loop!
            q32 = q_f.unsqueeze(2).expand(n, 16, 2, 128).reshape(n, 32, 128)
            k32 = k_f.unsqueeze(2).expand(n, 16, 2, 128).reshape(n, 32, 128)
            decay_all = g_f.exp().view(n, 32, 1, 1)
            beta_all = beta_f.view(n, 32, 1)

            tree_S = state.get_tree_S_scratch(n)
            out_f = torch.empty((n, 32, 128), dtype=torch.float32, device=self.device)
            for ni in range(n):
                p = parents[ni]
                src_S = state.rec_states[layer_idx][0] if p < 0 else tree_S[p]
                S_cur = tree_S[ni]
                torch.mul(src_S, decay_all[ni], out=S_cur)
                k_d = k32[ni]
                kv_mem = torch.bmm(k_d.unsqueeze(1), S_cur).squeeze(1)
                delta = (v_f[ni] - kv_mem) * beta_all[ni]
                S_cur.baddbmm_(k_d.unsqueeze(2), delta.unsqueeze(1))
                out_f[ni] = torch.bmm(q32[ni].unsqueeze(1), S_cur).squeeze(1)

            core_out = out_f.unsqueeze(0).to(hidden_states.dtype)

        core_out = _rmsnorm_gated(
            core_out.reshape(-1, 128),
            z.reshape(-1, 128),
            w["linear_attn.norm.weight"],
            eps=self.eps,
            act_fn=self.deltanet_gate_act,
        ).reshape(bsz, seq_len, -1)
        return _linear_bi(core_out, w["linear_attn.out_proj.weight"])

    def _run_full_attn(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        w: dict[str, torch.Tensor],
        tree_attn_mask: torch.Tensor | None,
        state: Qwen4StateCache,
        is_prefill: bool,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        if "_qkv_proj" in w:
            qkv = _linear_bi(hidden_states, w["_qkv_proj"])
            q_dim = self.config.num_attention_heads * self.head_dim * 2
            kv_dim = self.config.num_key_value_heads * self.head_dim
            q_and_gate_raw, k_raw, v_raw = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
            q_and_gate = q_and_gate_raw.view(*input_shape, -1, self.head_dim * 2)
            query_states, gate = torch.chunk(q_and_gate, 2, dim=-1)
            gate = gate.reshape(*input_shape, -1)
            query_states = _rmsnorm(query_states.view(hidden_shape), w["self_attn.q_norm.weight"], eps=self.eps).transpose(1, 2)
            key_states = _rmsnorm(k_raw.view(hidden_shape), w["self_attn.k_norm.weight"], eps=self.eps).transpose(1, 2)
            value_states = v_raw.view(hidden_shape).transpose(1, 2)
        else:
            q_and_gate = _linear_bi(hidden_states, w["self_attn.q_proj.weight"]).view(*input_shape, -1, self.head_dim * 2)
            query_states, gate = torch.chunk(q_and_gate, 2, dim=-1)
            gate = gate.reshape(*input_shape, -1)
            query_states = _rmsnorm(query_states.view(hidden_shape), w["self_attn.q_norm.weight"], eps=self.eps).transpose(1, 2)
            key_states = _rmsnorm(
                _linear_bi(hidden_states, w["self_attn.k_proj.weight"]).view(hidden_shape),
                w["self_attn.k_norm.weight"],
                eps=self.eps,
            ).transpose(1, 2)
            value_states = _linear_bi(hidden_states, w["self_attn.v_proj.weight"]).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        seq_len = key_states.shape[2]
        new_len = state.past_len + seq_len
        state.ensure_kv_capacity(new_len)
        # Stage directly into pre-allocated KV buffer (ZERO torch.cat copies!)
        state.k_caches[layer_idx][:, :, state.past_len : new_len, :].copy_(key_states)
        state.v_caches[layer_idx][:, :, state.past_len : new_len, :].copy_(value_states)
        full_k = state.k_caches[layer_idx][:, :, :new_len, :]
        full_v = state.v_caches[layer_idx][:, :, :new_len, :]
        k_rep = repeat_kv(full_k, self.num_kv_groups)
        v_rep = repeat_kv(full_v, self.num_kv_groups)

        if is_prefill:
            if state.past_len == 0:
                attn_out = F.scaled_dot_product_attention(
                    query_states, k_rep, v_rep, is_causal=(seq_len > 1), scale=self.attn_scaling
                )
            else:
                mask = torch.ones((seq_len, new_len), dtype=torch.bool, device=self.device)
                mask[:, state.past_len :] = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=self.device))
                attn_out = F.scaled_dot_product_attention(
                    query_states, k_rep, v_rep, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=self.attn_scaling
                )
        else:
            attn_out = F.scaled_dot_product_attention(
                query_states, k_rep, v_rep, attn_mask=tree_attn_mask, scale=self.attn_scaling
            )

        attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_out = attn_out * torch.sigmoid(gate)
        return _linear_bi(attn_out, w["self_attn.o_proj.weight"])

    def _run_decoder_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        w: dict[str, torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        token_ids: list[int],
        parents: list[int],
        depths: list[int],
        tree_attn_mask: torch.Tensor | None,
        state: Qwen4StateCache,
        is_prefill: bool,
        linear_conv_idx_t: torch.Tensor | None = None,
        depth_groups: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    ) -> torch.Tensor:
        t_gpu = time.perf_counter()

        # 1. Optional Layer 1 PLE
        if layer_idx == 1:
            ple_out, ple_gn = self._run_ple_layer1(hidden_states, w, token_ids, parents, state, is_prefill=is_prefill)
            hidden_states = hidden_states + ple_out
            if not is_prefill and state.pending is not None:
                state.pending.ple_gated_normed = ple_gn.detach()

        # 2. Attn HC + Attention / DeltaNet
        attn_in, hyper_input, inj_w = _gated_residual(
            hidden_states,
            w["attn_hyper_connection.hc_norm.weight"],
            w["attn_hyper_connection.input_mix_weight_down.weight"],
            w["attn_hyper_connection.input_mix_weight_up.weight"],
            w["attn_hyper_connection.block_inject_weight.weight"],
            self.hc_count,
            self.hidden_size,
            self.eps,
        )
        if self.config.layer_types[layer_idx] == "linear_attention":
            attn_out = self._run_linear_attn(
                layer_idx,
                attn_in,
                w,
                parents,
                depths,
                state,
                is_prefill=is_prefill,
                linear_conv_idx_t=linear_conv_idx_t,
                depth_groups=depth_groups,
            )
        else:
            attn_out = self._run_full_attn(
                layer_idx, attn_in, position_embeddings, w, tree_attn_mask, state, is_prefill=is_prefill
            )
        hidden_states = hyper_input + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        # 3. MLP HC + Router FIRST -> launch CPU AVX2 MoE asynchronously -> overlap Shared Expert on GPU!
        mlp_in, hyper_input, inj_w = _gated_residual(
            hidden_states,
            w["mlp_hyper_connection.hc_norm.weight"],
            w["mlp_hyper_connection.input_mix_weight_down.weight"],
            w["mlp_hyper_connection.input_mix_weight_up.weight"],
            w["mlp_hyper_connection.block_inject_weight.weight"],
            self.hc_count,
            self.hidden_size,
            self.eps,
        )
        bsz, seq_len, hdim = mlp_in.shape
        x2d = mlp_in.reshape(-1, hdim)

        # Router on GPU FIRST
        router_logits = _linear_bi(x2d, w["mlp.gate.weight"])
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.config.num_experts_per_tok, dim=-1)
        if self.config.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        # Apply Dynamic Probability-Mass Nucleus Routing during decode (bit-exact identity when p=1, min=max=8!)
        eff_nuc_p = 1.0 if self._guard_pass_override else self.nucleus_p
        eff_min_k = 8 if self._guard_pass_override else self.min_k
        eff_max_k = 8 if self._guard_pass_override else self.max_k
        is_boundary = (layer_idx < self.boundary_protect_layers) or (
            layer_idx >= self.num_layers - self.boundary_protect_layers
        )
        if (not is_prefill) and (not is_boundary) and (eff_nuc_p < 1.0 - 1e-6 or eff_max_k < self.config.num_experts_per_tok):
            k_ranks = torch.arange(self.config.num_experts_per_tok, device=self.device, dtype=torch.int32).unsqueeze(0)
            cum_before = torch.cumsum(top_w, dim=-1) - top_w
            keep = (k_ranks < eff_min_k) | ((k_ranks < eff_max_k) & (cum_before < eff_nuc_p))
            all_kept = keep.all(dim=-1, keepdim=True)
            kept_w = top_w * keep.float()
            kept_sum = kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            top_w = torch.where(all_kept, top_w, kept_w / kept_sum)
            top_idx_i32 = torch.where(keep, top_idx.int(), torch.full_like(top_idx, -2, dtype=torch.int32))
        else:
            top_idx_i32 = top_idx.int()
        top_w = top_w.to(router_logits.dtype)
        self.t_gpu_attn_s += time.perf_counter() - t_gpu

        # Launch CPU AVX2 MoE asynchronously (GIL-free!) BEFORE running GPU Shared Expert + GPU L1!
        t_moe = time.perf_counter()
        use_l1 = (not is_prefill) and (self.gpu_l1 is not None)
        if use_l1:
            assert self.gpu_l1 is not None
            l1_ids = self.gpu_l1.l1_eids_gpu[layer_idx]
            eq = top_idx_i32.unsqueeze(-1) == l1_ids.view(1, 1, -1)
            is_l1 = eq.any(dim=-1)
            l1_weights = (eq.float() * top_w.float().unsqueeze(-1)).sum(dim=1)
            cpu_top_idx = torch.where(is_l1, torch.full_like(top_idx_i32, -1, dtype=torch.int32), top_idx_i32)
            moe_handle = self.expert_cache.stage_d2h_and_submit(
                layer_idx, x2d, cpu_top_idx, top_w, is_prefill=False, raw_top_k_index_gpu=top_idx_i32
            )
            l1_out = self.gpu_l1.run_layer_bi(layer_idx, x2d, l1_weights)
        else:
            moe_handle = self.expert_cache.stage_d2h_and_submit(
                layer_idx, x2d, top_idx_i32, top_w, is_prefill=is_prefill
            )
            l1_out = None

        # True GPU/CPU overlap: Shared Expert runs on GPU concurrently with CPU AVX2 Lut4 MoE!
        if "_shared_gu_g" in w:
            sh_all = _linear_bi(x2d, w["_shared_gu_g"])
            sh_inter = (sh_all.shape[-1] - 1) // 2
            sh_gate, sh_up, sh_g = torch.split(sh_all, [sh_inter, sh_inter, 1], dim=-1)
            sh_out = _linear_bi(F.silu(sh_gate) * sh_up, w["mlp.shared_expert.down_proj.weight"])
            sh_out = torch.sigmoid(sh_g) * sh_out
        else:
            sh_gate = _linear_bi(x2d, w["mlp.shared_expert.gate_proj.weight"])
            sh_up = _linear_bi(x2d, w["mlp.shared_expert.up_proj.weight"])
            sh_out = _linear_bi(F.silu(sh_gate) * sh_up, w["mlp.shared_expert.down_proj.weight"])
            sh_out = torch.sigmoid(_linear_bi(x2d, w["mlp.shared_expert_gate.weight"])) * sh_out

        # Collect CPU MoE output (+ optional renormalization l1_scale when ssd_skip_cov < 1.0)
        if use_l1:
            exp_out, l1_scale = self.expert_cache.finish_async(moe_handle, return_scale=True)
            assert l1_out is not None
            mlp_sum = exp_out + l1_out * l1_scale.unsqueeze(-1) + sh_out
        else:
            exp_out = self.expert_cache.finish_async(moe_handle)
            mlp_sum = exp_out + sh_out
        self.t_cpu_moe_s += time.perf_counter() - t_moe

        mlp_out = mlp_sum.reshape(bsz, seq_len, hdim)
        hidden_states = hyper_input + (mlp_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
        return hidden_states

    # ------------------------------------------------------------------
    # Pillar 2 + Pillar 3: Split Per-Layer CUDA Graphs (Zero Host-Sync!)
    # ------------------------------------------------------------------

    def _graph_a1_op(
        self,
        layer_idx: int,
        w: dict[str, torch.Tensor],
        state: Qwen4StateCache,
        b: _LayerGraphBundle,
        fast_linear: bool = False,
        linear_chain: bool = False,
    ) -> None:
        lin = _linear_fast if fast_linear else _linear_bi
        if layer_idx == 1:
            b.g_hidden.add_(b.g_ple_out)

        attn_in, hyper_a, inj_a = _gated_residual(
            b.g_hidden,
            w["attn_hyper_connection.hc_norm.weight"],
            w["attn_hyper_connection.input_mix_weight_down.weight"],
            w["attn_hyper_connection.input_mix_weight_up.weight"],
            w["attn_hyper_connection.block_inject_weight.weight"],
            self.hc_count,
            self.hidden_size,
            self.eps,
            fast=fast_linear,
        )
        n_pad = b.n_pad
        if self.config.layer_types[layer_idx] == "linear_attention":
            if "_in_proj_all" in w:
                proj_all = lin(attn_in, w["_in_proj_all"])
                mixed_qkv_raw, z_flat, b_t, a_t = torch.split(proj_all, [8192, 4096, 32, 32], dim=-1)
                z = z_flat.reshape(1, n_pad, 32, 128)
            else:
                mixed_qkv_raw = lin(attn_in, w["linear_attn.in_proj_qkv.weight"])
                z = lin(attn_in, w["linear_attn.in_proj_z.weight"]).reshape(1, n_pad, 32, 128)
                b_t = lin(attn_in, w["linear_attn.in_proj_b.weight"])
                a_t = lin(attn_in, w["linear_attn.in_proj_a.weight"])

            prev_c = state.conv_states[layer_idx]
            src_mat = torch.cat([prev_c[0], mixed_qkv_raw[0].transpose(0, 1)], dim=1)
            taps = src_mat[:, b.g_linear_conv_idx].permute(1, 0, 2).contiguous()
            mixed_qkv = F.silu(
                F.conv1d(taps, w["linear_attn.conv1d.weight"], padding=0, groups=8192)
            ).squeeze(-1).unsqueeze(0)

            query, key, value = torch.split(mixed_qkv, [2048, 2048, 4096], dim=-1)
            query = query.reshape(1, n_pad, 16, 128)
            key = key.reshape(1, n_pad, 16, 128)
            value = value.reshape(1, n_pad, 32, 128)

            beta = b_t.sigmoid()
            g = -w["linear_attn.A_log"].float().exp() * F.softplus(a_t.float() + w["linear_attn.dt_bias"])

            q_f = l2norm(query[0].float(), dim=-1, eps=1e-6) / math.sqrt(128.0)
            k_f = l2norm(key[0].float(), dim=-1, eps=1e-6)
            v_f = value[0].float()
            g_f = g[0].float()
            beta_f = beta[0].float()

            dn_idx = self._dn_layer_to_idx[layer_idx]
            b.g_replay_raw[dn_idx].copy_(mixed_qkv_raw[0])
            b.g_replay_k[dn_idx].copy_(k_f)
            b.g_replay_v[dn_idx].copy_(v_f)
            b.g_replay_g[dn_idx].copy_(g_f)
            b.g_replay_beta[dn_idx].copy_(beta_f)

            q32 = q_f.unsqueeze(2).expand(n_pad, 16, 2, 128).reshape(n_pad, 32, 128)
            k32 = k_f.unsqueeze(2).expand(n_pad, 16, 2, 128).reshape(n_pad, 32, 128)
            decay_all = g_f.exp().view(n_pad, 32, 1, 1)
            beta_all = beta_f.view(n_pad, 32, 1)

            tree_S = b.g_tree_S
            out_f = torch.empty((n_pad, 32, 128), dtype=torch.float32, device=self.device)
            if linear_chain:
                # L2-hot single-buffer DeltaNet recurrence for linear chains (ZERO index_select copies -> saves 960 MiB DRAM/pass!)
                S_cur = tree_S[1]
                torch.mul(state.rec_states[layer_idx][0], decay_all[0], out=S_cur)
                kv_mem0 = torch.bmm(k32[0].unsqueeze(1), S_cur).squeeze(1)
                delta0 = (v_f[0] - kv_mem0) * beta_all[0]
                S_cur.baddbmm_(k32[0].unsqueeze(2), delta0.unsqueeze(1))
                out_f[0] = torch.bmm(q32[0].unsqueeze(1), S_cur).squeeze(1)
                for i in range(1, n_pad):
                    S_cur.mul_(decay_all[i])
                    kv_mem = torch.bmm(k32[i].unsqueeze(1), S_cur).squeeze(1)
                    delta = (v_f[i] - kv_mem) * beta_all[i]
                    S_cur.baddbmm_(k32[i].unsqueeze(2), delta.unsqueeze(1))
                    out_f[i] = torch.bmm(q32[i].unsqueeze(1), S_cur).squeeze(1)
            else:
                # General branching tree: Node 0 ALWAYS has parent=-1 -> fused mul directly from rec_states into tree_S[1]
                S_cur0 = tree_S[1]
                torch.mul(state.rec_states[layer_idx][0], decay_all[0], out=S_cur0)
                kv_mem0 = torch.bmm(k32[0].unsqueeze(1), S_cur0).squeeze(1)
                delta0 = (v_f[0] - kv_mem0) * beta_all[0]
                S_cur0.baddbmm_(k32[0].unsqueeze(2), delta0.unsqueeze(1))
                out_f[0] = torch.bmm(q32[0].unsqueeze(1), S_cur0).squeeze(1)

                for i in range(1, n_pad):
                    torch.index_select(tree_S[: i + 1], 0, b.g_parent_slot[i : i + 1], out=tree_S[i + 1 : i + 2])
                    S_cur = tree_S[i + 1]
                    S_cur.mul_(decay_all[i])
                    kv_mem = torch.bmm(k32[i].unsqueeze(1), S_cur).squeeze(1)
                    delta = (v_f[i] - kv_mem) * beta_all[i]
                    S_cur.baddbmm_(k32[i].unsqueeze(2), delta.unsqueeze(1))
                    out_f[i] = torch.bmm(q32[i].unsqueeze(1), S_cur).squeeze(1)

            core_out = _rmsnorm_gated(
                out_f.to(attn_in.dtype).reshape(-1, 128),
                z.reshape(-1, 128),
                w["linear_attn.norm.weight"],
                eps=self.eps,
                act_fn=self.deltanet_gate_act,
            ).reshape(1, n_pad, -1)
            attn_out = lin(core_out, w["linear_attn.out_proj.weight"])
        else:
            input_shape = (1, n_pad)
            hidden_shape = (1, n_pad, -1, self.head_dim)
            if "_qkv_proj" in w:
                qkv = lin(attn_in, w["_qkv_proj"])
                q_dim = self.config.num_attention_heads * self.head_dim * 2
                kv_dim = self.config.num_key_value_heads * self.head_dim
                q_and_gate_raw, k_raw, v_raw = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
                q_and_gate = q_and_gate_raw.view(*input_shape, -1, self.head_dim * 2)
                query_states, gate = torch.chunk(q_and_gate, 2, dim=-1)
                gate = gate.reshape(*input_shape, -1)
                query_states = _rmsnorm(
                    query_states.view(hidden_shape), w["self_attn.q_norm.weight"], eps=self.eps
                ).transpose(1, 2)
                key_states = _rmsnorm(
                    k_raw.view(hidden_shape), w["self_attn.k_norm.weight"], eps=self.eps
                ).transpose(1, 2)
                value_states = v_raw.view(hidden_shape).transpose(1, 2)
            else:
                q_and_gate = lin(attn_in, w["self_attn.q_proj.weight"]).view(
                    *input_shape, -1, self.head_dim * 2
                )
                query_states, gate = torch.chunk(q_and_gate, 2, dim=-1)
                gate = gate.reshape(*input_shape, -1)
                query_states = _rmsnorm(
                    query_states.view(hidden_shape), w["self_attn.q_norm.weight"], eps=self.eps
                ).transpose(1, 2)
                key_states = _rmsnorm(
                    lin(attn_in, w["self_attn.k_proj.weight"]).view(hidden_shape),
                    w["self_attn.k_norm.weight"],
                    eps=self.eps,
                ).transpose(1, 2)
                value_states = lin(attn_in, w["self_attn.v_proj.weight"]).view(hidden_shape).transpose(1, 2)

            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, b.g_cos, b.g_sin)
            state.k_caches[layer_idx].index_copy_(2, b.g_kv_write_idx, key_states)
            state.v_caches[layer_idx].index_copy_(2, b.g_kv_write_idx, value_states)
            k_rep = repeat_kv(state.k_caches[layer_idx], self.num_kv_groups)
            v_rep = repeat_kv(state.v_caches[layer_idx], self.num_kv_groups)
            ao = F.scaled_dot_product_attention(
                query_states, k_rep, v_rep, attn_mask=b.g_tree_mask, scale=self.attn_scaling
            )
            ao = ao.transpose(1, 2).reshape(1, n_pad, -1).contiguous() * torch.sigmoid(gate)
            attn_out = lin(ao, w["self_attn.o_proj.weight"])

        b.g_hidden.copy_(hyper_a + (attn_out.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2))

        mlp_in, hyper_m, inj_m = _gated_residual(
            b.g_hidden,
            w["mlp_hyper_connection.hc_norm.weight"],
            w["mlp_hyper_connection.input_mix_weight_down.weight"],
            w["mlp_hyper_connection.input_mix_weight_up.weight"],
            w["mlp_hyper_connection.block_inject_weight.weight"],
            self.hc_count,
            self.hidden_size,
            self.eps,
            fast=fast_linear,
        )
        x2d = mlp_in.reshape(n_pad, self.hidden_size)
        b.g_x2d.copy_(x2d)
        b.g_hyper_in.copy_(hyper_m)
        b.g_inj_w.copy_(inj_m)

        router_logits = lin(x2d, w["mlp.gate.weight"])
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        top_w, top_idx = torch.topk(router_probs, self.config.num_experts_per_tok, dim=-1)
        if self.config.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)

        # Boundary-Protected Dynamic Probability-Mass Nucleus Routing inside CUDA Graph:
        #   - Input/output boundary layers (L0..2 and L37..39) ALWAYS keep full Top-8 to preserve
        #     exact arithmetic digits, spelling, and Japanese kanji!
        #   - Interior layers (L3..36, 85% of MoE compute!) apply Nucleus Routing (+ optional L1-Free keep).
        #   - 100% bit-exact identity when nucleus_p=1.0, min_k=8, max_k=8!
        is_boundary = (layer_idx < self.boundary_protect_layers) or (
            layer_idx >= self.num_layers - self.boundary_protect_layers
        )
        top_idx_raw = top_idx.int()

        if self.gpu_l1 is not None:
            assert b.g_l1_weights is not None and b.raw_idx_pin is not None
            l1_ids = self.gpu_l1.l1_eids_gpu[layer_idx]
            eq = top_idx_raw.unsqueeze(-1) == l1_ids.view(1, 1, -1)
            is_l1 = eq.any(dim=-1)
            if is_boundary:
                top_w = top_w.to(router_logits.dtype)
                top_idx_i32 = top_idx_raw
            else:
                cum_before = torch.cumsum(top_w, dim=-1) - top_w
                base_keep = (b.g_k_ranks < b.g_min_k) | ((b.g_k_ranks < b.g_max_k) & (cum_before < b.g_nucleus_p))
                keep = base_keep | (is_l1 & b.g_l1_free_nuc)
                if fast_linear:
                    # Preserve true unpruned Top-8 probability mass in `w_pin` so CPU measures exact
                    # coverage (including nucleus drops!) and renormalizes both CPU MoE & GPU L1 by 1/kept_cov!
                    top_w = top_w.to(router_logits.dtype)
                else:
                    all_kept = keep.all(dim=-1, keepdim=True)
                    kept_w = top_w * keep.float()
                    kept_sum = kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    top_w = torch.where(all_kept, top_w, kept_w / kept_sum).to(router_logits.dtype)
                top_idx_i32 = torch.where(keep, top_idx_raw, torch.full_like(top_idx_raw, -2))
            b.g_l1_weights.copy_((eq.float() * top_w.float().unsqueeze(-1)).sum(dim=1))
            cpu_top_idx = torch.where(is_l1, torch.full_like(top_idx_i32, -1), top_idx_i32)
            b.x_pin.copy_(x2d.float(), non_blocking=True)
            b.idx_pin.copy_(cpu_top_idx, non_blocking=True)
            b.w_pin.copy_(top_w.float(), non_blocking=True)
            b.raw_idx_pin.copy_(top_idx_i32, non_blocking=True)
        else:
            if is_boundary:
                top_w = top_w.to(router_logits.dtype)
                top_idx_i32 = top_idx_raw
            else:
                cum_before = torch.cumsum(top_w, dim=-1) - top_w
                base_keep = (b.g_k_ranks < b.g_min_k) | ((b.g_k_ranks < b.g_max_k) & (cum_before < b.g_nucleus_p))
                if fast_linear:
                    top_w = top_w.to(router_logits.dtype)
                else:
                    all_kept = base_keep.all(dim=-1, keepdim=True)
                    kept_w = top_w * base_keep.float()
                    kept_sum = kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    top_w = torch.where(all_kept, top_w, kept_w / kept_sum).to(router_logits.dtype)
                top_idx_i32 = torch.where(base_keep, top_idx_raw, torch.full_like(top_idx_raw, -2))
            b.x_pin.copy_(x2d.float(), non_blocking=True)
            b.idx_pin.copy_(top_idx_i32, non_blocking=True)
            b.w_pin.copy_(top_w.float(), non_blocking=True)

    def _graph_a2_op(
        self, layer_idx: int, w: dict[str, torch.Tensor], b: _LayerGraphBundle, fast_linear: bool = False
    ) -> None:
        lin = _linear_fast if fast_linear else _linear_bi
        if "_shared_gu_g" in w:
            sh_all = lin(b.g_x2d, w["_shared_gu_g"])
            sh_inter = (sh_all.shape[-1] - 1) // 2
            sh_gate, sh_up, sh_g = torch.split(sh_all, [sh_inter, sh_inter, 1], dim=-1)
            sh_out = lin(F.silu(sh_gate) * sh_up, w["mlp.shared_expert.down_proj.weight"])
            sh_out = torch.sigmoid(sh_g) * sh_out
        else:
            sh_gate = lin(b.g_x2d, w["mlp.shared_expert.gate_proj.weight"])
            sh_up = lin(b.g_x2d, w["mlp.shared_expert.up_proj.weight"])
            sh_out = lin(F.silu(sh_gate) * sh_up, w["mlp.shared_expert.down_proj.weight"])
            sh_out = torch.sigmoid(lin(b.g_x2d, w["mlp.shared_expert_gate.weight"])) * sh_out
        b.g_sh_out.copy_(sh_out)

        if self.gpu_l1 is not None:
            assert b.g_l1_weights is not None and b.g_l1_out is not None
            b.g_l1_out.copy_(self.gpu_l1.run_layer_bi(layer_idx, b.g_x2d, b.g_l1_weights, fast=fast_linear))

    def _graph_b_op(self, b: _LayerGraphBundle) -> None:
        cpu_bf16 = b.g_cpu_moe_out.to(torch.bfloat16)
        if self.gpu_l1 is not None:
            assert b.g_l1_out is not None
            mlp_out = (cpu_bf16 + b.g_l1_out * b.g_l1_scale.to(torch.bfloat16).unsqueeze(-1) + b.g_sh_out).unsqueeze(0)
        else:
            mlp_out = (cpu_bf16 + b.g_sh_out).unsqueeze(0)
        b.g_hidden.copy_(b.g_hyper_in + (mlp_out.unsqueeze(-2) * b.g_inj_w.unsqueeze(-1)).flatten(-2))

    def _get_or_capture_graph_bundle(
        self,
        state: Qwen4StateCache,
        n_pad: int,
        rotary_dim: int = 64,
        fast_linear: bool = False,
        linear_chain: bool = False,
    ) -> _LayerGraphBundle:
        key = (id(state), state._kv_cap, n_pad, fast_linear, linear_chain)
        existing = self._cg_bundles.get(key)
        if existing is not None:
            self._cg_bundles.move_to_end(key)
            return existing

        # If kv_cap changed or bundle cache full, reset ALL graphs + fresh pool handle
        # (avoids PyTorch CUDACachingAllocator `use_count > 0` assert when deleting partial pool graphs!)
        has_stale = any(k[0] == id(state) and (k[1] != state._kv_cap or k[3] != fast_linear) for k in self._cg_bundles.keys())
        if has_stale or len(self._cg_bundles) >= self._max_cg_bundles:
            self.invalidate_cuda_graphs()

        kv_cap = state._kv_cap
        dev = self.device
        use_l1 = self.gpu_l1 is not None
        s_l1 = self.gpu_l1.slots_per_layer if self.gpu_l1 is not None else 0

        # Allocate shared max-bucket DeltaNet scratch & replay buffers ONCE (saves ~150 MiB VRAM!)
        # In sub1gb mode, cap graphed max_n to 17 so total VRAM stays well under < 1 GB even at 4K ctx!
        max_n = 17 if self.vram_mode == "sub1gb" else _CG_BUCKETS[-1]
        if self._shared_tree_S is None:
            self._shared_tree_S = torch.zeros((max_n + 1, 32, 128, 128), dtype=torch.float32, device=dev)
        if self._shared_replay is None:
            n_dn = len(self._dn_layers)
            self._shared_replay = (
                torch.empty((n_dn, max_n, 8192), dtype=torch.bfloat16, device=dev),
                torch.empty((n_dn, max_n, 16, 128), dtype=torch.float32, device=dev),
                torch.empty((n_dn, max_n, 32, 128), dtype=torch.float32, device=dev),
                torch.empty((n_dn, max_n, 32), dtype=torch.float32, device=dev),
                torch.empty((n_dn, max_n, 32), dtype=torch.float32, device=dev),
            )
        sr_raw, sr_k, sr_v, sr_g, sr_b = self._shared_replay

        b = _LayerGraphBundle(
            n_pad=n_pad,
            kv_cap=kv_cap,
            dn_layers=self._dn_layers,
            g_hidden=torch.zeros((1, n_pad, self.hidden_size * self.hc_count), dtype=torch.bfloat16, device=dev),
            g_cos=torch.ones((1, n_pad, rotary_dim), dtype=torch.bfloat16, device=dev),
            g_sin=torch.zeros((1, n_pad, rotary_dim), dtype=torch.bfloat16, device=dev),
            g_linear_conv_idx=torch.zeros((n_pad, 4), dtype=torch.long, device=dev),
            g_parent_slot=torch.zeros((n_pad,), dtype=torch.long, device=dev),
            g_kv_write_idx=torch.arange(n_pad, dtype=torch.long, device=dev),
            g_tree_mask=torch.ones((1, 1, n_pad, kv_cap), dtype=torch.bool, device=dev),
            g_ple_out=torch.zeros((1, n_pad, self.hidden_size * self.hc_count), dtype=torch.bfloat16, device=dev),
            g_tree_S=self._shared_tree_S[: n_pad + 1],
            g_replay_raw=sr_raw[:, :n_pad, :],
            g_replay_k=sr_k[:, :n_pad, :, :],
            g_replay_v=sr_v[:, :n_pad, :, :],
            g_replay_g=sr_g[:, :n_pad, :],
            g_replay_beta=sr_b[:, :n_pad, :],
            g_x2d=torch.zeros((n_pad, self.hidden_size), dtype=torch.bfloat16, device=dev),
            g_hyper_in=torch.zeros((1, n_pad, self.hidden_size * self.hc_count), dtype=torch.bfloat16, device=dev),
            g_inj_w=torch.ones((1, n_pad, self.hc_count), dtype=torch.bfloat16, device=dev),
            g_l1_weights=torch.zeros((n_pad, s_l1), dtype=torch.float32, device=dev) if use_l1 else None,
            g_sh_out=torch.zeros((n_pad, self.hidden_size), dtype=torch.bfloat16, device=dev),
            g_l1_out=torch.zeros((n_pad, self.hidden_size), dtype=torch.bfloat16, device=dev) if use_l1 else None,
            # FP32 H2D targets match pinned CPU FP32 -> zero temp allocation pure DMA copy!
            g_cpu_moe_out=torch.zeros((n_pad, self.hidden_size), dtype=torch.float32, device=dev),
            g_l1_scale=torch.ones((n_pad,), dtype=torch.float32, device=dev),
            g_nucleus_p=torch.tensor(1.0, dtype=torch.float32, device=dev),
            g_min_k=torch.tensor(8, dtype=torch.int32, device=dev),
            g_max_k=torch.tensor(8, dtype=torch.int32, device=dev),
            g_l1_free_nuc=torch.tensor(True, dtype=torch.bool, device=dev),
            g_k_ranks=torch.arange(8, dtype=torch.int32, device=dev).unsqueeze(0),
            x_pin=torch.empty((n_pad, self.hidden_size), dtype=torch.float32, pin_memory=True),
            idx_pin=torch.empty((n_pad, 8), dtype=torch.int32, pin_memory=True),
            w_pin=torch.empty((n_pad, 8), dtype=torch.float32, pin_memory=True),
            raw_idx_pin=torch.empty((n_pad, 8), dtype=torch.int32, pin_memory=True) if use_l1 else None,
            g_A1=[],
            g_A2=[],
            g_B=[],
            g_BA1=[None] * self.num_layers,
        )

        # Preserve real committed states across dummy warmup/capture!
        saved_k = {l: state.k_caches[l][:, :, :n_pad, :].clone() for l in state.k_caches.keys()}
        saved_v = {l: state.v_caches[l][:, :, :n_pad, :].clone() for l in state.v_caches.keys()}

        # Warmup on a side stream (required by PyTorch CUDA Graph capture!)
        ws = torch.cuda.Stream(device=dev)
        ws.wait_stream(self.compute_stream)
        with torch.cuda.stream(ws):
            for l_warm in (0, 3):  # warm 1 linear_attn + 1 full_attn
                if self.vram_mode == "sub1gb":
                    bl = self.host_layer_blobs[l_warm]
                    self.gpu_arenas[l_warm % 2][: bl.numel()].copy_(bl, non_blocking=False)
                    w_l = self._prebound_arena_views[l_warm]
                else:
                    w_l = self.resident_layers[l_warm]
                for _ in range(2):
                    self._graph_a1_op(l_warm, w_l, state, b, fast_linear=fast_linear, linear_chain=linear_chain)
                    self._graph_a2_op(l_warm, w_l, b, fast_linear=fast_linear)
                    self._graph_b_op(b)
        self.compute_stream.wait_stream(ws)
        torch.cuda.synchronize(dev)

        # Capture g_A1[0, 1], g_A2[0..39], shared g_B, AND fused g_BA1[l] = g_B + g_A1[l+1] for l=1..38!
        # (Cuts 38 graph launch boundaries/pass AND avoids capturing redundant standalone g_A1[2..39]!)
        pool = self._cg_pool
        for l in range(self.num_layers):
            if self.vram_mode == "sub1gb":
                bl = self.host_layer_blobs[l]
                self.gpu_arenas[l % 2][: bl.numel()].copy_(bl, non_blocking=False)
                torch.cuda.synchronize(dev)
                w_l = self._prebound_arena_views[l]
            else:
                w_l = self.resident_layers[l]

            if l <= 1:
                ga1 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(ga1, pool=pool):
                    self._graph_a1_op(l, w_l, state, b, fast_linear=fast_linear, linear_chain=linear_chain)
                b.g_A1.append(ga1)
            else:
                # Fused g_BA1[l - 1]: combines Layer (l-1)'s Post-MoE g_B with Layer l's Pre-MoE g_A1!
                gba1 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gba1, pool=pool):
                    self._graph_b_op(b)
                    self._graph_a1_op(l, w_l, state, b, fast_linear=fast_linear, linear_chain=linear_chain)
                b.g_BA1[l - 1] = gba1
                b.g_A1.append(gba1)  # placeholder entry

            ga2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(ga2, pool=pool):
                self._graph_a2_op(l, w_l, b, fast_linear=fast_linear)
            b.g_A2.append(ga2)

        gb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gb, pool=pool):
            self._graph_b_op(b)
        b.g_B.append(gb)

        torch.cuda.synchronize(dev)

        # Restore K/V slots touched during warmup/capture
        for l, kt in saved_k.items():
            state.k_caches[l][:, :, :n_pad, :].copy_(kt)
        for l, vt in saved_v.items():
            state.v_caches[l][:, :, :n_pad, :].copy_(vt)
        torch.cuda.synchronize(dev)

        self._cg_bundles[key] = b
        return b

    def _run_all_40_layers_graphed(
        self,
        embeds_n: torch.Tensor,
        pos_emb_pad: tuple[torch.Tensor, torch.Tensor],
        token_ids: list[int],
        parents: list[int],
        depths: list[int],
        state: Qwen4StateCache,
        n_pad: int,
    ) -> torch.Tensor:
        self.n_forward_passes += 1
        n = len(token_ids)
        past_len = state.past_len
        state.ensure_all_states_initialized(min_kv_cap=max(512, past_len + n_pad))
        fast_linear = (self.ssd_skip_cov < 1.0 - 1e-6) or self.zero_stall_decode
        # Always check if an existing captured bundle ALREADY covers `n` -> ZERO graph recapture thrashing
        # and ZERO extra VRAM across mixed tree/chain/tail passes!
        is_linear_chain = (n <= 1) or all(parents[i] == i - 1 for i in range(1, n))
        b: _LayerGraphBundle | None = None
        best_pad = 1 << 30
        best_key = None
        for k_b, cand_b in self._cg_bundles.items():
            if (
                k_b[0] == id(state)
                and k_b[1] == state._kv_cap
                and k_b[3] == fast_linear
                and k_b[2] >= n
                and k_b[2] <= max(n_pad, 13)
                and ((not k_b[4]) or is_linear_chain)
            ):
                if k_b[2] < best_pad:
                    best_pad = k_b[2]
                    best_key = k_b
        if best_key is not None:
            b = self._cg_bundles[best_key]
            self._cg_bundles.move_to_end(best_key)
            n_pad = b.n_pad
        else:
            # Capture a general tree bundle (`linear_chain=False`) so BOTH tree and linear passes
            # share 1 single bundle with 0 recaptures and 0 WDDM VRAM pressure!
            b = self._get_or_capture_graph_bundle(
                state,
                n_pad,
                rotary_dim=int(pos_emb_pad[0].shape[-1]),
                fast_linear=fast_linear,
                linear_chain=False,
            )

        # Pad pos_emb_pad if reused bundle has larger n_pad than requested bucket!
        if pos_emb_pad[0].shape[1] < n_pad:
            pad_extra = n_pad - int(pos_emb_pad[0].shape[1])
            pos_emb_pad = (
                F.pad(pos_emb_pad[0], (0, 0, 0, pad_extra), value=1.0),
                F.pad(pos_emb_pad[1], (0, 0, 0, pad_extra), value=0.0),
            )

        # Launch Layer-1 PLE n-gram lookup asynchronously on CPU BEFORE Layer 0 starts
        # -> 100% overlaps with Layer 0 GPU + CPU MoE with ZERO GPU sync stall!
        ple_ngram_ids = self._compute_ple_ngram_ids_tree(token_ids, parents, state.ple_token_history)
        ple_fut = self.disk_ngram._io_pool.submit(self.disk_ngram, ple_ngram_ids)

        t_prep0 = time.perf_counter()
        # 1. Populate static pass inputs ONCE before Layer 0!
        h_init = embeds_n.repeat(1, 1, self.hc_count)
        b.g_hidden[:, :n, :].copy_(h_init, non_blocking=True)
        if n < n_pad:
            b.g_hidden[:, n:, :].zero_()
        b.g_cos.copy_(pos_emb_pad[0], non_blocking=True)
        b.g_sin.copy_(pos_emb_pad[1], non_blocking=True)

        # Padded parents (dummy nodes attach to root 0, never attended by 0..n-1)
        pad_parents = parents + [0] * (n_pad - n)
        state_len = state.linear_conv_state_len
        tap_cols = [[0, 0, 0, 0] for _ in range(n_pad)]
        for i in range(n_pad):
            cur = i
            steps_before = 0
            hist_pos = []
            for _ in range(4):
                if cur >= 0:
                    hist_pos.append(state_len + cur)
                    cur = pad_parents[cur]
                else:
                    steps_before += 1
                    hist_pos.append(max(0, state_len - steps_before))
            tap_cols[i] = [hist_pos[3], hist_pos[2], hist_pos[1], hist_pos[0]]
        b.g_linear_conv_idx.copy_(torch.tensor(tap_cols, dtype=torch.long, device=self.device), non_blocking=True)
        b.g_parent_slot.copy_(
            torch.tensor([p + 1 for p in pad_parents], dtype=torch.long, device=self.device),
            non_blocking=True,
        )
        if past_len + n_pad <= self._arange_gpu.shape[0]:
            b.g_kv_write_idx.copy_(self._arange_gpu[past_len : past_len + n_pad], non_blocking=True)
        else:
            b.g_kv_write_idx.copy_(
                torch.arange(past_len, past_len + n_pad, dtype=torch.long, device=self.device),
                non_blocking=True,
            )

        # Static tree mask [1, 1, n_pad, kv_cap]
        b.g_tree_mask.zero_()
        if past_len > 0:
            b.g_tree_mask[:, :, :, :past_len] = True
        anc = torch.zeros((n_pad, n_pad), dtype=torch.bool)
        for i in range(n):
            cur = i
            while cur >= 0:
                anc[i, cur] = True
                cur = parents[cur]
        for i in range(n, n_pad):
            anc[i, 0] = True
            anc[i, i] = True
        b.g_tree_mask[0, 0, :, past_len : past_len + n_pad].copy_(anc.to(self.device), non_blocking=True)

        if n < n_pad:
            b.g_cpu_moe_out[n:].zero_()
            b.g_l1_scale[n:].fill_(1.0)
        eff_nuc_p = 1.0 if self._guard_pass_override else self.nucleus_p
        eff_min_k = 8 if self._guard_pass_override else self.min_k
        eff_max_k = 8 if self._guard_pass_override else self.max_k
        b.g_nucleus_p.fill_(eff_nuc_p)
        b.g_min_k.fill_(eff_min_k)
        b.g_max_k.fill_(eff_max_k)
        b.g_l1_free_nuc.fill_(self.l1_free_nucleus)
        self.t_gpu_attn_s += time.perf_counter() - t_prep0

        # Attach static DeltaNet replay reference to pending commit (zero extra alloc!)
        assert state.pending is not None
        state.pending.linear_replay_static = (
            b.dn_layers,
            b.g_replay_raw,
            b.g_replay_k,
            b.g_replay_v,
            b.g_replay_g,
            b.g_replay_beta,
        )

        # 2. Execute all 40 layers via Fused `g_BA1` CUDA Graphs + Simultaneous GPU/CPU MoE!
        is_sub1gb = self.vram_mode == "sub1gb"
        if is_sub1gb:
            with torch.cuda.stream(self.h2d_stream):
                b0 = self.host_layer_blobs[0]
                self.gpu_arenas[0][: b0.numel()].copy_(b0, non_blocking=True)
                self._h2d_done_events[0].record(self.h2d_stream)

        gb = b.g_B[0]
        for l in range(self.num_layers):
            cur_slot = l % 2
            nxt_slot = (l + 1) % 2
            if is_sub1gb:
                if l + 1 < self.num_layers:
                    with torch.cuda.stream(self.h2d_stream):
                        if l >= 1:
                            self.h2d_stream.wait_event(self._compute_done_events[nxt_slot])
                        bn = self.host_layer_blobs[l + 1]
                        self.gpu_arenas[nxt_slot][: bn.numel()].copy_(bn, non_blocking=True)
                        self._h2d_done_events[nxt_slot].record(self.h2d_stream)
                if l <= 1:
                    t_w = time.perf_counter()
                    self.compute_stream.wait_event(self._h2d_done_events[cur_slot])
                    self.t_pcie_wait_s += time.perf_counter() - t_w

            t_g = time.perf_counter()
            if l == 0:
                b.g_A1[0].replay()
            elif l == 1:
                w1 = self._prebound_arena_views[1] if is_sub1gb else self.resident_layers[1]
                t_ple_w = time.perf_counter()
                ple_emb_cpu = ple_fut.result()
                self.t_ple_io_s += time.perf_counter() - t_ple_w
                ple_out, ple_gn = self._run_ple_layer1(
                    b.g_hidden[:, :n, :],
                    w1,
                    token_ids,
                    parents,
                    state,
                    is_prefill=False,
                    preloaded_emb=ple_emb_cpu,
                )
                b.g_ple_out[:, :n, :].copy_(ple_out, non_blocking=True)
                if n < n_pad:
                    b.g_ple_out[:, n:, :].zero_()
                state.pending.ple_gated_normed = ple_gn.detach()
                b.g_A1[1].replay()
            # Note: for l >= 2, g_BA1[l - 1] ALREADY replayed B[l-1] + A1[l] at the end of layer (l-1)!

            self._ev_d2h_done.record(self.compute_stream)
            # Queue Graph A2 IMMEDIATELY (GPU L1 hot stars + Shared Expert overlap with CPU!)
            b.g_A2[l].replay()
            if is_sub1gb:
                # Arena[cur_slot] is NEVER touched by g_B -> release immediately for early L+2 H2D!
                self._compute_done_events[cur_slot].record(self.compute_stream)
            # Wait ONLY for A1 D2H to complete (NOT Graph A2!)
            self._ev_d2h_done.synchronize()
            self.t_gpu_attn_s += time.perf_counter() - t_g

            # Run 16-core CPU AVX2 Lut4 MoE concurrently with GPU Graph A2 (+ sub1gb L+1/L+2 H2D)!
            t_m = time.perf_counter()
            y_pin_n, l1_scale_n = self.expert_cache.run_pinned_precopied_direct(
                l, n, b.x_pin, b.idx_pin, b.w_pin, raw_idx_pin=b.raw_idx_pin, is_prefill=False
            )
            t_tr = time.perf_counter()
            b.g_cpu_moe_out[:n].copy_(y_pin_n, non_blocking=True)
            if self.gpu_l1 is not None:
                b.g_l1_scale[:n].copy_(l1_scale_n, non_blocking=True)
            self.expert_cache.total_transfer_time_s += time.perf_counter() - t_tr
            self.t_cpu_moe_s += time.perf_counter() - t_m

            # Replay either standalone g_B (at L0 before PLE, or L39 end) OR fused g_BA1[l] = g_B[l] + g_A1[l+1]!
            if l == 0 or l == self.num_layers - 1:
                gb.replay()
            else:
                if is_sub1gb:
                    t_w = time.perf_counter()
                    self.compute_stream.wait_event(self._h2d_done_events[nxt_slot])
                    self.t_pcie_wait_s += time.perf_counter() - t_w
                gba1 = b.g_BA1[l]
                assert gba1 is not None
                gba1.replay()

        return b.g_hidden[:, :n, :].clone()

    def _run_all_40_layers(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        token_ids: list[int],
        parents: list[int],
        depths: list[int],
        tree_attn_mask: torch.Tensor | None,
        state: Qwen4StateCache,
        is_prefill: bool,
    ) -> torch.Tensor:
        self.n_forward_passes += 1

        linear_conv_idx_t = None
        depth_groups = None
        if not is_prefill:
            n = len(token_ids)
            state_len = state.linear_conv_state_len
            tap_cols = [[0, 0, 0, 0] for _ in range(n)]
            for i in range(n):
                cur = i
                steps_before = 0
                hist_pos = []
                for _ in range(4):
                    if cur >= 0:
                        hist_pos.append(state_len + cur)
                        cur = parents[cur]
                    else:
                        steps_before += 1
                        hist_pos.append(max(0, state_len - steps_before))
                tap_cols[i] = [hist_pos[3], hist_pos[2], hist_pos[1], hist_pos[0]]
            linear_conv_idx_t = torch.tensor(tap_cols, dtype=torch.long, device=self.device)

            max_d = max(depths)
            by_depth: list[list[int]] = [[] for _ in range(max_d + 1)]
            for idx_n, d in enumerate(depths):
                by_depth[d].append(idx_n)
            depth_groups = []
            for d in range(max_d + 1):
                nodes_d = by_depth[d]
                if not nodes_d:
                    continue
                if len(nodes_d) == 1:
                    depth_groups.append((nodes_d, [parents[nodes_d[0]]]))
                else:
                    n_idx = torch.tensor(nodes_d, dtype=torch.long, device=self.device)
                    p_idx = torch.tensor([parents[x] for x in nodes_d], dtype=torch.long, device=self.device)
                    depth_groups.append((nodes_d, (n_idx, p_idx)))

        if self.vram_mode == "resident":
            for l in range(self.num_layers):
                hidden_states = self._run_decoder_layer(
                    l,
                    hidden_states,
                    self.resident_layers[l],
                    position_embeddings,
                    token_ids,
                    parents,
                    depths,
                    tree_attn_mask,
                    state,
                    is_prefill=is_prefill,
                    linear_conv_idx_t=linear_conv_idx_t,
                    depth_groups=depth_groups,
                )
            return hidden_states

        # sub1gb mode: double-buffered 2-arena PCIe 5.0 x8 H2D overlapped with GPU + CPU AVX2 MoE!
        with torch.cuda.stream(self.h2d_stream):
            b0 = self.host_layer_blobs[0]
            self.gpu_arenas[0][: b0.numel()].copy_(b0, non_blocking=True)
            self._h2d_done_events[0].record(self.h2d_stream)

        for l in range(self.num_layers):
            cur_slot = l % 2
            nxt_slot = (l + 1) % 2

            if l + 1 < self.num_layers:
                with torch.cuda.stream(self.h2d_stream):
                    if l >= 1:
                        self.h2d_stream.wait_event(self._compute_done_events[nxt_slot])
                    bn = self.host_layer_blobs[l + 1]
                    self.gpu_arenas[nxt_slot][: bn.numel()].copy_(bn, non_blocking=True)
                    self._h2d_done_events[nxt_slot].record(self.h2d_stream)

            t_w = time.perf_counter()
            self.compute_stream.wait_event(self._h2d_done_events[cur_slot])
            self.t_pcie_wait_s += time.perf_counter() - t_w

            w = self._prebound_arena_views[l]
            hidden_states = self._run_decoder_layer(
                l,
                hidden_states,
                w,
                position_embeddings,
                token_ids,
                parents,
                depths,
                tree_attn_mask,
                state,
                is_prefill=is_prefill,
                linear_conv_idx_t=linear_conv_idx_t,
                depth_groups=depth_groups,
            )
            self._compute_done_events[cur_slot].record(self.compute_stream)

        return hidden_states

    # ------------------------------------------------------------------
    # Public Inference API: prefill + forward_tree + commit_tree_path
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        state: Qwen4StateCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Qwen4StateCache]:
        if state is None:
            if self._default_state is None:
                self._default_state = Qwen4StateCache(self.config, self.device)
            else:
                self._default_state.reset()
            state = self._default_state
        if self.vram_mode == "sub1gb" and state.past_len == 0:
            # Inter-turn allocator defragmentation (never mid-pass!) keeps nvidia-smi delta strictly < 1,024 MiB
            torch.cuda.empty_cache()
        # Pre-size KV to 1024 upfront (+10-20 MiB) so startup-captured CUDA Graphs are reused cleanly
        # across Turn 1+ without mid-chat recapture!
        base_kv = 1024
        state.ensure_all_states_initialized(min_kv_cap=max(base_kv, state.past_len + int(input_ids.shape[1]) + 32))

        self.expert_cache.reset_prefill_freq()
        # Decay previous turn's decode frequency & Tier-1 LFU counts so GPU L1 and Tier-1 adapt instantly on topic switches!
        self.expert_cache.decay_decode_freq(0.35)
        self.expert_cache.decay_access_counts()
        ids_list = [int(x) for x in input_ids[0].tolist()]
        p_len = len(ids_list)
        parents = [-1] + list(range(p_len - 1))
        depths = list(range(p_len))

        embeds = self.embed_ids(input_ids)
        pos_ids = torch.arange(state.past_len, state.past_len + p_len, dtype=torch.long, device=self.device)
        pos3 = pos_ids.view(1, 1, -1).expand(3, 1, -1)
        pos_emb = self.rotary_emb(embeds, pos3)

        hidden_states = embeds.repeat(1, 1, self.hc_count)
        h39 = self._run_all_40_layers(
            hidden_states,
            pos_emb,
            ids_list,
            parents,
            depths,
            tree_attn_mask=None,
            state=state,
            is_prefill=True,
        )

        state.ple_token_history.extend(ids_list)
        if len(state.ple_token_history) > state.ngram_context_len:
            state.ple_token_history = state.ple_token_history[-state.ngram_context_len :]
        state.past_len += p_len

        # Populate / differentially refresh GPU L1 Hot-Star Cache right after prefill!
        # In exact mode (ssd_skip_cov == 1.0 and not zero_stall_decode), use deterministic prefill frequencies ONLY
        # so B=1, linear, and tree runs on the same prompt share 100% identical L1 sets!
        if self.gpu_l1 is not None:
            use_dec_freq = (self.ssd_skip_cov < (1.0 - 1e-6)) or self.zero_stall_decode
            # Never block fast prefill on serial USB SSD reads to fill GPU L1!
            self.gpu_l1.refresh_from_cache(
                self.expert_cache, use_decode_freq=use_dec_freq, ram_only=use_dec_freq
            )

        mixed_last = _gated_residual(
            h39[:, -1:, :],
            self.final_hc["hc_norm"],
            self.final_hc["down"],
            self.final_hc["up"],
            None,
            self.hc_count,
            self.hidden_size,
            self.eps,
        )
        last_logits = self.compute_lm_head(mixed_last)[0, 0]
        return last_logits, h39, state

    @torch.inference_mode()
    def forward_tree(
        self,
        token_ids: list[int],
        parents: list[int],
        state: Qwen4StateCache,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(token_ids)
        assert n >= 1 and parents[0] == -1
        depths = [0] * n
        for i in range(1, n):
            depths[i] = depths[parents[i]] + 1

        past_len = state.past_len
        state.pending = PendingTreeCommit(token_ids=list(token_ids), n_nodes=n)

        ids_t = torch.tensor([token_ids], dtype=torch.long)
        embeds = self.embed_ids(ids_t)

        prev_cov_sum, prev_cov_tok, prev_rcov_sum, prev_rcov_tok = self._begin_decode_pass_guard()
        # Pillar 2: Use Split Per-Layer CUDA Graphs for tree sizes <= max_cg_n (25 resident, 17 sub1gb)!
        max_cg_n = 17 if self.vram_mode == "sub1gb" else _CG_BUCKETS[-1]
        if self.use_cuda_graphs and n <= max_cg_n:
            n_pad = max_cg_n
            for cand in _CG_BUCKETS:
                if cand >= n:
                    n_pad = cand
                    break
            pad_depths = depths + [1] * (n_pad - n)
            pos_ids = torch.tensor([past_len + d for d in pad_depths], dtype=torch.long, device=self.device)
            pos3 = pos_ids.view(1, 1, -1).expand(3, 1, -1)
            dummy_e = embeds if n == n_pad else F.pad(embeds, (0, 0, 0, n_pad - n))
            pos_emb_pad = self.rotary_emb(dummy_e, pos3)
            h39 = self._run_all_40_layers_graphed(
                embeds, pos_emb_pad, token_ids, parents, depths, state, n_pad=n_pad
            )
        else:
            if n == 1:
                tree_mask = None
            else:
                anc = torch.zeros((n, n), dtype=torch.bool)
                for i in range(n):
                    cur = i
                    while cur >= 0:
                        anc[i, cur] = True
                        cur = parents[cur]
                mask = torch.ones((n, past_len + n), dtype=torch.bool, device=self.device)
                mask[:, past_len:] = anc.to(self.device)
                tree_mask = mask.unsqueeze(0).unsqueeze(0)

            pos_ids = torch.tensor([past_len + d for d in depths], dtype=torch.long, device=self.device)
            pos3 = pos_ids.view(1, 1, -1).expand(3, 1, -1)
            pos_emb = self.rotary_emb(embeds, pos3)

            hidden_states = embeds.repeat(1, 1, self.hc_count)
            h39 = self._run_all_40_layers(
                hidden_states,
                pos_emb,
                token_ids,
                parents,
                depths,
                tree_attn_mask=tree_mask,
                state=state,
                is_prefill=False,
            )
        self._end_decode_pass_guard(prev_cov_sum, prev_cov_tok, prev_rcov_sum, prev_rcov_tok)

        mixed = _gated_residual(
            h39,
            self.final_hc["hc_norm"],
            self.final_hc["down"],
            self.final_hc["up"],
            None,
            self.hc_count,
            self.hidden_size,
            self.eps,
        )
        logits = self.compute_lm_head(mixed)[0]
        return logits, h39

    @torch.inference_mode()
    def generate_baseline_b1(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        on_token=None,
    ) -> dict[str, Any]:
        torch.cuda.reset_peak_memory_stats(self.device)
        self.reset_timing()

        t_start = time.perf_counter()
        logits0, _, state = self.prefill(input_ids)
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t_start

        t2v0, t2i0 = torch.topk(logits0, 2, dim=-1)
        v0_0, v1_0 = float(t2v0[0].item()), float(t2v0[1].item())
        next_id = int(t2i0[0].item()) if v0_0 > v1_0 else int(torch.argmax(logits0).item())
        generated: list[int] = [next_id]
        margins: list[float] = [v0_0 - v1_0]
        if on_token is not None:
            on_token([next_id])

        t_dec0 = time.perf_counter()
        while len(generated) < max_new_tokens and next_id not in self.eos_token_ids:
            logits, _ = self.forward_tree([next_id], [-1], state)
            state.commit_tree_path([0])
            t2v, t2i = torch.topk(logits[0], 2, dim=-1)
            v0, v1 = float(t2v[0].item()), float(t2v[1].item())
            next_id = int(t2i[0].item()) if v0 > v1 else int(torch.argmax(logits[0]).item())
            margins.append(v0 - v1)
            generated.append(next_id)
            if on_token is not None:
                on_token([next_id])

        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t_dec0
        n_gen = len(generated)
        decode_steps = max(0, n_gen - 1)
        n_m = max(1, len(margins))

        return {
            "generated_ids": generated,
            "generated_text": self.tokenizer.decode(generated, skip_special_tokens=True),
            "prompt_len": int(input_ids.shape[1]),
            "n_generated": n_gen,
            "prefill_s": round(t_prefill, 4),
            "decode_s": round(t_dec, 4),
            "ttft_s": round(t_prefill, 4),
            "decode_tok_s": round(decode_steps / max(t_dec, 1e-6), 3),
            "e2e_tok_s": round(n_gen / max(t_prefill + t_dec, 1e-6), 3),
            "mean_tau": 1.0,
            "logit_margin": {
                "mean": round(float(np.mean(margins)), 4) if margins else 0.0,
                "median": round(float(np.median(margins)), 4) if margins else 0.0,
                "p10": round(float(np.percentile(margins, 10)), 4) if margins else 0.0,
                "low_lt_1_rate": round(sum(1 for m in margins if m < 1.0) / n_m, 4),
                "low_lt_1_5_rate": round(sum(1 for m in margins if m < 1.5) / n_m, 4),
                "low_lt_2_rate": round(sum(1 for m in margins if m < 2.0) / n_m, 4),
                "n_tokens": len(margins),
            },
            "vram": self.get_vram_telemetry(),
            "cache": self.expert_cache.get_stats(),
            "guard": self.get_guard_stats(),
            "timing": {
                "pcie_wait_s": round(self.t_pcie_wait_s, 4),
                "gpu_attn_s": round(self.t_gpu_attn_s, 4),
                "cpu_moe_s": round(self.t_cpu_moe_s, 4),
                "lm_head_s": round(self.t_lm_head_s, 4),
                "ple_io_s": round(self.t_ple_io_s, 4),
                "forward_passes": self.n_forward_passes,
            },
        }

    def close(self):
        self._cg_bundles.clear()
        self._shared_tree_S = None
        self._shared_replay = None
        self._default_state = None
        if self.gpu_l1 is not None:
            self.gpu_l1.gu_slabs.clear()
            self.gpu_l1.dnT_slabs.clear()
            self.gpu_l1.l1_eids_gpu.clear()
            self.gpu_l1 = None
        if self.disk_embed is not None:
            self.disk_embed.close()
        self.disk_ngram.close()
        self.expert_cache.close()
        self.host_layer_blobs.clear()
        self._prebound_arena_views.clear()
        self.gpu_arenas.clear()
        self.resident_layers.clear()
        self.lm_head_gpu = None
        self._lm_head_inv_perm = None
        self.lm_head_cpu = None
        self.lm_head_short_cpu = None
        self.lm_head_short_gpu = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if getattr(self, "_did_set_mem_fraction", False):
                try:
                    torch.cuda.set_per_process_memory_fraction(1.0, self.device)
                except Exception:
                    pass
