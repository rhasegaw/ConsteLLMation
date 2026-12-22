"""Exact unquantized BF16 streaming inference harness for Qwen4-35B-A3B.

Strictly read-only access to D:\\Models\\Qwen4-35B-A3B.
- Keeps core_skeleton + lm_head + ple_proj resident on CUDA in raw BF16 (~4.32 GiB).
- Keeps embed_tokens on CPU RAM in raw BF16 (~0.95 GiB).
- Performs exact N-gram PLE lookup directly from D: safetensors shards (zero RAM residency).
- Streams routed experts (6.00 MiB/expert) on demand from D: using zero-copy readinto(),
  QD=4 threaded disk reads, pinned H2D staging, a bounded L2 Host-RAM LRU cache, and an
  inclusive frequency-gated L1 GPU VRAM cache (zero D2H eviction copies).
- Zero quantization: all weights and math match official transformers Qwen4MoeForCausalLM.
- Supports full routing trace recording and constellation / top-k routing restriction.
"""

from __future__ import annotations

import gc
import json
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextRotaryEmbedding,
)

MODEL_DIR = Path(r"D:\Models\Qwen4-35B-A3B")

DTYPE_MAP = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "U8": (torch.uint8, 1),
}


@dataclass(frozen=True)
class TensorSliceInfo:
    file_path: str
    abs_offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype_str: str

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPE_MAP[self.dtype_str][0]

    @property
    def itemsize(self) -> int:
        return DTYPE_MAP[self.dtype_str][1]


class SafetensorsIndex:
    """Strictly read-only header index over sharded safetensors files."""

    def __init__(self, model_dir: Path | str = MODEL_DIR):
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        self.weight_map: dict[str, str] = index_data["weight_map"]
        self.tensors: dict[str, TensorSliceInfo] = {}

        shard_files = sorted(set(self.weight_map.values()))
        for shard_name in shard_files:
            shard_path = str(self.model_dir / shard_name)
            with open(shard_path, "rb") as sf:
                header_len = struct.unpack("<Q", sf.read(8))[0]
                header = json.loads(sf.read(header_len).decode("utf-8"))
                data_base = 8 + header_len
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                self.tensors[key] = TensorSliceInfo(
                    file_path=shard_path,
                    abs_offset=data_base + start,
                    nbytes=end - start,
                    shape=tuple(meta["shape"]),
                    dtype_str=meta["dtype"],
                )

    def read_tensor(self, key: str) -> torch.Tensor:
        info = self.tensors[key]
        out = torch.empty(info.nbytes, dtype=torch.uint8)
        mv = memoryview(out.numpy())
        with open(info.file_path, "rb") as f:
            f.seek(info.abs_offset)
            got = f.readinto(mv)
        if got != info.nbytes:
            raise IOError(f"Short read for {key}: expected {info.nbytes}, got {got}")
        return out.view(info.torch_dtype).reshape(info.shape)


class ThreadLocalFilePool:
    """Thread-local read-only file descriptors for concurrent pread-style seeks."""

    def __init__(self):
        self._local = threading.local()
        self._all_handles: list[Any] = []
        self._lock = threading.Lock()

    def get(self, file_path: str):
        handles = getattr(self._local, "handles", None)
        if handles is None:
            handles = {}
            self._local.handles = handles
        fh = handles.get(file_path)
        if fh is None:
            fh = open(file_path, "rb")
            handles[file_path] = fh
            with self._lock:
                self._all_handles.append(fh)
        return fh

    def close_all(self):
        with self._lock:
            for fh in self._all_handles:
                try:
                    fh.close()
                except Exception:
                    pass
            self._all_handles.clear()


class DiskNgramEmbedding(nn.Module):
    """Exact direct-from-disk N-gram PLE embedding lookup (zero RAM residency)."""

    def __init__(self, st_index: SafetensorsIndex, layer_idx: int = 1, num_shards: int = 128):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="meta"), persistent=False)
        self.num_shards = num_shards
        self.shard_infos: list[TensorSliceInfo] = []
        prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
        for i in range(num_shards):
            key = f"{prefix}.shard_{i}.weight"
            self.shard_infos.append(st_index.tensors[key])
        self.rows_per_shard = self.shard_infos[0].shape[0]
        self.embed_dim = self.shard_infos[0].shape[1]
        self.row_bytes = self.embed_dim * 2  # BF16 = 2 bytes
        for info in self.shard_infos:
            assert info.shape == (self.rows_per_shard, self.embed_dim)
            assert info.dtype_str == "BF16"
        self._pool = ThreadLocalFilePool()
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ngram_io")
        self.total_rows_read = 0
        self.total_io_time_s = 0.0

    def _read_chunk(self, tasks: list[tuple[int, int, int]], out_mv: memoryview) -> None:
        row_bytes = self.row_bytes
        for out_pos, shard_idx, local_row in tasks:
            info = self.shard_infos[shard_idx]
            fh = self._pool.get(info.file_path)
            fh.seek(info.abs_offset + local_row * row_bytes)
            start = out_pos * row_bytes
            fh.readinto(out_mv[start : start + row_bytes])

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        orig_shape = ngram_ids.shape
        device = ngram_ids.device
        flat_ids = ngram_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).numpy()
        n = int(flat_ids.size)
        raw_t = torch.empty(n * self.row_bytes, dtype=torch.uint8)
        mv = memoryview(raw_t.numpy())

        shard_ids = flat_ids // self.rows_per_shard
        local_rows = flat_ids % self.rows_per_shard
        tasks = [(i, int(shard_ids[i]), int(local_rows[i])) for i in range(n)]
        if n > 32:
            tasks.sort(key=lambda x: (x[1], x[2]))
        chunk_size = max(1, (n + 7) // 8)
        futures = [
            self._executor.submit(self._read_chunk, tasks[i : i + chunk_size], mv)
            for i in range(0, n, chunk_size)
        ]
        for fut in futures:
            fut.result()

        self.total_rows_read += n
        self.total_io_time_s += time.perf_counter() - t0
        out = raw_t.view(torch.bfloat16).reshape(*orig_shape, self.embed_dim)
        return out.to(device=device)

    def close(self):
        self._executor.shutdown(wait=True)
        self._pool.close_all()


class ExpertStore:
    """Zero-copy disk reader + L2 Host-RAM LRU + inclusive 2-hit GPU L1 cache.

    Each expert is stored as a single contiguous 6.00 MiB BF16 flat tensor:
      - [:2,097,152] -> gate_up_proj [1024, 2048] (4.00 MiB)
      - [2,097,152:] -> down_proj    [2048,  512] (2.00 MiB)
    """

    GU_ELEMS = 1024 * 2048
    DN_ELEMS = 2048 * 512
    TOTAL_ELEMS = GU_ELEMS + DN_ELEMS
    GU_BYTES = GU_ELEMS * 2
    DN_BYTES = DN_ELEMS * 2
    EXPERT_BYTES = TOTAL_ELEMS * 2

    def __init__(
        self,
        st_index: SafetensorsIndex,
        num_layers: int = 40,
        gpu_cache_experts: int = 240,
        cpu_cache_experts: int = 1024,
        io_threads: int = 4,
        device: str = "cuda",
    ):
        self.st_index = st_index
        self.num_layers = num_layers
        self.gpu_cap = gpu_cache_experts
        self.cpu_cap = cpu_cache_experts
        self.device = torch.device(device)

        self.gate_up_info: list[TensorSliceInfo] = []
        self.down_info: list[TensorSliceInfo] = []
        for layer_idx in range(num_layers):
            gu = st_index.tensors[f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"]
            dn = st_index.tensors[f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"]
            assert gu.shape == (256, 1024, 2048) and gu.dtype_str == "BF16"
            assert dn.shape == (256, 2048, 512) and dn.dtype_str == "BF16"
            self.gate_up_info.append(gu)
            self.down_info.append(dn)

        # Inclusive GPU L1 cache (NO D2H copies on eviction!)
        self._gpu_cache: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()
        self._cpu_lru: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()
        self._access_counts: dict[tuple[int, int], int] = {}

        # Small pinned staging buffer (16 experts = 96 MiB) for fast PCIe H2D DMA
        self._stage_slots = 16
        self._pinned_stage = torch.empty(
            (self._stage_slots, self.TOTAL_ELEMS), dtype=torch.bfloat16, pin_memory=True
        )
        self._pool = ThreadLocalFilePool()
        self._executor = ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="expert_io")

        self.gpu_hits = 0
        self.cpu_hits = 0
        self.disk_misses = 0
        self.disk_io_time_s = 0.0
        self.h2d_time_s = 0.0

    @classmethod
    def _unpack_views(cls, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            flat[: cls.GU_ELEMS].view(1024, 2048),
            flat[cls.GU_ELEMS :].view(2048, 512),
        )

    def reset_stats(self):
        self.gpu_hits = 0
        self.cpu_hits = 0
        self.disk_misses = 0
        self.disk_io_time_s = 0.0
        self.h2d_time_s = 0.0

    def _read_expert_into(self, layer_idx: int, expert_idx: int, dst_flat: torch.Tensor) -> torch.Tensor:
        gu_info = self.gate_up_info[layer_idx]
        dn_info = self.down_info[layer_idx]
        mv = memoryview(dst_flat.view(torch.uint8).numpy())

        fh_gu = self._pool.get(gu_info.file_path)
        fh_gu.seek(gu_info.abs_offset + expert_idx * self.GU_BYTES)
        fh_gu.readinto(mv[: self.GU_BYTES])

        fh_dn = self._pool.get(dn_info.file_path)
        fh_dn.seek(dn_info.abs_offset + expert_idx * self.DN_BYTES)
        fh_dn.readinto(mv[self.GU_BYTES :])
        return dst_flat

    def _put_cpu(self, key: tuple[int, int], flat_cpu: torch.Tensor):
        if self.cpu_cap <= 0:
            return
        if key in self._cpu_lru:
            self._cpu_lru.move_to_end(key)
            return
        while len(self._cpu_lru) >= self.cpu_cap:
            self._cpu_lru.popitem(last=False)
        self._cpu_lru[key] = flat_cpu

    def _maybe_put_gpu(self, key: tuple[int, int], flat_gpu: torch.Tensor):
        if self.gpu_cap <= 0:
            return
        if key in self._gpu_cache:
            self._gpu_cache.move_to_end(key)
            return
        # 2-hit admission filter prevents sequential-scan thrashing when gpu_cap < 320
        cnt = self._access_counts.get(key, 0)
        if len(self._gpu_cache) < self.gpu_cap:
            self._gpu_cache[key] = flat_gpu
            return
        if cnt < 2:
            return
        # Evict lowest-frequency among the oldest 16 GPU entries (2-way LFU/LRU)
        victim_key = None
        victim_cnt = 1 << 30
        for idx, k in enumerate(self._gpu_cache.keys()):
            c = self._access_counts.get(k, 0)
            if c < victim_cnt:
                victim_cnt = c
                victim_key = k
            if idx >= 15:
                break
        if victim_key is not None and cnt >= victim_cnt:
            del self._gpu_cache[victim_key]
            self._gpu_cache[key] = flat_gpu

    def fetch_batch_for_layer(
        self, layer_idx: int, expert_ids: list[int], cache_on_gpu: bool = True
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Return GPU BF16 (gate_up, down) views for all requested expert_ids (len <= 16)."""
        assert len(expert_ids) <= self._stage_slots
        result: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        cpu_keys: list[int] = []
        disk_keys: list[int] = []

        for eid in expert_ids:
            key = (layer_idx, eid)
            self._access_counts[key] = self._access_counts.get(key, 0) + 1
            if key in self._gpu_cache:
                self._gpu_cache.move_to_end(key)
                result[eid] = self._unpack_views(self._gpu_cache[key])
                self.gpu_hits += 1
            elif key in self._cpu_lru:
                cpu_keys.append(eid)
                self.cpu_hits += 1
            else:
                disk_keys.append(eid)
                self.disk_misses += 1

        # Submit QD=4 zero-copy disk reads directly into new CPU tensors
        t_io = time.perf_counter()
        disk_futures = {}
        if disk_keys:
            for eid in disk_keys:
                buf = torch.empty(self.TOTAL_ELEMS, dtype=torch.bfloat16)
                disk_futures[eid] = self._executor.submit(self._read_expert_into, layer_idx, eid, buf)

        # Stage CPU hits into pinned memory and bulk-copy to GPU
        t_h2d = time.perf_counter()
        if cpu_keys:
            n_cpu = len(cpu_keys)
            for slot, eid in enumerate(cpu_keys):
                key = (layer_idx, eid)
                self._cpu_lru.move_to_end(key)
                self._pinned_stage[slot].copy_(self._cpu_lru[key])
            gpu_batch = self._pinned_stage[:n_cpu].to(self.device, non_blocking=True)
            for slot, eid in enumerate(cpu_keys):
                flat_gpu = gpu_batch[slot]
                if cache_on_gpu:
                    self._maybe_put_gpu((layer_idx, eid), flat_gpu.clone())
                    # Use cached copy if admitted, else batch slice
                    ref = self._gpu_cache.get((layer_idx, eid), flat_gpu)
                    result[eid] = self._unpack_views(ref)
                else:
                    result[eid] = self._unpack_views(flat_gpu)
        self.h2d_time_s += time.perf_counter() - t_h2d

        # Collect disk reads, insert into CPU LRU, and bulk-transfer to GPU
        if disk_keys:
            loaded_cpu = []
            for eid in disk_keys:
                flat_cpu = disk_futures[eid].result()
                self._put_cpu((layer_idx, eid), flat_cpu)
                loaded_cpu.append((eid, flat_cpu))
            self.disk_io_time_s += time.perf_counter() - t_io

            t_h2d2 = time.perf_counter()
            n_disk = len(loaded_cpu)
            for slot, (_, flat_cpu) in enumerate(loaded_cpu):
                self._pinned_stage[slot].copy_(flat_cpu)
            gpu_batch = self._pinned_stage[:n_disk].to(self.device, non_blocking=True)
            for slot, (eid, _) in enumerate(loaded_cpu):
                flat_gpu = gpu_batch[slot]
                if cache_on_gpu:
                    self._maybe_put_gpu((layer_idx, eid), flat_gpu.clone())
                    ref = self._gpu_cache.get((layer_idx, eid), flat_gpu)
                    result[eid] = self._unpack_views(ref)
                else:
                    result[eid] = self._unpack_views(flat_gpu)
            self.h2d_time_s += time.perf_counter() - t_h2d2

        return result

    def clear_caches(self):
        self._gpu_cache.clear()
        self._cpu_lru.clear()
        self._access_counts.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def close(self):
        self._executor.shutdown(wait=True)
        self._pool.close_all()
        self.clear_caches()


@dataclass
class RoutingControl:
    """Controls trace recording and constellation/top-k routing overrides."""

    record: bool = False
    record_full_probs: bool = False
    mode: str = "full"  # "full", "topk", "constellation", "dynamic_constellation"
    override_top_k: int = 8
    constellation_mask: torch.Tensor | None = None  # [40, 256] bool on CUDA
    dynamic_layer_threshold: float = 0.0
    dynamic_grow: bool = False

    top16_ids: list[list[np.ndarray]] = field(default_factory=lambda: [[] for _ in range(40)])
    top16_probs: list[list[np.ndarray]] = field(default_factory=lambda: [[] for _ in range(40)])
    top8_mass: list[list[np.ndarray]] = field(default_factory=lambda: [[] for _ in range(40)])
    router_entropy: list[list[np.ndarray]] = field(default_factory=lambda: [[] for _ in range(40)])
    full_probs: list[list[np.ndarray]] = field(default_factory=lambda: [[] for _ in range(40)])
    cov_per_layer: list[list[np.ndarray]] = field(default_factory=lambda: [[] for _ in range(40)])
    fallback_count: int = 0
    total_layer_tokens: int = 0

    def reset_traces(self):
        self.top16_ids = [[] for _ in range(40)]
        self.top16_probs = [[] for _ in range(40)]
        self.top8_mass = [[] for _ in range(40)]
        self.router_entropy = [[] for _ in range(40)]
        self.full_probs = [[] for _ in range(40)]
        self.cov_per_layer = [[] for _ in range(40)]
        self.fallback_count = 0
        self.total_layer_tokens = 0

    def export_arrays(self) -> dict[str, np.ndarray]:
        out = {
            "top16_ids": np.stack([np.concatenate(self.top16_ids[l], axis=0) for l in range(40)], axis=0),
            "top16_probs": np.stack([np.concatenate(self.top16_probs[l], axis=0) for l in range(40)], axis=0),
            "top8_mass": np.stack([np.concatenate(self.top8_mass[l], axis=0) for l in range(40)], axis=0),
            "router_entropy": np.stack([np.concatenate(self.router_entropy[l], axis=0) for l in range(40)], axis=0),
        }
        if self.record_full_probs and self.full_probs[0]:
            out["full_probs"] = np.stack([np.concatenate(self.full_probs[l], axis=0) for l in range(40)], axis=0)
        if self.cov_per_layer[0]:
            out["cov_per_layer"] = np.stack([np.concatenate(self.cov_per_layer[l], axis=0) for l in range(40)], axis=0)
        return out


class InstrumentedRouter(nn.Module):
    """Exact Qwen4MoeTextTopKRouter with tracing and constellation/top-k overrides."""

    def __init__(self, orig_router: nn.Module, layer_idx: int, control: RoutingControl):
        super().__init__()
        self.top_k = orig_router.top_k
        self.num_experts = orig_router.num_experts
        self.norm_topk_prob = orig_router.norm_topk_prob
        self.hidden_dim = orig_router.hidden_dim
        self.weight = orig_router.weight
        self.layer_idx = layer_idx
        self.control = control

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)  # (N, 256) BF16
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)  # (N, 256) FP32

        top16_val, top16_idx = torch.topk(router_probs, 16, dim=-1)
        full_top8_val = top16_val[:, : self.top_k]
        full_top8_idx = top16_idx[:, : self.top_k]
        full_top8_sum = full_top8_val.sum(dim=-1)

        ctrl = self.control
        if ctrl.record:
            ctrl.top16_ids[self.layer_idx].append(top16_idx.to(torch.uint8).cpu().numpy())
            ctrl.top16_probs[self.layer_idx].append(top16_val.to(torch.float32).cpu().numpy())
            ctrl.top8_mass[self.layer_idx].append(full_top8_sum.to(torch.float32).cpu().numpy())
            ent = -(router_probs * (router_probs.clamp_min(1e-12).log())).sum(dim=-1)
            ctrl.router_entropy[self.layer_idx].append(ent.to(torch.float32).cpu().numpy())
            if ctrl.record_full_probs:
                ctrl.full_probs[self.layer_idx].append(router_probs.to(torch.float16).cpu().numpy())

        if ctrl.constellation_mask is not None:
            layer_mask = ctrl.constellation_mask[self.layer_idx]
            in_c = layer_mask[full_top8_idx]
            cov = (full_top8_val * in_c.float()).sum(dim=-1) / full_top8_sum.clamp_min(1e-12)
            if ctrl.record or ctrl.mode in ("constellation", "dynamic_constellation"):
                ctrl.cov_per_layer[self.layer_idx].append(cov.to(torch.float32).cpu().numpy())

        if ctrl.mode == "full":
            sel_val = full_top8_val
            sel_idx = full_top8_idx
        elif ctrl.mode == "topk":
            k = ctrl.override_top_k
            sel_val = full_top8_val[:, :k]
            sel_idx = full_top8_idx[:, :k]
        elif ctrl.mode == "constellation":
            assert ctrl.constellation_mask is not None
            layer_mask = ctrl.constellation_mask[self.layer_idx]
            k = min(ctrl.override_top_k, int(layer_mask.sum().item()))
            masked_probs = router_probs.masked_fill(~layer_mask.unsqueeze(0), -1.0)
            sel_val, sel_idx = torch.topk(masked_probs, k, dim=-1)
            sel_val = sel_val.clamp_min(1e-12)
        elif ctrl.mode == "dynamic_constellation":
            assert ctrl.constellation_mask is not None
            layer_mask = ctrl.constellation_mask[self.layer_idx]
            k = min(ctrl.override_top_k, int(layer_mask.sum().item()))
            masked_probs = router_probs.masked_fill(~layer_mask.unsqueeze(0), -1.0)
            c_val, c_idx = torch.topk(masked_probs, k, dim=-1)
            c_val = c_val.clamp_min(1e-12)
            in_c = layer_mask[full_top8_idx]
            cov = (full_top8_val * in_c.float()).sum(dim=-1) / full_top8_sum.clamp_min(1e-12)
            need_fb = cov < ctrl.dynamic_layer_threshold
            ctrl.total_layer_tokens += int(need_fb.numel())
            n_fb = int(need_fb.sum().item())
            ctrl.fallback_count += n_fb
            if n_fb > 0 and ctrl.dynamic_grow:
                fb_experts = full_top8_idx[need_fb].reshape(-1).unique()
                ctrl.constellation_mask[self.layer_idx, fb_experts] = True
            if k == self.top_k:
                sel_val = torch.where(need_fb.unsqueeze(-1), full_top8_val, c_val)
                sel_idx = torch.where(need_fb.unsqueeze(-1), full_top8_idx, c_idx)
            else:
                sel_val = full_top8_val if n_fb > 0 else c_val
                sel_idx = full_top8_idx if n_fb > 0 else c_idx
        else:
            raise ValueError(f"Unknown routing mode: {ctrl.mode}")

        if self.norm_topk_prob:
            sel_val = sel_val / sel_val.sum(dim=-1, keepdim=True)
        sel_val = sel_val.to(router_logits.dtype)
        return router_logits, sel_val, sel_idx


class StreamingMoEExperts(nn.Module):
    """Exact BF16 MoE expert execution backed by ExpertStore."""

    def __init__(self, layer_idx: int, config, store: ExpertStore):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = F.silu
        self.store = store

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        n_tokens = hidden_states.shape[0]

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            hit_ids = [int(x.item()) for x in expert_hit[:, 0] if int(x.item()) < self.num_experts]

        if not hit_ids:
            return final_hidden_states

        if n_tokens == 1 and len(hit_ids) <= 16:
            weights_map = self.store.fetch_batch_for_layer(self.layer_idx, hit_ids, cache_on_gpu=True)
            for eid in hit_ids:
                top_k_pos, token_idx = torch.where(expert_mask[eid])
                current_state = hidden_states[token_idx]
                gu, dn = weights_map[eid]
                gate, up = F.linear(current_state, gu).chunk(2, dim=-1)
                current_hidden_states = self.act_fn(gate) * up
                current_hidden_states = F.linear(current_hidden_states, dn)
                current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        else:
            chunk_size = 16
            for start in range(0, len(hit_ids), chunk_size):
                chunk_ids = hit_ids[start : start + chunk_size]
                weights_map = self.store.fetch_batch_for_layer(self.layer_idx, chunk_ids, cache_on_gpu=False)
                for eid in chunk_ids:
                    top_k_pos, token_idx = torch.where(expert_mask[eid])
                    current_state = hidden_states[token_idx]
                    gu, dn = weights_map[eid]
                    gate, up = F.linear(current_state, gu).chunk(2, dim=-1)
                    current_hidden_states = self.act_fn(gate) * up
                    current_hidden_states = F.linear(current_hidden_states, dn)
                    current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
                    final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
                del weights_map

        return final_hidden_states


class CPUEmbeddingWrapper(nn.Module):
    """Keeps embed_tokens on CPU RAM (0.95 GiB) and transfers tiny output to CUDA."""

    def __init__(self, weight_cpu: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight_cpu, requires_grad=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out_device = input_ids.device
        out = F.embedding(input_ids.to("cpu"), self.weight)
        return out.to(device=out_device)


class Qwen4StreamingEngine:
    """Exact BF16 streaming inference engine for Qwen4-35B-A3B."""

    def __init__(
        self,
        model_dir: Path | str = MODEL_DIR,
        gpu_cache_experts: int = 240,
        cpu_cache_experts: int | None = None,
        device: str = "cuda",
    ):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        t0 = time.perf_counter()

        avail_gib = psutil.virtual_memory().available / (1024**3)
        if cpu_cache_experts is None:
            usable_gib = max(1.5, min(6.5, avail_gib - 3.0))
            cpu_cache_experts = int(usable_gib * 1024 / 6)
        print(
            f"[Qwen4Streaming] Avail RAM={avail_gib:.2f} GiB -> "
            f"GPU L1 cache={gpu_cache_experts} experts ({gpu_cache_experts*6/1024:.2f} GiB, inclusive), "
            f"CPU L2 cache={cpu_cache_experts} experts ({cpu_cache_experts*6/1024:.2f} GiB)"
        )

        self.st_index = SafetensorsIndex(self.model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        full_cfg = AutoConfig.from_pretrained(str(self.model_dir))
        self.config = full_cfg.text_config
        self.config._attn_implementation = "sdpa"

        with torch.device("meta"):
            self.model = Qwen4MoeForCausalLM(self.config)

        self.control = RoutingControl()
        self.expert_store = ExpertStore(
            self.st_index,
            num_layers=self.config.num_hidden_layers,
            gpu_cache_experts=gpu_cache_experts,
            cpu_cache_experts=cpu_cache_experts,
            io_threads=4,
            device=device,
        )

        self.disk_ngram = DiskNgramEmbedding(self.st_index, layer_idx=1, num_shards=self.config.split_ngram_parts)
        self.model.model.layers[1].ple.ple_embedding.ngram_embedding = self.disk_ngram

        for layer_idx in range(self.config.num_hidden_layers):
            layer = self.model.model.layers[layer_idx]
            layer.mlp.experts = StreamingMoEExperts(layer_idx, self.config, self.expert_store)

        self.model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(self.config).to(self.device)
        self._load_skeleton_weights()

        for layer_idx in range(self.config.num_hidden_layers):
            layer = self.model.model.layers[layer_idx]
            layer.mlp.gate = InstrumentedRouter(layer.mlp.gate, layer_idx, self.control)

        self.model.eval()
        self._verify_no_meta_params()

        alloc_gib = torch.cuda.memory_allocated(self.device) / (1024**3)
        rss_gib = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        print(
            f"[Qwen4Streaming] Loaded in {time.perf_counter() - t0:.2f}s | "
            f"VRAM allocated={alloc_gib:.3f} GiB | Process RSS={rss_gib:.3f} GiB"
        )

    def _set_nested_tensor(self, module: nn.Module, param_name: str, tensor: torch.Tensor, is_buffer: bool):
        parts = param_name.split(".")
        sub = module
        for p in parts[:-1]:
            sub = getattr(sub, p)
        leaf = parts[-1]
        if is_buffer:
            sub.register_buffer(leaf, tensor, persistent=True)
        else:
            setattr(sub, leaf, nn.Parameter(tensor, requires_grad=False))

    def _load_skeleton_weights(self):
        param_names = set(name for name, _ in self.model.named_parameters())
        buffer_names = set(name for name, _ in self.model.named_buffers())
        loaded = 0

        emb_weight = self.st_index.read_tensor("model.language_model.embed_tokens.weight")
        self.model.model.embed_tokens = CPUEmbeddingWrapper(emb_weight)
        param_names.discard("model.embed_tokens.weight")
        loaded += 1

        lm_w = self.st_index.read_tensor("lm_head.weight").to(self.device)
        self._set_nested_tensor(self.model, "lm_head.weight", lm_w, is_buffer=False)
        param_names.discard("lm_head.weight")
        loaded += 1

        for ckpt_key in sorted(self.st_index.tensors.keys()):
            if not ckpt_key.startswith("model.language_model."):
                continue
            if ".mlp.experts." in ckpt_key or ".ngram_embedding.shard_" in ckpt_key:
                continue
            if ckpt_key == "model.language_model.embed_tokens.weight":
                continue

            model_key = "model." + ckpt_key[len("model.language_model.") :]
            if model_key in param_names:
                t = self.st_index.read_tensor(ckpt_key).to(self.device)
                self._set_nested_tensor(self.model, model_key, t, is_buffer=False)
                param_names.discard(model_key)
                loaded += 1
            elif model_key in buffer_names:
                t = self.st_index.read_tensor(ckpt_key).to(self.device)
                self._set_nested_tensor(self.model, model_key, t, is_buffer=True)
                buffer_names.discard(model_key)
                loaded += 1
            else:
                raise KeyError(f"Unexpected checkpoint key: {ckpt_key} -> {model_key}")

        remaining_params = list(param_names)
        remaining_buffers = [
            b for b in buffer_names if not b.endswith(".ngram_embedding.weight") and "rotary_emb" not in b
        ]
        if remaining_params or remaining_buffers:
            raise RuntimeError(f"Unloaded tensors! params={remaining_params}, buffers={remaining_buffers}")
        print(f"[Qwen4Streaming] Loaded {loaded} skeleton tensors cleanly.")

    def _verify_no_meta_params(self):
        for name, p in self.model.named_parameters():
            if p.device.type == "meta":
                raise RuntimeError(f"Parameter still on meta: {name}")
        for name, b in self.model.named_buffers():
            if b.device.type == "meta" and not name.endswith(".ngram_embedding.weight"):
                raise RuntimeError(f"Buffer still on meta: {name}")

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

    @torch.inference_mode()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 96,
        record_traces: bool = True,
        record_full_probs: bool = False,
        return_logits: bool = False,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
    ) -> dict[str, Any]:
        self.control.reset_traces()
        self.control.record = record_traces
        self.control.record_full_probs = record_full_probs

        input_ids = input_ids.to(self.device)
        prompt_len = int(input_ids.shape[1])
        cache = DynamicCache(config=self.config)

        t_prefill_start = time.perf_counter()
        out = self.model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t_prefill_start

        logits = out.logits[:, -1, :]
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise RuntimeError("NaN/Inf detected in prefill logits!")

        generated_ids: list[int] = []
        step_logits_list: list[torch.Tensor] = []

        t_decode_start = time.perf_counter()
        for step in range(max_new_tokens):
            if return_logits:
                step_logits_list.append(logits[0].float().cpu())
            next_id = int(torch.argmax(logits[0]).item())
            generated_ids.append(next_id)
            if next_id in eos_token_ids:
                break
            if step == max_new_tokens - 1:
                break

            next_input = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=next_input, cache=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[:, -1, :]
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                raise RuntimeError(f"NaN/Inf detected at decode step {step}!")

        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_decode_start
        n_gen = len(generated_ids)

        res = {
            "prompt_len": prompt_len,
            "generated_ids": generated_ids,
            "generated_text": self.tokenizer.decode(generated_ids),
            "prefill_s": t_prefill,
            "decode_s": t_decode,
            "decode_tok_s": n_gen / max(t_decode, 1e-6),
        }
        if record_traces:
            res["traces"] = self.control.export_arrays()
        if return_logits:
            res["step_logits"] = torch.stack(step_logits_list, dim=0)
        return res

    @torch.inference_mode()
    def teacher_forced_logits(
        self,
        prompt_ids: torch.Tensor,
        gen_ids: list[int],
        record_traces: bool = False,
    ) -> tuple[torch.Tensor, dict[str, np.ndarray] | None]:
        """Single-pass exact teacher-forced forward over prompt + gen_ids[:-1].

        Returns float32 logits of shape (len(gen_ids), vocab_size) on CPU.
        """
        self.control.reset_traces()
        self.control.record = record_traces
        self.control.record_full_probs = False

        if len(gen_ids) > 1:
            seq = torch.cat(
                [prompt_ids.to(self.device), torch.tensor([gen_ids[:-1]], dtype=torch.long, device=self.device)],
                dim=1,
            )
        else:
            seq = prompt_ids.to(self.device)

        n_gen = len(gen_ids)
        out = self.model(input_ids=seq, cache=None, use_cache=False, logits_to_keep=n_gen)
        torch.cuda.synchronize()
        logits = out.logits[0].float().cpu()
        traces = self.control.export_arrays() if record_traces else None
        return logits, traces

    def close(self):
        self.disk_ngram.close()
        self.expert_store.close()
