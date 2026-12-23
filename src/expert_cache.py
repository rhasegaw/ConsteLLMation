"""v2 Constellation CPU-Hybrid AVX2 MoE Executor & W-TinyLFU Two-Tier RAM Cache.

Unified 100% Bit-Exact Lut4 Architecture (Zero Weight Quantization):
  1. Single-File 4 KiB-Aligned `.pack` Reader (`D:\\Models\\Qwen4-35B-A3B-packed\\`):
     - Pure I/O thread pool (`_io_exec`, QD=6) saturates `D:` USB SSD at full 1.85 GB/s line rate
       with 1 aligned read of `4.09 MiB` per miss, pipelining blobs straight to `_cpu_exec` (16T)!
  2. Unified Bit-Exact 4-Bit-LUT Execution (`lut4_moe_forward_batch`, `4.570 MiB/star`):
     - Every expert (Tier-1 AND Scratch) runs through the EXACT same batch-invariant Lut4 kernel
       in sorted `eid` order -> guarantees 100% bit-for-bit greedy equivalence (`B=1 == lin4 == tree8`)!
     - `70–85 GB/s` BF16-equiv in exact `512`-neuron mode; `125–133 GB/s` in Goldmine-3 `up`-guided
       sparse `192 / 256`-neuron mode!
  3. W-TinyLFU Exclusive Two-Tier Constellation Pool (Zero Cyclic LRU Thrashing!):
     - Tier 1 (`~35%` usable RAM, `24–36` stars/layer = `960–1,440` hot Lut4 stars): 2-hit/3-hit gated
       admission + zero-copy spare-slot background demotion (`evict_comp_time_s = 0.000s`!).
     - Tier 2 (`~65%` usable RAM, `54–80+` stars/layer = `2,160–3,200+` `.pack` stars): LFU-guarded
       admission prevents 1-hit tail scans from evicting proven multi-hit Constellation stars!
  4. True GPU/CPU Layer Overlap:
     - Single reusable pinned staging buffer + async worker submission (`stage_d2h_and_submit`)
       overlaps CPU AVX2 MoE concurrently with GPU Shared Expert + Layer L+1 H2D DMA!
"""

from __future__ import annotations

import ctypes
import gc
import json
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
import torch
import zstandard as zstd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from build_cpu_kernel import build_dll
from qwen4_streaming import SafetensorsIndex, TensorSliceInfo, ThreadLocalFilePool

DEFAULT_PACK_DIR = Path(r"D:\Models\Qwen4-35B-A3B-packed")
DEFAULT_PROFILES_PATH = DEFAULT_PACK_DIR / "constellation_profiles.json"
DEFAULT_LAST_SESSION_PATH = DEFAULT_PACK_DIR / "last_session_stars.json"

H_DIM = 2048
I_DIM = 512
GU_ELEMS = 2 * I_DIM * H_DIM       # 2,097,152 BF16 = 4.00 MiB
DN_ELEMS = H_DIM * I_DIM           # 1,048,576 BF16 = 2.00 MiB
EXPERT_ELEMS = GU_ELEMS + DN_ELEMS # 3,145,728 BF16 = 6.00 MiB
GU_BYTES = GU_ELEMS * 2
DN_BYTES = DN_ELEMS * 2
EXPERT_BYTES = EXPERT_ELEMS * 2

_CACHED_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()


def get_cpu_moe_lib() -> ctypes.CDLL:
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    with _LIB_LOCK:
        if _CACHED_LIB is not None:
            return _CACHED_LIB
        dll_path = build_dll(force=False)
        lib = ctypes.CDLL(str(dll_path))

        lib.lut4_expert_nbytes.argtypes = []
        lib.lut4_expert_nbytes.restype = ctypes.c_uint64

        lib.lut4_pack_from_rot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.lut4_pack_from_rot.restype = ctypes.c_int

        lib.lut4_pack_from_rot_opt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.lut4_pack_from_rot_opt.restype = ctypes.c_int

        lib.lut4_pack_from_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.lut4_pack_from_bf16.restype = ctypes.c_int

        lib.lut4_unpack_to_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.lut4_unpack_to_bf16.restype = None

        lib.lut4_unpack_to_gpu_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.lut4_unpack_to_gpu_bf16.restype = None

        lib.lut4_unpack_to_rot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.lut4_unpack_to_rot.restype = None

        lib.bf16_moe_forward_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.bf16_moe_forward_batch.restype = None

        lib.lut4_moe_forward_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.lut4_moe_forward_batch.restype = None

        lib.bf16_rot_split_avx2.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int
        ]
        lib.bf16_rot_split_avx2.restype = None

        lib.bf16_rot_merge_avx2.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int
        ]
        lib.bf16_rot_merge_avx2.restype = None

        lib.bf16_moe_get_max_threads.argtypes = []
        lib.bf16_moe_get_max_threads.restype = ctypes.c_int

        lib.bf16_linear_cpu.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.bf16_linear_cpu.restype = None

        _CACHED_LIB = lib
        return lib


class PackedExpertStore:
    """Strictly read-only single-file 4 KiB-aligned `rot_exp_only + zstd-1` expert reader."""

    def __init__(self, pack_dir: Path | str = DEFAULT_PACK_DIR):
        self.pack_dir = Path(pack_dir)
        self.index_path = self.pack_dir / "index.json"
        if not self.index_path.exists():
            raise FileNotFoundError(f"Packed expert index not found: {self.index_path}")
        with open(self.index_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.pack_path = str(self.pack_dir / meta["pack_file"])
        if not Path(self.pack_path).exists():
            raise FileNotFoundError(f"Packed expert file not found: {self.pack_path}")
        self.entries: list[list[list[int]]] = meta["entries"]
        self.num_layers = int(meta["num_layers"])
        self.experts_per_layer = int(meta["experts_per_layer"])
        self._pool = ThreadLocalFilePool()

    def read_compressed(self, layer_idx: int, expert_idx: int) -> tuple[bytes, int]:
        """Single aligned SSD read returning `(raw_blob_bytes, exp_comp_size)`."""
        offset, comp_sz, exp_sz, lo_sz = self.entries[layer_idx][expert_idx]
        buf = bytearray(comp_sz)
        fh = self._pool.get(self.pack_path)
        fh.seek(offset)
        got = fh.readinto(buf)
        if got != comp_sz:
            raise IOError(f"Short pack read L{layer_idx} E{expert_idx}: {got}/{comp_sz}")
        return bytes(buf), exp_sz

    def close(self):
        self._pool.close_all()


class TwoTierCPUExpertCache:
    """v2 W-TinyLFU Constellation Cache + Unified Bit-Exact 4-Bit-LUT AVX2 MoE Executor."""

    def __init__(
        self,
        st_index: SafetensorsIndex,
        num_layers: int = 40,
        tier1_experts: int = 1000,
        tier2_experts: int = 2400,
        io_threads: int = 4,
        decomp_threads: int = 16,
        num_omp_threads: int = 0,
        pack_dir: Path | str | None = DEFAULT_PACK_DIR,
        neuron_top_m: int = 512,
        ssd_skip_cov: float = 1.0,
        zero_stall_decode: bool = False,
        zero_stall_floor: float = 0.50,
        batch_coalesce_cov: float = 1.0,
        batch_coalesce_root_cov: float = 1.0,
    ):
        self.st_index = st_index
        self.num_layers = num_layers
        self.neuron_top_m = int(neuron_top_m)
        self.ssd_skip_cov = max(0.0, min(1.0, float(ssd_skip_cov)))
        self.zero_stall_decode = bool(zero_stall_decode)
        self.zero_stall_floor = max(0.10, min(0.95, float(zero_stall_floor)))
        self.batch_coalesce_cov = max(0.10, min(1.0, float(batch_coalesce_cov)))
        self.batch_coalesce_root_cov = max(0.10, min(1.0, float(batch_coalesce_root_cov)))
        self.boundary_protect_layers = 3
        # Two-stage live coverage self-defense guard (set dynamically per-pass by engine, zero overhead!)
        # 0 = off, 1 = Stage 1 Soft Guard (disable pruning/coalescing, KEEP zero_stall=True),
        # 2 = Stage 2 Hard Guard (force synchronous SSD fallback reads under severe collapse danger).
        self._guard_level: int = 0
        self._guard_override_active: bool = False
        self._guard_safe_cov: float = 0.75
        self.tier1_per_layer = max(8, int(tier1_experts) // num_layers)
        self.tier2_per_layer = max(0, int(tier2_experts) // num_layers)
        self.tier1_cap = self.tier1_per_layer * num_layers
        self.tier2_cap = self.tier2_per_layer * num_layers

        self.lib = get_cpu_moe_lib()
        self.lut4_bytes = int(self.lib.lut4_expert_nbytes())
        max_hw = self.lib.bf16_moe_get_max_threads()
        # Optimal DDR5 thread count on 20C Ultra 7 265 is 16 (leaves 4 cores free for WDDM + Python + translator!)
        self.num_omp_threads = num_omp_threads if num_omp_threads > 0 else min(16, max(1, max_hw - 2))

        self.pack_store: PackedExpertStore | None = None
        if pack_dir is not None:
            try:
                self.pack_store = PackedExpertStore(pack_dir)
            except FileNotFoundError:
                self.pack_store = None

        self.gate_up_info: list[TensorSliceInfo] = []
        self.down_info: list[TensorSliceInfo] = []
        for l in range(num_layers):
            gu = st_index.tensors[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
            dn = st_index.tensors[f"model.language_model.layers.{l}.mlp.experts.down_proj"]
            self.gate_up_info.append(gu)
            self.down_info.append(dn)

        # Tier 1: Bit-exact 4-bit-LUT slab (4.570 MiB/star) + 32 spare zero-copy demotion/promotion slots!
        self._num_spare_slots = 32
        self._total_t1_slots = self.tier1_cap + self._num_spare_slots
        self._tier1_pool = np.empty((self._total_t1_slots, self.lut4_bytes), dtype=np.uint8)
        self._tier1_base_ptr = int(self._tier1_pool.ctypes.data)

        self._free_slots_per_layer: list[list[int]] = [
            list(range((l + 1) * self.tier1_per_layer - 1, l * self.tier1_per_layer - 1, -1))
            for l in range(num_layers)
        ]
        self._spare_slots: list[int] = list(range(self.tier1_cap, self._total_t1_slots))
        self._spare_lock = threading.Lock()

        self._tier1_lru: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(num_layers)]
        # Capped aging LFU counts (0..8) -> protects hot Constellation stars while adapting to topic pivots!
        self._access_counts: list[dict[int, int]] = [{} for _ in range(num_layers)]

        # Unified Lut4 scratch slab (48 slots x 4.57 MiB = 219 MiB, pre-touched!)
        self._scratch_cap = 48
        self._scratch_pool = np.zeros((self._scratch_cap, self.lut4_bytes), dtype=np.uint8)
        self._scratch_base_ptr = int(self._scratch_pool.ctypes.data)

        # Tier 2 (EXCLUSIVE of Tier 1): GLOBAL flexible Decode-SLRU pool of `(layer_idx, eid) -> (blob, exp_sz)`
        # Global pooling lets wider shallow/deep layers (L0-9, L30-39) borrow unused slots from tighter mid layers!
        self._t2_lock = threading.Lock()
        self._tier2_lru: OrderedDict[tuple[int, int], tuple[bytes, int]] = OrderedDict()

        # Separate thread pools: pure SSD I/O (`_io_exec`) vs pure CPU decode (`_cpu_exec`)!
        self._demote_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exp_demote")
        self._tls = threading.local()
        self._pool = ThreadLocalFilePool()
        self._io_exec = ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="exp_ssd")
        self._cpu_exec = ThreadPoolExecutor(max_workers=decomp_threads, thread_name_prefix="exp_dec")
        self._async_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moe_async")

        # Pre-allocated scratch buffers for zero-alloc _run_cpu_moe_core hot path!
        self._lut_ptrs_buf = np.empty(64, dtype=np.uint64)
        self._exp_offs_buf = np.empty(65, dtype=np.int32)
        self._tok_idx_buf = np.empty(512, dtype=np.int32)
        self._tok_w_buf = np.empty(512, dtype=np.float32)

        # Single reusable pinned activation staging buffers (up to 64 tokens!)
        self._pin_cap = 64
        self._x_pin = torch.empty((self._pin_cap, H_DIM), dtype=torch.float32, pin_memory=True)
        self._y_pin = torch.empty((self._pin_cap, H_DIM), dtype=torch.float32, pin_memory=True)
        self._idx_pin = torch.empty((self._pin_cap, 8), dtype=torch.int32, pin_memory=True)
        self._w_pin = torch.empty((self._pin_cap, 8), dtype=torch.float32, pin_memory=True)
        self._l1_scale_pin = torch.ones((self._pin_cap,), dtype=torch.float32, pin_memory=True)

        # Self-healing non-blocking background SSD prefetcher + Tier-2->Tier-1 promoter (idle windows only!)
        self._t1_idle_lock = threading.Lock()
        self._bg_lock = threading.Lock()
        self._bg_cond = threading.Condition(self._bg_lock)
        self._bg_queue: dict[tuple[int, int], float] = {}
        self._bg_prom_queue: dict[tuple[int, int], float] = {}
        self._bg_max_queue = 512
        self._fg_io_active = 0
        self._fg_pass_active = 0
        self._bg_stop = False
        self._bg_thread: threading.Thread | None = None
        if self.pack_store is not None and self.tier2_cap > 0:
            self._bg_thread = threading.Thread(
                target=self._bg_prefetch_loop, name="exp_bg_prefetch", daemon=True
            )
            self._bg_thread.start()

        # Self-healing background Tier-2 -> Tier-1 pre-decoder (0 ms foreground decomp stall!)
        self._bg_prom_lock = threading.Lock()
        self._bg_prom_inflight: set[tuple[int, int]] = set()
        self._bg_prom_ready: list[tuple[int, int, int]] = []  # (layer_idx, eid, predecoded_slot)
        self._bg_prom_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exp_prom")

        # Per-layer weighted frequency histograms for GPU L1 Hot-Star Cache
        self._prefill_freq: list[dict[int, float]] = [{} for _ in range(num_layers)]
        self._decode_freq: list[dict[int, float]] = [{} for _ in range(num_layers)]

        self.reset_stats()

    def begin_foreground_pass(self) -> None:
        """Pause background Python prefetch/promote threads during active decode (zero GIL contention!)."""
        with self._bg_lock:
            self._fg_pass_active += 1
        # Wait for any in-progress O(1) idle Tier-1 dict install to finish before touching _tier1_lru!
        with self._t1_idle_lock:
            pass

    def end_foreground_pass(self) -> None:
        """Resume background SSD prefetching & Tier-2->Tier-1 promotion in idle gaps between turns."""
        with self._bg_lock:
            if self._fg_pass_active > 0:
                self._fg_pass_active -= 1
            if self._fg_pass_active == 0 and self._fg_io_active == 0 and (self._bg_queue or self._bg_prom_queue):
                self._bg_cond.notify()

    def _enqueue_bg_prefetch(self, layer_idx: int, items: dict[int, float]) -> None:
        if self._bg_thread is None or not items:
            return
        with self._bg_lock:
            q = self._bg_queue
            for eid, prio in items.items():
                key = (layer_idx, eid)
                prev = q.get(key)
                if prev is None or prio > prev:
                    q[key] = prio
            if len(q) > self._bg_max_queue:
                top_items = sorted(q.items(), key=lambda kv: kv[1], reverse=True)[: self._bg_max_queue]
                q.clear()
                q.update(top_items)
            if self._fg_pass_active == 0 and self._fg_io_active == 0:
                self._bg_cond.notify()

    def _enqueue_bg_prom_queue(self, layer_idx: int, items: list[tuple[float, int]]) -> None:
        """Record Tier-2 stars for zero-stall idle-window Tier-2->Tier-1 Lut4 promotion."""
        if self._bg_thread is None or not items:
            return
        with self._bg_lock:
            q = self._bg_prom_queue
            for prio, eid in items:
                key = (layer_idx, eid)
                prev = q.get(key)
                if prev is None or prio > prev:
                    q[key] = prio
            if len(q) > self._bg_max_queue:
                top_items = sorted(q.items(), key=lambda kv: kv[1], reverse=True)[: self._bg_max_queue]
                q.clear()
                q.update(top_items)
            if self._fg_pass_active == 0 and self._fg_io_active == 0:
                self._bg_cond.notify()

    def _bg_prefetch_loop(self) -> None:
        """Non-blocking idle-window background healer:
          1. Promotes queued Tier-2 zstd-1 stars into zero-decode Tier-1 Lut4 slots (0 ms foreground decomp!).
          2. Streams skipped SSD misses into Tier-2 RAM and queues them straight for Tier-1 promotion!
        """
        assert self.pack_store is not None
        while True:
            with self._bg_lock:
                while (not self._bg_stop) and (
                    (not self._bg_queue and not self._bg_prom_queue)
                    or self._fg_io_active > 0
                    or self._fg_pass_active > 0
                ):
                    self._bg_cond.wait(timeout=0.05)
                if self._bg_stop:
                    return
                if self._fg_io_active > 0 or self._fg_pass_active > 0:
                    continue

            if self._bg_prom_queue:
                prom_batch: list[tuple[int, int]] = []
                with self._bg_lock:
                    while len(prom_batch) < 4 and self._bg_prom_queue and self._fg_pass_active == 0:
                        pk = max(self._bg_prom_queue.items(), key=lambda kv: kv[1])[0]
                        del self._bg_prom_queue[pk]
                        prom_batch.append(pk)
                for prom_key in prom_batch:
                    if self._fg_pass_active > 0 or self._bg_stop:
                        break
                    layer_idx, eid = prom_key
                    with self._t1_idle_lock:
                        if self._fg_pass_active > 0 or eid in self._tier1_lru[layer_idx]:
                            continue
                    with self._t2_lock:
                        t2_entry = self._tier2_lru.get(prom_key)
                    if t2_entry is None:
                        continue
                    spare = None
                    with self._spare_lock:
                        if len(self._spare_slots) > 4:
                            spare = self._spare_slots.pop()
                    if spare is None:
                        break
                    ok = False
                    try:
                        blob, exp_sz = t2_entry
                        self._decode_blob_to_lut4(blob, exp_sz, self._slot_ptr(spare), compute_norms=1)
                        ok = True
                    except Exception:
                        ok = False
                    if not ok:
                        with self._spare_lock:
                            self._spare_slots.append(spare)
                        continue
                    installed = False
                    with self._t1_idle_lock:
                        if self._fg_pass_active == 0:
                            self._install_predecoded_t1_slot(layer_idx, eid, spare)
                            installed = True
                    if not installed:
                        with self._bg_prom_lock:
                            self._bg_prom_ready.append((layer_idx, eid, spare))
                    else:
                        self.t2_bg_promoted += 1

            # 2. Idle-window parallel QD=4 SSD -> Tier-2 prefetch (+ queue straight for Tier-1 promotion!)
            ssd_batch: list[tuple[tuple[int, int], float]] = []
            with self._bg_lock:
                while len(ssd_batch) < 4 and self._bg_queue and self._fg_pass_active == 0 and self._fg_io_active == 0:
                    sk, sp = max(self._bg_queue.items(), key=lambda kv: kv[1])
                    del self._bg_queue[sk]
                    ssd_batch.append((sk, sp))
            if ssd_batch:
                to_read: list[tuple[tuple[int, int], float]] = []
                for sk, sp in ssd_batch:
                    layer_idx, eid = sk
                    with self._t1_idle_lock:
                        if self._fg_pass_active > 0 or eid in self._tier1_lru[layer_idx]:
                            continue
                    with self._t2_lock:
                        if sk in self._tier2_lru:
                            continue
                    to_read.append((sk, sp))
                if to_read and self._fg_pass_active == 0 and self._fg_io_active == 0 and not self._bg_stop:
                    try:
                        futs = {
                            self._io_exec.submit(self.pack_store.read_compressed, sk[0], sk[1]): (sk, sp)
                            for sk, sp in to_read
                        }
                    except RuntimeError:
                        return
                    for fut in as_completed(futs):
                        sk, sp = futs[fut]
                        try:
                            blob, exp_sz = fut.result()
                        except Exception:
                            continue
                        with self._t2_lock:
                            if sk not in self._tier2_lru:
                                self._insert_tier2_lru_locked(sk[0], sk[1], (blob, exp_sz), is_prefill=False)
                        self.ssd_bg_prefetched += 1
                        with self._bg_lock:
                            prev = self._bg_prom_queue.get(sk)
                            if prev is None or sp > prev:
                                self._bg_prom_queue[sk] = sp

    def reset_prefill_freq(self) -> None:
        for l in range(self.num_layers):
            self._prefill_freq[l].clear()

    def decay_decode_freq(self, factor: float = 0.5) -> None:
        for l in range(self.num_layers):
            d = self._decode_freq[l]
            for k in list(d.keys()):
                nv = d[k] * factor
                if nv < 0.05:
                    del d[k]
                else:
                    d[k] = nv

    def decay_access_counts(self) -> None:
        """Age Tier-1 LFU counts on new turn/topic switch so stale stars never deadlock eviction!"""
        for l in range(self.num_layers):
            c = self._access_counts[l]
            for k in list(c.keys()):
                nv = c[k] >> 1
                if nv == 0:
                    del c[k]
                else:
                    c[k] = nv

    def get_top_l1_candidates(
        self, layer_idx: int, k: int, use_decode_freq: bool = True, ram_only: bool = False
    ) -> list[int]:
        """Return deterministic top-k hottest expert IDs for GPU L1 at `layer_idx`."""
        pf = self._prefill_freq[layer_idx]
        if not use_decode_freq:
            scores = pf
        else:
            df = self._decode_freq[layer_idx]
            scores = dict(pf)
            for eid, val in df.items():
                scores[eid] = scores.get(eid, 0.0) + 1.5 * val
        if not scores:
            return []
        if ram_only:
            lru = self._tier1_lru[layer_idx]
            with self._t2_lock:
                t2 = self._tier2_lru
                filtered = [
                    (eid, sc)
                    for eid, sc in scores.items()
                    if (eid in lru) or ((layer_idx, eid) in t2)
                ]
            if not filtered:
                return []
            filtered.sort(key=lambda kv: (-kv[1], kv[0]))
            return [eid for eid, _ in filtered[:k]]
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [eid for eid, _ in ranked[:k]]

    def unpack_expert_for_gpu_l1(
        self,
        layer_idx: int,
        eid: int,
        dst_gu_u16: np.ndarray,
        dst_dnT_u16: np.ndarray,
    ) -> None:
        """Unpack 100% bit-exact BF16 expert (gu[1024, 2048], dnT[512, 2048]) for GPU L1."""
        lru = self._tier1_lru[layer_idx]
        if eid in lru:
            slot = lru[eid]
            self.lib.lut4_unpack_to_gpu_bf16(
                self._slot_ptr(slot), dst_gu_u16.ctypes.data, dst_dnT_u16.ctypes.data
            )
            return

        t2_entry = None
        with self._t2_lock:
            t2_entry = self._tier2_lru.get((layer_idx, eid))

        if t2_entry is not None:
            blob, exp_sz = t2_entry
            tmp_ptr = self._scratch_ptr(self._scratch_cap - 1)
            self._decode_blob_to_lut4(blob, exp_sz, tmp_ptr, compute_norms=0)
            self.lib.lut4_unpack_to_gpu_bf16(tmp_ptr, dst_gu_u16.ctypes.data, dst_dnT_u16.ctypes.data)
            return

        if self.pack_store is not None:
            blob, exp_sz = self.pack_store.read_compressed(layer_idx, eid)
            tmp_ptr = self._scratch_ptr(self._scratch_cap - 1)
            self._decode_blob_to_lut4(blob, exp_sz, tmp_ptr, compute_norms=0)
            self.lib.lut4_unpack_to_gpu_bf16(tmp_ptr, dst_gu_u16.ctypes.data, dst_dnT_u16.ctypes.data)
            return

        # Direct safetensors fallback
        tmp_ptr = self._scratch_ptr(self._scratch_cap - 1)
        self._read_safetensors_into_lut4(layer_idx, eid, tmp_ptr)
        self.lib.lut4_unpack_to_gpu_bf16(tmp_ptr, dst_gu_u16.ctypes.data, dst_dnT_u16.ctypes.data)

    def _get_dctx(self) -> zstd.ZstdDecompressor:
        dctx = getattr(self._tls, "dctx", None)
        if dctx is None:
            dctx = zstd.ZstdDecompressor()
            self._tls.dctx = dctx
        return dctx

    def _get_cctx(self) -> zstd.ZstdCompressor:
        cctx = getattr(self._tls, "cctx", None)
        if cctx is None:
            cctx = zstd.ZstdCompressor(level=1)
            self._tls.cctx = cctx
        return cctx

    def set_guard_level(self, level: int, safe_cov: float = 0.75) -> None:
        """Set Two-Stage self-defense guard: 0=off, 1=soft (Top-8 + zero_stall), 2=hard (Top-8 + sync SSD)."""
        self._guard_level = max(0, min(2, int(level)))
        self._guard_override_active = self._guard_level > 0
        self._guard_safe_cov = max(0.50, min(1.0, float(safe_cov)))

    def set_guard_override(self, active: bool, safe_cov: float = 0.75) -> None:
        """Backwards-compatible helper (True -> Stage 2 Hard Guard, False -> Off)."""
        self.set_guard_level(2 if active else 0, safe_cov=safe_cov)

    def total_tier1_used(self) -> int:
        return sum(len(d) for d in self._tier1_lru)

    def reset_stats(self):
        self.tier1_hits = 0
        self.tier2_hits = 0
        self.ssd_misses = 0
        self.gpu_l1_hits = 0
        self.ssd_skipped_calls = 0
        self.ssd_bg_prefetched = 0
        self.t2_bg_promoted = 0
        self.nucleus_pruned_calls = 0
        self.total_cov_sum = 0.0
        self.total_cov_tokens = 0
        self.total_root_cov_sum = 0.0
        self.total_root_cov_tokens = 0
        self.sync_fallback_tokens = 0
        self.total_expert_calls = 0
        self.total_gemm_time_s = 0.0
        self.total_ssd_time_s = 0.0
        self.total_decomp_time_s = 0.0
        self.total_evict_comp_time_s = 0.0
        self.total_transfer_time_s = 0.0

    def get_stats(self) -> dict[str, Any]:
        total = max(1, self.tier1_hits + self.tier2_hits + self.ssd_misses)
        ram_hits = self.tier1_hits + self.tier2_hits
        t1_used = sum(len(d) for d in self._tier1_lru)
        with self._t2_lock:
            t2_used = len(self._tier2_lru)
        total_with_l1 = max(1, self.gpu_l1_hits + self.tier1_hits + self.tier2_hits + self.ssd_misses)
        return {
            "pack_store": self.pack_store is not None,
            "tier1_format": "lut4_bitexact",
            "neuron_top_m": self.neuron_top_m,
            "ssd_skip_cov": self.ssd_skip_cov,
            "zero_stall_decode": self.zero_stall_decode,
            "zero_stall_floor": self.zero_stall_floor,
            "tier1_cap": self.tier1_cap,
            "tier2_cap": self.tier2_cap,
            "tier1_per_layer": self.tier1_per_layer,
            "tier2_per_layer": self.tier2_per_layer,
            "tier1_used": t1_used,
            "tier2_used": t2_used,
            "total_ram_used": t1_used + t2_used,
            "gpu_l1_hits": self.gpu_l1_hits,
            "gpu_l1_hit_rate": round(self.gpu_l1_hits / total_with_l1, 4),
            "tier1_hits": self.tier1_hits,
            "tier2_hits": self.tier2_hits,
            "ssd_misses": self.ssd_misses,
            "ssd_skipped_calls": self.ssd_skipped_calls,
            "ssd_bg_prefetched": self.ssd_bg_prefetched,
            "t2_bg_promoted": self.t2_bg_promoted,
            "nucleus_pruned_calls": self.nucleus_pruned_calls,
            "mean_token_cov": round(
                (self.total_cov_sum / self.total_cov_tokens) if self.total_cov_tokens > 0 else 1.0,
                4,
            ),
            "mean_root_cov": round(
                (self.total_root_cov_sum / self.total_root_cov_tokens) if self.total_root_cov_tokens > 0 else 1.0,
                4,
            ),
            "sync_fallback_rate": round(self.sync_fallback_tokens / max(1, self.total_cov_tokens), 4),
            "ram_hit_rate": round(ram_hits / total, 4),
            "tier1_hit_rate": round(self.tier1_hits / total, 4),
            "tier2_hit_rate": round(self.tier2_hits / total, 4),
            "ssd_miss_rate": round(self.ssd_misses / total, 4),
            "gemm_time_s": round(self.total_gemm_time_s, 4),
            "ssd_time_s": round(self.total_ssd_time_s, 4),
            "decomp_time_s": round(self.total_decomp_time_s, 4),
            "evict_comp_time_s": round(self.total_evict_comp_time_s, 4),
            "transfer_time_s": round(self.total_transfer_time_s, 4),
        }

    def recent_ram_hit_rate(self) -> float:
        total = self.tier1_hits + self.tier2_hits + self.ssd_misses
        if total == 0:
            return 0.0
        return (self.tier1_hits + self.tier2_hits) / total

    def _slot_ptr(self, slot_idx: int) -> int:
        return self._tier1_base_ptr + slot_idx * self.lut4_bytes

    def _scratch_ptr(self, idx: int) -> int:
        return self._scratch_base_ptr + idx * self.lut4_bytes

    def _decode_blob_to_lut4(self, blob: bytes, exp_sz: int, dst_ptr: int, compute_norms: int = 1) -> None:
        dctx = self._get_dctx()
        exp_bytes = dctx.decompress(memoryview(blob)[:exp_sz], max_output_size=EXPERT_ELEMS)
        exp_arr = np.frombuffer(exp_bytes, dtype=np.uint8)
        lo_arr = np.frombuffer(blob, dtype=np.uint8, count=EXPERT_ELEMS, offset=exp_sz)
        rc = self.lib.lut4_pack_from_rot_opt(exp_arr.ctypes.data, lo_arr.ctypes.data, dst_ptr, compute_norms)
        if rc < 0:
            raise RuntimeError("Lut4 escape buffer overflow!")

    def _read_safetensors_into_lut4(self, layer_idx: int, expert_idx: int, dst_ptr: int) -> None:
        raw_buf = getattr(self._tls, "raw_u16", None)
        if raw_buf is None:
            raw_buf = np.empty(EXPERT_ELEMS, dtype=np.uint16)
            self._tls.raw_u16 = raw_buf
        mv = memoryview(raw_buf.view(np.uint8))
        gu_info = self.gate_up_info[layer_idx]
        dn_info = self.down_info[layer_idx]
        fh_gu = self._pool.get(gu_info.file_path)
        fh_gu.seek(gu_info.abs_offset + expert_idx * GU_BYTES)
        fh_gu.readinto(mv[:GU_BYTES])
        fh_dn = self._pool.get(dn_info.file_path)
        fh_dn.seek(dn_info.abs_offset + expert_idx * DN_BYTES)
        fh_dn.readinto(mv[GU_BYTES:])
        self.lib.lut4_pack_from_bf16(raw_buf.ctypes.data, raw_buf.ctypes.data + GU_BYTES, dst_ptr)

    def _insert_tier2_lru_locked(self, layer_idx: int, eid: int, item: tuple[bytes, int], is_prefill: bool = False) -> None:
        """Global Decode-SLRU Tier-2 admission across all 40 layers.

        - Prefill experts (`count == 0`) fill empty slots cleanly and yield immediately to ANY decode expert.
        - Decode experts (`cand_cnt >= 1`) evict the lowest-count victim among the oldest 32 entries,
          never letting a 1-hit tail expert evict a proven 2+ hit decode Constellation star!
        """
        t2 = self._tier2_lru
        if self.tier2_cap <= 0:
            return
        key = (layer_idx, eid)
        if key in t2:
            if not is_prefill:
                t2.move_to_end(key)
            return
        if len(t2) < self.tier2_cap:
            t2[key] = item
            return
        if is_prefill:
            return

        cand_cnt = self._access_counts[layer_idx].get(eid, 1)
        victim_key = None
        victim_cnt = 1 << 30
        checked = 0
        for old_k in t2.keys():
            c = self._access_counts[old_k[0]].get(old_k[1], 0)
            if c < victim_cnt:
                victim_cnt = c
                victim_key = old_k
                if victim_cnt == 0:
                    break
            checked += 1
            if checked >= 32:
                break

        if victim_key is not None and cand_cnt >= victim_cnt:
            del t2[victim_key]
            t2[key] = item

    def _bg_demote_slot_worker(self, layer_idx: int, victim_eid: int, victim_slot: int) -> None:
        try:
            exp_buf = getattr(self._tls, "dem_exp", None)
            if exp_buf is None:
                exp_buf = np.empty(EXPERT_ELEMS, dtype=np.uint8)
                self._tls.dem_exp = exp_buf
            lo_buf = getattr(self._tls, "dem_lo", None)
            if lo_buf is None:
                lo_buf = np.empty(EXPERT_ELEMS, dtype=np.uint8)
                self._tls.dem_lo = lo_buf

            self.lib.lut4_unpack_to_rot(
                self._slot_ptr(victim_slot), exp_buf.ctypes.data, lo_buf.ctypes.data
            )
            comp_exp = self._get_cctx().compress(memoryview(exp_buf))
            blob = comp_exp + lo_buf.tobytes()
            exp_sz = len(comp_exp)
            with self._t2_lock:
                self._insert_tier2_lru_locked(layer_idx, victim_eid, (blob, exp_sz), is_prefill=False)
        finally:
            with self._spare_lock:
                self._spare_slots.append(victim_slot)

    def _alloc_tier1_slot(self, layer_idx: int, cand_cnt: int, protected_eids: set[int]) -> int | None:
        free = self._free_slots_per_layer[layer_idx]
        if free:
            return free.pop()

        lru = self._tier1_lru[layer_idx]
        counts = self._access_counts[layer_idx]

        victim_eid = None
        victim_cnt = 1 << 30
        checked = 0
        scanned: list[int] = []
        for eid in lru.keys():
            if eid in protected_eids:
                continue
            c = counts.get(eid, 0)
            scanned.append(eid)
            if c < victim_cnt:
                victim_cnt = c
                victim_eid = eid
                if victim_cnt == 0:
                    break
            checked += 1
            if checked >= 12:
                break

        # Clock-Pro / TinyLFU aging: if incoming candidate loses to hotter LRU victims, age those
        # cold-tail victims down by 1 so Tier-1 adapts cleanly across topic/language switches!
        if victim_eid is None:
            return None
        if cand_cnt < victim_cnt:
            for s_eid in scanned:
                sc = counts.get(s_eid, 0)
                if sc > 1:
                    counts[s_eid] = sc - 1
                elif sc == 1:
                    del counts[s_eid]
            # Still allow eviction of the coldest tail star if victim_cnt <= 2 (prevents cache freeze!)
            if victim_cnt > 2:
                return None

        victim_slot = lru.pop(victim_eid)
        if self.tier2_per_layer > 0:
            spare = None
            with self._spare_lock:
                if self._spare_slots:
                    spare = self._spare_slots.pop()
            if spare is not None:
                self._demote_exec.submit(self._bg_demote_slot_worker, layer_idx, victim_eid, victim_slot)
                return spare
        return victim_slot

    def _fetch_pointers(
        self,
        layer_idx: int,
        unique_eids: list[int],
        promote_set: set[int] | None,
        is_prefill: bool = False,
    ) -> list[int]:
        """Resolve unified Lut4 pointers for all `unique_eids` in sorted order."""
        lru = self._tier1_lru[layer_idx]
        counts = self._access_counts[layer_idx]
        protected = set(unique_eids)

        ptrs: dict[int, int] = {}
        t2_jobs: list[tuple[int, bytes, int, int, int | None]] = []
        ssd_jobs: list[tuple[int, int, int | None, bool]] = []
        scratch_cursor = 0

        for eid in unique_eids:
            # Never inflate access_counts during prefill boilerplate!
            if not is_prefill:
                new_cnt = min(counts.get(eid, 0) + 1, 8)
                counts[eid] = new_cnt
            else:
                new_cnt = counts.get(eid, 0)

            # 1. Tier-1 Hit (instant!)
            if eid in lru:
                slot = lru[eid]
                if not is_prefill:
                    lru.move_to_end(eid)
                ptrs[eid] = self._slot_ptr(slot)
                self.tier1_hits += 1
                continue

            has_free_t1 = len(self._free_slots_per_layer[layer_idx]) > 0
            want_t1 = (not is_prefill and (has_free_t1 or new_cnt >= 1)) or (
                is_prefill and has_free_t1 and (promote_set is None or eid in promote_set)
            )

            # 2. Tier-2 Check (global flexible compressed Constellation!)
            t2_key = (layer_idx, eid)
            t2_entry = None
            with self._t2_lock:
                t2 = self._tier2_lru
                if t2_key in t2:
                    t2_entry = t2[t2_key]
                    if not is_prefill:
                        t2.move_to_end(t2_key)

            if t2_entry is not None:
                self.tier2_hits += 1
                blob, exp_sz = t2_entry
                slot = self._alloc_tier1_slot(layer_idx, new_cnt, protected) if want_t1 else None
                if slot is not None:
                    with self._t2_lock:
                        self._tier2_lru.pop(t2_key, None)
                    dst_ptr = self._slot_ptr(slot)
                    t2_jobs.append((eid, blob, exp_sz, dst_ptr, slot))
                    ptrs[eid] = dst_ptr
                else:
                    dst_ptr = self._scratch_ptr(scratch_cursor)
                    t2_jobs.append((eid, blob, exp_sz, dst_ptr, None))
                    ptrs[eid] = dst_ptr
                    scratch_cursor += 1
            else:
                # 3. SSD Miss (Tier 3): single aligned `.pack` read!
                self.ssd_misses += 1
                admit_t1 = (has_free_t1 and ((promote_set is None) or (eid in promote_set))) or (not is_prefill)
                slot = self._alloc_tier1_slot(layer_idx, new_cnt, protected) if admit_t1 else None
                if slot is not None:
                    dst_ptr = self._slot_ptr(slot)
                    ssd_jobs.append((eid, dst_ptr, slot, False))
                    ptrs[eid] = dst_ptr
                else:
                    dst_ptr = self._scratch_ptr(scratch_cursor)
                    store_t2 = (self.tier2_per_layer > 0) and (self.pack_store is not None)
                    ssd_jobs.append((eid, dst_ptr, None, store_t2))
                    ptrs[eid] = dst_ptr
                    scratch_cursor += 1

        need_scratch_norms = 1 if self.neuron_top_m < I_DIM else 0

        # Launch pure-SSD reads (`_io_exec`) AND Tier-2 parallel decodes (`_cpu_exec`) CONCURRENTLY!
        t_io0 = time.perf_counter()
        io_fut_map: dict[Future, tuple[int, int, int | None, bool]] = {}
        if ssd_jobs:
            with self._bg_lock:
                self._fg_io_active += 1
            if self.pack_store is not None:
                for eid, dst_ptr, slot, store_t2 in ssd_jobs:
                    f = self._io_exec.submit(self.pack_store.read_compressed, layer_idx, eid)
                    io_fut_map[f] = (eid, dst_ptr, slot, store_t2)
            else:
                for eid, dst_ptr, slot, _ in ssd_jobs:
                    f = self._io_exec.submit(self._read_safetensors_into_lut4, layer_idx, eid, dst_ptr)
                    io_fut_map[f] = (eid, dst_ptr, slot, False)

        t_dec0 = time.perf_counter()
        t2_futs: list[tuple[int, int | None, Future]] = []
        for eid, blob, exp_sz, dst_ptr, slot in t2_jobs:
            cn = 1 if slot is not None else need_scratch_norms
            t2_futs.append((eid, slot, self._cpu_exec.submit(self._decode_blob_to_lut4, blob, exp_sz, dst_ptr, cn)))

        ssd_dec_futs: list[tuple[int, int | None, Future]] = []
        new_t2_items: list[tuple[int, tuple[bytes, int]]] = []
        if io_fut_map:
            try:
                if self.pack_store is not None:
                    for f in as_completed(io_fut_map):
                        eid, dst_ptr, slot, store_t2 = io_fut_map[f]
                        blob, exp_sz = f.result()
                        if store_t2:
                            new_t2_items.append((eid, (blob, exp_sz)))
                        cn = 1 if slot is not None else need_scratch_norms
                        ssd_dec_futs.append(
                            (eid, slot, self._cpu_exec.submit(self._decode_blob_to_lut4, blob, exp_sz, dst_ptr, cn))
                        )
                else:
                    for f, (eid, dst_ptr, slot, _) in io_fut_map.items():
                        f.result()
                        if slot is not None:
                            lru[eid] = slot
            finally:
                with self._bg_lock:
                    self._fg_io_active -= 1
                    if self._fg_io_active == 0 and self._bg_queue:
                        self._bg_cond.notify()

        if t2_futs:
            for eid, slot, fut in t2_futs:
                fut.result()
                if slot is not None:
                    lru[eid] = slot
            if not io_fut_map:
                self.total_decomp_time_s += time.perf_counter() - t_dec0

        if ssd_dec_futs:
            for eid, slot, fut in ssd_dec_futs:
                fut.result()
                if slot is not None:
                    lru[eid] = slot

        if new_t2_items:
            with self._t2_lock:
                for eid, item in new_t2_items:
                    self._insert_tier2_lru_locked(layer_idx, eid, item, is_prefill=is_prefill)

        if io_fut_map:
            self.total_ssd_time_s += time.perf_counter() - t_io0

        return [ptrs[eid] for eid in unique_eids]

    def _bg_promote_t2_worker(self, layer_idx: int, eid: int, blob: bytes, exp_sz: int, slot: int) -> None:
        ok = False
        try:
            self._decode_blob_to_lut4(blob, exp_sz, self._slot_ptr(slot), compute_norms=1)
            ok = True
        except Exception:
            ok = False
        finally:
            if ok:
                with self._bg_prom_lock:
                    self._bg_prom_ready.append((layer_idx, eid, slot))
                    self._bg_prom_inflight.discard((layer_idx, eid))
            else:
                with self._spare_lock:
                    self._spare_slots.append(slot)
                with self._bg_prom_lock:
                    self._bg_prom_inflight.discard((layer_idx, eid))

    def _enqueue_bg_t2_promote(self, layer_idx: int, eids: list[int]) -> None:
        """Asynchronously pre-decode hot Tier-2 experts ONLY when foreground pass is idle (zero GIL stall!)."""
        if not eids or self._fg_pass_active > 0:
            return
        for eid in eids[:2]:  # cap at 2 promotions per layer to keep CPU free for MoE GEMM
            key = (layer_idx, eid)
            with self._bg_prom_lock:
                if key in self._bg_prom_inflight or len(self._bg_prom_inflight) >= 6:
                    return
            with self._t2_lock:
                t2_entry = self._tier2_lru.get(key)
            if t2_entry is None:
                continue
            spare = None
            with self._spare_lock:
                if len(self._spare_slots) > 4:  # always keep 4 spares for demotion
                    spare = self._spare_slots.pop()
            if spare is None:
                return
            with self._bg_prom_lock:
                if key in self._bg_prom_inflight:
                    with self._spare_lock:
                        self._spare_slots.append(spare)
                    continue
                self._bg_prom_inflight.add(key)
            blob, exp_sz = t2_entry
            self._bg_prom_exec.submit(self._bg_promote_t2_worker, layer_idx, eid, blob, exp_sz, spare)

    def _install_predecoded_t1_slot(self, layer_idx: int, eid: int, new_slot: int) -> None:
        lru = self._tier1_lru[layer_idx]
        if eid in lru:
            with self._spare_lock:
                self._spare_slots.append(new_slot)
            return
        free = self._free_slots_per_layer[layer_idx]
        if free:
            old_free = free.pop()
            lru[eid] = new_slot
            with self._spare_lock:
                self._spare_slots.append(old_free)
            with self._t2_lock:
                self._tier2_lru.pop((layer_idx, eid), None)
            return

        counts = self._access_counts[layer_idx]
        cand_cnt = max(1, counts.get(eid, 1))
        victim_eid = None
        victim_cnt = 1 << 30
        checked = 0
        scanned: list[int] = []
        for old_e in lru.keys():
            c = counts.get(old_e, 0)
            scanned.append(old_e)
            if c < victim_cnt:
                victim_cnt = c
                victim_eid = old_e
                if victim_cnt == 0:
                    break
            checked += 1
            if checked >= 12:
                break
        if victim_eid is not None and (cand_cnt >= victim_cnt or victim_cnt <= 2):
            victim_slot = lru.pop(victim_eid)
            lru[eid] = new_slot
            with self._t2_lock:
                self._tier2_lru.pop((layer_idx, eid), None)
            if self.tier2_per_layer > 0:
                self._demote_exec.submit(self._bg_demote_slot_worker, layer_idx, victim_eid, victim_slot)
            else:
                with self._spare_lock:
                    self._spare_slots.append(victim_slot)
        else:
            for s_eid in scanned:
                sc = counts.get(s_eid, 0)
                if sc > 1:
                    counts[s_eid] = sc - 1
                elif sc == 1:
                    del counts[s_eid]
            with self._spare_lock:
                self._spare_slots.append(new_slot)

    def _absorb_ready_t1_promotions(self) -> None:
        """Install pre-decoded Tier-1 slots in O(1) nanoseconds on the single foreground MoE thread."""
        with self._bg_prom_lock:
            if not self._bg_prom_ready:
                return
            ready = list(self._bg_prom_ready)
            self._bg_prom_ready.clear()

        for layer_idx, eid, new_slot in ready:
            self._install_predecoded_t1_slot(layer_idx, eid, new_slot)

    def _run_cpu_moe_core(
        self,
        layer_idx: int,
        x_cpu: torch.Tensor,
        idx_cpu: np.ndarray,
        w_cpu: np.ndarray,
        is_prefill: bool,
        raw_idx_cpu: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Install any background pre-decoded Tier-1 stars in O(1) ns!
        if self._bg_prom_ready:
            self._absorb_ready_t1_promotions()

        n_tokens = int(x_cpu.shape[0])
        top_k = idx_cpu.shape[1]
        # Convert small (n_tokens x 8) numpy arrays to native Python lists ONCE (eliminates ~7 ms/pass of numpy scalar boxing!)
        idx_rows: list[list[int]] = idx_cpu.tolist()
        w_rows: list[list[float]] = w_cpu.tolist()

        # Record router probability-weighted frequency for GPU L1 Hot-Star selection
        # During decode, sampling root token t=0 scaled by n_tokens preserves exact decode-vs-prefill
        # balance for GPU L1 selection while avoiding 9x Python dict hashing!
        if is_prefill:
            freq_map = self._prefill_freq[layer_idx]
            freq_rows = raw_idx_cpu.tolist() if raw_idx_cpu is not None else idx_rows
            for t in range(n_tokens):
                r_i = freq_rows[t]
                r_w = w_rows[t]
                for k in range(top_k):
                    eid = r_i[k]
                    if eid >= 0:
                        freq_map[eid] = freq_map.get(eid, 0.0) + r_w[k]
        elif n_tokens > 0:
            freq_map = self._decode_freq[layer_idx]
            r_i = raw_idx_cpu[0].tolist() if raw_idx_cpu is not None else idx_rows[0]
            r_w = w_rows[0]
            w_mul = float(n_tokens)
            for k in range(top_k):
                eid = r_i[k]
                if eid >= 0:
                    freq_map[eid] = freq_map.get(eid, 0.0) + r_w[k] * w_mul

        use_pin = n_tokens <= self._pin_cap
        if use_pin:
            y_out_t = self._y_pin[:n_tokens]
            y_cpu = y_out_t.numpy()
            l1_scale_t = self._l1_scale_pin[:n_tokens]
            l1_scale = l1_scale_t.numpy()
        else:
            y_cpu = np.empty((n_tokens, H_DIM), dtype=np.float32)
            y_out_t = torch.from_numpy(y_cpu)
            l1_scale = np.ones((n_tokens,), dtype=np.float32)
            l1_scale_t = torch.from_numpy(l1_scale)

        by_exp: dict[int, list[tuple[int, float]]] = {}
        allow_approx = (self.ssd_skip_cov < 1.0 - 1e-6) or self.zero_stall_decode
        apply_skip = (not is_prefill) and allow_approx
        apply_prefill_skip = is_prefill and allow_approx
        is_boundary = (layer_idx < self.boundary_protect_layers) or (
            layer_idx >= self.num_layers - self.boundary_protect_layers
        )

        if apply_prefill_skip:
            # Fast Prefill SSD Handling (active ONLY when ssd_skip_cov < 1.0 or zero_stall_decode;
            # lossless mode NEVER enters here and stays 100% bit-exact synchronous!):
            # Uses all Tier-1 RAM hits free, pulls cheap Tier-2 CPU-RAM hits up to 0.85-0.90,
            # and only blocks on USB SSD when a prompt token drops below its safe coverage floor
            # (with extra protection on boundary layers and the final prompt token!).
            l1_scale.fill(1.0)
            cand_eids: set[int] = set()
            for t in range(n_tokens):
                row_i = idx_rows[t]
                for k in range(top_k):
                    eid = row_i[k]
                    if eid >= 0:
                        cand_eids.add(eid)

            lru = self._tier1_lru[layer_idx]
            lru_contains = lru.__contains__
            t1_is_warm = len(lru) >= min(24, max(8, self.tier1_per_layer // 2))

            in_t1: set[int] = set()
            in_t2: set[int] = set()
            if cand_eids:
                rem_after_t1 = []
                for eid in cand_eids:
                    if lru_contains(eid):
                        in_t1.add(eid)
                    else:
                        rem_after_t1.append(eid)
                if rem_after_t1:
                    with self._t2_lock:
                        t2_contains = self._tier2_lru.__contains__
                        for eid in rem_after_t1:
                            if t2_contains((layer_idx, eid)):
                                in_t2.add(eid)

            if self.zero_stall_decode:
                if t1_is_warm:
                    last_ssd_need = 0.85 if is_boundary else 0.78
                    body_ssd_need = 0.80 if is_boundary else 0.72
                else:
                    last_ssd_need = 0.85 if is_boundary else 0.78
                    body_ssd_need = 0.80 if is_boundary else 0.72
            else:
                base_c = self.ssd_skip_cov
                last_ssd_need = max(base_c, 0.85) if is_boundary else max(base_c, 0.78)
                body_ssd_need = max(base_c, 0.80) if is_boundary else min(base_c, 0.72)
            last_t2_need = 0.90
            body_t2_need = 0.88 if is_boundary else 0.85

            forced_fetch: set[int] = set()
            if len(in_t1) < len(cand_eids):
                last_t = n_tokens - 1
                for t in range(n_tokens):
                    row_i = idx_rows[t]
                    row_w = w_rows[t]
                    cur_cov = 0.0
                    t2_cands: list[tuple[float, int]] = []
                    ssd_cands: list[tuple[float, int]] = []
                    for k in range(top_k):
                        eid = row_i[k]
                        if eid < 0:
                            continue
                        w = row_w[k]
                        if eid in in_t1 or eid in forced_fetch:
                            cur_cov += w
                        elif eid in in_t2:
                            t2_cands.append((w, eid))
                        else:
                            ssd_cands.append((w, eid))
                    is_last = t == last_t
                    t2_need = last_t2_need if is_last else body_t2_need
                    if cur_cov < t2_need:
                        if t2_cands:
                            t2_cands.sort(reverse=True)
                            for w, eid in t2_cands:
                                forced_fetch.add(eid)
                                cur_cov += w
                                if cur_cov >= t2_need:
                                    break
                        ssd_need = last_ssd_need if is_last else body_ssd_need
                        if cur_cov < ssd_need and ssd_cands:
                            ssd_cands.sort(reverse=True)
                            for w, eid in ssd_cands:
                                forced_fetch.add(eid)
                                cur_cov += w
                                if cur_cov >= ssd_need:
                                    break

            avail = (in_t1 | forced_fetch) if forced_fetch else in_t1
            bg_ssd_enqueue: dict[int, float] = {}
            bg_t2_promote: list[tuple[float, int]] = []
            skipped_c = 0
            for t in range(n_tokens):
                row_i = idx_rows[t]
                row_w = w_rows[t]
                kept_cov = 0.0
                for k in range(top_k):
                    eid = row_i[k]
                    if eid >= 0 and eid in avail:
                        kept_cov += row_w[k]
                scale = (1.0 / kept_cov) if (0.0 < kept_cov < 0.999999) else 1.0
                for k in range(top_k):
                    eid = row_i[k]
                    if eid < 0:
                        continue
                    w = row_w[k]
                    if eid in avail:
                        lst = by_exp.get(eid)
                        if lst is None:
                            by_exp[eid] = [(t, w * scale)]
                        else:
                            lst.append((t, w * scale))
                        if eid in in_t2:
                            bg_t2_promote.append((w, eid))
                    elif eid in in_t2:
                        skipped_c += 1
                        bg_t2_promote.append((w, eid))
                    else:
                        skipped_c += 1
                        prev_w = bg_ssd_enqueue.get(eid, 0.0)
                        if w > prev_w:
                            bg_ssd_enqueue[eid] = w
            self.ssd_skipped_calls += skipped_c
            if bg_t2_promote:
                bg_t2_promote.sort(reverse=True)
                self._enqueue_bg_prom_queue(layer_idx, bg_t2_promote[:4])
            if bg_ssd_enqueue:
                self._enqueue_bg_prefetch(layer_idx, bg_ssd_enqueue)
        elif not apply_skip:
            l1_scale.fill(1.0)
            l1_hits = 0
            nuc_pruned = 0
            for t in range(n_tokens):
                row_i = idx_rows[t]
                row_w = w_rows[t]
                for k in range(top_k):
                    eid = row_i[k]
                    if eid >= 0:
                        lst = by_exp.get(eid)
                        if lst is None:
                            by_exp[eid] = [(t, row_w[k])]
                        else:
                            lst.append((t, row_w[k]))
                    elif eid == -1:
                        l1_hits += 1
                    else:
                        nuc_pruned += 1
            self.gpu_l1_hits += l1_hits
            self.nucleus_pruned_calls += nuc_pruned
        else:
            # Pillar 1+4 (v4) + Two-Stage Quality-Floor Self-Defense Guard (v0.5.2):
            # - Stage 0 (off): full turbo50 speed (nucleus + leaf coalescing + zero_stall=True).
            # - Stage 1 Soft Guard (0.75 <= cov < 0.80 or tier1_per_layer < 58): disable nucleus &
            #   leaf coalescing, raise root zero_stall_floor to >= 0.75 (boundary L0..2 / L37..39 >= 0.84),
            #   and keep speculative leaves fast while preventing catastrophic routing drops!
            # - Stage 2 Hard Guard (cov < 0.75 or cold cache): disable zero_stall to force
            #   synchronous SSD fallback reads and prevent reasoning/coding collapse.
            guard_lvl = self._guard_level
            eff_zero_stall = False if guard_lvl >= 2 else self.zero_stall_decode
            eff_cov_thresh = max(self.ssd_skip_cov, self._guard_safe_cov) if guard_lvl >= 1 else self.ssd_skip_cov
            do_coalesce = (
                (guard_lvl == 0)
                and (not is_boundary)
                and (n_tokens > 1)
                and (self.batch_coalesce_cov < 1.0 - 1e-6 or self.batch_coalesce_root_cov < 1.0 - 1e-6)
            )
            l1_hits = 0
            nuc_pruned = 0
            exp_tok_cnt: dict[int, int] = {}
            for t in range(n_tokens):
                row_i = idx_rows[t]
                for k in range(top_k):
                    eid = row_i[k]
                    if eid >= 0:
                        exp_tok_cnt[eid] = exp_tok_cnt.get(eid, 0) + 1
                    elif eid == -1:
                        l1_hits += 1
                    else:
                        nuc_pruned += 1
            self.gpu_l1_hits += l1_hits
            self.nucleus_pruned_calls += nuc_pruned

            lru = self._tier1_lru[layer_idx]
            lru_contains = lru.__contains__
            # Cold-start safeguard: only enable zero-stall / coalescing once Tier-1 is seeded (>=24 stars/layer)
            # so Turn 1 cleanly populates the Constellation without coverage collapse!
            t1_is_warm = len(lru) >= min(24, max(8, self.tier1_per_layer // 2))
            if do_coalesce and t1_is_warm:
                # ONLY Tier-1 RAM-resident shared experts (cnt >= 2 AND in Tier-1!) are truly free of SSD stalls!
                # Never drop Tier-1 experts in favor of SSD misses, and protect root (t=0) at root_cov!
                shared_eids = {e for e, c in exp_tok_cnt.items() if c >= 2 and lru_contains(e)}
                active_eids: set[int] = set(shared_eids)
                root_c = self.batch_coalesce_root_cov
                leaf_c = self.batch_coalesce_cov
                coal_pruned = 0
                for t in range(n_tokens):
                    row_i = idx_rows[t]
                    row_w = w_rows[t]
                    need_t = root_c if t == 0 else leaf_c
                    if need_t >= 1.0 - 1e-6:
                        for k in range(top_k):
                            eid = row_i[k]
                            if eid >= 0:
                                active_eids.add(eid)
                        continue
                    cov_t = 0.0
                    cands: list[tuple[int, float, int, int]] = []
                    for k in range(top_k):
                        eid = row_i[k]
                        if eid == -2:
                            continue
                        w = row_w[k]
                        if eid == -1 or eid in shared_eids:
                            cov_t += w
                        else:
                            # Prefer Tier-1 resident singletons (priority 1) over non-Tier-1 (priority 0)!
                            cands.append((1 if lru_contains(eid) else 0, w, eid, k))
                    if cands:
                        if cov_t >= need_t:
                            for _, _, _, k in cands:
                                row_i[k] = -2
                                coal_pruned += 1
                        else:
                            cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                            for _, w, eid, k in cands:
                                if cov_t < need_t:
                                    cov_t += w
                                    active_eids.add(eid)
                                else:
                                    row_i[k] = -2
                                    coal_pruned += 1
                self.nucleus_pruned_calls += coal_pruned
                cand_eids = active_eids
            else:
                cand_eids = set(exp_tok_cnt.keys())

            in_t1: set[int] = set()
            in_t2: set[int] = set()
            if cand_eids:
                rem_after_t1 = []
                for eid in cand_eids:
                    if lru_contains(eid):
                        in_t1.add(eid)
                    else:
                        rem_after_t1.append(eid)
                if rem_after_t1:
                    with self._t2_lock:
                        t2_contains = self._tier2_lru.__contains__
                        for eid in rem_after_t1:
                            if t2_contains((layer_idx, eid)):
                                in_t2.add(eid)

            cov_thresh = eff_cov_thresh
            if eff_zero_stall and t1_is_warm:
                # Pillar 1 (v4) + v0.5.2 Two-Stage Quality-Floor Guard:
                # - Stage 0 (warm RAM, cov >= 0.80): full zero-stall speed (root floor = zero_stall_floor,
                #   boundary L0..2 / L37..39 protected at >= 0.84; leaves stay zero-stall at 0.05).
                # - Stage 1 Soft Guard (guard_lvl == 1): raise committed root-token floor to >= 0.75
                #   (boundary L0..2 / L37..39 >= 0.84) so committed root tokens NEVER suffer ~24% routing
                #   mass loss, while pulling cheap Tier-2 RAM and guarding leaves against severe drops.
                # - Stage 2 Hard Guard (guard_lvl >= 2): disables eff_zero_stall completely when rolling_cov < 0.75.
                base_root_floor = max(self.zero_stall_floor, 0.75) if guard_lvl >= 1 else self.zero_stall_floor
                root_floor = max(base_root_floor, 0.84) if is_boundary else base_root_floor
                root_t2_thresh = max(cov_thresh, 0.86 if is_boundary else 0.82)
                leaf_t2_thresh = min(
                    cov_thresh,
                    (0.82 if is_boundary else 0.75) if guard_lvl >= 1 else (0.75 if is_boundary else 0.65),
                )
                root_ssd_thresh = root_floor if is_boundary else (
                    max(min(cov_thresh, base_root_floor), 0.75) if guard_lvl >= 1 else min(cov_thresh, base_root_floor)
                )
                leaf_ssd_thresh = (0.75 if is_boundary else 0.65) if guard_lvl >= 1 else (0.70 if is_boundary else 0.60)
            else:
                root_bnd = max(cov_thresh, 0.85) if is_boundary else cov_thresh
                root_t2_thresh = root_bnd
                leaf_t2_thresh = min(cov_thresh, (0.82 if is_boundary else 0.75) if guard_lvl >= 2 else 0.55)
                root_ssd_thresh = root_bnd
                leaf_ssd_thresh = min(cov_thresh, (0.78 if is_boundary else 0.68) if guard_lvl >= 2 else 0.45)

            forced_fetch: set[int] = set()
            # Fast-path: if ALL cand_eids are already in Tier-1, skip the forced_fetch scan completely!
            if len(in_t1) < len(cand_eids):
                for t in range(n_tokens):
                    row_i = idx_rows[t]
                    row_w = w_rows[t]
                    cur_cov = 0.0
                    t2_cands: list[tuple[float, int]] = []
                    ssd_cands: list[tuple[float, int]] = []
                    for k in range(top_k):
                        eid = row_i[k]
                        if eid == -2:
                            continue
                        w = row_w[k]
                        if eid == -1 or eid in in_t1 or eid in forced_fetch:
                            cur_cov += w
                        elif eid in in_t2:
                            t2_cands.append((w, eid))
                        else:
                            ssd_cands.append((w, eid))
                    t2_need = root_t2_thresh if t == 0 else leaf_t2_thresh
                    if cur_cov < t2_need:
                        if t2_cands:
                            t2_cands.sort(reverse=True)
                            for w, eid in t2_cands:
                                forced_fetch.add(eid)
                                cur_cov += w
                                if cur_cov >= t2_need:
                                    break
                        ssd_need = root_ssd_thresh if t == 0 else leaf_ssd_thresh
                        if cur_cov < ssd_need and ssd_cands:
                            self.sync_fallback_tokens += 1
                            ssd_cands.sort(reverse=True)
                            for w, eid in ssd_cands:
                                forced_fetch.add(eid)
                                cur_cov += w
                                if cur_cov >= ssd_need:
                                    break

            avail = (in_t1 | forced_fetch) if forced_fetch else in_t1
            bg_ssd_enqueue: dict[int, float] = {}
            bg_t2_promote: list[tuple[float, int]] = []
            counts = self._access_counts[layer_idx]
            cov_sum = 0.0
            skipped_c = 0
            for t in range(n_tokens):
                row_i = idx_rows[t]
                row_w = w_rows[t]
                kept_cov = 0.0
                for k in range(top_k):
                    eid = row_i[k]
                    if eid == -1 or (eid >= 0 and eid in avail):
                        kept_cov += row_w[k]
                cov_sum += kept_cov
                if t == 0:
                    self.total_root_cov_sum += kept_cov
                    self.total_root_cov_tokens += 1
                scale = (1.0 / kept_cov) if (0.0 < kept_cov < 0.999999) else 1.0
                l1_scale[t] = scale
                for k in range(top_k):
                    eid = row_i[k]
                    if eid < 0:
                        continue
                    w = row_w[k]
                    if eid in avail:
                        lst = by_exp.get(eid)
                        if lst is None:
                            by_exp[eid] = [(t, w * scale)]
                        else:
                            lst.append((t, w * scale))
                        if eid in in_t2:
                            bg_t2_promote.append((w, eid))
                    elif eid in in_t2:
                        skipped_c += 1
                        counts[eid] = min(counts.get(eid, 0) + 1, 8)
                        bg_t2_promote.append((w, eid))
                    else:
                        skipped_c += 1
                        prev_w = bg_ssd_enqueue.get(eid, 0.0)
                        if w > prev_w:
                            bg_ssd_enqueue[eid] = w
            self.total_cov_sum += cov_sum
            self.total_cov_tokens += n_tokens
            self.ssd_skipped_calls += skipped_c

            if bg_t2_promote:
                bg_t2_promote.sort(reverse=True)
                self._enqueue_bg_prom_queue(layer_idx, bg_t2_promote[:4])
            if bg_ssd_enqueue:
                self._enqueue_bg_prefetch(layer_idx, bg_ssd_enqueue)

        unique_eids = sorted(by_exp.keys())
        self.total_expert_calls += len(unique_eids)
        if not unique_eids:
            y_cpu.fill(0.0)
            return y_out_t, l1_scale_t

        promote_set: set[int] | None = None
        if is_prefill:
            free_cnt = len(self._free_slots_per_layer[layer_idx])
            if free_cnt > 0:
                lru = self._tier1_lru[layer_idx]
                cands = [(len(by_exp[eid]), eid) for eid in unique_eids if eid not in lru]
                cands.sort(reverse=True)
                promote_set = {eid for _, eid in cands[:free_cnt]}
            else:
                promote_set = set()

        chunk_size = self._scratch_cap - 1  # reserve last slot for L1 unpack
        if len(unique_eids) > chunk_size:
            y_cpu.fill(0.0)
            y_part = np.empty((n_tokens, H_DIM), dtype=np.float32)
        else:
            y_part = y_cpu

        for start_e in range(0, len(unique_eids), chunk_size):
            chunk_eids = unique_eids[start_e : start_e + chunk_size]
            n_ce = len(chunk_eids)
            ptrs_list = self._fetch_pointers(layer_idx, chunk_eids, promote_set=promote_set, is_prefill=is_prefill)
            if n_ce <= 64 and n_tokens * top_k <= 512:
                lut_ptrs = self._lut_ptrs_buf[:n_ce]
                lut_ptrs[:] = ptrs_list
                exp_offsets = self._exp_offs_buf[: n_ce + 1]
                tok_indices = self._tok_idx_buf
                tok_weights = self._tok_w_buf
                exp_offsets[0] = 0
                pos_a = 0
                for idx_e, eid in enumerate(chunk_eids):
                    for t, w in by_exp[eid]:
                        tok_indices[pos_a] = t
                        tok_weights[pos_a] = w
                        pos_a += 1
                    exp_offsets[idx_e + 1] = pos_a
            else:
                lut_ptrs = np.array(ptrs_list, dtype=np.uint64)
                offsets = [0]
                t_idx, t_w = [], []
                for eid in chunk_eids:
                    for t, w in by_exp[eid]:
                        t_idx.append(t)
                        t_w.append(w)
                    offsets.append(len(t_idx))
                exp_offsets = np.array(offsets, dtype=np.int32)
                tok_indices = np.array(t_idx, dtype=np.int32)
                tok_weights = np.array(t_w, dtype=np.float32)

            # Boundary-exact neuron protection: L0..2 and L37..39 ALWAYS run exact-512 neurons
            # (protects arithmetic digits, spelling, and Japanese kanji!), while interior L3..36 use neuron_top_m!
            eff_m = I_DIM if (layer_idx < 3 or layer_idx >= self.num_layers - 3) else self.neuron_top_m
            t_gemm = time.perf_counter()
            self.lib.lut4_moe_forward_batch(
                x_cpu.data_ptr(),
                y_part.ctypes.data,
                n_tokens,
                n_ce,
                lut_ptrs.ctypes.data,
                exp_offsets.ctypes.data,
                tok_indices.ctypes.data,
                tok_weights.ctypes.data,
                eff_m,
                self.num_omp_threads,
            )
            self.total_gemm_time_s += time.perf_counter() - t_gemm

            if y_part is not y_cpu:
                y_cpu += y_part

        return y_out_t, l1_scale_t

    def run_pinned_precopied_direct(
        self,
        layer_idx: int,
        n_tokens: int,
        x_pin: torch.Tensor,
        idx_pin: torch.Tensor,
        w_pin: torch.Tensor,
        raw_idx_pin: torch.Tensor | None = None,
        is_prefill: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run CPU MoE directly on the calling thread (zero Future/context-switch overhead!).

        GPU Graph A2 (L1 + Shared Expert) is already queued asynchronously on CUDA, so calling
        directly still achieves 100% GPU/CPU overlap while eliminating 40 thread wakeups/pass!
        """
        x_cpu = x_pin[:n_tokens]
        idx_cpu = idx_pin[:n_tokens].numpy()
        w_cpu = w_pin[:n_tokens].numpy()
        raw_cpu = raw_idx_pin[:n_tokens].numpy() if raw_idx_pin is not None else None
        return self._run_cpu_moe_core(layer_idx, x_cpu, idx_cpu, w_cpu, is_prefill, raw_cpu)

    def submit_pinned_precopied(
        self,
        layer_idx: int,
        n_tokens: int,
        x_pin: torch.Tensor,
        idx_pin: torch.Tensor,
        w_pin: torch.Tensor,
        raw_idx_pin: torch.Tensor | None = None,
        is_prefill: bool = False,
    ) -> Future:
        """Submit CPU MoE directly on already-staged pinned buffers (zero D2H inside CPU thread!)."""
        x_cpu = x_pin[:n_tokens]
        idx_cpu = idx_pin[:n_tokens].numpy()
        w_cpu = w_pin[:n_tokens].numpy()
        raw_cpu = raw_idx_pin[:n_tokens].numpy() if raw_idx_pin is not None else None
        return self._async_exec.submit(
            self._run_cpu_moe_core, layer_idx, x_cpu, idx_cpu, w_cpu, is_prefill, raw_cpu
        )

    def stage_d2h_and_submit(
        self,
        layer_idx: int,
        hidden_states_gpu: torch.Tensor,
        top_k_index_gpu: torch.Tensor,
        top_k_weights_gpu: torch.Tensor,
        is_prefill: bool = False,
        raw_top_k_index_gpu: torch.Tensor | None = None,
    ) -> tuple[Future, torch.device, torch.dtype]:
        device = hidden_states_gpu.device
        out_dtype = hidden_states_gpu.dtype
        n_tokens = int(hidden_states_gpu.shape[0])

        t_tr = time.perf_counter()
        if n_tokens <= self._pin_cap and top_k_index_gpu.shape[1] == 8:
            x_cpu = self._x_pin[:n_tokens]
            x_cpu.copy_(hidden_states_gpu.detach().float(), non_blocking=False)
            idx_t = self._idx_pin[:n_tokens]
            idx_t.copy_(top_k_index_gpu.detach().to(torch.int32), non_blocking=False)
            w_t = self._w_pin[:n_tokens]
            w_t.copy_(top_k_weights_gpu.detach().float(), non_blocking=False)
            idx_cpu = idx_t.numpy()
            w_cpu = w_t.numpy()
            raw_cpu = (
                raw_top_k_index_gpu.detach().to(device="cpu", dtype=torch.int32).numpy()
                if raw_top_k_index_gpu is not None
                else None
            )
        else:
            x_cpu = hidden_states_gpu.detach().to(device="cpu", dtype=torch.float32).contiguous()
            idx_cpu = top_k_index_gpu.detach().to(device="cpu", dtype=torch.int32).numpy()
            w_cpu = top_k_weights_gpu.detach().to(device="cpu", dtype=torch.float32).numpy()
            raw_cpu = (
                raw_top_k_index_gpu.detach().to(device="cpu", dtype=torch.int32).numpy()
                if raw_top_k_index_gpu is not None
                else None
            )
        self.total_transfer_time_s += time.perf_counter() - t_tr

        fut = self._async_exec.submit(
            self._run_cpu_moe_core, layer_idx, x_cpu, idx_cpu, w_cpu, is_prefill, raw_cpu
        )
        return fut, device, out_dtype

    def finish_async(
        self, handle: tuple[Future, torch.device, torch.dtype], return_scale: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        fut, device, out_dtype = handle
        y_out_t, l1_scale_t = fut.result()
        t_tr2 = time.perf_counter()
        out_gpu = y_out_t.to(device=device, dtype=out_dtype, non_blocking=False)
        if return_scale:
            scale_gpu = l1_scale_t.to(device=device, dtype=out_dtype, non_blocking=False)
            self.total_transfer_time_s += time.perf_counter() - t_tr2
            return out_gpu, scale_gpu
        self.total_transfer_time_s += time.perf_counter() - t_tr2
        return out_gpu

    def execute_layer(
        self,
        layer_idx: int,
        hidden_states_gpu: torch.Tensor,
        top_k_index_gpu: torch.Tensor,
        top_k_weights_gpu: torch.Tensor,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        handle = self.stage_d2h_and_submit(
            layer_idx, hidden_states_gpu, top_k_index_gpu, top_k_weights_gpu, is_prefill=is_prefill
        )
        return self.finish_async(handle)

    def export_session_constellation(self, max_per_layer: int = 80) -> dict[str, Any]:
        """Export current session's ranked hottest `(layer, eid)` stars for `--warmup last`."""
        per_layer_ranked: list[list[int]] = []
        per_layer_weights: list[list[float]] = []
        l1_top_per_layer: list[list[int]] = []
        total_recorded = 0
        for l in range(self.num_layers):
            scores: dict[int, float] = {}
            for eid, val in self._prefill_freq[l].items():
                scores[eid] = scores.get(eid, 0.0) + float(val)
            for eid, val in self._decode_freq[l].items():
                scores[eid] = scores.get(eid, 0.0) + 2.0 * float(val)
            for eid, cnt in self._access_counts[l].items():
                scores[eid] = scores.get(eid, 0.0) + 0.5 * float(cnt)
            # Include current Tier-1 residents with a small floor score if not already scored
            for rank_i, eid in enumerate(reversed(list(self._tier1_lru[l].keys()))):
                if eid not in scores:
                    scores[eid] = 0.05 / (1.0 + 0.05 * rank_i)
            total_recorded += len(scores)
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_per_layer]
            max_w = ranked[0][1] if ranked and ranked[0][1] > 0 else 1.0
            per_layer_ranked.append([int(e) for e, _ in ranked])
            per_layer_weights.append([round(float(w) / max_w, 4) for _, w in ranked])
            l1_top_per_layer.append([int(e) for e, _ in ranked[:8]])
        return {
            "version": "v5_last_session_1",
            "num_layers": self.num_layers,
            "total_recorded": total_recorded,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "description": "Personal constellation from previous session",
            "per_layer_ranked": per_layer_ranked,
            "per_layer_weights": per_layer_weights,
            "l1_top_per_layer": l1_top_per_layer,
        }

    def save_session_constellation(self, path: Path | str | None = None) -> Path | None:
        """Persist session's active constellation to `last_session_stars.json` for next `--warmup last`."""
        if self.total_tier1_used() < self.num_layers:
            return None
        out_path = Path(path) if path is not None else (
            (self.pack_store.pack_dir / "last_session_stars.json")
            if self.pack_store is not None
            else DEFAULT_LAST_SESSION_PATH
        )
        data = self.export_session_constellation(max_per_layer=80)
        if data["total_recorded"] <= 0:
            return None
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, separators=(",", ":"))
            tmp.replace(out_path)
            return out_path
        except OSError:
            return None

    def warmup_constellation(
        self,
        profile: str = "general",
        max_stars: int | None = None,
        progress_cb: Callable[[int, int, float], None] | None = None,
        profiles_path: Path | str | None = None,
        last_session_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Fast multi-threaded SSD -> Tier-1 Lut4 constellation pre-warmer (QD=4 async I/O + 16T Lut4 decode).

        Reads the profile's top `(layer, eid)` stars sorted by `.pack` file offset (maximizing
        sequential USB SSD bandwidth!) and populates Tier-1 Lut4 RAM in ~4-8 seconds.
        """
        prof_name = (profile or "off").strip().lower()
        if prof_name in ("off", "none", ""):
            return {
                "profile": "off",
                "stars_loaded": 0,
                "already_resident": 0,
                "target_stars": 0,
                "elapsed_s": 0.0,
                "read_mb": 0.0,
                "throughput_mb_s": 0.0,
                "tier1_used": self.total_tier1_used(),
                "tier1_cap": self.tier1_cap,
                "l1_candidates": None,
            }

        base_dir = self.pack_store.pack_dir if self.pack_store is not None else DEFAULT_PACK_DIR
        p_path = Path(profiles_path) if profiles_path is not None else (base_dir / "constellation_profiles.json")
        l_path = Path(last_session_path) if last_session_path is not None else (base_dir / "last_session_stars.json")

        prof_data: dict[str, Any] | None = None
        fallback_note = ""
        if prof_name == "last":
            if l_path.exists():
                with open(l_path, "r", encoding="utf-8") as f:
                    prof_data = json.load(f)
            else:
                prof_name = "general"
                fallback_note = "last_session_stars.json not found; fell back to general"

        if prof_data is None:
            if not p_path.exists():
                raise FileNotFoundError(
                    f"Constellation profiles not found at {p_path}. "
                    "Run `python scripts/build_constellation_profiles.py` first."
                )
            with open(p_path, "r", encoding="utf-8") as f:
                all_profs = json.load(f)
            profs = all_profs.get("profiles", {})
            if prof_name not in profs:
                raise ValueError(
                    f"Unknown warmup profile {prof_name!r}. Available: {sorted(profs.keys())} + ['last', 'off']"
                )
            prof_data = profs[prof_name]

        per_layer_ranked: list[list[int]] = prof_data["per_layer_ranked"]
        per_layer_weights: list[list[float]] = prof_data.get("per_layer_weights") or [
            [1.0 / (1.0 + 0.1 * i) for i in range(len(row))] for row in per_layer_ranked
        ]
        l1_top_per_layer: list[list[int]] = prof_data.get("l1_top_per_layer") or [
            row[:8] for row in per_layer_ranked
        ]

        # Default target: fill ~87% of allocated Tier-1 capacity (leaving ~13% headroom for
        # prompt-specific stars) instead of artificially capping at 1,600!
        if max_stars is None:
            target_total = int(self.tier1_cap * 0.87)
        else:
            target_total = min(int(max_stars), self.tier1_cap)
        target_total = max(self.num_layers * min(8, self.tier1_per_layer), target_total)

        per_layer_limit = min(self.tier1_per_layer, max(1, target_total // self.num_layers))
        extra = max(0, target_total - per_layer_limit * self.num_layers)

        selected: list[tuple[int, int, float]] = []  # (layer_idx, eid, weight)
        for l in range(self.num_layers):
            lim = min(self.tier1_per_layer, len(per_layer_ranked[l]), per_layer_limit + (1 if l < extra else 0))
            eids_l = per_layer_ranked[l][:lim]
            ws_l = per_layer_weights[l][:lim]
            for eid, w in zip(eids_l, ws_l):
                selected.append((l, int(eid), float(w)))

        t0 = time.perf_counter()
        self.begin_foreground_pass()
        already_resident = 0
        loaded = 0
        read_bytes = 0
        try:
            # Partition into already-resident vs Tier-2 RAM vs SSD reads
            t2_jobs: list[tuple[int, int, float, bytes, int]] = []
            ssd_jobs: list[tuple[int, int, int, float]] = []  # (file_offset, layer_idx, eid, weight)

            for l, eid, w in selected:
                lru = self._tier1_lru[l]
                if eid in lru:
                    lru.move_to_end(eid)
                    self._access_counts[l][eid] = max(self._access_counts[l].get(eid, 0), 2)
                    self._prefill_freq[l][eid] = max(self._prefill_freq[l].get(eid, 0.0), w * 10.0)
                    self._decode_freq[l][eid] = max(self._decode_freq[l].get(eid, 0.0), w * 2.5)
                    already_resident += 1
                    continue

                t2_entry = None
                with self._t2_lock:
                    t2_entry = self._tier2_lru.pop((l, eid), None)
                if t2_entry is not None:
                    t2_jobs.append((l, eid, w, t2_entry[0], t2_entry[1]))
                else:
                    off = (
                        self.pack_store.entries[l][eid][0]
                        if self.pack_store is not None
                        else (l * 256 + eid)
                    )
                    ssd_jobs.append((off, l, eid, w))

            # Sort SSD reads strictly by `.pack` file offset -> pure sequential USB SSD streaming!
            ssd_jobs.sort(key=lambda x: x[0])

            total_work = len(t2_jobs) + len(ssd_jobs)
            done_work = 0
            last_cb_t = t0

            # Pre-allocate Tier-1 slots safely (protecting already-selected stars of each layer)
            selected_by_layer: list[set[int]] = [set() for _ in range(self.num_layers)]
            for l, eid, _ in selected:
                selected_by_layer[l].add(eid)

            def _alloc_warmup_slot(l: int) -> int | None:
                free = self._free_slots_per_layer[l]
                if free:
                    return free.pop()
                lru = self._tier1_lru[l]
                # Evict oldest star not in the new warmup profile
                for old_e in list(lru.keys()):
                    if old_e not in selected_by_layer[l]:
                        return lru.pop(old_e)
                return None

            dec_futs: list[tuple[int, int, int, float, Future]] = []

            # 1. Decode Tier-2 RAM entries in parallel on 16T _cpu_exec
            for l, eid, w, blob, exp_sz in t2_jobs:
                slot = _alloc_warmup_slot(l)
                if slot is None:
                    continue
                fut = self._cpu_exec.submit(self._decode_blob_to_lut4, blob, exp_sz, self._slot_ptr(slot), 1)
                dec_futs.append((l, eid, slot, w, fut))

            # 2. Pipelined QD=4 async SSD reads -> immediate 16T parallel zstd-1->Lut4 decode!
            max_inflight_io = 8
            io_inflight: dict[Future, tuple[int, int, int, float]] = {}
            job_iter = iter(ssd_jobs)

            def _submit_next_io() -> bool:
                try:
                    _, l, eid, w = next(job_iter)
                except StopIteration:
                    return False
                slot = _alloc_warmup_slot(l)
                if slot is None:
                    return True
                if self.pack_store is not None:
                    f = self._io_exec.submit(self.pack_store.read_compressed, l, eid)
                else:
                    f = self._io_exec.submit(self._read_safetensors_into_lut4, l, eid, self._slot_ptr(slot))
                io_inflight[f] = (l, eid, slot, w)
                return True

            for _ in range(max_inflight_io):
                if not _submit_next_io():
                    break

            while io_inflight:
                done_set, _ = wait(io_inflight.keys(), return_when=FIRST_COMPLETED)
                for f in done_set:
                    l, eid, slot, w = io_inflight.pop(f)
                    if self.pack_store is not None:
                        blob, exp_sz = f.result()
                        read_bytes += len(blob)
                        dfut = self._cpu_exec.submit(
                            self._decode_blob_to_lut4, blob, exp_sz, self._slot_ptr(slot), 1
                        )
                        dec_futs.append((l, eid, slot, w, dfut))
                    else:
                        f.result()
                        read_bytes += EXPERT_BYTES
                        self._tier1_lru[l][eid] = slot
                        self._access_counts[l][eid] = max(self._access_counts[l].get(eid, 0), 2)
                        self._prefill_freq[l][eid] = max(self._prefill_freq[l].get(eid, 0.0), w * 10.0)
                        loaded += 1
                    done_work += 1
                    if len(io_inflight) < max_inflight_io:
                        _submit_next_io()

                # Drain completed decodes periodically so RAM stays bounded
                if len(dec_futs) >= 32:
                    still_pending: list[tuple[int, int, int, float, Future]] = []
                    for item in dec_futs:
                        l, eid, slot, w, dfut = item
                        if dfut.done():
                            dfut.result()
                            self._tier1_lru[l][eid] = slot
                            self._access_counts[l][eid] = max(self._access_counts[l].get(eid, 0), 2)
                            self._prefill_freq[l][eid] = max(self._prefill_freq[l].get(eid, 0.0), w * 10.0)
                            self._decode_freq[l][eid] = max(self._decode_freq[l].get(eid, 0.0), w * 2.5)
                            loaded += 1
                        else:
                            still_pending.append(item)
                    dec_futs = still_pending

                now = time.perf_counter()
                if progress_cb is not None and (now - last_cb_t >= 0.25 or done_work == total_work):
                    last_cb_t = now
                    progress_cb(loaded + already_resident, len(selected), now - t0)

            for l, eid, slot, w, dfut in dec_futs:
                dfut.result()
                self._tier1_lru[l][eid] = slot
                self._access_counts[l][eid] = max(self._access_counts[l].get(eid, 0), 2)
                self._prefill_freq[l][eid] = max(self._prefill_freq[l].get(eid, 0.0), w * 10.0)
                self._decode_freq[l][eid] = max(self._decode_freq[l].get(eid, 0.0), w * 2.5)
                loaded += 1
        finally:
            self.end_foreground_pass()

        elapsed_s = time.perf_counter() - t0
        read_mb = read_bytes / (1024.0**2)
        if progress_cb is not None:
            progress_cb(loaded + already_resident, len(selected), elapsed_s)

        return {
            "profile": prof_name,
            "fallback_note": fallback_note,
            "stars_loaded": loaded,
            "already_resident": already_resident,
            "target_stars": len(selected),
            "elapsed_s": round(elapsed_s, 3),
            "read_mb": round(read_mb, 1),
            "throughput_mb_s": round(read_mb / max(elapsed_s, 1e-6), 1),
            "tier1_used": self.total_tier1_used(),
            "tier1_cap": self.tier1_cap,
            "l1_candidates": l1_top_per_layer,
        }

    def clear(self):
        with self._bg_lock:
            self._bg_queue.clear()
            self._bg_prom_queue.clear()
        self._bg_prom_exec.shutdown(wait=True)
        self._bg_prom_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exp_prom")
        with self._bg_prom_lock:
            self._bg_prom_ready.clear()
            self._bg_prom_inflight.clear()
        self._demote_exec.shutdown(wait=True)
        self._demote_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exp_demote")
        for l in range(self.num_layers):
            self._tier1_lru[l].clear()
            self._access_counts[l].clear()
            self._prefill_freq[l].clear()
            self._decode_freq[l].clear()
            self._free_slots_per_layer[l] = list(
                range((l + 1) * self.tier1_per_layer - 1, l * self.tier1_per_layer - 1, -1)
            )
        with self._spare_lock:
            self._spare_slots = list(range(self.tier1_cap, self._total_t1_slots))
        with self._t2_lock:
            self._tier2_lru.clear()
        gc.collect()

    def close(self):
        if self._bg_thread is not None:
            with self._bg_lock:
                self._bg_stop = True
                self._bg_queue.clear()
                self._bg_prom_queue.clear()
                self._bg_cond.notify_all()
            self._bg_thread.join(timeout=2.0)
            self._bg_thread = None
        self._bg_prom_exec.shutdown(wait=True)
        self._demote_exec.shutdown(wait=True)
        self._async_exec.shutdown(wait=True)
        self._io_exec.shutdown(wait=True)
        self._cpu_exec.shutdown(wait=True)
        self._pool.close_all()
        if self.pack_store is not None:
            self.pack_store.close()
        for l in range(self.num_layers):
            self._tier1_lru[l].clear()
        with self._t2_lock:
            self._tier2_lru.clear()


class MTPCPUExperts:
    """Keeps all 256 MTP routed experts in Bit-Exact 4-Bit-LUT Host RAM (1.14 GiB, 0 MiB VRAM!)."""

    def __init__(self, st_index: SafetensorsIndex, num_omp_threads: int = 0):
        self.lib = get_cpu_moe_lib()
        self.lut4_bytes = int(self.lib.lut4_expert_nbytes())
        max_hw = self.lib.bf16_moe_get_max_threads()
        # Optimal DDR5 thread count on 20C Ultra 7 265 is 16 (leaves 4 cores free for WDDM + Python + translator!)
        self.num_omp_threads = num_omp_threads if num_omp_threads > 0 else min(16, max(1, max_hw - 2))

        gu = st_index.read_tensor("mtp.layers.0.mlp.experts.gate_up_proj").contiguous()
        dn = st_index.read_tensor("mtp.layers.0.mlp.experts.down_proj").contiguous()
        assert gu.shape == (256, 1024, 2048) and gu.dtype == torch.bfloat16
        assert dn.shape == (256, 2048, 512) and dn.dtype == torch.bfloat16

        self._lut4_pool = np.empty((256, self.lut4_bytes), dtype=np.uint8)
        self._lut4_base = int(self._lut4_pool.ctypes.data)
        gu_u16 = gu.view(torch.uint16).numpy()
        dn_u16 = dn.view(torch.uint16).numpy()

        def _pack_e(e: int):
            rc = self.lib.lut4_pack_from_bf16(
                gu_u16[e].ctypes.data,
                dn_u16[e].ctypes.data,
                self._lut4_base + e * self.lut4_bytes,
            )
            if rc < 0:
                raise RuntimeError(f"MTP Lut4 overflow on expert {e}")

        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(_pack_e, range(256)))

        del gu, dn, gu_u16, dn_u16

        self._pin_cap = 32
        self._x_pin = torch.empty((self._pin_cap, H_DIM), dtype=torch.float32, pin_memory=True)
        self._y_pin = torch.empty((self._pin_cap, H_DIM), dtype=torch.float32, pin_memory=True)
        self._idx_pin = torch.empty((self._pin_cap, 8), dtype=torch.int32, pin_memory=True)
        self._w_pin = torch.empty((self._pin_cap, 8), dtype=torch.float32, pin_memory=True)
        self._lut_ptrs_buf = np.empty(64, dtype=np.uint64)
        self._exp_offs_buf = np.empty(65, dtype=np.int32)
        self._tok_idx_buf = np.empty(256, dtype=np.int32)
        self._tok_w_buf = np.empty(256, dtype=np.float32)

    def forward_pinned_direct(
        self,
        n_tokens: int,
        top_k: int,
        x_pin: torch.Tensor,
        idx_pin: torch.Tensor,
        w_pin: torch.Tensor,
        neuron_top_m: int = 192,
    ) -> torch.Tensor:
        """Zero-alloc direct C++ Lut4 forward on pinned buffers populated by Split MTP CUDA Graph."""
        x_cpu = x_pin[:n_tokens]
        idx_cpu = idx_pin[:n_tokens, :top_k].numpy()
        w_cpu = w_pin[:n_tokens, :top_k].numpy()
        y_out_t = self._y_pin[:n_tokens]
        y_cpu = y_out_t.numpy()

        by_exp: dict[int, list[tuple[int, float]]] = {}
        for t in range(n_tokens):
            row_i = idx_cpu[t]
            row_w = w_cpu[t]
            for k in range(top_k):
                eid = int(row_i[k])
                by_exp.setdefault(eid, []).append((t, float(row_w[k])))

        unique_eids = sorted(by_exp.keys())
        n_ce = len(unique_eids)
        lut_ptrs = self._lut_ptrs_buf[:n_ce]
        exp_offsets = self._exp_offs_buf[: n_ce + 1]
        tok_indices = self._tok_idx_buf
        tok_weights = self._tok_w_buf
        exp_offsets[0] = 0
        pos_a = 0
        base = self._lut4_base
        stride = self.lut4_bytes
        for idx_e, eid in enumerate(unique_eids):
            lut_ptrs[idx_e] = base + eid * stride
            for t, w in by_exp[eid]:
                tok_indices[pos_a] = t
                tok_weights[pos_a] = w
                pos_a += 1
            exp_offsets[idx_e + 1] = pos_a

        self.lib.lut4_moe_forward_batch(
            x_cpu.data_ptr(),
            y_cpu.ctypes.data,
            n_tokens,
            n_ce,
            lut_ptrs.ctypes.data,
            exp_offsets.ctypes.data,
            tok_indices.ctypes.data,
            tok_weights.ctypes.data,
            neuron_top_m,
            self.num_omp_threads,
        )
        return y_out_t

    def unpack_expert_for_gpu(
        self, eid: int, dst_gu_u16: np.ndarray, dst_dnT_u16: np.ndarray
    ) -> None:
        """Unpack 100% bit-exact BF16 MTP expert (gu[1024, 2048], dnT[512, 2048]) for GPU MTP cache."""
        ptr = self._lut4_base + int(eid) * self.lut4_bytes
        self.lib.lut4_unpack_to_gpu_bf16(ptr, dst_gu_u16.ctypes.data, dst_dnT_u16.ctypes.data)

    def forward(
        self,
        hidden_states_gpu: torch.Tensor,
        top_k_index_gpu: torch.Tensor,
        top_k_weights_gpu: torch.Tensor,
        neuron_top_m: int = 512,
    ) -> torch.Tensor:
        device = hidden_states_gpu.device
        out_dtype = hidden_states_gpu.dtype
        n_tokens = int(hidden_states_gpu.shape[0])
        top_k = int(top_k_index_gpu.shape[1])

        if n_tokens <= self._pin_cap and top_k <= 8:
            x_cpu = self._x_pin[:n_tokens]
            x_cpu.copy_(hidden_states_gpu.detach().float(), non_blocking=False)
            idx_t = self._idx_pin[:n_tokens, :top_k]
            idx_t.copy_(top_k_index_gpu.detach().to(torch.int32), non_blocking=False)
            w_t = self._w_pin[:n_tokens, :top_k]
            w_t.copy_(top_k_weights_gpu.detach().float(), non_blocking=False)
            idx_cpu = idx_t.numpy()
            w_cpu = w_t.numpy()
            y_out_t = self._y_pin[:n_tokens]
            y_cpu = y_out_t.numpy()
        else:
            x_cpu = hidden_states_gpu.detach().to(device="cpu", dtype=torch.float32).contiguous()
            idx_cpu = top_k_index_gpu.detach().to(device="cpu", dtype=torch.int32).numpy()
            w_cpu = top_k_weights_gpu.detach().to(device="cpu", dtype=torch.float32).numpy()
            y_cpu = np.empty((n_tokens, H_DIM), dtype=np.float32)
            y_out_t = torch.from_numpy(y_cpu)

        by_exp: dict[int, list[tuple[int, float]]] = {}
        for t in range(n_tokens):
            for k in range(top_k):
                eid = int(idx_cpu[t, k])
                by_exp.setdefault(eid, []).append((t, float(w_cpu[t, k])))

        unique_eids = sorted(by_exp.keys())
        lut_ptrs = np.array([self._lut4_base + eid * self.lut4_bytes for eid in unique_eids], dtype=np.uint64)

        offsets = [0]
        t_idx, t_w = [], []
        for eid in unique_eids:
            for t, w in by_exp[eid]:
                t_idx.append(t)
                t_w.append(w)
            offsets.append(len(t_idx))

        exp_offsets = np.array(offsets, dtype=np.int32)
        tok_indices = np.array(t_idx, dtype=np.int32)
        tok_weights = np.array(t_w, dtype=np.float32)

        self.lib.lut4_moe_forward_batch(
            x_cpu.data_ptr(),
            y_cpu.ctypes.data,
            n_tokens,
            len(unique_eids),
            lut_ptrs.ctypes.data,
            exp_offsets.ctypes.data,
            tok_indices.ctypes.data,
            tok_weights.ctypes.data,
            neuron_top_m,
            self.num_omp_threads,
        )
        return y_out_t.to(device=device, dtype=out_dtype, non_blocking=False)


def compute_safe_cache_tiers(
    ram_budget_gb: float,
    vram_mode: str,
    include_mtp_ram: bool = True,
    reserve_translator_gb: float = 0.15,
    lazy_embed: bool = True,
) -> tuple[int, int]:
    """Compute safe per-layer-aligned (tier1_lut4_experts, tier2_zstd_experts) inside `ram_budget_gb`."""
    avail_gib = psutil.virtual_memory().available / (1024**3)
    # Accurate real runtime RSS (PyTorch + CUDA driver + scratch 219 MiB + 20 spares 92 MiB + Python + PLE cache)
    fixed_gib = 1.65 + (0.05 if lazy_embed else 0.95) + (1.14 if include_mtp_ram else 0.0) + reserve_translator_gb
    if vram_mode == "sub1gb":
        fixed_gib += 4.57

    # Keep healthy OS headroom (2.0 GiB when >=16 GiB avail, 2.4 GiB under tighter host RAM)
    # so 17+ GiB available RAM utilizes safe Tier-1 capacity without risking Windows pagefile thrashing!
    os_headroom = 2.0 if avail_gib >= 16.0 else 2.4
    effective_budget = min(ram_budget_gb, max(fixed_gib + 2.5, avail_gib - os_headroom))
    usable_gib = max(2.5, effective_budget - fixed_gib)

    # Optimal Lut4 Constellation split (EXCLUSIVE tiers, Decode-SLRU):
    # Allocating ~91% to Tier-1 Lut4 maximizes ZERO-DECODE hits (~94-98% T1!) while keeping ~9% Tier-2 overflow
    # for background SSD prefetching and rapid topic-pivot absorption!
    t1_per_l = int((usable_gib * 0.91 * 1024.0 / 4.57) // 40)
    t1_per_l = max(16, min(124, t1_per_l))
    t1_gib = (t1_per_l * 40 * 4.57) / 1024.0
    rem_gib = max(0.4, usable_gib - t1_gib)
    t2_per_l = max(6, int((rem_gib * 1024.0 / 4.10) // 40))
    return t1_per_l * 40, t2_per_l * 40
