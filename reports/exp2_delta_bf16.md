# Experiment 2 Report: Qwen4-35B-A3B Checkpoint Audit, `D:` I/O, Inter-Expert Redundancy & Bit-Exact BF16 Lossless Compression

**Model (read-only):** `D:\Models\Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, 40 layers, 256 experts/layer, top-8 active, `hidden_size=2048`, `moe_intermediate_size=512`, raw BF16)  
**Test Hardware:** Intel Core Ultra 7 265 (20C/20T), 31.4 GiB (33.69 GB) RAM, NVIDIA GeForce RTX 5060 (8,151 MiB VRAM), `D:` = `KOOTION X1 Max` 1 TB USB SSD (`BusType: USB`, 512 B sectors)  
**Raw Data Artifact:** [`reports/exp2_results.json`](exp2_results.json)  
**Reproducible Scripts:** [`scripts/run_all_exp2.py`](../scripts/run_all_exp2.py), [`scripts/exp2_checkpoint_audit.py`](../scripts/exp2_checkpoint_audit.py), [`scripts/exp2_storage_bench.py`](../scripts/exp2_storage_bench.py), [`scripts/exp2_inter_expert.py`](../scripts/exp2_inter_expert.py), [`scripts/exp2_bf16_lossless.py`](../scripts/exp2_bf16_lossless.py), [`scripts/exp2_zstd_decode_isolation.py`](../scripts/exp2_zstd_decode_isolation.py)

---

## Executive Summary & Verdict

| Research Question | Measured Ground Truth | Verdict |
|---|---|---|
| **1. Checkpoint Integrity** | **33/33 shards verified, 0 errors**. Exact tensor payload = **113,646,523,896 B** (`105.842 GiB`), exact match to `model.safetensors.index.json`. Routed experts = **60.000 GiB** (`6.00 MiB/expert`, `1.875 GiB` active/tok). Core + embed + lm_head + PLE proj = **5.263 GiB** (fits in 8 GiB VRAM). | **PASS** — clean, intact BF16 checkpoint. |
| **2. `D:` Storage Bandwidth (unbuffered)** | `KOOTION X1 Max` (USB 3.2 Gen2x2): **1,906.6 MB/s** seq (16 MiB), **1,846.5 MB/s** 6 MiB random QD=4. 4 KiB random: **5,628 IOPS** (QD=1, 177 µs) → **46,399 IOPS** (QD=32, 645 µs). | **N-gram SSD lookup is effectively FREE (< 0.7 ms/tok at QD=16)**. Cold raw expert streaming = **0.92 tok/s**. |
| **3. Theme C-1: Inter-Expert Delta Redundancy (Exp 2a)** | Mean subtraction leaves **99.61%** residual energy on `down_proj` (exact random-orthogonal floor `255/256 = 99.609%`) and **99.44%–99.57%** on `gate_up_proj`. Pairwise cosine median = **0.0000 to +0.0016**. Shared-basis SVD effective rank = **245–255.7 / 256**. | **DEAD.** Experts are mutually orthogonal in parameter space. Inter-expert mean/low-rank delta yields ~0% energy reduction. |
| **4. Theme C-2: Bit-Exact Lossless BF16 Compression (Exp 2b)** | Shannon lower bound `H(u16)` = **10.485–10.558 bits/param** (**0.655–0.660** ratio, max **1.52×**). Sign+mantissa = **7.972 bits/param** (near-white noise). Best real bit-exact codec (`rot_exp_only + zstd-1`): **0.681–0.683 ratio** (**10.90–10.93 bits/param**, **31.7%–31.9% savings**, **1.466×** multiplier, **2,151 MB/s** single-core pure zstd decode, **0 bit errors**). Every delta method **hurts** compression (**0.739–0.818**). | **USE `rot_exp_only + zstd-1` (or GPU Huffman/4-bit-exp).** Gives a solid **1.47×** bandwidth & RAM-cache boost with 0 rounding loss, but **cannot** replace high Weight-RAG cache hit rates (`h ≥ 85–92%`). |

---

## 1. Checkpoint Integrity & Exact Byte Breakdown

All 33 `.safetensors` shards in `D:\Models\Qwen4-35B-A3B` were audited via header-only inspection (no weights modified):
- **Integrity:** `33/33` shards present, `1,466` tensors matched 1:1 between `model.safetensors.index.json` and shard headers, every `data_offsets` span equals `prod(shape) * dtype_bytes`, every shard file size equals `8 + header_len + max_offset` (**0 errors**).
- **Total bytes:** `113,646,523,896 B` (`113.647 GB` / `105.842 GiB`) tensor data; `113,646,722,552 B` on disk including `198,656 B` of safetensors headers.
- **Dtypes:** `BF16`: `113,646,523,616 B` (99.9999998%), `I64`: `280 B` (N-gram head offset/vocab-size tables).

### Component Breakdown

| Component | Sub-component | Exact Bytes | GB (10⁹) | GiB (2³⁰) | % Total | Tensors |
|---|---|---:|---:|---:|---:|---:|
| **`routed_experts`** | **Total (40 layers × 256 experts)** | **64,424,509,440** | **64.425** | **60.000** | **56.69%** | **80** |
| | `gate_up_proj` (`[256, 1024, 2048]` BF16 × 40) | 42,949,672,960 | 42.950 | 40.000 | 37.79% | 40 |
| | `down_proj` (`[256, 2048, 512]` BF16 × 40) | 21,474,836,480 | 21.475 | 20.000 | 18.90% | 40 |
| **`ngram/ple`** | **Total** | **41,002,975,512** | **41.003** | **38.187** | **36.08%** | **137** |
| | `ngram_embedding_table` (128 shards × `[1,250,028, 128]` BF16) | 40,960,917,504 | 40.961 | 38.148 | 36.04% | 128 |
| | `ple_projections_and_meta` (conv1d, key/val proj, norms, offsets) | 42,058,008 | 0.042 | 0.039 | 0.04% | 9 |
| **`core_skeleton`** | **Total (all 40 layers)** | **3,574,409,472** | **3.574** | **3.329** | **3.15%** | **883** |
| | `linear_attention_deltanet` (30 layers) | 2,023,107,840 | 2.023 | 1.884 | 1.78% | 270 |
| | `hyper_connections` (attn + mlp + final mixer) | 686,047,232 | 0.686 | 0.639 | 0.60% | 323 |
| | `full_attention` (10 layers, incl. indexer) | 571,489,280 | 0.571 | 0.532 | 0.50% | 90 |
| | `shared_experts` (40 layers) | 251,822,080 | 0.252 | 0.235 | 0.22% | 160 |
| | `moe_routers` (40 layers) | 41,943,040 | 0.042 | 0.039 | 0.04% | 40 |
| **`embed_tokens` + `lm_head`** | **Total (untied, vocab = 248,320)** | **2,034,237,440** | **2.034** | **1.895** | **1.79%** | **2** |
| | `embed_tokens` (`[248320, 2048]` BF16) | 1,017,118,720 | 1.017 | 0.947 | 0.89% | 1 |
| | `lm_head` (`[248320, 2048]` BF16) | 1,017,118,720 | 1.017 | 0.947 | 0.89% | 1 |
| **`mtp`** | **Total (1 MTP full-attn MoE layer)** | **1,717,249,536** | **1.717** | **1.599** | **1.51%** | **31** |
| | `mtp_routed_experts` (256 experts) | 1,610,612,736 | 1.611 | 1.500 | 1.42% | 2 |
| | `mtp_skeleton` | 106,636,800 | 0.107 | 0.099 | 0.09% | 29 |
| **`vision`** | **Visual encoder + merger (27 blocks)** | **893,142,496** | **0.893** | **0.832** | **0.79%** | **333** |
| **TOTAL** | **All 33 shards** | **113,646,523,896** | **113.647** | **105.842** | **100.00%** | **1,466** |

### Exact Per-Expert & N-gram Geometry
- **Routed experts (uniform across all 40 layers):**
  - `gate_up_proj`: `4,194,304 B` (**4.00 MiB exact**) per expert
  - `down_proj`: `2,097,152 B` (**2.00 MiB exact**) per expert
  - **1 full expert = `6,291,456 B` (6.00 MiB exact)**
  - **1 layer (256 experts) = `1,610,612,736 B` (1.5000 GiB exact)**
  - **Active per token (top-8 × 40 layers = 320 experts) = `2,013,265,920 B` (1.8750 GiB / 2,013.3 MB)**
- **Always-resident text inference skeleton (raw BF16):**
  - `core_skeleton` (`3.329 GiB`) + `embed_tokens` (`0.947 GiB`) + `lm_head` (`0.947 GiB`) + `ple_projections` (`0.039 GiB`) = **`5.263 GiB`** (or **`4.316 GiB`** in VRAM if `embed_tokens` stays in host RAM, leaving **~2.7–3.7 GiB** of RTX 5060 8 GiB VRAM for KV cache, DeltaNet recurrent states, and expert staging/hot cache).
- **N-gram PLE table architecture detail (critical for SSD lookup):**
  - `ngram_heads_offsets` has **16 heads** (prime vocab sizes `10,000,019` to `10,000,339`; `160,003,584` total rows distributed across 128 shards of shape `[1,250,028, 128]` BF16).
  - Each head row is `128 × 2 B = 256 B`, so 16 heads concatenate to `2048 × 2 B = 4,096 B` (`ple_embed_dim = 2048`). Because the 16 heads hash into independent table locations, **1 token triggers 16 independent 4 KiB-aligned SSD random reads** (not 1), which can all be issued concurrently (`QD=16`).

---

## 2. Read-Only Storage Bandwidth Benchmark on `D:` (`KOOTION X1 Max` USB SSD)

All benchmarks used strictly read-only Win32 `CreateFileW(GENERIC_READ, OPEN_EXISTING)`. Unbuffered direct I/O used `FILE_FLAG_NO_BUFFERING` + `VirtualAlloc` 4 KiB-aligned buffers to completely bypass the Windows OS page cache.

### Sequential Read (`model-00013-of-00033.safetensors`, 3.22 GB routed-experts shard)

| Mode | Chunk Size | Bytes Read | Elapsed | Throughput (MB/s) | Throughput (MiB/s) |
|---|---:|---:|---:|---:|---:|
| **Unbuffered Direct I/O** (full shard) | 4 MiB | 3,221,225,472 | 1.815 s | **1,774.5 MB/s** | 1,692.3 MiB/s |
| **Unbuffered Direct I/O** (full shard) | 16 MiB | 3,221,225,472 | 1.689 s | **1,906.6 MB/s** | 1,818.3 MiB/s |
| OS-Buffered Pass 1 (cold → cache, 512 MiB) | 4 MiB | 536,870,912 | 0.325 s | 1,649.6 MB/s | 1,573.2 MiB/s |
| OS-Buffered Pass 2 (warm RAM cache, 512 MiB) | 4 MiB | 536,870,912 | 0.069 s | 7,766.6 MB/s | 7,406.8 MiB/s |

### 4 KiB Random Read (`model-00001-of-00033.safetensors`, 3.84 GB N-gram shard)

| Mode | Concurrency (QD) | Reads | IOPS | Throughput | Latency Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unbuffered Direct I/O** | 1 | 2,000 | **5,627.9** | 23.05 MB/s | 176.9 µs | 182.2 µs | 231.1 µs | 255.8 µs |
| **Unbuffered Direct I/O** | 8 | 4,000 | **25,498.5** | 104.44 MB/s | 307.0 µs | 306.6 µs | 390.8 µs | 445.1 µs |
| **Unbuffered Direct I/O** | 32 | 8,000 | **46,399.4** | 190.05 MB/s | 645.3 µs | 639.3 µs | 923.4 µs | 1,069.0 µs |
| OS-Buffered (warm 64 MiB region) | 1 | 20,000 | 160,369.1 | 656.87 MB/s | 5.91 µs | 4.90 µs | 10.70 µs | 15.00 µs |

### Expert-Sized Unbuffered Random Reads (`model-00013-of-00033.safetensors`)

| Block Size (Expert Component) | QD | Reads | Throughput (MB/s) | Throughput (MiB/s) | Latency Mean | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 MiB (`down_proj` size) | 1 | 128 | **1,134.1 MB/s** | 1,081.6 MiB/s | 1.56 ms | 1.55 ms | 1.76 ms |
| 4 MiB (`gate_up_proj` size) | 1 | 128 | **1,510.2 MB/s** | 1,440.2 MiB/s | 2.77 ms | 2.76 ms | 3.05 ms |
| 6 MiB (full expert) | 1 | 96 | **1,600.0 MB/s** | 1,525.9 MiB/s | 3.92 ms | 3.87 ms | 4.29 ms |
| **6 MiB (full expert, pipelined)** | **4** | **128** | **1,846.5 MB/s** | **1,760.9 MiB/s** | 13.38 ms | 13.40 ms | 14.34 ms |

**Key I/O Takeaway:** Even over USB, `KOOTION X1 Max` sustains **1,846.5 MB/s** on pipelined 6 MiB expert random reads (97% of sequential peak) and **46,399 IOPS** on 4 KiB unbuffered random reads. Issuing all 16 N-gram head reads in parallel (`QD=16`) takes **~0.45–0.65 ms/token**, completely negligible compared to expert I/O.

---

## 3. Experiment 2a: Inter-Expert Redundancy & Spectral Structure

Evaluated across 7 representative layers spanning depth and both layer types (`0, 5, 10, 20, 30` = `linear_attention`; `19, 39` = `full_attention`), for both `gate_up_proj` (`[256, 1024, 2048]`, $D = 2,097,152$) and `down_proj` (`[256, 2048, 512]`, $D = 1,048,576$). All Gram matrices $G = X X^T$ and $G_c = X_c X_c^T$ were accumulated in FP64 from exact BF16→FP32 weights.

### Mean Subtraction, Shared-Basis SVD & Pairwise Cosine Similarity

> **Reference Baseline (256 purely orthogonal random experts of equal norm):**  
> Mean subtraction residual = $255/256 = \mathbf{99.61\%}$; rank-$r$ SVD residual = $1 - r/256$ → `r=1: 99.61%`, `r=4: 98.44%`, `r=8: 96.88%`, `r=16: 93.75%`, `r=32: 87.50%`, `r=64: 75.00%`.

| Layer (Type) | Tensor | Overall RMS | Mean-Sub Res. (Global) | Per-Ex Med [p10, p90] | SVD Raw Res `r=1` | `r=4` | `r=8` | `r=16` | `r=32` | `r=64` | Eff. Rank PR / Ent (of 256) | Pairwise Cos p50 [p10, p90] |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **L00** (`linear`) | `gate_up` | 0.02770 | **99.57%** | 99.57% [99.52, 99.61] | 99.54% | 98.19% | 96.43% | 93.00% | 86.30% | 73.21% | 255.1 / 255.5 | `+0.0004` [-0.0006, +0.0014] |
| **L00** (`linear`) | `down` | 0.02621 | **99.61%** | 99.61% [99.58, 99.64] | 99.57% | 98.28% | 96.59% | 93.26% | 86.69% | 73.73% | 255.4 / 255.7 | `-0.0000` [-0.0013, +0.0013] |
| **L05** (`linear`) | `gate_up` | 0.02691 | **99.54%** | 99.54% [99.49, 99.60] | 99.53% | 98.21% | 96.51% | 93.15% | 86.59% | 73.75% | 255.6 / 255.8 | `+0.0007` [-0.0004, +0.0017] |
| **L05** (`linear`) | `down` | 0.02636 | **99.61%** | 99.61% [99.59, 99.63] | 99.55% | 98.25% | 96.55% | 93.24% | 86.71% | 73.87% | 255.7 / 255.9 | `-0.0000` [-0.0013, +0.0013] |
| **L10** (`linear`) | `gate_up` | 0.02674 | **99.54%** | 99.53% [99.49, 99.59] | 99.53% | 98.23% | 96.53% | 93.18% | 86.60% | 73.68% | 255.5 / 255.8 | `+0.0007` [-0.0003, +0.0017] |
| **L10** (`linear`) | `down` | 0.02604 | **99.61%** | 99.61% [99.59, 99.64] | 99.56% | 98.26% | 96.56% | 93.21% | 86.60% | 73.63% | 255.5 / 255.7 | `-0.0000` [-0.0014, +0.0014] |
| **L19** (`full`) | `gate_up` | 0.02663 | **99.45%** | 99.43% [99.34, 99.57] | 99.43% | 98.10% | 96.37% | 92.95% | 86.25% | 73.22% | 255.2 / 255.6 | `+0.0016` [+0.0003, +0.0029] |
| **L19** (`full`) | `down` | 0.02621 | **99.61%** | 99.61% [99.58, 99.64] | 99.48% | 98.08% | 96.32% | 92.87% | 86.15% | 73.05% | 255.1 / 255.6 | `-0.0000` [-0.0013, +0.0013] |
| **L20** (`linear`) | `gate_up` | 0.02686 | **99.47%** | 99.46% [99.40, 99.54] | 99.46% | 98.08% | 96.29% | 92.79% | 86.01% | 72.87% | 255.0 / 255.5 | `+0.0014` [+0.0003, +0.0025] |
| **L20** (`linear`) | `down` | 0.02626 | **99.61%** | 99.61% [99.58, 99.65] | 99.49% | 98.12% | 96.34% | 92.85% | 86.07% | 72.84% | 255.0 / 255.5 | `-0.0000` [-0.0014, +0.0014] |
| **L30** (`linear`) | `gate_up` | 0.02773 | **99.45%** | 99.45% [99.36, 99.52] | 99.41% | 97.86% | 95.99% | 92.38% | 85.63% | 72.66% | 254.4 / 255.3 | `+0.0016` [+0.0004, +0.0029] |
| **L30** (`linear`) | `down` | 0.02747 | **99.61%** | 99.61% [99.58, 99.64] | 99.22% | 97.80% | 96.01% | 92.58% | 85.96% | 73.04% | 254.3 / 255.3 | `+0.0000` [-0.0013, +0.0013] |
| **L39** (`full`) | `gate_up` | 0.02920 | **99.44%** | 99.43% [99.26, 99.65] | 99.18% | 96.95% | 94.39% | 90.18% | 82.42% | 68.36% | 245.7 / 251.2 | `+0.0016` [+0.0001, +0.0036] |
| **L39** (`full`) | `down` | 0.02965 | **99.61%** | 99.62% [99.56, 99.68] | 99.32% | 97.44% | 95.28% | 91.40% | 84.20% | 70.58% | 251.2 / 253.8 | `-0.0000` [-0.0013, +0.0013] |

*(Mean-centered SVD residuals relative to centered energy are virtually identical, within ±0.05% of raw SVD residuals across all ranks; see `reports/exp2_results.json` for exact `centered_residual_rel_centered_by_rank` and `centered_residual_rel_raw_by_rank`.)*

### Diagnostic Explanation of Layer 39
Even the slight extra drop at `r=64` in Layer 39 (`68.36%` vs `75.00%` random baseline) is **not** due to a shared basis:
- Pairwise cosine similarity in Layer 39 is still `p50 = +0.0016` (`max = 0.014`).
- Instead, per-expert Frobenius norms in Layer 39 are heterogeneous (`min=35.81, median=41.39, p90=46.90, max=61.08`), and the top singular value `61.28` is simply the largest individual expert's norm! The top-64 singular vectors merely select the 64 heaviest orthogonal experts.

### Intra-Expert SVD Spectrum (Bonus: Layers 0, 19, 39; Mean Across 8 Sampled Experts)

| Layer | Sub-matrix (Shape) | Raw Top-64 | Raw Top-128 | Raw Top-256 | Raw PR / Ent Rank (of 512) | Delta ($\Delta_i$) Top-128 | Delta PR / Ent Rank |
|---|---|---:|---:|---:|---:|---:|---:|
| **L00** | `gate` `[512, 2048]` | 29.23% | 48.85% | 75.44% | 353.6 / 417.5 | 48.80% | 354.3 / 417.9 |
| **L00** | `up` `[512, 2048]` | 28.61% | 48.22% | 75.02% | 360.3 / 421.4 | 48.19% | 360.5 / 421.5 |
| **L00** | `down` `[2048, 512]` | 26.63% | 45.83% | 73.23% | 379.3 / 434.4 | 45.82% | 379.4 / 434.5 |
| **L19** | `gate` `[512, 2048]` | 31.18% | 50.23% | 75.96% | 330.6 / 407.4 | 50.03% | 335.1 / 409.2 |
| **L19** | `up` `[512, 2048]` | 28.03% | 47.62% | 74.63% | 366.3 / 424.9 | 47.59% | 366.6 / 425.1 |
| **L19** | `down` `[2048, 512]` | 28.78% | 48.05% | 74.80% | 352.8 / 420.0 | 48.02% | 353.1 / 420.2 |
| **L39** | `gate` `[512, 2048]` | 33.78% | 52.38% | 77.61% | 261.5 / 378.8 | 52.16% | 273.2 / 382.3 |
| **L39** | `up` `[512, 2048]` | 32.05% | 51.17% | 76.69% | 290.6 / 392.5 | 51.12% | 291.2 / 392.9 |
| **L39** | `down` `[2048, 512]` | 29.84% | 49.91% | 76.95% | 339.7 / 406.0 | 49.87% | 340.1 / 406.3 |

Individual experts are also **high-rank** (participation ratio `261–379` out of 512; top-128 captures `<53%` of energy), and subtracting $\bar{W}$ does not reduce intra-expert rank at all.

---

## 4. Experiment 2b: Bit-Exact Lossless BF16 Compression (ZERO Rounding Error)

Every single measured compressor below passed `np.array_equal(orig_u16, decomp_u16)` (**0 mismatched bits** across 100% of verified elements: 32 evenly spaced experts per tensor × 6 tensors = 192 experts = `603.98 MB` of weights roundtrip-verified). Shannon entropies were computed over **100% of all 256 experts** per tensor (`2.416B` parameters per 3-layer set).

### 4.1 Exact Shannon Entropy Lower Bounds (Bits / 16-bit Parameter)

| Layer | Tensor | `H(u16)` Joint (Min Ratio) | Unrot `H(hi)` + `H(lo)` | **Rot `H(exp)` (8b)** | **Rot `H(sign+mant)` (8b)** | **Rot `H(exp)+8.0` (Exp-Only Floor)** | Distinct Exp (99% / 99.9%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **L00** | `gate_up` | **10.5227 b** (0.6577) | 2.7415 + 7.9710 = 10.7125 b | **2.5942 b** | 7.9721 b | **10.5942 b (0.6621)** | 36 (9 / 13) |
| **L00** | `down` | **10.5193 b** (0.6575) | 2.7379 + 7.9710 = 10.7089 b | **2.5911 b** | 7.9721 b | **10.5911 b (0.6620)** | 35 (9 / 13) |
| **L19** | `gate_up` | **10.4852 b** (0.6553) | 2.7264 + 7.9704 = 10.6968 b | **2.5608 b** | 7.9722 b | **10.5608 b (0.6601)** | 34 (9 / 13) |
| **L19** | `down` | **10.4858 b** (0.6554) | 2.7264 + 7.9704 = 10.6968 b | **2.5614 b** | 7.9721 b | **10.5614 b (0.6601)** | 32 (9 / 12) |
| **L39** | `gate_up` | **10.5290 b** (0.6581) | 2.7448 + 7.9711 = 10.7159 b | **2.6000 b** | 7.9721 b | **10.6000 b (0.6625)** | 36 (9 / 13) |
| **L39** | `down` | **10.5579 b** (0.6599) | 2.7605 + 7.9714 = 10.7319 b | **2.6271 b** | 7.9721 b | **10.6271 b (0.6642)** | 36 (9 / 13) |

**Three Physics Constants Revealed by Shannon Analysis:**
1. **Bit rotation (`(u16 << 1) | (u16 >> 15)`) strictly wins over unrotated byte-split** by `~0.14–0.16 bits/param`, isolating the 8-bit exponent cleanly (`H(exp) ≈ 2.56–2.63 bits` vs `H(hi) ≈ 2.73–2.76 bits`).
2. **Sign + mantissa is virtually incompressible white noise:** `H(sign) = 1.0000 bit`, `H(mant) = 6.9721 bits`, `H(sign+mant) = 7.9721 / 8.0000 bits` (99.65% max entropy). Leaving `rot_lo` completely **raw** sacrifices only `0.07 bits/param` (`0.44%`) vs the full joint 16-bit Shannon lower bound!
3. **Extreme exponent concentration:** Exact zeros = `0.0000%`, subnormals = `0.0000%`, NaN/Inf = `0.0000%`. Just **5 exponents** (`exp ∈ {118..122}`, i.e. $2^{-9}$ to $2^{-5}$) cover **~91%** of all weights; **9 exponents cover >99%**; **13 exponents cover >99.9%**.

### 4.2 Real Bit-Exact Compressors (Per-Expert 4 MiB / 2 MiB Random-Access Units)

All numbers below are verified **0 mismatched bits** (`bit_exact_verified = True`). Ratios for delta methods show raw payload ratio (effective ratio including `1/256 = +0.0039` layer-mean storage overhead is noted in parentheses).

| Method (Bit-Exact Verified) | L00 `gate_up` | L00 `down` | L19 `gate_up` | L19 `down` | L39 `gate_up` | L39 `down` | Avg Bits/Param | Python End-to-End Decode (L19 `gu`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Shannon Bound `H(u16)` (theory)* | *0.6577* | *0.6575* | *0.6553* | *0.6554* | *0.6581* | *0.6599* | *10.52 b* | *—* |
| *Shannon Bound `H(exp)+8.0` (theory)* | *0.6621* | *0.6620* | *0.6601* | *0.6601* | *0.6625* | *0.6642* | *10.59 b* | *—* |
| **`rot_exp_only_zstd_l1` (WINNER)** | **0.6824** | **0.6822** | **0.6814** | **0.6813** | **0.6823** | **0.6833** | **10.91 b (-31.8%)** | 340 MB/s (**2,151 MB/s pure zstd**) |
| `rot_both_zstd_l1` | 0.6824 | 0.6822 | 0.6814 | 0.6813 | 0.6824 | 0.6833 | 10.91 b (-31.8%) | 327 MB/s |
| `rot_exp_only_zstd_l3` | 0.7056 | 0.7043 | 0.7033 | 0.7026 | 0.7056 | 0.7066 | 11.27 b (-29.5%) | 330 MB/s (1,471 MB/s pure zstd) |
| `rot_both_zstd_l3` | 0.7056 | 0.7044 | 0.7033 | 0.7026 | 0.7056 | 0.7066 | 11.27 b (-29.5%) | 319 MB/s |
| `bytesplit_unrot_both_zstd_l3` | 0.7144 | 0.7132 | 0.7134 | 0.7125 | 0.7142 | 0.7142 | 11.42 b (-28.6%) | 520 MB/s |
| `raw_zstd_l1` | 0.7839 | 0.7836 | 0.7830 | 0.7830 | 0.7839 | 0.7852 | 12.54 b (-21.6%) | 1,106 MB/s |
| `raw_zstd_l3` | 0.7839 | 0.7837 | 0.7831 | 0.7831 | 0.7839 | 0.7853 | 12.54 b (-21.6%) | 1,111 MB/s |
| `rot_exp_only_lz4` | 0.8285 | 0.8278 | 0.8242 | 0.8246 | 0.8283 | 0.8325 | 13.24 b (-17.2%) | 348 MB/s |
| `raw_lz4` | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 1.0001 | 16.00 b (0.0%) | 1,909 MB/s |
| **Inter-Expert Delta Methods (ALL HURT!)** | | | | | | | | |
| `delta_exp_sub_exp_only_zstd_l3` | 0.7411 *(0.7450)* | 0.7397 *(0.7436)* | 0.7407 *(0.7447)* | 0.7394 *(0.7433)* | 0.7414 *(0.7453)* | 0.7400 *(0.7439)* | 11.85 b *(11.91 b)* | 289 MB/s |
| `delta_modsub_split_zstd_l3` | 0.7424 *(0.7463)* | 0.7411 *(0.7450)* | 0.7421 *(0.7460)* | 0.7408 *(0.7447)* | 0.7427 *(0.7466)* | 0.7413 *(0.7452)* | 11.87 b *(11.93 b)* | 391 MB/s |
| `delta_xor_rot_both_zstd_l3` | 0.7575 *(0.7614)* | 0.7582 *(0.7621)* | 0.7574 *(0.7613)* | 0.7576 *(0.7615)* | 0.7559 *(0.7598)* | 0.7565 *(0.7604)* | 12.12 b *(12.18 b)* | 263 MB/s |
| `delta_sortable_sub_split_zstd_l3` | 0.7729 *(0.7768)* | 0.7726 *(0.7766)* | 0.7725 *(0.7764)* | 0.7724 *(0.7763)* | 0.7725 *(0.7764)* | 0.7731 *(0.7770)* | 12.36 b *(12.42 b)* | 261 MB/s |
| **`value_space_bf16_residual + exact_corr`** | **0.8139** | **0.8098** | **0.8113** | **0.8067** | **0.8183** | **0.8143** | **13.00 b** | 91 MB/s |

### 4.3 Critical Empirical Findings on Zstd Levels, Decode Speed, and Value-Space Residuals

1. **Why `zstd level 1` Beats `zstd level 3` AND `level 6` on Exponent Planes (Isolated Microbenchmark, L19 `gate_up`, 16 experts = 64 MiB):**

| `rot_exp_only` Zstd Level | Ratio vs BF16 | Total Bits/Param | Exponent Bits/Param | Pure C-Zstd Decode (BF16-equiv, 1 thread) | NumPy Bit-Merge Overhead |
|---:|---:|---:|---:|---:|---:|
| `-5` | 0.84860 | 13.578 b | 5.578 b | 2,831.9 MB/s | 286.2 MB/s |
| `-1` | 0.79847 | 12.775 b | 4.776 b | 2,612.3 MB/s | 286.6 MB/s |
| **`1` (OPTIMAL)** | **0.68140** | **10.902 b** | **2.902 b** | **2,151.3 MB/s** | 283.5 MB/s |
| `3` | 0.70331 | 11.253 b | 3.253 b | 1,471.0 MB/s | 293.5 MB/s |
| `6` | 0.69291 | 11.086 b | 3.087 b | 1,673.1 MB/s | 289.3 MB/s |

- **Why `l1` beats `l3`:** On i.i.d. low-entropy exponent bytes (`H = 2.56 b`), `zstd -3` wastes bits emitting spurious LZ77 match tokens instead of pure Huffman/FSE literals; `zstd -1` achieves **2.90 bits/exponent** (only `0.34 b` above Shannon!) AND decodes **1.46× faster** (`2,151 MB/s` single-threaded BF16-equivalent — on 4–8 cores of the Ultra 7 265, easily **>8 GB/s**, far faster than `D:` SSD!).
- **Why Python end-to-end decode showed `~340 MB/s`:** Pure `zstd` decompression is `2,151 MB/s/core`; the `284 MB/s` bottleneck was purely NumPy allocating temporary arrays inside `bf16_rot_merge()`. In C++/AVX2 or fused into the GPU BF16 GEMV loader, merging `rot_hi` + `rot_lo` runs at memory bandwidth (>30 GB/s CPU / >250 GB/s GPU).
- **Even simpler GPU-native option:** Because 13 exponents cover >99.9% of weights, a fixed **4-bit exponent LUT (top-15 + 1 escape) + raw 8-bit sign/mantissa** gives **~12.004 bits/param (`0.750` ratio, 25% smaller)** with branchless warp-level bit-unpacking directly inside the CUDA kernel.

2. **Brutally Honest Verdict on BF16 Value-Space Residuals (`W_i - W_bar`):**
   - **Naive BF16 roundtrip (`bf16(mean + bf16(W - mean))`) is NOT lossless:** **8.57% – 9.56%** of all weights suffer rounding errors, with worst-case errors up to **14,581 ULPs** (catastrophic cancellation near zero).
   - **It does NOT reduce exponent entropy:** Residual `H(exp)` is `2.559–2.638 b` vs raw `2.561–2.627 b` (actually slightly *higher* on L0 and L39!), because `mean_rms ≈ 0.0018` is 15× smaller than `weight_rms ≈ 0.027`.
   - **Making it bit-exact hurts severely:** Adding the exact correction stream (`H(corr) = 0.57–0.63 b`) inflates compressed size to **0.807–0.818** (**+12.5 to +13.6 percentage points worse** than direct `rot_exp_only + zstd-1`).
   - **Why ALL bit-exact delta methods lose:** Subtracting or XORing two independent random exponent distributions (from orthogonal experts) *convolves* their PMFs, strictly increasing entropy ($H(E_i - E_{\text{mean}}) > H(E_i)$).

---

## 5. Plugging Ground-Truth Constants into the Weight-RAG Physics Inequality

With our measured constants on this machine (`D:` sustained pipelined 6 MiB read bandwidth $B_{\text{SSD}} = 1,846.5\text{ MB/s}$, active BF16 experts per token $V_{\text{tok}} = 2,013.3\text{ MB}$, N-gram 16-head parallel lookup $T_{\text{ngram}} \approx 0.6\text{ ms}$, cache miss rate $m = 1 - h$, lossless compression ratio $\rho$):

$$T_{\text{SSD}}(h, \rho) = \frac{2,013.3\text{ MB} \cdot (1 - h) \cdot \rho}{1,846.5\text{ MB/s}} + 0.6\text{ ms}$$

| Expert Cache Hit Rate $h$ | Raw BF16 ($\rho = 1.000$) ms/tok | Raw BF16 Ceiling (tok/s) | **`rot_exp_only + zstd-1` ($\rho = 0.682$)** ms/tok | **`rot_exp_only + zstd-1` Ceiling (tok/s)** | Shannon Floor ($\rho = 0.660$) Ceiling (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **0%** (cold streaming) | 1,090.9 ms | **0.92 tok/s** | 744.2 ms | **1.34 tok/s** | 1.39 tok/s |
| **50%** | 545.8 ms | **1.83 tok/s** | 372.4 ms | **2.69 tok/s** | 2.78 tok/s |
| **80%** | 218.7 ms | **4.57 tok/s** | 149.3 ms | **6.70 tok/s** | 6.92 tok/s |
| **90%** | 109.6 ms | **9.12 tok/s** | 75.0 ms | **13.34 tok/s** | 13.79 tok/s |
| **95%** | 55.1 ms | **18.14 tok/s** | 37.8 ms | **26.46 tok/s** | 27.33 tok/s |

*(On an internal PCIe Gen4 NVMe at `5,000 MB/s`, multiply the SSD-bound ceilings above by ~2.7×: e.g. `h=80%` + `rot_exp_only` reaches ~18.0 tok/s, `h=90%` reaches ~35.7 tok/s.)*

### Strategic Architectural Conclusions for Weight-RAG
1. **Drop inter-expert delta coding completely.** Do not store layer means, shared expert bases, XOR deltas, or value-space residuals — they add complexity and strictly *increase* bytes transferred.
2. **Adopt bit-rotated exponent-only lossless compression (`rot_exp_only + zstd-1`, or GPU Huffman/tANS) as a clean 1.47× force multiplier:**
   - Shrinks total routed experts from **60.00 GiB → 40.92 GiB** (`6.00 MiB → 4.09 MiB` per expert), zero rounding error.
   - Boosts effective `D:` USB SSD throughput from `1,846.5 MB/s` → **`2,707 MB/s` BF16-equivalent** (and CPU single-core `zstd-1` decode is `2,151 MB/s`, so 2+ CPU threads saturate the SSD effortlessly).
   - Expands a **24 GiB host RAM expert cache** from **4,096 raw experts (40.0%)** to **~6,000 compressed experts (58.6% of all 10,240 experts in the entire 35B model!)**.
3. **Keep N-gram PLE on `D:` SSD with async `QD=16` direct lookup.** It saves `38.15 GiB` of RAM/VRAM for **< 0.7 ms/token** latency cost.
4. **The decisive lever for ≥10 tok/s unquantized BF16 on this 8 GB VRAM + 32 GB RAM + USB SSD rig is cache hit rate ($h \ge 88\%–92\%$):** With ~58% of all experts fitting compressed in host RAM and ~5.26 GiB resident skeleton fitting in RTX 5060 VRAM, the next experiment must measure **real routing skew / Zipfian working-set locality** (Experiment 1 / Weight-RAG hit rate) and multi-token/MTP speculative prefetch batching to see whether real workloads stay above `h ≈ 90%`.
