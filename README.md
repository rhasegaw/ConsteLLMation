# ConsteLLMation

**Zero-Quantization Raw-BF16 Pure Accelerator for Fine-Grained MoE LLMs on Consumer GPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Precision](https://img.shields.io/badge/Weights-100%25_Raw_BF16_(Zero_Quantization)-emerald.svg)](#core-idea)
[![VRAM](https://img.shields.io/badge/VRAM-Sub--1GB_to_8GB_Consumer_GPU-sky.svg)](#verified-benchmarks)

**English** | [日本語 (Japanese Overview)](#japanese-overview)

> **ConsteLLMation v0.5.2** runs **105.8 GiB raw unquantized BF16 `Qwen4-35B-A3B`** (40 layers × 256 experts/layer, Top-8 active, 38.2 GiB N-gram PLE tables) on a single **8 GB VRAM consumer GPU + 32 GB RAM + USB SSD** — with **zero weight quantization (0 bits dropped)**, **12/12 bit-exact lossless speculative equivalence**, a **strict `< 1,024 MiB` `nvidia-smi` VRAM mode (`sub1gb`)**, live calibrated degradation telemetry, and a **0 MiB extra VRAM** local Big Dipper (北斗七星) Web UI.
>
> *What's new in v0.5.2:* Hardened quality floor for `turbo50` (Stage-1 Soft Guard raises committed root-token floor to `0.75` with boundary L0..2 / L37..39 at `≥ 0.84` and Stage-2 Hard Guard engages at `cov < 0.75` to eliminate code/CJK corruption under domain mismatch while preserving warm-RAM 38–63 tok/s speeds), honest routing-drop badge calibration (`EXACT` / `≤12% NEAR-LOSSLESS` / `12–17% MILD` / `17–22% MODERATE` / `>22% HIGH` red warning), and explicit target hardware requirements for benchmark testers.

---

## Core Idea

Most local LLM engines fit 35B+ parameter models onto 8 GB GPUs by **quantizing weights** to INT4/INT3/Q2, permanently altering every weight tensor. **ConsteLLMation** takes the opposite path: **keep 100% of weights in bit-exact raw BF16** and exploit the physical and statistical structure of fine-grained MoE architectures instead:

1. **Zero-RAM Direct SSD N-Gram PLE (`38.2 GiB -> 0 GiB` resident):** `Qwen4-35B-A3B`'s 38.2 GiB 16-head N-gram embedding table is read directly via concurrent `QD=16` 4 KiB SSD I/O + a 262K-row CPU LRU cache (`64 MiB` RAM), overlapped asynchronously behind Layer 0 (`0.0–0.3 ms/pass`, **100% bit-exact**).
2. **Bit-Exact Lossless BF16 Codec (`rot_exp_only + zstd-1` & `Lut4`):** Rotating BF16 `(u16 << 1) | (u16 >> 15)` separates the low-entropy exponent plane from near-white-noise sign+mantissa bytes, compressing experts **`1.47×` (`6.00 -> 4.09 MiB`)** with **0 mismatched bits** (`0.682` ratio vs `0.655` Shannon floor). Hot experts decode once into a bit-exact 4-bit-exponent LUT (`Lut4`, `4.57 MiB/star`) executed by a custom multi-threaded AVX2 C++ kernel (`csrc/bf16_moe_cpu.cpp`, 70–85 GB/s BF16-equiv).
3. **Constellation Cache Hierarchy (GPU L1 + W-TinyLFU Tier-1 `Lut4` + Tier-2 `.pack` + Pre-Warming):** Prompt-local expert routing forms tight "constellations" (top 20% of experts carry ~91% of routing mass; domain profiles `general`/`code`/`math`/`jp`/`last` pre-warm 1,600 stars + 240 GPU L1 stars in `~5.6–6.2s` at `1.1 GB/s`). Clock-Pro eviction aging prevents cross-topic cache poisoning.
4. **Split CUDA-Graphed Full-256 MTP + Zero-VRAM PLD Speculative Trees:** Uses `Qwen4-35B-A3B`'s built-in 4-stream hyper-connection MTP layer (Full-256 CPU experts + 64K shortlist + **0 MiB extra expert VRAM**, `1.87 ms/step`) paired with Zero-VRAM Prompt Lookup Decoding (PLD) and fused `g_BA1` CUDA Graphs (`80 -> 41` launches/pass) to amortize every layer pass across `τ = 3.2–11.8` verified tokens — **100% bit-exact** in `lossless` mode.
5. **Hardware-Adaptive Presets + Zero-Overhead Live Self-Defense Guard:** All lossless accelerators stay always on. Opt-in coverage/routing presets (`balanced`, `turbo50`, `sub1gb`) monitor true unpruned router probability mass and batched `topk(2)` output logit margin at `< 0.01 ms` overhead, automatically engaging the **v5 Coverage Self-Defense Guard** (`guard=ON`) whenever live host RAM pressure threatens reasoning or coding fidelity.

---

## Pipeline Architecture

```mermaid
flowchart LR
    U["User Prompt\n(JP / EN)"] --> R{"Auto Lang Router\n(native vs en2ja)"}
    R --> E["Lazy Disk Embed\n+ Async 16-Head SSD PLE\n(38.2 GiB -> 0 GiB VRAM)"]
    E --> G["GPU Core Skeleton\n(40L: 30 DeltaNet + 10 QSA\nFused g_BA1 CUDA Graphs)"]

    subgraph MoE["Bit-Exact BF16 Constellation MoE (Per Layer)"]
        G --> L1["GPU L1 Hot Stars\n(240 stars in resident,\n0 in sub1gb)"]
        G --> T1["CPU Tier-1 Lut4 Cache\n(AVX2 Bit-Exact Kernel\n4.57 MiB/star)"]
        T1 -. "miss" .-> T2["CPU Tier-2 zstd1 Pool\n(4.09 MiB/star)"]
        T2 -. "miss (QD=6)" .-> SSD["Single-File 4KiB-Aligned\nexperts_rot_zstd1.pack"]
        L1 --> COMB["Boundary-Protected\n+ Self-Defense Guard\nCombine (100% Raw BF16)"]
        T1 --> COMB
    end

    COMB --> LM["Full 248K lm_head\n(GPU Resident or\n32 MiB Streamed)"]
    LM --> V["Speculative Tree Verifier\n+ Batched topk(2) Margin"]
    V -- "Pre-mixer 4-stream h" --> MTP["Built-in Split-CG Full-256 MTP\n(64K Shortlist, 0 MiB Extra VRAM)\n+ Zero-VRAM PLD"]
    MTP -- "Draft Tree (K=8)" --> G

    V --> OUT{"Output Mode"}
    OUT -- "native" --> STREAM["CLI / Big Dipper Web UI\nSSE Stream + Telemetry"]
    OUT -- "en2ja (CPU INT8\n0 MiB GPU VRAM)" --> TR["Streaming fugumt-en-ja\n(100% Code/LaTeX Passthrough)"]
    TR --> STREAM
```

---

## Verified Benchmarks

### Hardware & Environment Disclosure
- **Model (Read-Only):** `Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, 105.84 GiB raw BF16, 40 layers, 256 experts/layer, Top-8 active, 0 weight quantization; read-only local checkpoint).
- **Test Workstation:** Intel Core Ultra 7 265 (20C/20T), `31.38 GiB` DDR5 RAM (~65 GB/s sustained Lut4), NVIDIA GeForce RTX 5060 (`8,151 MiB` VRAM, 272 GB/s, PCIe 5.0 x8 `26.89 GB/s`), external 1 TB USB SSD (`1,846.5 MB/s` QD=4).
- **CPU Translator (`en2ja`):** `staka/fugumt-en-ja` (CTranslate2 INT8 on CPU, `0 MiB` GPU VRAM).

### 1. Unclipped 36-Task Intelligence × Speed Benchmark (v5 Release)
*Full report: [`reports/constellmation_benchmark.md`](reports/constellmation_benchmark.md) | Raw JSON: [`reports/constellmation_benchmark.json`](reports/constellmation_benchmark.json)*

Budgets: Suite A Math (`512 tok`, 12 tasks), Suite B Executable Python `pass@1` in isolated subprocess after `en2ja` passthrough (`640 tok`, 10 tasks), Suite C Logic/CS (`512 tok`, 8 tasks), Suite D Japanese (`512 tok`, 6 tasks). Warmed with `--warmup general`.

| Preset | Exact / Approx | Tasks | **Overall Strict** | **Completed Acc** *(Trunc)* | **Math (512)** | **Code `pass@1` (640)** | **Logic (512)** | **JP (512)** | **12-Anchor Parity** | **Live Contended `eff jp/s`** *(12–18 GiB avail)* | **Light/Idle `eff jp/s`** *(14–22 GiB avail)* | **Guard Rate** | **Peak VRAM (`torch` / `smi Δ`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`lossless`** | **100% Bit-Exact** (`cov=1.0`) | 21* | **19/21 (90.5%)** | **17/18 (94.4%)** *(3)* | **8/9 (88.9%)** | **3/3 (100%)** | 5/6 (83.3%) | **3/3 (100%)** | *Baseline (`11/12`)* | 1.81 / 2.50 pk | 2.80 / 4.61 pk | `0%` *(off)* | 5,991 / +5,862 MiB |
| **`balanced`** | Safe Top-8 (`cov=0.75`, `m=512`) | **36** | **29/36 (80.6%)** | **26/28 (92.9%)** *(8)* | 7/12 (58.3%) | **10/10 (100%)** | **7/8 (87.5%)** | 5/6 (83.3%) | **11/12 (91.7%)** | 5.32 / 8.53 pk | **13.66 / 25.11 pk** | `0%` *(off)* | **5,161 / +5,345 MiB** |
| **`turbo50`** | Guarded Accel (`m=512`, v5 guard) | **36** | **30/36 (83.3%)** | **26/29 (89.7%)** *(7)* | **8/12 (66.7%)** | **10/10 (100%)** | 6/8 (75.0%) | **6/6 (100%)** | **11/12 (91.7%)** | **6.22 / 9.27 pk** | **38.9–40.8 gf / 63.0 edit** | **100%** *(RAM tight)* | 5,730 / +5,924 MiB |
| **`sub1gb`** | `<1 GB` Stream (`cov=0.80`, `m=512`) | 6† | **5/6 (83.3%)** | **5/5 (100.0%)** *(1)* | 1/2 (50.0%) | **2/2 (100%)** | **1/1 (100%)** | **1/1 (100%)** | *5/6 (`100%` comp)* | **6.69 / 9.18 pk** | **8.09 / 11.92 pk** | `0%` *(off)* | **876 / +685 MiB** |

*\*`lossless` evaluated all 12 balanced Anchors (3/suite) plus all 9 additional tasks failed by `balanced` or `turbo50` (exact parity check). †`sub1gb` evaluated 6 representative tasks across all 4 suites. Live contended speeds reflect heavy concurrent host load during the 3.25-hour run (`11.98 GiB` avail RAM, `44–55%` external CPU for `balanced`/`turbo50`, auto-sizing `Tier1` to `32–40/layer`; `15.5–18.2 GiB` avail for `lossless`/`sub1gb`), demonstrating the v5 self-defense guard protecting accuracy (`30/36`, `10/10` Code `pass@1`, `6/6` JP) even under severe RAM pressure.*

### 2. Verified Peak Speed & Strict `< 1 GB VRAM` Footprint (Raw BF16, `m=512` Exact Neurons)

| Workload / Mode | Host Condition | `eff jp tok/s` | `eng tok/s` | Mean `τ` | `pass_ms` | Peak `torch_alloc` | Peak `nvidia-smi` Δ | Exact / Quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Edit / RAG (`turbo50`, warm)** | Shared workstation (`v4/v5`) | **63.03** | **59.30** | **11.54** | 194.7 ms | 6,389 MiB | +6,882 MiB | Spotless (exact prefix match) |
| **Greenfield Code (`exact-512`)** | Idle workstation (zero contention) | **38.89–40.76** | 37.42 | 4.54–5.77 | 104–121 ms | ~6,350 MiB | ~+6,900 MiB | Spotless `exact-512` |
| **Greenfield Math (`exact-512`)** | Idle workstation (zero contention) | **37.70** | 37.71 | 4.38 | 116.1 ms | ~6,350 MiB | ~+6,900 MiB | Exact combinatorics |
| **`sub1gb` 4K-Context Audit** | Strict `< 1 GB VRAM` | — | — | — | — | **610.8 MiB** | **+479.0 MiB** | 545 MiB under 1 GiB cap |
| **`sub1gb` Live Decode (v5 cap)** | Unclipped 512–640 tok tasks | **6.69** (9.18 pk) | **6.71** | 4.62 | 675 ms | **876.0 MiB** | **+685.0 MiB** | **5/5 Completed PASS (`< 1,024 MiB`)** |
| **`lossless` Equivalence Gate** | `resident` + `sub1gb` (`lin4` + `tr8`) | — | — | 3.13–11.75 | — | 532–6,343 MiB | +760–6,784 MiB | **12/12 Bit-Exact PASS** |

---

## Empirical Negative Results (What Did *Not* Work — And Why)

We report our negative research findings transparently from Experiments 1–4 so others building unquantized MoE accelerators do not repeat dead ends:

| Hypothesis Tested | Measured Ground Truth on Raw BF16 `Qwen4-35B-A3B` | Conclusion | Report |
|---|---|---|---|
| **Exp 2: Inter-Expert Delta Compression** | Subtracting the per-layer mean expert leaves **99.45%–99.61% residual energy** (matching the random-orthogonal floor `255/256 = 99.609%`). Pairwise expert cosine median = `0.0000 to +0.0016`; shared-basis effective rank = **`255.1–255.7 / 256`**. Every delta scheme *worsens* lossless compression (`0.739–0.818` vs `0.682`). | **Dead.** Routed experts are mutually orthogonal in parameter space; compress each expert independently via `rot_exp_only + zstd-1`. | [`exp2_delta_bf16.md`](reports/exp2_delta_bf16.md) |
| **Exp 3A: Permutation-Invariant 131K Neuron Dictionary ($G_\theta + z$)** | Exact all-pairs `131,072 × 131,072` cross-expert nearest-neighbor SwiGLU cosine sits just `0.01–0.05` above isotropic noise (`p50 = 0.083–0.111` vs random `0.058`). All 131K neurons span `PR = 1,575–1,971 / 2048`. Even a giant **`M = 16,384`** dictionary (`7.50 GiB` VRAM!) leaves **`77.0%–83.9%` Frobenius MSE** (near random packing `87.5%`). | **Dead.** High-dimensional hypersphere packing blocks shared neuron codebooks. | [`exp3_neuron_subspace.md`](reports/exp3_neuron_subspace.md) |
| **Exp 3B: Activation-Aware Low-Rank SVD (ASVD)** | Real routed hidden states have a giant mean-cone (`PR = 18.2`), but capturing 90%/95% semantic energy requires **`rank 372 / 555`** (larger than `moe_intermediate_size = 512`). Multiplicative SwiGLU error compounding (`SiLU(g) ⊙ u -> down`) causes 40-layer end-to-end OOS ASVD to collapse: **`KL = 3.99` (`r=64`)**, **`KL = 2.97` (`r=128`, Top-1 `45.1%`)**, and still **`KL = 1.43` (`r=256`, Top-1 `70.0%`, only `1.6×` byte cut)**. | **Dead** for unquantized low-rank acceleration. | [`exp3_neuron_subspace.md`](reports/exp3_neuron_subspace.md) |
| **Exp 4A: Zero-Training Early-Exit Self-Speculation** | Early-exit logit lens (`L12..L32`) achieves only **`1.2%–15.8%` Top-1** (`KL = 7.71–10.40`); 40-layer shared-experts-only achieves **`18.8%` Top-1** (`KL = 6.02`). | **Dead.** 4-stream hyper-connections prevent naive layer skipping. | [`exp4_mtp_spec_tree.md`](reports/exp4_mtp_spec_tree.md) |
| **Exp 4B: Companion Drafter `Qwen3.5-0.8B` vs Built-in Split-CG MTP** | `Qwen3.5-0.8B` consumes **`1,435 MiB` VRAM** (triggering Windows WDDM paging on 8 GB GPUs) and runs at `29.6 ms/step` eager (`~28+ ms` for 8 steps even graphed) with lower greenfield `τ` (`3.84` vs `4.38–5.08` on code; `3.31` vs `4.54–5.29` on math). Built-in **Split-CG Full-256 MTP** uses **`0 MiB` extra expert VRAM**, runs in **`1.87 ms/step` (`12–20 ms/pass`)**, and achieves **`α1 = 83.0%`**. | **Built-in Split-CG MTP wins** on `τ`, latency, AND VRAM. | [`exp4_mtp_spec_tree.md`](reports/exp4_mtp_spec_tree.md) |

---

## First-Time Quickstart

### 1. Requirements & Installation
- **GPU (Required):** **NVIDIA RTX 30 / 40 / 50-series** (CUDA with native BF16 support, **Compute Capability ≥ 8.0**). Older NVIDIA GPUs (**GTX 10-series / RTX 20-series** lack native BF16), **AMD ROCm**, and **Apple Silicon / Mac Unified Memory** are **NOT supported**.
- **CPU (Required):** **x86-64** with **AVX2 + FMA**.
- **OS & Compiler:** Verified on **Windows 10/11 + MSVC 2022 Build Tools** (auto-compiles `csrc/bf16_moe_cpu.cpp` on first run via `scripts/build_cpu_kernel.py`). The Linux GCC/Clang build wrapper is **not yet tested**.
- **Python:** 3.10–3.12 with PyTorch CUDA (`torch>=2.6`), `transformers>=5.0`, `numpy`, `psutil`, `zstandard`, `ctranslate2`, `sentencepiece`.
- **Model (Read-Only):** Raw BF16 `Qwen4-35B-A3B` checkpoint stored locally (e.g., `/path/to/Qwen4-35B-A3B`; never modified). Pass `--pack-dir /path/to/Qwen4-35B-A3B-packed` and `--translator-dir /path/to/fugumt-en-ja-ct2-int8` if using custom locations.

> **Important (Windows):** Install a **CUDA-enabled PyTorch build first** inside your virtual environment before running `pip install -e .`. Running plain `pip install -e .` on Windows resolves `torch` from default PyPI and installs **CPU-only PyTorch**.

```powershell
git clone https://github.com/Rhasegaw/ConsteLLMation.git
cd ConsteLLMation

# Step 1: Create and activate a Python 3.10–3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Optional fast alternative (uv): uv venv --python 3.12 .venv
# (with uv, activate as above and use `uv pip install` for Steps 2–3, or pass `--seed` to include `pip`)

# Step 2: Install CUDA PyTorch FIRST (before `pip install -e .`)
# RTX 50-series (Blackwell, CUDA 12.8):
pip install torch --index-url https://download.pytorch.org/whl/cu128
# RTX 30/40-series (CUDA 12.6):
# pip install torch --index-url https://download.pytorch.org/whl/cu126

# Step 3: Install ConsteLLMation and remaining dependencies
pip install -e .
```

### 2. One-Time Offline Preparation (Read-Only Source Model)
```bash
# 1. Compile the bit-exact AVX2 Lut4 CPU MoE kernel
python scripts/build_cpu_kernel.py

# 2. Pack routed experts into 4 KiB-aligned bit-exact rot_exp_only+zstd-1 store (~41 GB on SSD)
python scripts/pack_experts_rot_zstd1.py

# 3. Build real domain routing constellation profiles (general/code/math/jp)
python scripts/build_constellation_profiles.py

# 4. (Optional, for fast EN->JA mode) Convert staka/fugumt-en-ja to CPU CTranslate2 INT8 (0 MiB GPU VRAM)
python scripts/setup_translator.py
```

### 3. Launch — Interactive CLI Wizard or Big Dipper Local Web UI

**Option A: Local Big Dipper (北斗七星) Web UI (`http://127.0.0.1:7860`, `0 MiB` extra VRAM)**
```bash
constellmation serve
# or:
python -m src.cli serve --preset balanced --warmup general --port 7860
python -m src.web --preset balanced --port 7860
```
- Pure Python stdlib `ThreadingHTTPServer` + Server-Sent Events (SSE), single self-contained offline HTML file (`src/static/index.html`).
- Live 7-star Big Dipper SVG reflects engine state (`idle`, `warming`, `streaming`, `exact`, `guarded`).
- First-time setup bar: Preset (`Balanced` / `Turbo` / `Lossless` / `Sub-1GB VRAM` / `Auto`), Output (`Direct` [default] / `Auto` / `Force EN→JA`), Max Tokens (default `1024`), and one-click Cache Warm-Up (`general`/`code`/`math`/`jp`/`last`).
- Every turn displays zero-overhead telemetry (`eff jp tok/s`, `eng tok/s`, `TTFT`, `τ`, Calibrated Degradation badge + `guard=SOFT/HARD/OFF`, `VRAM MiB`, `RAM Tier-1 hit %`).

**Option B: Interactive CLI & Startup Wizard**
```bash
constellmation --interactive            # Shows compact 3-line setup wizard (Enter = smart defaults)
constellmation --interactive --no-wizard --preset balanced --warmup general
```
In-chat REPL slash commands:
- `/warmup [general|code|math|jp|last]` — Hot-expert RAM pre-load (`~5–8s`, fills ~87% Tier-1)
- `/preset [balanced|turbo50|lossless|sub1gb|auto]` — Switch acceleration preset live
- `/lang [direct|auto|en2ja]` — Switch output mode live (`direct`/`native` default; `en2ja` lazy-loads on demand)
- `/stats` — Inspect live VRAM, RSS, Tier-1/Tier-2/GPU-L1 fill, and self-defense guard state
- `/help`, `/quit` — Show help or save `last_session_stars.json` and exit

**Option C: Single-Prompt CLI**
```bash
constellmation --prompt "10000から99999までの5桁の整数のうち7を少なくとも1つ含む個数は？" --preset balanced --warmup math
constellmation --prompt "What is 17 * 23?" --preset lossless --max-new-tokens 1024
```

---

## Generalizability to Other Fine-Grained MoE Models

ConsteLLMation is currently implemented and verified end-to-end on **`Qwen4-35B-A3B`** — a deliberately demanding target combining a 256-expert fine-grained MoE (Top-8 active), a 30:10 Gated DeltaNet + QSA hybrid attention backbone, 4-stream Hyper-Connections, a 38.2 GiB 16-head N-gram PLE table, and a built-in 4-stream MTP head.

At the same time, the core zero-quantization acceleration primitives are **model-agnostic** and directly transferable to other fine-grained BF16 MoE architectures (such as **Qwen3-MoE**, **DeepSeek-V3/R1**, **Llama 4 MoE**, and **GLM-MoE**) by implementing a model-specific backbone adapter:
- **Directly reusable across fine-grained MoE models:** bit-exact `rot_exp_only + zstd-1` expert packing (`1.46–1.47×` lossless), the zero-error AVX2 `Lut4` MoE GEMM kernel, the two-tier W-TinyLFU + GPU L1 Constellation cache and domain pre-warmer, the live coverage self-defense guard, speculative tree verification (paired with built-in MTP or PLD), and zero-overhead degradation telemetry.
- **Model-specific adapter scope:** attention/KV/recurrent-state backbone layers, router/SwiGLU tensor dimensions, and optional built-in MTP head wiring.
- **Where it does *not* apply:** dense non-MoE transformers activate 100% of parameters on every token and therefore do not exhibit sparse routing constellations; while lossless BF16 exponent compression (`rot_exp+zstd`/`Lut4`) still applies, constellation expert caching provides no working-set reduction on dense models.

---

## Honest Limitations & Hardware Scaling Roofline

1. **Physical DDR5 Roofline on 8 GB VRAM / 32 GB RAM:** On an RTX 5060 (`8 GB` VRAM) + `~65 GB/s` DDR5, 100% raw-BF16 `exact-512` spends `~25–26 ms/pass` on GPU attention/DeltaNet, `~16–19 ms/pass` on Split-CG Full-256 MTP drafting, and `~40–46 ms/pass` streaming uncached Lut4 experts over DDR5 — setting a hard physical floor around `~98–104 ms/pass` (`~38–49 eff jp tok/s` greenfield idle, `63 tok/s` edit/RAG).
2. **Host RAM Contention Sensitivity:** When background applications reduce live available RAM on a 32 GB machine below `14–16 GiB`, Tier-1 capacity shrinks (`~23–43` stars/layer), raising SSD miss traffic and lowering live throughput. The v5 self-defense guard deliberately engages safe `balanced` routing (`guard=ON`) under RAM pressure to preserve accuracy rather than chasing corrupted speed.
3. **Hardware Scaling (Same Code, Zero Changes):**
   - **64 GB+ RAM (`--preset auto -> lossless`):** Hot constellations fit completely in Tier-1 `Lut4` RAM, eliminating USB SSD stalls even in 100% bit-exact `lossless` mode.
   - **16 GB VRAM GPU:** GPU L1 expands from `240 -> 640+` stars (absorbing `~80%+` of active expert calls at `272+ GB/s` VRAM bandwidth), dropping pass latency to `~65–72 ms` and pushing pure greenfield raw-BF16 `exact-512` past **70–85+ eff jp tok/s**.
4. **Translator Trade-Off (`en2ja` vs `native`):** `fugumt-en-ja` (CPU INT8, `0 MiB` VRAM) preserves fenced code, inline code, and LaTeX `100%` verbatim with `0` placeholder leaks, but occasionally translates CS idioms literally (e.g., `"Working Tree"` → `"作業木"`). Pass `--lang-mode native` whenever spotless Japanese literary/technical prose matters more than 2× throughput.
5. **Target Hardware, Platform Scope & Maintenance Policy:**
   - **GPU:** Requires **NVIDIA RTX 30 / 40 / 50-series** (CUDA + native BF16, **Compute Capability ≥ 8.0**). GTX 10-series and RTX 20-series GPUs lack native BF16; **AMD ROCm** and **Apple Silicon / Mac Unified Memory** are **not supported**.
   - **CPU:** Requires **x86-64 with AVX2 + FMA** for the bit-exact `Lut4` CPU MoE kernel (`csrc/bf16_moe_cpu.cpp`).
   - **OS:** Verified on **Windows 10/11 + MSVC 2022** (tested on NVIDIA RTX 5060 8 GB VRAM + 32 GB DDR5 RAM + USB SSD). The Linux GCC/Clang build wrapper (`-mavx2 -mfma -O3`) is **not yet tested**.
   - **Benchmark reports on other supported GPUs/RAM tiers and bug reports in GitHub Issues are warmly welcome!** Because ConsteLLMation is a personal research prototype, active PR review and ongoing maintenance are not supported — please feel free to fork and modify freely under the Apache 2.0 license.

---

## Related Work & Acknowledgments

ConsteLLMation builds directly on insights from the open-source systems and ML research community:

- **Lossless Floating-Point Weight Compression:** [ZipNN](https://arxiv.org/abs/2411.05239) (Hershcovitch et al.) and [DFloat11](https://arxiv.org/abs/2504.11651) (Zhang et al.) for demonstrating near-Shannon-limit bit-exact exponent compression of BF16 weights.
- **CPU-GPU Hybrid MoE Offloading & Caching:** [Fiddler](https://arxiv.org/abs/2402.07033) (Kamahori et al.), [MoE-Infinity](https://arxiv.org/abs/2401.14361) (Xue et al.), and [KTransformers](https://github.com/kvcache-ai/ktransformers) for proving that CPU-side MoE computation + hot-expert caching outperforms naive PCIe weight streaming.
- **Sparsity & Dynamic Routing:** [PowerInfer](https://arxiv.org/abs/2312.12456) (Song et al.), [DejaVu](https://arxiv.org/abs/2310.17157) (Liu et al.), and Dynamic Top-p MoE routing for characterizing skewed neuron/expert locality.
- **Speculative Decoding & Tree Verification:** [Speculative Decoding](https://arxiv.org/abs/2211.17192) (Leviathan et al.; Chen et al.), [EAGLE](https://arxiv.org/abs/2401.15077) (Li et al.), [Prompt Lookup Decoding (PLD)](https://github.com/apoorvumang/prompt-lookup-decoding) (Saxena), and Qwen4's built-in Multi-Token Prediction (MTP) head.
- **Systems Inspiration:** [Veltra](https://github.com/veltra-ai) and open consumer-GPU MoE inference research.
- **Models:** Alibaba Qwen Team's **Qwen4-35B-A3B** (Apache 2.0) and **staka/fugumt-en-ja** (CC-BY-SA-4.0 / CTranslate2 INT8 CPU backend).

---

## Citation & License

ConsteLLMation is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)) — you are completely free to use, modify, benchmark, and fork it for personal, academic, or commercial projects. If ConsteLLMation or its empirical findings are helpful in your benchmarks, blog posts, or research, a citation or credit is warmly appreciated:

```bibtex
@software{rhasegaw2026constellmation,
  author  = {Rhasegaw},
  title   = {ConsteLLMation: Zero-Quantization Raw-BF16 Pure Accelerator for Fine-Grained MoE LLMs},
  year    = {2026},
  version = {0.5.2},
  url     = {https://github.com/Rhasegaw/ConsteLLMation},
  license = {Apache-2.0}
}
```

---

<a id="japanese-overview"></a>

## 日本語概要・クイックスタート (Japanese Overview)

**ConsteLLMation** は、重み量子化を一切行わない **100% Raw BF16（ビット完全一致）** のまま、超細粒度 MoE モデル（`Qwen4-35B-A3B`、105.8 GiB）を家庭用 **8 GB VRAM GPU（または `< 1 GB VRAM` モード）＋ 32 GB RAM ＋ SSD** 上で実用速度に加速するローカル推論エンジンです。

- **量子化ゼロ・ビット完全一致:** 独自の `rot_exp_only + zstd-1`（1.47× 可逆圧縮）および 4-bit-LUT (`Lut4`) CPU AVX2 カーネルにより、全エキスパート重みを **丸め誤差 0 ビット** のまま保持。`--preset lossless` では `B=1` 逐次生成と **12/12 ビット完全一致** を保証します。
- **ハードウェア適応型プリセット:** 起動時に RAM/VRAM を自動検出し、`lossless`（100% 完全一致）/ `balanced`（実用推奨・高品質）/ `turbo50`（v5 自律カバレッジ保護ガード付き最高速）/ `sub1gb`（`nvidia-smi` 増分 `< 1,024 MiB` 厳守）を切り替えます。
- **0 MiB 追加 VRAM のローカル Web UI（北斗七星）:** Python 標準ライブラリのみで動作する `constellmation serve` により、プリセット切替・ドメイン別事前ウォームアップ（`~5–6秒`）・リアルタイム劣化テレメトリ付きストリーミングチャットがブラウザから即座に使えます。

> ※ 初回インストールは上の [1. Requirements & Installation](#1-requirements--installation) に従い、Python 3.10–3.12 仮想環境を作成して **CUDA 版 PyTorch を先にインストール**してから `pip install -e .` を実行してください（Windows で直接 `pip install -e .` を実行すると PyPI から CPU 版 PyTorch が入ります）。

```bash
# 1. 初回セットアップ（対話ウィザード + 自動プリセット）
constellmation --interactive
# または: python -m src.cli --interactive

# 2. ローカル Web UI 起動（http://127.0.0.1:7860、追加 VRAM 0 MiB）
constellmation serve
# または: python -m src.web --preset balanced --warmup general

# 3. ワンショット推論（例: 実用推奨 balanced / 完全一致 lossless / 1GB未満 sub1gb）
constellmation --prompt "PythonでTTL付きLRUキャッシュを実装してください" --preset balanced --warmup code
constellmation --prompt "17 * 23 = ?" --preset lossless
constellmation --prompt "Explain Gated DeltaNet." --preset sub1gb
```
