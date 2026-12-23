"""Interactive CLI & Single-Prompt Runner for ConsteLLMation (v0.5.2 Unquantized BF16 Engine).

Hardware-Adaptive Pure Accelerator Presets (`--preset`):
  - `auto`     : Match this PC (`lossless` on >=56 GiB RAM, `sub1gb` on <6.5 GiB VRAM,
                 `balanced` on 8 GB VRAM / 32 GB RAM rigs with hint for `turbo50`).
  - `balanced` : Recommended (Fast & accurate: exact-512 Top-8 + safe `--ssd-skip-cov 0.75`).
  - `turbo50`  : Max speed with Two-Stage Quality-Floor Auto-Guard (`resident` + GPU L1 + Split-CG MTP +
                 Stage 1 Soft root floor 0.75 / boundary >= 0.84, Stage 2 Hard guard at cov < 0.75, `m=512`).
  - `lossless` : 100% bit-exact BF16 (`cov=1.0`, `max_k=8`, `m=512`, `lang=native`, `zero_stall=False`).
  - `sub1gb`   : Strict `< 1,024 MiB` `nvidia-smi` VRAM layer-streaming mode + safe balanced acceleration.

Output / Translation Modes (`--lang-mode` / `--lang`):
  - `native` (`direct`) : Direct output [default; zero translator RAM/startup cost]
  - `auto`              : Optional EN->JA translation for Japanese technical prompts
  - `en2ja`             : Optional EN->JA translation (CPU CTranslate2 INT8, 0 MiB GPU VRAM)

Interactive Startup, Local Web UI & Live Commands:
  - `constellmation serve` / `python -m src.cli serve` : Local Big Dipper Web UI (0 MiB extra VRAM)
  - `--warmup off|general|code|math|last|jp`           : ~5-8s hot-expert RAM pre-load (fills ~87% Tier-1)
  - `--wizard` / `--no-wizard`                         : Optional 3-line startup menu (Enter = defaults)
  - In-chat REPL slash commands                        : `/preset`, `/warmup`, `/lang`, `/stats`, `/help`, `/quit`

Usage:
  constellmation --prompt "Write a thread-safe LRU cache in Python" --preset auto
  constellmation --interactive
  constellmation serve --preset balanced
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Callable

import src as _constellmation_pkg  # noqa: F401 - installs clean third-party warning filters early

import psutil
import torch

from src.engine import Qwen4HybridEngine
from src.expert_cache import DEFAULT_PACK_DIR
from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier
from src.translator import (
    CPUTranslatorBackend,
    EN2JA_SYSTEM_PROMPT,
    EN2JA_USER_SUFFIX,
    StreamingEN2JATranslator,
    normalize_lang_mode,
    resolve_lang_mode,
)


class IncrementalTokenDecoder:
    """UTF-8-safe incremental tokenizer decoder (never emits broken multi-byte replacement chars)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.all_ids: list[int] = []
        self.emitted_text: str = ""

    def push(self, new_ids: list[int]) -> str:
        self.all_ids.extend(new_ids)
        decoded = self.tokenizer.decode(self.all_ids, skip_special_tokens=True)
        if decoded.endswith("\ufffd"):
            clean = decoded.rstrip("\ufffd")
        else:
            clean = decoded
        delta = clean[len(self.emitted_text) :]
        if delta:
            self.emitted_text = clean
        return delta

    def flush(self) -> str:
        decoded = self.tokenizer.decode(self.all_ids, skip_special_tokens=True)
        delta = decoded[len(self.emitted_text) :]
        self.emitted_text = decoded
        return delta


def parse_tree_k(val: str | int) -> int | str:
    if isinstance(val, int):
        return val
    s = str(val).strip().lower()
    if s == "auto":
        return "auto"
    return int(s)


def classify_degradation_tier(drop_pct: float, is_exact: bool = False) -> str:
    """Calibrate quality badge strictly on routing mass drop (`1 - cov`; lossless always EXACT).

      - lossless (drop == 0.0%) -> EXACT
      - drop <= 12.0%           -> NEAR-LOSSLESS
      - 12.0% < drop <= 17.0%   -> MILD
      - 17.0% < drop <= 22.0%   -> MODERATE
      - drop > 22.0%            -> HIGH (red warning)
    """
    if is_exact or drop_pct <= 0.0:
        return "EXACT"
    d = round(float(drop_pct), 1)
    if d > 22.0:
        return "HIGH"
    if d > 17.0:
        return "MODERATE"
    if d > 12.0:
        return "MILD"
    return "NEAR-LOSSLESS"


def compute_degradation_telemetry(
    engine: Qwen4HybridEngine,
    gen_res: dict[str, Any],
) -> dict[str, Any]:
    """Zero-overhead speed/degradation calibration strictly grounded in routing mass drop (`1 - cov`).

    Uses ONLY scalar metrics already computed during decode (0 extra GPU ops, 0 extra CUDA syncs):
      - `drop_pct`  : 1 - mean_cov (Top-8 router probability mass dropped; 0.0% in lossless)
      - `risk_pct`  : drop_rate * P(logit_margin < 1.5) (low-margin-under-drop argmax flip risk)
      - `tier`      : Calibrated quality tier (`EXACT`, `NEAR-LOSSLESS`, `MILD`, `MODERATE`, `HIGH`)
    """
    is_exact = (
        engine.ssd_skip_cov >= 1.0 - 1e-6
        and not engine.zero_stall_decode
        and engine.nucleus_p >= 1.0 - 1e-6
        and engine.min_k >= 8
        and engine.max_k >= 8
        and engine.batch_coalesce_cov >= 1.0 - 1e-6
        and engine.batch_coalesce_root_cov >= 1.0 - 1e-6
        and engine.neuron_top_m >= 512
    )
    cache = gen_res.get("cache") or {}
    lm = gen_res.get("logit_margin") or {}
    mean_margin = float(lm.get("mean", 0.0))
    low_m15 = float(lm.get("low_lt_1_5_rate", 0.0))

    if is_exact:
        return {
            "is_exact": True,
            "tier": "EXACT",
            "drop_pct": 0.0,
            "risk_pct": 0.0,
            "mean_margin": round(mean_margin, 2),
            "low_margin_pct": round(low_m15 * 100.0, 1),
            "est_kl": "0.00",
            "summary_str": f"0.0% EXACT (drop 0.0% | risk 0.0% | margin {mean_margin:.2f} | KL=0.00)",
        }

    mean_tok_cov = float(cache.get("mean_token_cov", 1.0))
    mean_root_cov = cache.get("mean_root_cov")
    # In zero-stall tree decode, un-fetched draft leaves never read SSD (and rejected leaves are discarded),
    # so weight committed root coverage (65%) + tree coverage (35%) to measure true output degradation!
    if engine.zero_stall_decode and mean_root_cov is not None and float(mean_root_cov) > 0.0:
        mean_cov = 0.65 * float(mean_root_cov) + 0.35 * mean_tok_cov
    else:
        mean_cov = mean_tok_cov
    drop_rate = max(0.0, min(1.0, 1.0 - mean_cov))
    drop_pct = round(drop_rate * 100.0, 1)
    risk_pct = drop_rate * low_m15 * 100.0
    sparse_m = engine.neuron_top_m < 512
    is_aggressive = bool(
        engine.zero_stall_decode
        or engine.nucleus_p < 1.0 - 1e-6
        or engine.max_k < 8
        or engine.batch_coalesce_cov < 1.0 - 1e-6
    )
    high_hint = " -> use --preset balanced" if is_aggressive else " -> low RAM/cold cache (or --preset lossless)"

    if sparse_m and engine.neuron_top_m <= 192:
        tier, est_kl, hint = "HIGH", ">0.40", " -> m<512"
    elif drop_pct > 22.0:
        tier, est_kl, hint = "HIGH", ">0.35", high_hint
    elif drop_pct > 17.0 or sparse_m:
        tier, est_kl, hint = "MODERATE", "~0.22", ""
    elif drop_pct > 12.0:
        tier, est_kl, hint = "MILD", "~0.12", ""
    else:
        tier, est_kl, hint = "NEAR-LOSSLESS", "~0.06", ""

    return {
        "is_exact": False,
        "tier": tier,
        "drop_pct": drop_pct,
        "risk_pct": round(risk_pct, 2),
        "mean_margin": round(mean_margin, 2),
        "low_margin_pct": round(low_m15 * 100.0, 1),
        "est_kl": est_kl,
        "summary_str": (
            f"{tier} (drop {drop_pct:.1f}% | risk {risk_pct:.1f}% | "
            f"margin {mean_margin:.2f} | KL{est_kl}{hint})"
        ),
    }


def _live_title_update(
    engine: Qwen4HybridEngine,
    n_toks: int,
    t_start: float,
    is_exact: bool,
) -> None:
    """Zero-overhead terminal title progress update (OSC 0 on stderr TTY; never touches stdout or CUDA)."""
    dt = time.perf_counter() - t_start
    if dt <= 0.05 or n_toks <= 1:
        return
    tps = n_toks / dt
    if is_exact:
        deg = "0.0% EXACT"
    else:
        ec = engine.expert_cache
        tok_cov = (ec.total_cov_sum / ec.total_cov_tokens) if ec.total_cov_tokens > 0 else 1.0
        if engine.zero_stall_decode and ec.total_root_cov_tokens > 0:
            root_cov = ec.total_root_cov_sum / ec.total_root_cov_tokens
            cov = 0.65 * root_cov + 0.35 * tok_cov
        else:
            cov = tok_cov
        drop_pct = round(max(0.0, (1.0 - cov) * 100.0), 1)
        tier = classify_degradation_tier(drop_pct, is_exact=False)
        deg = f"drop {drop_pct:.1f}% ({tier})"
    try:
        sys.stderr.write(f"\033]0;ConsteLLMation | {tps:.1f} tok/s | {deg}\007")
        sys.stderr.flush()
    except OSError:
        pass


def _cli_supports_color() -> bool:
    return bool(hasattr(sys.stdout, "isatty") and sys.stdout.isatty())


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _cli_supports_color() else text


def format_dipper_banner(subtitle: str = "Qwen4-35B-A3B · Raw BF16 · Zero Quantization") -> str:
    """Compact 7-star Big Dipper CLI banner matching the local Web UI."""
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    star = "★" if "utf" in enc else "*"
    s = _c("96", star)
    d = _c("90", "-")
    v = _c("90", "|")
    bs = _c("90", "\\")
    line1 = f"  {s}{d}{d}{s}{d}{d}{s}{d}{d}{s}      {s}   {_c('1;97', 'ConsteLLMation')} {_c('96', 'v0.5.2')}  {_c('90', '[Raw BF16 · 0-Quant]')}"
    line2 = f"             {bs}    {v}   {_c('37', subtitle)}"
    line3 = f"              {s}{d}{d}{d}{s}"
    return "\n".join([line1, line2, line3])


def run_single_turn(
    engine: Qwen4HybridEngine,
    verifier: SpeculativeVerifier,
    translator_backend: CPUTranslatorBackend | None,
    prompt: str,
    lang_mode: str = "native",
    spec_mode: str = "tree",
    tree_k: int | str = "auto",
    max_new_tokens: int = 128,
    stream_stdout: bool = True,
    translator_loader: Callable[[], CPUTranslatorBackend | None] | None = None,
) -> dict[str, Any]:
    """Run one generation turn with live streaming output and zero-overhead speed + degradation telemetry."""
    resolved_lang = resolve_lang_mode(prompt, lang_mode)
    if resolved_lang == "en2ja" and translator_backend is None and translator_loader is not None:
        translator_backend = translator_loader()
    use_en2ja = resolved_lang == "en2ja" and translator_backend is not None

    system_prompt = EN2JA_SYSTEM_PROMPT if use_en2ja else None
    effective_prompt = (prompt + EN2JA_USER_SUFFIX) if use_en2ja else prompt
    input_ids = engine.format_chat(effective_prompt, reasoning_effort="off", system=system_prompt)
    decoder = IncrementalTokenDecoder(engine.tokenizer)

    t_wall0 = time.perf_counter()
    first_out_s: float | None = None
    live_tty = bool(stream_stdout and hasattr(sys.stderr, "isatty") and sys.stderr.isatty())
    is_exact_cfg = (
        engine.ssd_skip_cov >= 1.0 - 1e-6
        and not engine.zero_stall_decode
        and engine.nucleus_p >= 1.0 - 1e-6
        and engine.min_k >= 8
        and engine.max_k >= 8
        and engine.batch_coalesce_cov >= 1.0 - 1e-6
        and engine.batch_coalesce_root_cov >= 1.0 - 1e-6
        and engine.neuron_top_m >= 512
    )
    live_toks = 0
    live_t0: float | None = None
    live_last_upd = 0.0

    def _tick_live(batch_len: int) -> None:
        nonlocal live_toks, live_t0, live_last_upd
        if not live_tty:
            return
        now = time.perf_counter()
        if live_t0 is None:
            live_t0 = now
            live_toks = batch_len
            return
        live_toks += batch_len
        if now - live_last_upd >= 0.30:
            live_last_upd = now
            _live_title_update(engine, live_toks, live_t0, is_exact_cfg)

    if use_en2ja:
        assert translator_backend is not None

        def _on_ja_out(chunk: str):
            nonlocal first_out_s
            if first_out_s is None:
                first_out_s = time.perf_counter() - t_wall0
            if stream_stdout:
                sys.stdout.write(chunk)
                sys.stdout.flush()

        tr_stream = StreamingEN2JATranslator(translator_backend, on_output=_on_ja_out)
        tr_stream.start()

        def _on_en_tokens(new_ids: list[int]):
            delta = decoder.push(new_ids)
            if delta:
                tr_stream.feed(delta)
            _tick_live(len(new_ids))

        gen_res = verifier.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            spec_mode=spec_mode,
            tree_k=tree_k,
            on_tokens=_on_en_tokens,
        )
        rem = decoder.flush()
        if rem:
            tr_stream.feed(rem)
        tr_stats = tr_stream.finish()
        final_text = tr_stats["translated_text"]
        eff_ja_tokens = len(engine.tokenizer.encode(final_text, add_special_tokens=False))
        total_decode_plus_tail_s = gen_res["decode_s"] + tr_stats["translator_tail_wait_s"]
        eff_jp_tok_s = eff_ja_tokens / max(total_decode_plus_tail_s, 1e-6)
        ttft_s = first_out_s if first_out_s is not None else gen_res["ttft_s"]
    else:
        def _on_native_tokens(new_ids: list[int]):
            nonlocal first_out_s
            delta = decoder.push(new_ids)
            if delta:
                if first_out_s is None:
                    first_out_s = time.perf_counter() - t_wall0
                if stream_stdout:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
            _tick_live(len(new_ids))

        gen_res = verifier.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            spec_mode=spec_mode,
            tree_k=tree_k,
            on_tokens=_on_native_tokens,
        )
        rem = decoder.flush()
        if rem and stream_stdout:
            sys.stdout.write(rem)
            sys.stdout.flush()
        tr_stats = None
        final_text = gen_res["generated_text"]
        eff_ja_tokens = gen_res["n_generated"]
        eff_jp_tok_s = gen_res["decode_tok_s"]
        ttft_s = first_out_s if first_out_s is not None else gen_res["ttft_s"]

    if stream_stdout:
        sys.stdout.write("\n")
        sys.stdout.flush()

    vram = gen_res["vram"]
    cache = gen_res["cache"]
    deg = compute_degradation_telemetry(engine, gen_res)
    ram_hit_pct = cache["ram_hit_rate"] * 100.0
    ssd_hit_pct = cache["ssd_miss_rate"] * 100.0

    m_tag = f"m{engine.neuron_top_m}"
    cov_tag = f"cov{engine.ssd_skip_cov:.2f}" if engine.ssd_skip_cov < 1.0 - 1e-6 else "exact"
    mode_tag = f"{engine.vram_mode}+{spec_mode}{tree_k if spec_mode != 'off' else ''}+{m_tag}+{cov_tag}+{resolved_lang}"
    smi_str = (
        f"smi +{vram['nvidia_smi_delta_mib']:.0f} MiB (gpu {vram['nvidia_smi_total_mib']:.0f} MiB)"
        if vram.get("nvidia_smi_delta_mib") is not None and vram.get("nvidia_smi_total_mib") is not None
        else f"smi {vram.get('nvidia_smi_total_mib')} MiB"
    )
    l1_str = f"L1 {cache.get('gpu_l1_hit_rate', 0.0)*100:.0f}%/" if engine.gpu_l1 is not None else ""
    guard = gen_res.get("guard") or {}
    guard_str = ""
    if guard.get("engaged_passes", 0) > 0:
        g_tot = max(1, int(guard.get("total_passes", 0)))
        g_soft = int(guard.get("soft_passes", 0))
        g_hard = int(guard.get("hard_passes", 0))
        g_eng = int(guard.get("engaged_passes", 0))
        g_reason = f", {guard['reason']}" if guard.get("reason") else ""
        if g_hard > 0 and g_soft > 0:
            guard_str = f" | guard=SOFT({g_soft})+HARD({g_hard})/{g_tot}{g_reason}"
        elif g_hard > 0:
            guard_str = f" | guard=HARD({g_hard}/{g_tot}{g_reason})"
        else:
            guard_str = f" | guard=SOFT({g_eng}/{g_tot}{g_reason})"
    if use_en2ja:
        speed_str = (
            f"[Speed] {eff_jp_tok_s:.2f} eff jp tok/s (eng {gen_res['decode_tok_s']:.2f} tok/s | "
            f"tau {gen_res['mean_tau']:.2f} | TTFT {ttft_s:.2f}s)"
        )
    else:
        speed_str = (
            f"[Speed] {gen_res['decode_tok_s']:.2f} tok/s "
            f"(tau {gen_res['mean_tau']:.2f} | TTFT {ttft_s:.2f}s)"
        )
    footer = (
        f"{speed_str} | "
        f"[Degradation] {deg['summary_str']}{guard_str}\n"
        f"[Engine] {mode_tag} | VRAM {vram['torch_max_alloc_mib']:.1f} MiB ({smi_str}) | "
        f"RAM {ram_hit_pct:.1f}% ({l1_str}T1 {cache['tier1_hit_rate']*100:.0f}%/T2 {cache['tier2_hit_rate']*100:.0f}%) | "
        f"SSD {ssd_hit_pct:.1f}%"
    )
    if stream_stdout:
        print(footer)

    return {
        "resolved_lang_mode": resolved_lang if use_en2ja else "native",
        "used_translation": bool(use_en2ja),
        "english_text": gen_res["generated_text"],
        "output_text": final_text,
        "tok_s": round(float(gen_res["decode_tok_s"]), 3),
        "eff_ja_tokens": eff_ja_tokens,
        "eff_jp_tok_s": round(eff_jp_tok_s, 3),
        "ttft_s": round(ttft_s, 4),
        "degradation": deg,
        "footer": footer,
        "generation": gen_res,
        "translation": tr_stats,
    }


def detect_host_hardware() -> dict[str, float]:
    """Inspect live host RAM and CUDA GPU VRAM (GiB) for hardware-adaptive preset selection."""
    vm = psutil.virtual_memory()
    total_ram_gib = vm.total / (1024.0**3)
    avail_ram_gib = vm.available / (1024.0**3)
    total_vram_gib = 0.0
    free_vram_gib = 0.0
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            total_vram_gib = total_b / (1024.0**3)
            free_vram_gib = free_b / (1024.0**3)
        except Exception:
            props = torch.cuda.get_device_properties(0)
            total_vram_gib = props.total_memory / (1024.0**3)
            free_vram_gib = total_vram_gib
    return {
        "total_ram_gib": round(total_ram_gib, 2),
        "avail_ram_gib": round(avail_ram_gib, 2),
        "total_vram_gib": round(total_vram_gib, 2),
        "free_vram_gib": round(free_vram_gib, 2),
    }


def resolve_preset(
    preset: str = "auto",
    hw: dict[str, float] | None = None,
) -> tuple[str, dict[str, Any], dict[str, float]]:
    """Resolve a hardware-adaptive accelerator preset into concrete default settings.

    All 100% lossless core accelerators (zero-RAM N-gram SSD + LRU, rot_exp/Lut4, split fused
    CUDA Graphs, Split-CG Full-256 MTP + PLD tree verification, hardware auto-sizing) stay ALWAYS on!
    """
    if hw is None:
        hw = detect_host_hardware()
    total_ram = hw["total_ram_gib"]
    total_vram = hw["total_vram_gib"]
    can_resident = total_vram >= 6.5

    req = (preset or "auto").strip().lower()
    if req == "auto":
        if total_ram >= 56.0:
            resolved = "lossless"
        elif not can_resident:
            resolved = "sub1gb"
        else:
            resolved = "balanced"
    else:
        resolved = req

    # Default RAM budget adapts safely to host total RAM
    default_ram_budget = max(12.0, round(min(max(total_ram - 7.5, 16.0), 64.0), 1))

    presets: dict[str, dict[str, Any]] = {
        "lossless": {
            "vram_mode": "resident" if can_resident else "sub1gb",
            "lang_mode": "native",
            "spec_mode": "tree",
            "tree_k": "auto",
            "ram_budget_gb": default_ram_budget,
            "neuron_top_m": 512,
            "ssd_skip_cov": 1.0,
            "zero_stall_decode": False,
            "zero_stall_floor": 0.50,
            "nucleus_p": 1.0,
            "min_k": 8,
            "max_k": 8,
            "batch_coalesce_cov": 1.0,
            "batch_coalesce_root_cov": 1.0,
            "gpu_l1_slots": "auto",
            "gpu_mtp_slots": "auto",
            "mtp_top_k": 8,
        },
        "balanced": {
            "vram_mode": "resident" if can_resident else "sub1gb",
            "lang_mode": "native",
            "spec_mode": "tree",
            "tree_k": "8",
            "ram_budget_gb": default_ram_budget,
            "neuron_top_m": 512,
            "ssd_skip_cov": 0.75,
            "zero_stall_decode": False,
            "zero_stall_floor": 0.45,
            "nucleus_p": 1.0,
            "min_k": 8,
            "max_k": 8,
            "batch_coalesce_cov": 1.0,
            "batch_coalesce_root_cov": 1.0,
            "gpu_l1_slots": "auto",
            "gpu_mtp_slots": "auto",
            "mtp_top_k": 4,
        },
        "turbo50": {
            "vram_mode": "resident" if can_resident else "sub1gb",
            "lang_mode": "native",
            "spec_mode": "tree",
            "tree_k": "8",
            "ram_budget_gb": default_ram_budget,
            "neuron_top_m": 512,
            "ssd_skip_cov": 0.78,
            "zero_stall_decode": True,
            "zero_stall_floor": 0.75,
            "nucleus_p": 0.95,
            "min_k": 7,
            "max_k": 8,
            "batch_coalesce_cov": 0.86,
            "batch_coalesce_root_cov": 1.0,
            "gpu_l1_slots": "auto",
            "gpu_mtp_slots": "auto",
            "mtp_top_k": 4,
        },
        "sub1gb": {
            "vram_mode": "sub1gb",
            "lang_mode": "native",
            "spec_mode": "tree",
            "tree_k": "8",
            "ram_budget_gb": default_ram_budget,
            "neuron_top_m": 512,
            "ssd_skip_cov": 0.80,
            "zero_stall_decode": False,
            "zero_stall_floor": 0.75,
            "nucleus_p": 1.0,
            "min_k": 8,
            "max_k": 8,
            "batch_coalesce_cov": 1.0,
            "batch_coalesce_root_cov": 1.0,
            "gpu_l1_slots": "0",
            "gpu_mtp_slots": "0",
            "mtp_top_k": 4,
        },
    }
    if resolved not in presets:
        raise ValueError(f"Unknown preset: {preset!r}. Expected one of auto, lossless, balanced, turbo50, sub1gb.")
    return resolved, dict(presets[resolved]), hw


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="constellmation",
        description="ConsteLLMation v0.5.2 — Zero-Quantization Raw-BF16 Pure Accelerator for Qwen4-35B-A3B (use `serve` for local Web UI)",
    )
    p.add_argument("--prompt", type=str, default=None, help="Single prompt to run")
    p.add_argument("--interactive", action="store_true", help="Interactive chat REPL")
    p.add_argument(
        "--preset",
        choices=["auto", "lossless", "balanced", "turbo50", "sub1gb"],
        default="auto",
        help="Preset: balanced (Recommended), turbo50 (Max speed, 2-stage auto-guard), lossless (100%% bit-exact), sub1gb (<1 GB VRAM), auto (Match this PC)",
    )
    p.add_argument(
        "--warmup",
        choices=["off", "general", "code", "math", "last", "jp"],
        default=None,
        help="Hot-expert RAM pre-load (~5-8s so Turn 1 starts fast; default: off for scripts, general in wizard)",
    )
    p.add_argument(
        "--warmup-max-stars",
        type=int,
        default=None,
        help="Optional cap on stars loaded during startup warm-up",
    )
    p.add_argument(
        "--wizard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show/skip the compact 3-line interactive startup picker (Enter = defaults)",
    )
    p.add_argument("--vram-mode", choices=["sub1gb", "resident"], default=None)
    p.add_argument(
        "--lang-mode",
        "--lang",
        dest="lang_mode",
        choices=["native", "direct", "auto", "en2ja"],
        default=None,
        help="Output mode: native/direct (Direct output, default), auto (optional JP tech EN->JA), en2ja (optional EN->JA)",
    )
    p.add_argument("--spec-mode", choices=["tree", "linear", "off"], default=None)
    p.add_argument("--tree-k", type=str, default=None, help="auto | 4 | 8 | 10 | 12 | 16")
    p.add_argument("--ram-budget-gb", type=float, default=None)
    p.add_argument("--neuron-top-m", type=int, default=None, help="512 (100%% exact) or 192/256 (up-guided sparse)")
    p.add_argument("--ssd-skip-cov", type=float, default=None, help="Layer coverage threshold (1.0=exact Full Top-8, 0.70-0.85=fast)")
    p.add_argument(
        "--zero-stall-decode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable v4 zero-stall async decode (never sync-block on SSD above floor)",
    )
    p.add_argument("--zero-stall-floor", type=float, default=None, help="Emergency sync SSD fallback coverage floor for zero-stall decode")
    p.add_argument("--nucleus-p", type=float, default=None, help="Dynamic Nucleus Expert Routing probability mass (1.0=exact Top-8, 0.80-0.88=fast)")
    p.add_argument("--min-k", type=int, default=None, help="Minimum active experts/token for Nucleus Routing")
    p.add_argument("--max-k", type=int, default=None, help="Maximum active experts/token for Nucleus Routing")
    p.add_argument("--batch-coalesce-cov", type=float, default=None, help="Batch-aware expert coalescing leaf coverage (1.0=exact off, 0.70-0.85=fast)")
    p.add_argument("--batch-coalesce-root-cov", type=float, default=None, help="Batch-aware expert coalescing root coverage (1.0=exact protected)")
    p.add_argument("--gpu-l1-slots", type=str, default=None, help="GPU L1 hot stars/layer in resident mode (auto | 0..12)")
    p.add_argument("--gpu-mtp-slots", type=str, default=None, help="GPU-resident MTP hot stars in resident mode (auto | 0..128)")
    p.add_argument("--no-cuda-graphs", action="store_true", help="Disable CUDA Graph capture")
    p.add_argument("--mtp-top-k", type=int, default=None, help="MTP draft expert top-k (2..8)")
    p.add_argument("--pack-dir", type=str, default=str(DEFAULT_PACK_DIR))
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--lm-head-mode", choices=["cpu", "gpu_stream", "gpu_resident"], default=None)
    p.add_argument("--translator-dir", type=str, default=None)
    p.add_argument("--no-pld", action="store_true", help="Disable Zero-VRAM PLD")
    p.add_argument("--no-shortlist", action="store_true", help="Disable MTP 64K vocab shortlist")
    return p


def _pick_option(prompt_text: str, mapping: dict[str, str], default_val: str) -> str:
    try:
        raw = input(prompt_text).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("")
        return default_val
    if not raw:
        return default_val
    if raw in mapping:
        return mapping[raw]
    if raw in mapping.values():
        return raw
    print(f"  (Unrecognized '{raw}', using default '{default_val}')")
    return default_val


def run_startup_wizard(
    default_lang: str = "native",
    default_warmup: str = "general",
    default_preset: str = "auto",
) -> dict[str, str]:
    """Compact English-first interactive startup setup (pressing Enter accepts defaults)."""
    print("\n" + format_dipper_banner("Startup Setup (Enter = defaults)"))
    preset_map = {
        "1": "auto",
        "auto": "auto",
        "2": "balanced",
        "balanced": "balanced",
        "3": "turbo50",
        "turbo": "turbo50",
        "turbo50": "turbo50",
        "4": "lossless",
        "lossless": "lossless",
        "5": "sub1gb",
        "sub1gb": "sub1gb",
    }
    warm_map = {
        "1": "general",
        "2": "code",
        "3": "math",
        "4": "last",
        "5": "off",
        "6": "jp",
    }
    lang_map = {
        "1": "native",
        "direct": "native",
        "native": "native",
        "2": "auto",
        "auto": "auto",
        "3": "en2ja",
        "en2ja": "en2ja",
    }

    preset_choice = _pick_option(
        "  Preset  [1=Auto (Match this PC), 2=Balanced (Recommended), 3=Turbo (Max speed), 4=Lossless (Bit-exact BF16), 5=Sub-1GB] (default 1): ",
        preset_map,
        default_preset,
    )
    warmup_choice = _pick_option(
        "  Warm-Up [1=general (recommended), 2=code, 3=math, 4=last, 5=off, 6=jp] (default 1): ",
        warm_map,
        default_warmup,
    )
    lang_choice = _pick_option(
        "  Output  [1=Direct (default), 2=Auto (optional EN->JA), 3=EN->JA] (default 1): ",
        lang_map,
        normalize_lang_mode(default_lang),
    )
    return {
        "preset": preset_choice,
        "warmup": warmup_choice,
        "lang_mode": lang_choice,
    }


def run_warmup_with_progress(
    engine: Qwen4HybridEngine,
    profile: str,
    max_stars: int | None = None,
) -> dict[str, Any] | None:
    """Execute constellation pre-warm with a clean single-line status indicator."""
    prof = (profile or "off").strip().lower()
    if prof in ("off", "none", ""):
        return None
    is_tty = bool(hasattr(sys.stdout, "isatty") and sys.stdout.isatty())

    def _cb(done: int, total: int, elapsed: float) -> None:
        if is_tty and total > 0:
            pct = 100.0 * done / total
            sys.stdout.write(f"\r[Warmup: {prof}] {done:,}/{total:,} stars ({pct:.0f}%, {elapsed:.1f}s)...")
            sys.stdout.flush()

    try:
        stats = engine.warmup_constellation(profile=prof, max_stars=max_stars, progress_cb=_cb)
    except (FileNotFoundError, ValueError) as e:
        print(f"[Warmup] Skipped: {e}", file=sys.stderr)
        return None

    if is_tty:
        sys.stdout.write("\r" + " " * 72 + "\r")
    l1_str = f" + {stats['gpu_l1_loaded']} GPU L1" if stats.get("gpu_l1_total", 0) > 0 else ""
    res_note = f" ({stats['already_resident']:,} already warm)" if stats.get("already_resident", 0) > 0 else ""
    fb_note = f" [{stats['fallback_note']}]" if stats.get("fallback_note") else ""
    print(
        f"[Warmup: {stats['profile']}] {stats['stars_loaded']:,} stars{l1_str} loaded "
        f"in {stats['total_elapsed_s']:.2f}s ({stats['throughput_mb_s']:,.0f} MB/s)"
        f"{res_note}{fb_note} | Tier1 {stats['tier1_used']:,}/{stats['tier1_cap']:,}"
    )
    return stats


def apply_live_preset(
    engine: Qwen4HybridEngine,
    mtp: Qwen4MTPDrafter | None,
    preset_name: str,
    hw: dict[str, float],
) -> tuple[str, dict[str, Any], str]:
    """Switch acceleration preset live inside the interactive REPL (notes if vram_mode needs restart)."""
    resolved, new_cfg, _ = resolve_preset(preset_name, hw=hw)
    note = ""
    if new_cfg["vram_mode"] != engine.vram_mode:
        note = (
            f"Note: vram_mode change ({engine.vram_mode} -> {new_cfg['vram_mode']}) requires restart "
            f"(`--preset {resolved}`); applied acceleration parameters live."
        )
    engine.set_neuron_top_m(new_cfg["neuron_top_m"])
    engine.set_ssd_skip_cov(new_cfg["ssd_skip_cov"])
    engine.set_zero_stall(new_cfg["zero_stall_decode"], new_cfg["zero_stall_floor"])
    engine.set_nucleus(new_cfg["nucleus_p"], new_cfg["min_k"], new_cfg["max_k"])
    engine.set_batch_coalesce(new_cfg["batch_coalesce_cov"], new_cfg["batch_coalesce_root_cov"])
    engine.reset_timing()
    if mtp is not None:
        mtp.mtp_top_k = int(new_cfg["mtp_top_k"])
    return resolved, new_cfg, note


def format_session_stats(
    engine: Qwen4HybridEngine,
    resolved_preset: str,
    lang_mode: str,
    session_turns: list[dict[str, Any]],
) -> str:
    """Format current RAM/VRAM/Tier-1/GPU-L1 cache fill & session telemetry for `/stats`."""
    c = engine.expert_cache.get_stats()
    v = engine.get_vram_telemetry()
    g = engine.get_guard_stats()
    t1_pct = 100.0 * c["tier1_used"] / max(1, c["tier1_cap"])
    t2_pct = 100.0 * c["tier2_used"] / max(1, c["tier2_cap"])
    l1_slots = engine.gpu_l1.total_slots if engine.gpu_l1 is not None else 0
    l1_filled = (
        sum(1 for row in engine.gpu_l1.l1_eids_cpu for e in row if e >= 0)
        if engine.gpu_l1 is not None
        else 0
    )
    smi_d = f"+{v['nvidia_smi_delta_mib']:.0f} MiB" if v.get("nvidia_smi_delta_mib") is not None else "n/a"
    lines = [
        f"=== ConsteLLMation Live Stats ===",
        f"  Mode   : preset={resolved_preset} | vram_mode={engine.vram_mode} | output={lang_mode} | cov={engine.ssd_skip_cov:.2f} | zs={engine.zero_stall_decode}({engine.zero_stall_floor:.2f})",
        f"  Guard  : enabled={g['enabled']} | stage={g.get('stage_name', 'off')} | soft={g.get('soft_passes', 0)} hard={g.get('hard_passes', 0)}/{g['total_passes']} | rolling_cov={g['rolling_cov']:.3f}"
        + (f" ({g['reason']})" if g.get("reason") else ""),
        f"  Cache  : Tier1 {c['tier1_used']:,}/{c['tier1_cap']:,} ({t1_pct:.0f}%, {c['tier1_per_layer']}/layer) | "
        f"Tier2 {c['tier2_used']:,}/{c['tier2_cap']:,} ({t2_pct:.0f}%) | GPU L1 {l1_filled}/{l1_slots}",
        f"  Memory : VRAM alloc={v['torch_alloc_mib']:.1f} MiB (peak {v['torch_max_alloc_mib']:.1f}, smi delta {smi_d}) | RSS={v['process_rss_gib']:.2f} GiB",
    ]
    if session_turns:
        last_t = session_turns[-1]
        any_tr = any(
            t.get("used_translation") or t.get("resolved_lang_mode") == "en2ja"
            for t in session_turns
        )
        if any_tr:
            mean_eff = sum(t["eff_jp_tok_s"] for t in session_turns) / len(session_turns)
            last_is_tr = bool(last_t.get("used_translation") or last_t.get("resolved_lang_mode") == "en2ja")
            last_val = last_t["eff_jp_tok_s"] if last_is_tr else last_t.get("tok_s", last_t["eff_jp_tok_s"])
            last_unit = "eff jp tok/s" if last_is_tr else "tok/s"
            lines.append(
                f"  Session: {len(session_turns)} turn(s) | mean {mean_eff:.2f} eff jp tok/s | "
                f"last {last_val:.2f} {last_unit} ({last_t['degradation']['tier']})"
            )
        else:
            mean_tps = sum(t.get("tok_s", t["eff_jp_tok_s"]) for t in session_turns) / len(session_turns)
            last_tps = last_t.get("tok_s", last_t["eff_jp_tok_s"])
            lines.append(
                f"  Session: {len(session_turns)} turn(s) | mean {mean_tps:.2f} tok/s | "
                f"last {last_tps:.2f} tok/s ({last_t['degradation']['tier']})"
            )
    else:
        lines.append("  Session: 0 turns completed yet")
    return "\n".join(lines)


def apply_preset_overrides(args: argparse.Namespace) -> tuple[str, dict[str, Any], dict[str, float]]:
    """Resolve `--preset` and apply any explicitly passed CLI overrides."""
    resolved_name, cfg, hw = resolve_preset(args.preset)
    for field_name in (
        "vram_mode",
        "lang_mode",
        "spec_mode",
        "tree_k",
        "ram_budget_gb",
        "neuron_top_m",
        "ssd_skip_cov",
        "zero_stall_decode",
        "zero_stall_floor",
        "nucleus_p",
        "min_k",
        "max_k",
        "batch_coalesce_cov",
        "batch_coalesce_root_cov",
        "gpu_l1_slots",
        "gpu_mtp_slots",
        "mtp_top_k",
    ):
        val = getattr(args, field_name, None)
        if val is not None:
            cfg[field_name] = normalize_lang_mode(val) if field_name == "lang_mode" else val
    return resolved_name, cfg, hw


def main(argv: list[str] | None = None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "serve":
        from src.web import main as web_main

        return web_main(raw_argv[1:])

    args = build_arg_parser().parse_args(raw_argv)
    if not args.prompt and not args.interactive:
        args.interactive = True

    # Optional compact startup wizard:
    # - Always shown if `--wizard` is explicitly passed.
    # - Automatically shown in `--interactive` TTY sessions when neither `--lang-mode` nor `--warmup`
    #   was explicitly provided (unless `--no-wizard` is passed).
    should_run_wizard = False
    if args.wizard is True:
        should_run_wizard = True
    elif args.wizard is False:
        should_run_wizard = False
    elif args.interactive and args.lang_mode is None and args.warmup is None:
        should_run_wizard = bool(hasattr(sys.stdin, "isatty") and sys.stdin.isatty())

    warmup_profile = args.warmup if args.warmup is not None else "off"
    if should_run_wizard:
        wiz = run_startup_wizard(
            default_lang=args.lang_mode or "native",
            default_warmup=args.warmup or "general",
            default_preset=args.preset or "auto",
        )
        args.lang_mode = wiz["lang_mode"]
        warmup_profile = wiz["warmup"]
        args.preset = wiz["preset"]

    resolved_preset, cfg, hw = apply_preset_overrides(args)
    print(
        f"[CLI] Preset: {args.preset} -> {resolved_preset} "
        f"(host RAM={hw['total_ram_gib']:.1f} GiB [avail {hw['avail_ram_gib']:.1f}], "
        f"VRAM={hw['total_vram_gib']:.2f} GiB) | "
        f"vram_mode={cfg['vram_mode']} | m={cfg['neuron_top_m']} | cov={cfg['ssd_skip_cov']:.2f} | "
        f"zs={cfg['zero_stall_decode']}({cfg['zero_stall_floor']:.2f}) | "
        f"nuc={cfg['nucleus_p']:.2f}({cfg['min_k']}..{cfg['max_k']}) | "
        f"coal=({cfg['batch_coalesce_cov']:.2f}/{cfg['batch_coalesce_root_cov']:.2f}) | "
        f"lang={cfg['lang_mode']} | warmup={warmup_profile}"
    )
    if args.preset == "auto" and resolved_preset == "balanced":
        print(
            "[CLI] Tip: Pass `--preset turbo50` for maximum zero-glitch greenfield throughput, "
            "or `--preset lossless` for 100% bit-exact Full Top-8 greedy output."
        )

    tree_k = parse_tree_k(cfg["tree_k"])
    need_mtp = cfg["spec_mode"] != "off"

    translator_backend: CPUTranslatorBackend | None = None

    def _ensure_translator() -> CPUTranslatorBackend | None:
        nonlocal translator_backend
        if translator_backend is not None:
            return translator_backend
        try:
            translator_backend = CPUTranslatorBackend(model_dir=args.translator_dir, intra_threads=2)
            print(f"[CLI] Loaded CPU EN->JA translator: {translator_backend.model_name} (0 MiB GPU VRAM)", file=sys.stderr)
        except FileNotFoundError as e:
            print(f"[CLI] Warning: {e} Falling back to direct (native) mode.", file=sys.stderr)
            translator_backend = None
        return translator_backend

    # Lazy-load fugumt-en-ja ONLY when auto/en2ja actually triggers translation (0 startup cost & 0 RAM in Direct mode!)
    engine = Qwen4HybridEngine(
        pack_dir=args.pack_dir,
        vram_mode=cfg["vram_mode"],
        ram_budget_gb=cfg["ram_budget_gb"],
        lm_head_mode=args.lm_head_mode,
        neuron_top_m=cfg["neuron_top_m"],
        ssd_skip_cov=cfg["ssd_skip_cov"],
        zero_stall_decode=cfg["zero_stall_decode"],
        zero_stall_floor=cfg["zero_stall_floor"],
        nucleus_p=cfg["nucleus_p"],
        min_k=cfg["min_k"],
        max_k=cfg["max_k"],
        batch_coalesce_cov=cfg["batch_coalesce_cov"],
        batch_coalesce_root_cov=cfg["batch_coalesce_root_cov"],
        use_cuda_graphs=(not args.no_cuda_graphs),
        gpu_l1_slots=cfg["gpu_l1_slots"],
        include_mtp_ram=need_mtp,
        reserve_translator_gb=0.15 if cfg["lang_mode"] in ("auto", "en2ja") else 0.0,
    )
    mtp = (
        Qwen4MTPDrafter(
            engine,
            mtp_top_k=cfg["mtp_top_k"],
            use_shortlist=(not args.no_shortlist),
            gpu_mtp_slots=cfg["gpu_mtp_slots"],
            use_cuda_graphs=(not args.no_cuda_graphs),
        )
        if need_mtp
        else None
    )
    verifier = SpeculativeVerifier(engine, mtp, enable_pld=(not args.no_pld))

    session_turns: list[dict[str, Any]] = []
    try:
        if warmup_profile != "off":
            run_warmup_with_progress(engine, warmup_profile, max_stars=args.warmup_max_stars)

        # Silent startup CUDA Graph pre-capture so Turn 1 never stalls on 40L+MTP graph capture!
        if engine.use_cuda_graphs:
            cg_s = engine.warmup_cuda_graphs(mtp=mtp, tree_k=(0 if not need_mtp else tree_k))
            if cg_s > 0.0:
                print(f"[CLI] Pre-captured CUDA Graphs in {cg_s:.2f}s (Turn 1 ready!)")

        if args.prompt:
            turn_res = run_single_turn(
                engine,
                verifier,
                translator_backend,
                prompt=args.prompt,
                lang_mode=cfg["lang_mode"],
                spec_mode=cfg["spec_mode"],
                tree_k=tree_k,
                max_new_tokens=args.max_new_tokens,
                stream_stdout=True,
                translator_loader=_ensure_translator,
            )
            session_turns.append(turn_res)
        if args.interactive:
            c_init = engine.expert_cache.get_stats()
            print(
                "\n"
                + format_dipper_banner(
                    f"preset={resolved_preset} · {cfg['vram_mode']} · output={cfg['lang_mode']} · "
                    f"max_tok={args.max_new_tokens} · T1 {c_init['tier1_used']}/{c_init['tier1_cap']}"
                )
                + "\n"
                + _c(
                    "90",
                    "  Commands: /preset [balanced|turbo50|lossless|sub1gb|auto] · /warmup [general|code|math|last|jp] · "
                    "/lang [direct|auto|en2ja] · /stats · /help · /quit\n"
                    "  Web UI  : run `constellmation serve` (http://127.0.0.1:7860, 0 MiB extra VRAM)",
                )
                + "\n"
            )
            while True:
                try:
                    user_prompt = input(f"\n{_c('1;96', 'You>')} ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting.")
                    break
                if not user_prompt:
                    continue
                low = user_prompt.lower()
                if low in ("exit", "quit", "/exit", "/quit"):
                    break
                if user_prompt.startswith("/"):
                    parts = user_prompt.split()
                    cmd = parts[0].lower()
                    arg = parts[1].lower() if len(parts) > 1 else ""
                    if cmd == "/help":
                        print(
                            "Available commands:\n"
                            "  /preset [balanced|turbo50|lossless|sub1gb|auto]\n"
                            "      balanced : Recommended (Fast & accurate)\n"
                            "      turbo50  : Max speed (2-stage auto-guard)\n"
                            "      lossless : 100% bit-exact BF16\n"
                            "      sub1gb   : <1 GB GPU VRAM mode\n"
                            "      auto     : Match this PC\n"
                            "  /warmup [general|code|math|last|jp]  - Pre-load hot experts into RAM (~5-8s)\n"
                            "  /lang [direct|auto|en2ja]            - Output mode (default: direct; optional EN->JA)\n"
                            "  /stats                               - Show RAM/VRAM/cache & guard stats\n"
                            "  /quit                                - Save constellation and exit"
                        )
                    elif cmd == "/warmup":
                        prof = arg or "general"
                        if prof not in ("general", "code", "math", "jp", "last"):
                            print("Usage: /warmup [general|code|math|last|jp] (~5-8s hot-expert RAM pre-load)")
                        else:
                            run_warmup_with_progress(engine, prof, max_stars=args.warmup_max_stars)
                            warmup_profile = prof
                    elif cmd == "/preset":
                        if arg == "turbo":
                            arg = "turbo50"
                        if arg not in ("auto", "balanced", "turbo50", "lossless", "sub1gb"):
                            print(f"Current preset: {resolved_preset}. Usage: /preset [balanced|turbo50|lossless|sub1gb|auto]")
                        else:
                            resolved_preset, new_cfg, note = apply_live_preset(engine, mtp, arg, hw)
                            tree_k = parse_tree_k(new_cfg["tree_k"])
                            cfg.update({k: v for k, v in new_cfg.items() if k != "lang_mode"})
                            print(
                                f"[CLI] Switched preset -> {resolved_preset} "
                                f"(cov={cfg['ssd_skip_cov']:.2f}, zs={cfg['zero_stall_decode']}({cfg['zero_stall_floor']:.2f}), "
                                f"nuc={cfg['nucleus_p']:.2f}({cfg['min_k']}..{cfg['max_k']}), K={tree_k})"
                            )
                            if note:
                                print(f"[CLI] {note}")
                    elif cmd == "/lang":
                        if arg not in ("native", "direct", "auto", "en2ja"):
                            print(f"Current output mode: {cfg['lang_mode']}. Usage: /lang [direct|auto|en2ja]")
                        else:
                            cfg["lang_mode"] = normalize_lang_mode(arg)
                            print(f"[CLI] Switched output mode -> {cfg['lang_mode']}")
                    elif cmd == "/stats":
                        print(format_session_stats(engine, resolved_preset, cfg["lang_mode"], session_turns))
                    else:
                        print(f"Unknown command: {cmd}. Type /help for available commands.")
                    continue

                print(f"\n{_c('1;92', 'ConsteLLMation>')} ", end="", flush=True)
                turn_res = run_single_turn(
                    engine,
                    verifier,
                    translator_backend,
                    prompt=user_prompt,
                    lang_mode=cfg["lang_mode"],
                    spec_mode=cfg["spec_mode"],
                    tree_k=tree_k,
                    max_new_tokens=args.max_new_tokens,
                    stream_stdout=True,
                    translator_loader=_ensure_translator,
                )
                session_turns.append(turn_res)
    finally:
        if session_turns:
            saved_path = engine.save_session_constellation()
            if saved_path is not None:
                print(f"[CLI] Saved session constellation -> {saved_path} (use `--warmup last` next time)")
        if mtp is not None:
            mtp.close()
        engine.close()


if __name__ == "__main__":
    main()
