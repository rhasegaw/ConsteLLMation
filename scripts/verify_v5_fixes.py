"""Comprehensive v5 Verification Suite for `llm-at-home`.

Verifies all 4 v5 deliverables honestly with real unit tests, real subprocess graders,
real `nvidia-smi` telemetry, and automated CLI smoke tests:
  1. `turbo50` Self-Defense Coverage Guard:
     - Re-runs ALL 15 previously failed tasks from `v4_eval_benchmark.json` (+ remaining 4 code tasks
       for complete 10/10 Code `pass@1` accounting!) under `--preset turbo50 --ram-budget-gb 14`
       (simulated RAM contention -> Tier-1 < 55/layer -> guard protects quality!).
     - Re-runs warm unconstrained `turbo50` (`--ram-budget-gb 24`, pre-warmed!) on key failed tasks
       + `edit_rag_refactor` & `code_py_lru` to confirm steady-state throughput & clean quality!
  2. `sub1gb` Strict `< 1,024 MiB` `nvidia-smi` Delta:
     - Runs `code_04_expr_parser` (448 tok), `code_01_lru_ttl`, `math_01_comb_7s`,
       `logic_02_bayes_medical`, `jp_01_keigo_email` in sequence, verifying every task stays
       strictly `< 1,024 MiB` `nvidia-smi` delta AND checks quality!
  3. Startup Constellation Pre-Warming Impact (`--warmup off` vs `code` / `general` / `jp` / `last`):
     - Measures exact warm-up wall time, MB/s, Turn-1 Cold TTFT, Turn-1 `eff jp tok/s`, and Turn-1 SSD%!
  4. Interactive Startup Wizard & REPL Slash Commands (`/warmup`, `/preset`, `/lang`, `/stats`, `/quit`):
     - Automated piped-stdin end-to-end smoke test of `python -m src.cli --interactive --wizard`!

Usage:
  python scripts/verify_v5_fixes.py --sections all
  python scripts/verify_v5_fixes.py --sections sub1gb,warmup,wizard
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_v4_benchmark import TASKS_BY_ID, grade_task
from scripts.test_spec_equivalence import TEST_PROMPTS as SPEC_PROMPTS
from src.cli import resolve_preset, run_single_turn
from src.engine import Qwen4HybridEngine
from src.expert_cache import DEFAULT_LAST_SESSION_PATH, DEFAULT_PROFILES_PATH
from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier
from src.translator import CPUTranslatorBackend

# Exact 15 tasks that `turbo50` failed in `v4_eval_benchmark.json`
TURBO50_FAILED_15: tuple[str, ...] = (
    "code_01_lru_ttl",
    "code_03_dijkstra",
    "code_06_topo_sort",
    "code_07_spiral_matrix",
    "code_09_nested_diff",
    "code_10_bracket_validator",
    "math_02_prob_dice",
    "math_05_system_profit",
    "math_06_trapezoid_area",
    "math_07_compound_tax",
    "math_10_salt_mixture",
    "jp_01_keigo_email",
    "jp_02_history_meiji",
    "jp_04_en2ja_async_python",
    "jp_06_en2ja_negation_git",
)

# Remaining 4 code tasks so we measure complete 10/10 Code pass@1
REMAINING_CODE_4: tuple[str, ...] = (
    "code_02_merge_intervals",
    "code_04_expr_parser",
    "code_05_trie_wildcard",
    "code_08_token_bucket",
)

SUB1GB_VERIFY_5: tuple[str, ...] = (
    "code_04_expr_parser",
    "code_01_lru_ttl",
    "math_01_comb_7s",
    "logic_02_bayes_medical",
    "jp_01_keigo_email",
)

_RE_LEAKED_SENTINEL = re.compile(
    r"(?<![A-Za-z0-9_])(?:CODE_|XCODE_|ZTOK_|MTOK_|VTOK_)\d+|(?<![A-Za-z0-9])対T\d+(?![0-9])"
)


def _make_engine(preset_name: str, ram_budget_gb: float | None = None, warmup_profile: str = "off"):
    resolved, cfg, hw = resolve_preset(preset_name)
    if ram_budget_gb is not None:
        cfg["ram_budget_gb"] = float(ram_budget_gb)
    translator = CPUTranslatorBackend(intra_threads=2)
    engine = Qwen4HybridEngine(
        vram_mode=cfg["vram_mode"],
        ram_budget_gb=cfg["ram_budget_gb"],
        neuron_top_m=cfg["neuron_top_m"],
        ssd_skip_cov=cfg["ssd_skip_cov"],
        zero_stall_decode=cfg["zero_stall_decode"],
        zero_stall_floor=cfg["zero_stall_floor"],
        nucleus_p=cfg["nucleus_p"],
        min_k=cfg["min_k"],
        max_k=cfg["max_k"],
        batch_coalesce_cov=cfg["batch_coalesce_cov"],
        batch_coalesce_root_cov=cfg["batch_coalesce_root_cov"],
        gpu_l1_slots=cfg["gpu_l1_slots"],
        include_mtp_ram=True,
        reserve_translator_gb=0.15,
        verbose=True,
    )
    mtp = Qwen4MTPDrafter(
        engine,
        mtp_top_k=cfg["mtp_top_k"],
        use_shortlist=True,
        gpu_mtp_slots=cfg["gpu_mtp_slots"],
        verbose=True,
    )
    verifier = SpeculativeVerifier(engine, mtp, enable_pld=True)
    warm_stats = None
    if warmup_profile and warmup_profile != "off":
        warm_stats = engine.warmup_constellation(warmup_profile)
    return engine, mtp, verifier, translator, cfg, warm_stats


def _close_all(engine, mtp) -> None:
    if mtp is not None:
        mtp.close()
    if engine is not None:
        engine.close()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_task_rec(engine, verifier, translator, task_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    task = TASKS_BY_ID[task_id]
    turn = run_single_turn(
        engine,
        verifier,
        translator,
        prompt=task["prompt"],
        lang_mode=cfg["lang_mode"],
        spec_mode=cfg["spec_mode"],
        tree_k=int(cfg["tree_k"]) if str(cfg["tree_k"]).isdigit() else cfg["tree_k"],
        max_new_tokens=task["max_new_tokens"],
        stream_stdout=False,
    )
    grade = grade_task(task, turn["output_text"], turn["english_text"], turn["resolved_lang_mode"])
    gen = turn["generation"]
    leaked = bool(_RE_LEAKED_SENTINEL.search(turn["output_text"]))
    return {
        "task_id": task_id,
        "suite": task["suite"],
        "passed": bool(grade["passed"]),
        "grade": grade,
        "sentinel_leaked": leaked,
        "eff_jp_tok_s": turn["eff_jp_tok_s"],
        "decode_tok_s": gen["decode_tok_s"],
        "ttft_s": turn["ttft_s"],
        "mean_tau": gen["mean_tau"],
        "n_generated": gen["n_generated"],
        "mean_token_cov": gen["cache"]["mean_token_cov"],
        "mean_root_cov": gen["cache"].get("mean_root_cov"),
        "tier1_hit_rate": gen["cache"]["tier1_hit_rate"],
        "ram_hit_rate": gen["cache"]["ram_hit_rate"],
        "guard": gen.get("guard"),
        "degradation": turn["degradation"],
        "vram": gen["vram"],
        "output_preview": turn["output_text"][:320],
    }


def verify_turbo50_tight_ram() -> dict[str, Any]:
    print("\n================ [1A] TURBO50 TIGHT-RAM (--ram-budget-gb 14) RECOVERY ================", flush=True)
    engine, mtp, verifier, translator, cfg, warm_stats = _make_engine("turbo50", ram_budget_gb=14.0, warmup_profile="general")
    results: dict[str, Any] = {}
    task_list = list(TURBO50_FAILED_15) + list(REMAINING_CODE_4)
    try:
        t1_pl = engine.expert_cache.tier1_per_layer
        print(f"[1A] Tier1={engine.expert_cache.tier1_cap} ({t1_pl}/layer) | warmup={warm_stats}", flush=True)
        for tid in task_list:
            rec = _run_task_rec(engine, verifier, translator, tid, cfg)
            results[tid] = rec
            g = rec["guard"] or {}
            print(
                f"  [{tid:26s}] pass={str(rec['passed']):5s} | eff={rec['eff_jp_tok_s']:5.2f} jp/s | "
                f"cov={rec['mean_token_cov']:.3f} | guard={g.get('engaged_passes',0)}/{g.get('total_passes',0)} | "
                f"leak={rec['sentinel_leaked']} | tier={rec['degradation']['tier']}",
                flush=True,
            )
    finally:
        _close_all(engine, mtp)

    code_ids = [t for t in task_list if TASKS_BY_ID[t]["suite"] == "code"]
    math_ids = [t for t in TURBO50_FAILED_15 if TASKS_BY_ID[t]["suite"] == "math"]
    jp_ids = [t for t in TURBO50_FAILED_15 if TASKS_BY_ID[t]["suite"] == "jp"]
    code_pass = sum(1 for t in code_ids if results[t]["passed"])
    math_pass = sum(1 for t in math_ids if results[t]["passed"])
    jp_pass = sum(1 for t in jp_ids if results[t]["passed"])
    leaks = sum(1 for r in results.values() if r["sentinel_leaked"])
    summary = {
        "ram_budget_gb": 14.0,
        "tier1_per_layer": t1_pl,
        "warmup": warm_stats,
        "code_pass_at_1": f"{code_pass}/{len(code_ids)}",
        "code_pass_rate": round(code_pass / len(code_ids), 4),
        "math_failed5_pass": f"{math_pass}/{len(math_ids)}",
        "jp_failed4_pass": f"{jp_pass}/{len(jp_ids)}",
        "sentinel_leaks": leaks,
        "mean_eff_jp_tok_s": round(sum(r["eff_jp_tok_s"] for r in results.values()) / len(results), 2),
        "mean_cov": round(sum(r["mean_token_cov"] for r in results.values()) / len(results), 4),
        "tasks": results,
    }
    print(
        f"[1A Summary] Code pass@1={summary['code_pass_at_1']} | Math(5)={summary['math_failed5_pass']} | "
        f"JP(4)={summary['jp_failed4_pass']} | Leaks={leaks} | Mean cov={summary['mean_cov']:.3f} | "
        f"Mean eff={summary['mean_eff_jp_tok_s']:.2f} jp/s",
        flush=True,
    )
    return summary


def verify_turbo50_warm_unconstrained() -> dict[str, Any]:
    print("\n================ [1B] TURBO50 WARM UNCONSTRAINED SPEED + QUALITY ================", flush=True)
    engine, mtp, verifier, translator, cfg, warm_stats = _make_engine("turbo50", ram_budget_gb=24.0, warmup_profile="code")
    results: dict[str, Any] = {}
    speed_checks: dict[str, Any] = {}
    key_tasks = (
        "code_01_lru_ttl",
        "code_03_dijkstra",
        "code_06_topo_sort",
        "math_02_prob_dice",
        "math_06_trapezoid_area",
        "math_10_salt_mixture",
        "jp_01_keigo_email",
        "jp_06_en2ja_negation_git",
    )
    try:
        t1_pl = engine.expert_cache.tier1_per_layer
        print(f"[1B] Tier1={engine.expert_cache.tier1_cap} ({t1_pl}/layer) | warmup={warm_stats}", flush=True)

        # Warm speed check on `code_py_lru` and `edit_rag_refactor` (2nd pass steady-state warm!)
        spec_map = {pid: prompt for pid, prompt in SPEC_PROMPTS}
        for pid in ("code_py_lru", "edit_rag_refactor"):
            p_text = spec_map[pid]
            # Run once to warm exact topic stars, then measure steady-state 2nd pass!
            _ = run_single_turn(
                engine, verifier, translator, prompt=p_text, lang_mode="en2ja",
                spec_mode="tree", tree_k=8, max_new_tokens=128, stream_stdout=False,
            )
            turn2 = run_single_turn(
                engine, verifier, translator, prompt=p_text, lang_mode="en2ja",
                spec_mode="tree", tree_k=8, max_new_tokens=128, stream_stdout=False,
            )
            gen2 = turn2["generation"]
            speed_checks[pid] = {
                "eff_jp_tok_s": turn2["eff_jp_tok_s"],
                "decode_tok_s": gen2["decode_tok_s"],
                "mean_tau": gen2["mean_tau"],
                "mean_token_cov": gen2["cache"]["mean_token_cov"],
                "tier1_hit_rate": gen2["cache"]["tier1_hit_rate"],
                "guard": gen2.get("guard"),
            }
            print(
                f"  [Steady {pid:18s}] eff={turn2['eff_jp_tok_s']:5.2f} jp/s | eng={gen2['decode_tok_s']:5.2f} tok/s | "
                f"tau={gen2['mean_tau']:.2f} | cov={gen2['cache']['mean_token_cov']:.3f} | "
                f"guard={gen2['guard']['engaged_passes']}/{gen2['guard']['total_passes']}",
                flush=True,
            )

        # Key failed-task re-check in warm unconstrained mode
        for tid in key_tasks:
            rec = _run_task_rec(engine, verifier, translator, tid, cfg)
            results[tid] = rec
            g = rec["guard"] or {}
            print(
                f"  [{tid:26s}] pass={str(rec['passed']):5s} | eff={rec['eff_jp_tok_s']:5.2f} jp/s | "
                f"cov={rec['mean_token_cov']:.3f} | guard={g.get('engaged_passes',0)}/{g.get('total_passes',0)} | "
                f"leak={rec['sentinel_leaked']}",
                flush=True,
            )
    finally:
        _close_all(engine, mtp)

    return {
        "ram_budget_gb": 24.0,
        "tier1_per_layer": t1_pl,
        "warmup": warm_stats,
        "steady_speed_checks": speed_checks,
        "tasks": results,
    }


def verify_sub1gb() -> dict[str, Any]:
    print("\n================ [2] SUB1GB STRICT < 1,024 MiB NVIDIA-SMI VERIFICATION ================", flush=True)
    engine, mtp, verifier, translator, cfg, _ = _make_engine("sub1gb", ram_budget_gb=18.0, warmup_profile="off")
    results: dict[str, Any] = {}
    max_smi_delta = 0.0
    max_torch_alloc = 0.0
    try:
        for tid in SUB1GB_VERIFY_5:
            rec = _run_task_rec(engine, verifier, translator, tid, cfg)
            results[tid] = rec
            v = rec["vram"]
            smi_d = float(v["nvidia_smi_delta_mib"] or 0.0)
            t_alloc = float(v["torch_max_alloc_mib"])
            max_smi_delta = max(max_smi_delta, smi_d)
            max_torch_alloc = max(max_torch_alloc, t_alloc)
            print(
                f"  [{tid:26s}] pass={str(rec['passed']):5s} | n={rec['n_generated']:3d} | "
                f"eff={rec['eff_jp_tok_s']:5.2f} jp/s | cov={rec['mean_token_cov']:.3f} | "
                f"torch_alloc={t_alloc:.1f} MiB | smi_delta=+{smi_d:.0f} MiB (<1024: {smi_d < 1024.0})",
                flush=True,
            )
    finally:
        _close_all(engine, mtp)

    return {
        "max_nvidia_smi_delta_mib": round(max_smi_delta, 1),
        "max_torch_alloc_mib": round(max_torch_alloc, 2),
        "strict_under_1024_mib": bool(max_smi_delta < 1024.0 and max_torch_alloc < 1024.0),
        "tasks": results,
    }


def _run_single_warmup_probe(task_id: str, warmup_profile: str, save_last: bool = False) -> dict[str, Any]:
    engine, mtp, verifier, translator, cfg, warm_stats = _make_engine(
        "balanced", ram_budget_gb=20.0, warmup_profile=warmup_profile
    )
    try:
        if task_id == "__reload_only__":
            return {
                "warmup_stats": warm_stats,
                "gpu_l1_slots": engine.gpu_l1.total_slots if engine.gpu_l1 is not None else 0,
                "tier1_cap": engine.expert_cache.tier1_cap,
            }
        task = TASKS_BY_ID[task_id]
        turn = run_single_turn(
            engine,
            verifier,
            translator,
            prompt=task["prompt"],
            lang_mode=cfg["lang_mode"],
            spec_mode=cfg["spec_mode"],
            tree_k=8,
            max_new_tokens=128,
            stream_stdout=False,
        )
        gen = turn["generation"]
        saved_path = None
        if save_last:
            sp = engine.save_session_constellation()
            saved_path = str(sp) if sp else None
        return {
            "warmup_stats": warm_stats,
            "gpu_l1_slots": engine.gpu_l1.total_slots if engine.gpu_l1 is not None else 0,
            "tier1_cap": engine.expert_cache.tier1_cap,
            "ttft_s": turn["ttft_s"],
            "prefill_s": gen["prefill_s"],
            "eff_jp_tok_s": turn["eff_jp_tok_s"],
            "decode_tok_s": gen["decode_tok_s"],
            "mean_tau": gen["mean_tau"],
            "ram_hit_rate": gen["cache"]["ram_hit_rate"],
            "tier1_hit_rate": gen["cache"]["tier1_hit_rate"],
            "gpu_l1_hit_rate": gen["cache"].get("gpu_l1_hit_rate", 0.0),
            "ssd_miss_rate": gen["cache"]["ssd_miss_rate"],
            "prefill_t1_hit_rate": gen["prefill_cache"]["tier1_hit_rate"],
            "mean_token_cov": gen["cache"]["mean_token_cov"],
            "saved_last": saved_path,
        }
    finally:
        _close_all(engine, mtp)


def verify_warmup_impact() -> dict[str, Any]:
    print("\n================ [3] WARMUP IMPACT BENCHMARK (ISOLATED SUBPROCESSES: OFF vs CODE / GENERAL / JP / LAST) ================", flush=True)
    pairs = [
        ("code", "code_03_dijkstra"),
        ("general", "math_02_prob_dice"),
        ("jp", "jp_01_keigo_email"),
    ]
    out: dict[str, Any] = {"comparisons": {}}

    def _invoke_probe(tid: str, w_prof: str, save_last: bool = False) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--probe-task",
            tid,
            "--probe-warmup",
            w_prof,
        ]
        if save_last:
            cmd.append("--probe-save-last")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
            cwd=str(ROOT_DIR),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Warmup probe failed ({tid}, {w_prof}):\n{proc.stderr[-800:]}\n{proc.stdout[-800:]}")
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__PROBE_JSON__:"):
                return json.loads(line[len("__PROBE_JSON__:") :])
        raise RuntimeError(f"Missing __PROBE_JSON__ marker for ({tid}, {w_prof})")

    for prof, tid in pairs:
        comp: dict[str, Any] = {}
        for mode_label, w_prof in (("cold_off", "off"), (f"warmup_{prof}", prof)):
            res = _invoke_probe(tid, w_prof, save_last=(w_prof == "code"))
            comp[mode_label] = res
            if res.get("saved_last"):
                out["last_session_saved"] = res["saved_last"]
            ws = res.get("warmup_stats") or {}
            print(
                f"  [{prof:7s} | {mode_label:14s}] TTFT={res['ttft_s']:5.2f}s (prefill {res['prefill_s']:5.2f}s, "
                f"preT1={res['prefill_t1_hit_rate']*100:4.1f}%) | eff={res['eff_jp_tok_s']:5.2f} jp/s | "
                f"L1={res['gpu_l1_hit_rate']*100:4.1f}% T1={res['tier1_hit_rate']*100:5.1f}% SSD={res['ssd_miss_rate']*100:4.1f}% | "
                f"warm={ws.get('total_elapsed_s', 0.0):.2f}s ({ws.get('stars_loaded', 0)} stars, {ws.get('throughput_mb_s', 0.0):.0f} MB/s)",
                flush=True,
            )
        out["comparisons"][prof] = {"task_id": tid, **comp}

    last_probe = _invoke_probe("__reload_only__", "last")
    out["warmup_last_stats"] = last_probe["warmup_stats"]
    print(f"  [last   | reload        ] {last_probe['warmup_stats']}", flush=True)
    return out


def verify_wizard_and_repl_smoke() -> dict[str, Any]:
    print("\n================ [4] INTERACTIVE WIZARD + SLASH COMMANDS SMOKE TEST ================", flush=True)
    # Piped stdin:
    #   Wizard: 1 (auto), 2 (code), 1 (auto/balanced)
    #   REPL: /stats -> /lang native -> /preset turbo50 -> /warmup general -> short prompt -> /stats -> /quit
    scripted_stdin = "\n".join([
        "1",
        "2",
        "1",
        "/stats",
        "/lang native",
        "/preset turbo50",
        "/warmup general",
        "17 * 23 = ? Answer with just the number.",
        "/stats",
        "/quit",
    ]) + "\n"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "src.cli",
            "--interactive",
            "--wizard",
            "--max-new-tokens",
            "24",
            "--ram-budget-gb",
            "18",
        ],
        input=scripted_stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
        cwd=str(ROOT_DIR),
    )
    elapsed = round(time.perf_counter() - t0, 2)
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    checks = {
        "exit_zero": proc.returncode == 0,
        "wizard_shown": "=== llm-at-home Startup Setup (Enter = default) ===" in stdout,
        "warmup_code_ran": "[Warmup: code]" in stdout,
        "stats_ran": "=== llm-at-home Live Stats ===" in stdout,
        "lang_switched": "Switched lang_mode -> native" in stdout,
        "preset_switched": "Switched preset -> turbo50" in stdout,
        "warmup_general_ran": "[Warmup: general]" in stdout,
        "answer_391": "391" in stdout,
        "last_session_saved": "Saved session constellation" in stdout and DEFAULT_LAST_SESSION_PATH.exists(),
    }
    all_ok = all(checks.values())
    print(f"[4] Wizard/REPL smoke: all_ok={all_ok} | elapsed={elapsed}s | checks={checks}", flush=True)
    if not all_ok:
        print("--- STDOUT TAIL ---\n", stdout[-1500:])
        print("--- STDERR TAIL ---\n", stderr[-800:])
    return {
        "all_ok": all_ok,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "checks": checks,
        "stdout_excerpt": stdout[-1800:],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sections",
        type=str,
        default="all",
        help="Comma-separated subset of: turbo50_tight,turbo50_warm,sub1gb,warmup,wizard (or 'all')",
    )
    parser.add_argument("--output", type=str, default=str(ROOT_DIR / "reports" / "v5_verify_results.json"))
    parser.add_argument("--probe-task", type=str, default=None)
    parser.add_argument("--probe-warmup", type=str, default="off")
    parser.add_argument("--probe-save-last", action="store_true")
    args = parser.parse_args()

    if args.probe_task is not None:
        res = _run_single_warmup_probe(args.probe_task, args.probe_warmup, save_last=args.probe_save_last)
        print("__PROBE_JSON__:" + json.dumps(res, ensure_ascii=False), flush=True)
        return

    wanted = (
        {"turbo50_tight", "turbo50_warm", "sub1gb", "warmup", "wizard"}
        if args.sections.strip().lower() == "all"
        else {s.strip().lower() for s in args.sections.split(",") if s.strip()}
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    vm = psutil.virtual_memory()
    report["meta"] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ram_total_gib": round(vm.total / 1024**3, 2),
        "ram_avail_gib": round(vm.available / 1024**3, 2),
        "profiles_exists": DEFAULT_PROFILES_PATH.exists(),
    }

    def _save():
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if "sub1gb" in wanted:
        report["sub1gb"] = verify_sub1gb()
        _save()
    if "warmup" in wanted:
        report["warmup_impact"] = verify_warmup_impact()
        _save()
    if "wizard" in wanted:
        report["wizard_repl_smoke"] = verify_wizard_and_repl_smoke()
        _save()
    if "turbo50_tight" in wanted:
        report["turbo50_tight_ram14"] = verify_turbo50_tight_ram()
        _save()
    if "turbo50_warm" in wanted:
        report["turbo50_warm_unconstrained"] = verify_turbo50_warm_unconstrained()
        _save()

    _save()
    print(f"\nSaved v5 verification results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
