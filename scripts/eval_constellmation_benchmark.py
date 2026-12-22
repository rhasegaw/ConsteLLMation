"""Unclipped 36-Task Intelligence x Speed Benchmark Suite for ConsteLLMation (v5 Release).

Extends `scripts/eval_v4_benchmark.py` (kept intact for reproducibility) with:
  1. Unclipped token budgets eliminating artificial verbosity truncation:
       - Suite A (12 Math)                 : max_new_tokens = 512
       - Suite B (10 Python Code pass@1)   : max_new_tokens = 640
       - Suite C (8 Hard Logic / CS)       : max_new_tokens = 512
       - Suite D (6 Native JP & en2ja)     : max_new_tokens = 512
  2. Clean Suite D repetition detector that never penalizes ASCII box-borders or
     Markdown table dividers while strictly flagging real repetition loops, UTF-8
     replacement chars (`\ufffd`), unwanted simplified Chinese, and placeholder leaks.
  3. Balanced 12-Task Anchor Subset (3/suite) + full failure-forensics parity check in
     100% bit-exact `lossless`, plus explicit warm-up (`general` profile) & v5 live
     self-defense guard telemetry (`guard_engaged_passes`, `guard_trigger_rate`).
  4. Transparent host RAM/CPU load snapshots at start, per-preset, and end.

Strictly read-only access to `D:\\Models\\Qwen4-35B-A3B`.

Usage:
  python scripts/eval_constellmation_benchmark.py --self-test
  python scripts/eval_constellmation_benchmark.py --presets balanced,turbo50,lossless,sub1gb --warmup general
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_v4_benchmark import (
    ALL_TASKS as _V4_ALL_TASKS,
    SUB1GB_IDS,
    WARMUP_PROMPT,
    _RE_ANY_FENCE,
    _RE_JP_SCRIPT,
    _RE_SC_LEAK,
    extract_python_code,
    grade_code,
    grade_math_or_logic,
    save_json,
    snapshot_host_load as _raw_snapshot_host_load,
)
from src.translator import resolve_lang_mode


def snapshot_host_load() -> dict[str, Any]:
    """Privacy-safe host load snapshot: keeps aggregate RAM/CPU/GPU metrics, omits local process names/PIDs."""
    snap = _raw_snapshot_host_load()
    procs = snap.pop("heavy_external_procs", None) or []
    snap["external_heavy_proc_count"] = len(procs)
    snap["external_heavy_rss_mib"] = round(sum(float(p.get("rss_mib", 0.0)) for p in procs), 1)
    return snap

# =============================================================================
# UNCLIPPED 36-TASK BENCHMARK DEFINITIONS (512 / 640 / 512 / 512)
# =============================================================================

SUITE_MAX_TOKENS: dict[str, int] = {
    "math": 512,
    "code": 640,
    "logic": 512,
    "jp": 512,
}

# Balanced 12-Task Anchor Subset: exactly 3 tasks per suite
ANCHOR_IDS: tuple[str, ...] = (
    # 3 Math
    "math_01_comb_7s",
    "math_03_pipes_rate",
    "math_07_compound_tax",
    # 3 Code
    "code_01_lru_ttl",
    "code_03_dijkstra",
    "code_04_expr_parser",
    # 3 Logic
    "logic_01_knights_knaves",
    "logic_02_bayes_medical",
    "logic_06_sql_not_in_null",
    # 3 Japanese (1 native keigo + 2 technical en2ja)
    "jp_01_keigo_email",
    "jp_04_en2ja_async_python",
    "jp_06_en2ja_negation_git",
)


def _build_unclipped_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for t in _V4_ALL_TASKS:
        tc = copy.deepcopy(t)
        tc["max_new_tokens"] = SUITE_MAX_TOKENS[tc["suite"]]
        tasks.append(tc)
    return tasks


ALL_TASKS: list[dict[str, Any]] = _build_unclipped_tasks()
TASKS_BY_ID: dict[str, dict[str, Any]] = {t["id"]: t for t in ALL_TASKS}


# =============================================================================
# SUITE D FIXED REPETITION & PLACEHOLDER LEAK GRADER
# =============================================================================

_RE_BORDER_RUN = re.compile(r"[─━═\-=_~│┃║┌┐└┘├┤┬┴┼╔╗╚╝|+•·]{4,}")
_RE_MEANINGFUL_CHAR = re.compile(r"[A-Za-z0-9\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
_RE_PLACEHOLDER_LEAK = re.compile(
    r"(?<![A-Za-z0-9_])(?:CODE_|XCODE_|ZTOK_|MTOK_|VTOK_)\d+|(?<![A-Za-z0-9])対T\d+(?![0-9])"
)


def has_real_repetition_loop(text: str) -> bool:
    """Detect genuine degenerate text repetition loops while ignoring ASCII box borders & table dividers."""
    # Remove decorative border/divider runs (e.g. `┌──────────┐`, `|---|---|`, `========`)
    stripped = _RE_BORDER_RUN.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", stripped).strip()
    if len(cleaned) < 80:
        return False
    for step in (18, 30):
        counts: dict[str, int] = {}
        for i in range(0, len(cleaned) - step + 1, 6):
            sub = cleaned[i : i + step]
            # Require real linguistic/code content (ignore punctuation/table framing)
            if len(_RE_MEANINGFUL_CHAR.findall(sub)) < 6:
                continue
            counts[sub] = counts.get(sub, 0) + 1
            if counts[sub] >= 4:
                return True
    return False


_RE_CLOSED_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n.*?```", re.DOTALL)


def grade_jp_quality_v5(task: dict[str, Any], output_text: str, resolved_lang_mode: str) -> dict[str, Any]:
    """Strict Japanese quality grader with clean table/box-border handling + placeholder leak detection."""
    flags: list[str] = []
    prose_only = _RE_CLOSED_FENCE.sub("", output_text)
    prose_only = re.sub(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n.*$", "", prose_only, flags=re.DOTALL)
    prose_no_borders = _RE_BORDER_RUN.sub(" ", prose_only)
    non_ws = re.sub(r"\s+", "", prose_no_borders)
    jp_chars = len(_RE_JP_SCRIPT.findall(non_ws))
    jp_ratio = jp_chars / max(1, len(non_ws))

    if len(output_text.strip()) < 45:
        flags.append("TOO_SHORT")
    if "\ufffd" in output_text:
        flags.append("UTF8_REPLACEMENT_CHAR")
    if has_real_repetition_loop(output_text):
        flags.append("REPETITION_LOOP")
    if jp_ratio < 0.30:
        flags.append(f"LOW_JP_RATIO({jp_ratio:.2f})")
    sc_hits = _RE_SC_LEAK.findall(prose_only)
    if len(sc_hits) >= 1:
        flags.append(f"SIMPLIFIED_CN_LEAK({''.join(sc_hits[:4])})")
    leak_hits = _RE_PLACEHOLDER_LEAK.findall(output_text)
    if leak_hits:
        flags.append(f"PLACEHOLDER_LEAK({','.join(leak_hits[:3])})")

    checks = task.get("checks", [])
    if "keigo" in checks:
        if not any(
            w in output_text
            for w in ("お世話になっております", "申し上げます", "いただけますでしょうか", "申し訳", "恐れ入りますが", "何卒", "よろしく")
        ):
            flags.append("MISSING_KEIGO_MARKERS")
    if "schedule_change" in checks:
        if not ("水曜" in output_text and ("変更" in output_text or "調整" in output_text or "延期" in output_text)):
            flags.append("MISSING_SCHEDULE_CHANGE")
    if "three_points" in checks:
        if len(re.findall(r"(?:^|\n)\s*(?:[1-3１-３①②③][\.．、\s\)]|[-*•]|###)", output_text)) < 2:
            flags.append("MISSING_STRUCTURED_POINTS")
    if "meiji_terms" in checks:
        if not any(w in output_text for w in ("中央集権", "藩", "県", "近代化", "明治政府")):
            flags.append("MISSING_MEIJI_TERMS")
    if "summary_content" in checks:
        if not any(w in output_text for w in ("サポート", "アップデート", "更新", "終了", "最新")):
            flags.append("MISSING_SUMMARY_CONTENT")
    if "code_block_intact" in checks:
        code, _ = extract_python_code(output_text)
        if not code:
            flags.append("MISSING_CODE_BLOCK")
        else:
            try:
                compile(code, "<jp_code>", "exec")
            except SyntaxError:
                flags.append("BROKEN_CODE_SYNTAX")
    if "asyncio_terms" in checks:
        if "asyncio.sleep" not in output_text and "to_thread" not in output_text:
            flags.append("MISSING_ASYNCIO_ALT")
    if "gpu_bandwidth_terms" in checks:
        if not any(w in output_text for w in ("帯域", "メモリ", "KV", "バッチ")):
            flags.append("MISSING_GPU_BW_TERMS")
    if "git_reset_terms" in checks:
        if "--soft" not in output_text or "--hard" not in output_text:
            flags.append("MISSING_GIT_FLAGS")

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "jp_ratio": round(jp_ratio, 3),
        "char_len": len(output_text),
        "resolved_lang_mode": resolved_lang_mode,
        "expected_auto_mode": task.get("expected_auto_mode"),
    }


def grade_task(task: dict[str, Any], output_text: str, english_text: str, resolved_lang_mode: str) -> dict[str, Any]:
    suite = task["suite"]
    if suite in ("math", "logic"):
        return grade_math_or_logic(task, output_text, english_text)
    if suite == "code":
        return grade_code(task, output_text, english_text)
    if suite == "jp":
        return grade_jp_quality_v5(task, output_text, resolved_lang_mode)
    raise ValueError(f"Unknown suite: {suite}")


# =============================================================================
# SELF-TEST (VERIFY ALL 36 TASKS, UNCLIPPED BUDGETS & FIXED SUITE D REGEX)
# =============================================================================

def run_self_test() -> None:
    print(f"[self-test] Verifying {len(ALL_TASKS)} unclipped tasks...")
    counts: dict[str, int] = {}
    for t in ALL_TASKS:
        counts[t["suite"]] = counts.get(t["suite"], 0) + 1
        assert t["max_new_tokens"] == SUITE_MAX_TOKENS[t["suite"]], t["id"]
    assert counts == {"math": 12, "code": 10, "logic": 8, "jp": 6}, counts

    # Verify 12 Anchors = exactly 3 per suite
    anchor_counts: dict[str, int] = {}
    for tid in ANCHOR_IDS:
        assert tid in TASKS_BY_ID
        s = TASKS_BY_ID[tid]["suite"]
        anchor_counts[s] = anchor_counts.get(s, 0) + 1
    assert len(ANCHOR_IDS) == 12 and anchor_counts == {"math": 3, "code": 3, "logic": 3, "jp": 3}, anchor_counts
    assert len(SUB1GB_IDS) == 6 and all(tid in TASKS_BY_ID for tid in SUB1GB_IDS)

    # Verify Suite D clean box/table is NOT flagged, while real loops / leaks / CN / \ufffd ARE flagged
    clean_box_jp = (
        "Pythonのasyncioではイベントループがシングルスレッドで動作するため、time.sleep(5)を直接呼ぶと全タスクが停止します。\n"
        "代わりに非ブロッキングのasyncio.sleep(5)やasyncio.to_threadを使うのが正しい方法です。\n"
        "┌──────────────────────────────────────────────┐\n"
        "│  Event Loop (Single Thread)                  │\n"
        "├──────────────────────┬───────────────────────┤\n"
        "│  asyncio.sleep(5)    │  非ブロッキング待機    │\n"
        "└──────────────────────┴───────────────────────┘\n"
        "| 項目 | 内容 | 推奨 |\n"
        "|------|------|------|\n"
        "| sleep | time.sleep(5) | 不可 |\n"
        "| alt | asyncio.sleep(5) | 推奨 |\n\n"
        "```python\nimport asyncio\nasync def main():\n    await asyncio.sleep(5)\n```\n"
    )
    assert not has_real_repetition_loop(clean_box_jp), "Clean ASCII box/table false-positived!"
    jp04_res = grade_jp_quality_v5(TASKS_BY_ID["jp_04_en2ja_async_python"], clean_box_jp, "en2ja")
    assert jp04_res["passed"], f"Clean jp_04 sample should pass: {jp04_res}"

    real_loop = "これは無限ループのテストです。" * 8
    assert has_real_repetition_loop(real_loop), "Real JP repetition loop was NOT caught!"

    leak_sample = clean_box_jp + "\n注意点: `git reset --hard`対T1 `git reset --soft` の違い。"
    leak_res = grade_jp_quality_v5(TASKS_BY_ID["jp_06_en2ja_negation_git"], leak_sample, "en2ja")
    assert not leak_res["passed"] and any("PLACEHOLDER_LEAK" in f for f in leak_res["flags"]), leak_res

    cn_sample = clean_box_jp + "\n这样すると問題が発生します。"
    cn_res = grade_jp_quality_v5(TASKS_BY_ID["jp_04_en2ja_async_python"], cn_sample, "en2ja")
    assert not cn_res["passed"] and any("SIMPLIFIED_CN_LEAK" in f for f in cn_res["flags"]), cn_res

    bad_utf8 = clean_box_jp + "\n壊れた文字: \ufffd"
    u_res = grade_jp_quality_v5(TASKS_BY_ID["jp_04_en2ja_async_python"], bad_utf8, "en2ja")
    assert not u_res["passed"] and "UTF8_REPLACEMENT_CHAR" in u_res["flags"], u_res

    # Verify all 10 reference Python solutions pass isolated subprocess tests
    for t in ALL_TASKS:
        if t["suite"] == "code":
            fenced = f"こちらが実装です。\n```python\n{t['reference_code'].strip()}\n```\n"
            res = grade_code(t, fenced, fenced)
            assert res["passed"], f"Reference failed for {t['id']}: {res}"
        elif t["suite"] in ("math", "logic"):
            fake = f"Steps...\n`ANSWER: {t['ground_truth']}`"
            res = grade_math_or_logic(t, fake, fake)
            assert res["passed"], f"Grader failed for {t['id']}: {res}"

    print("[self-test] ALL 36 tasks, 3/suite Anchors, fixed Suite D regex, leak/CN/UTF-8 checks & 10/10 code harnesses PASSED!")


# =============================================================================
# COMPACT RECORDING & SUMMARY
# =============================================================================

def compact_turn_record(task: dict[str, Any], res: dict[str, Any], grade: dict[str, Any]) -> dict[str, Any]:
    g = res["generation"]
    tr = res["translation"]
    n_passes = max(1, g["timing"].get("forward_passes", 1))
    n_ver = max(1, g.get("n_verify_passes", n_passes))
    cache = g["cache"]
    timing = g["timing"]
    guard = g.get("guard") or {}
    truncated = bool(g["n_generated"] >= task["max_new_tokens"])

    per_pass_ms = {
        "pass_ms": round(g["decode_s"] * 1000.0 / n_ver, 2),
        "ssd_ms": round(cache["ssd_time_s"] * 1000.0 / n_passes, 2),
        "gemm_ms": round(cache["gemm_time_s"] * 1000.0 / n_passes, 2),
        "decomp_ms": round(cache["decomp_time_s"] * 1000.0 / n_passes, 2),
        "transfer_ms": round(cache["transfer_time_s"] * 1000.0 / n_passes, 2),
        "gpu_attn_ms": round(timing["gpu_attn_s"] * 1000.0 / n_passes, 2),
        "mtp_draft_ms": round(timing.get("mtp_draft_s", 0.0) * 1000.0 / n_passes, 2),
        "ple_io_ms": round(timing["ple_io_s"] * 1000.0 / n_passes, 2),
    }
    return {
        "task_id": task["id"],
        "suite": task["suite"],
        "lang": task["lang"],
        "max_new_tokens": task["max_new_tokens"],
        "resolved_lang_mode": res["resolved_lang_mode"],
        "prompt_len": g["prompt_len"],
        "n_generated": g["n_generated"],
        "truncated": truncated,
        "eff_ja_tokens": res["eff_ja_tokens"],
        "prefill_s": g["prefill_s"],
        "decode_s": g["decode_s"],
        "ttft_s": res["ttft_s"],
        "eng_decode_tok_s": g["decode_tok_s"],
        "eff_jp_tok_s": res["eff_jp_tok_s"],
        "mean_tau": g["mean_tau"],
        "n_verify_passes": g.get("n_verify_passes", 0),
        "pld_triggers": g.get("pld_triggers", 0),
        "mtp_triggers": g.get("mtp_triggers", 0),
        "logit_margin": g.get("logit_margin"),
        "degradation": res.get("degradation"),
        "guard": guard,
        "vram": g["vram"],
        "cache": cache,
        "per_pass_ms": per_pass_ms,
        "translation_stats": (
            {k: v for k, v in tr.items() if k != "translated_text"} if tr is not None else None
        ),
        "grade": grade,
        "english_text": res["english_text"],
        "output_text": res["output_text"],
        "footer": res["footer"],
    }


def summarize_preset(per_task: dict[str, dict[str, Any]]) -> dict[str, Any]:
    vals = list(per_task.values())
    if not vals:
        return {}
    by_suite: dict[str, list[dict[str, Any]]] = {"math": [], "code": [], "logic": [], "jp": []}
    for v in vals:
        by_suite[v["suite"]].append(v)

    def _acc(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"passed": 0, "total": 0, "pct": None}
        p = sum(1 for x in items if x["grade"]["passed"])
        return {"passed": p, "total": len(items), "pct": round(100.0 * p / len(items), 1)}

    def _completed_acc(items: list[dict[str, Any]]) -> dict[str, Any]:
        comp = [x for x in items if not x.get("truncated", False)]
        if not comp:
            return {"passed": 0, "total": 0, "pct": None, "truncated": len(items)}
        p = sum(1 for x in comp if x["grade"]["passed"])
        return {
            "passed": p,
            "total": len(comp),
            "pct": round(100.0 * p / len(comp), 1),
            "truncated": len(items) - len(comp),
        }

    eff_speeds = [v["eff_jp_tok_s"] for v in vals]
    eng_speeds = [v["eng_decode_tok_s"] for v in vals]
    pass_ms = [v["per_pass_ms"]["pass_ms"] for v in vals]
    taus = [v["mean_tau"] for v in vals]
    covs = [v["cache"].get("mean_token_cov", 1.0) for v in vals]
    margins = [v["logit_margin"]["mean"] for v in vals if v.get("logit_margin")]
    low_m1 = [v["logit_margin"]["low_lt_1_rate"] for v in vals if v.get("logit_margin")]
    low_m15 = [v["logit_margin"]["low_lt_1_5_rate"] for v in vals if v.get("logit_margin")]

    guard_engaged_passes = sum(int((v.get("guard") or {}).get("engaged_passes", 0)) for v in vals)
    guard_total_passes = sum(int((v.get("guard") or {}).get("total_passes", 0)) for v in vals)
    guard_tasks_triggered = sum(1 for v in vals if int((v.get("guard") or {}).get("engaged_passes", 0)) > 0)

    tier_counts: dict[str, int] = {}
    for v in vals:
        tier = (v.get("degradation") or {}).get("tier", "UNKNOWN")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    return {
        "n_tasks": len(vals),
        "n_truncated": sum(1 for v in vals if v.get("truncated", False)),
        "accuracy": {
            "overall": _acc(vals),
            "math": _acc(by_suite["math"]),
            "code_pass_at_1": _acc(by_suite["code"]),
            "logic": _acc(by_suite["logic"]),
            "jp": _acc(by_suite["jp"]),
        },
        "completed_accuracy": {
            "overall": _completed_acc(vals),
            "math": _completed_acc(by_suite["math"]),
            "code_pass_at_1": _completed_acc(by_suite["code"]),
            "logic": _completed_acc(by_suite["logic"]),
            "jp": _completed_acc(by_suite["jp"]),
        },
        "guard": {
            "tasks_triggered": guard_tasks_triggered,
            "task_trigger_rate_pct": round(100.0 * guard_tasks_triggered / len(vals), 1),
            "engaged_passes": guard_engaged_passes,
            "total_passes": guard_total_passes,
            "pass_trigger_rate_pct": round(100.0 * guard_engaged_passes / max(1, guard_total_passes), 1)
            if guard_total_passes > 0
            else 0.0,
        },
        "degradation_tiers": tier_counts,
        "speed": {
            "mean_eng_tok_s": round(float(np.mean(eng_speeds)), 2),
            "median_eng_tok_s": round(float(np.median(eng_speeds)), 2),
            "mean_eff_jp_tok_s": round(float(np.mean(eff_speeds)), 2),
            "median_eff_jp_tok_s": round(float(np.median(eff_speeds)), 2),
            "p90_eff_jp_tok_s": round(float(np.percentile(eff_speeds, 90)), 2),
            "max_eff_jp_tok_s": round(float(np.max(eff_speeds)), 2),
            "mean_ttft_s": round(float(np.mean([v["ttft_s"] for v in vals])), 3),
            "mean_tau": round(float(np.mean(taus)), 2),
            "mean_pass_ms": round(float(np.mean(pass_ms)), 1),
            "median_pass_ms": round(float(np.median(pass_ms)), 1),
            "mean_l1_hit_rate": round(float(np.mean([v["cache"].get("gpu_l1_hit_rate", 0.0) for v in vals])), 4),
            "mean_t1_hit_rate": round(float(np.mean([v["cache"]["tier1_hit_rate"] for v in vals])), 4),
            "mean_ram_hit_rate": round(float(np.mean([v["cache"]["ram_hit_rate"] for v in vals])), 4),
            "mean_token_cov": round(float(np.mean(covs)), 4),
            "mean_drop_rate": round(1.0 - float(np.mean(covs)), 4),
            "mean_logit_margin": round(float(np.mean(margins)), 3) if margins else None,
            "mean_low_margin_lt1": round(float(np.mean(low_m1)), 4) if low_m1 else None,
            "mean_low_margin_lt1_5": round(float(np.mean(low_m15)), 4) if low_m15 else None,
        },
        "memory": {
            "peak_torch_alloc_mib": round(max(v["vram"]["torch_max_alloc_mib"] for v in vals), 1),
            "peak_smi_delta_mib": round(max((v["vram"].get("nvidia_smi_delta_mib") or 0.0) for v in vals), 1),
            "peak_smi_total_mib": round(max((v["vram"].get("nvidia_smi_total_mib") or 0.0) for v in vals), 1),
            "peak_rss_gib": round(max(v["vram"]["process_rss_gib"] for v in vals), 3),
        },
    }


def run_preset_eval(
    preset_name: str,
    task_ids: list[str],
    results: dict[str, Any],
    out_path: Path,
    translator: Any,
    pack_dir: str,
    ram_budget_gb: float | None,
    warmup_profile: str = "general",
    idle_heal_s: float = 0.50,
    resume: bool = True,
) -> None:
    import torch
    from src.cli import parse_tree_k, resolve_preset, run_single_turn
    from src.engine import Qwen4HybridEngine
    from src.spec_verifier import Qwen4MTPDrafter, SpeculativeVerifier

    resolved_name, cfg, hw = resolve_preset(preset_name)
    if ram_budget_gb is not None:
        cfg["ram_budget_gb"] = ram_budget_gb

    p_bucket = results.setdefault("presets", {}).setdefault(
        preset_name,
        {
            "preset_config": cfg,
            "host_hw": hw,
            "warmup_profile": warmup_profile,
            "warmup_stats": None,
            "host_load_before": snapshot_host_load(),
            "tasks": {},
            "summary": {},
        },
    )
    existing_tasks: dict[str, Any] = p_bucket["tasks"]
    pending_ids = [tid for tid in task_ids if not (resume and tid in existing_tasks)]
    if not pending_ids:
        print(f"\n[eval] Preset `{preset_name}` already complete ({len(existing_tasks)} tasks). Updating summary.", flush=True)
        p_bucket["summary"] = summarize_preset(existing_tasks)
        save_json(out_path, results)
        return

    print("\n" + "=" * 96, flush=True)
    print(
        f"[eval] PRESET `{preset_name}` ({len(pending_ids)}/{len(task_ids)} tasks) | warmup={warmup_profile} | "
        f"vram={cfg['vram_mode']} m={cfg['neuron_top_m']} cov={cfg['ssd_skip_cov']} "
        f"zs={cfg['zero_stall_decode']}({cfg['zero_stall_floor']}) "
        f"nuc={cfg['nucleus_p']}({cfg['min_k']}..{cfg['max_k']}) "
        f"coal=({cfg['batch_coalesce_cov']}/{cfg['batch_coalesce_root_cov']}) lang={cfg['lang_mode']}",
        flush=True,
    )
    print("=" * 96, flush=True)

    need_translator = cfg["lang_mode"] in ("auto", "en2ja")
    tr_use = translator if need_translator else None
    tree_k = parse_tree_k(cfg["tree_k"])

    eng = Qwen4HybridEngine(
        pack_dir=pack_dir,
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
        use_cuda_graphs=True,
        gpu_l1_slots=cfg["gpu_l1_slots"],
        include_mtp_ram=True,
        reserve_translator_gb=0.15 if tr_use is not None else 0.0,
    )
    mtp = Qwen4MTPDrafter(
        eng,
        mtp_top_k=cfg["mtp_top_k"],
        use_shortlist=True,
        gpu_mtp_slots=cfg["gpu_mtp_slots"],
        use_cuda_graphs=True,
    )
    ver = SpeculativeVerifier(eng, mtp, enable_pld=True, pld_min_n=4, pld_max_draft=24)

    p_bucket["runtime_tiers"] = {
        "gpu_l1_slots": eng.gpu_l1.slots_per_layer if eng.gpu_l1 else 0,
        "gpu_mtp_slots": mtp.gpu_mtp_slots,
        "tier1_cap": eng.expert_cache.tier1_cap,
        "tier1_per_layer": eng.expert_cache.tier1_per_layer,
        "tier2_cap": eng.expert_cache.tier2_cap,
    }

    try:
        # Optional Constellation pre-warmer (explicitly recorded!)
        if warmup_profile and warmup_profile.lower() not in ("off", "none"):
            print(f"[eval:{preset_name}] Constellation pre-warm: profile='{warmup_profile}'...", flush=True)
            w_stats = eng.warmup_constellation(profile=warmup_profile)
            p_bucket["warmup_stats"] = w_stats
            print(
                f"[eval:{preset_name}] Warmed {w_stats['stars_loaded']:,} stars + "
                f"{w_stats.get('gpu_l1_loaded', 0)} GPU L1 in {w_stats['total_elapsed_s']:.2f}s "
                f"({w_stats['throughput_mb_s']:,.0f} MB/s)",
                flush=True,
            )

        # 1-turn brief CUDA graph warm-up (32 tokens)
        print(f"[eval:{preset_name}] Running 1-turn CUDA Graph warm-up (32 tokens)...", flush=True)
        _ = run_single_turn(
            eng,
            ver,
            tr_use,
            WARMUP_PROMPT,
            lang_mode=cfg["lang_mode"],
            spec_mode=cfg["spec_mode"],
            tree_k=tree_k,
            max_new_tokens=32,
            stream_stdout=False,
        )
        time.sleep(idle_heal_s)

        for idx, tid in enumerate(pending_ids, 1):
            task = TASKS_BY_ID[tid]
            res = run_single_turn(
                eng,
                ver,
                tr_use,
                task["prompt"],
                lang_mode=cfg["lang_mode"],
                spec_mode=cfg["spec_mode"],
                tree_k=tree_k,
                max_new_tokens=task["max_new_tokens"],
                stream_stdout=False,
            )
            grade = grade_task(task, res["output_text"], res["english_text"], res["resolved_lang_mode"])
            rec = compact_turn_record(task, res, grade)
            existing_tasks[tid] = rec
            p_bucket["summary"] = summarize_preset(existing_tasks)
            save_json(out_path, results)

            status = "PASS" if grade["passed"] else "FAIL"
            pp = rec["per_pass_ms"]
            c = rec["cache"]
            lm = rec.get("logit_margin") or {}
            g_stat = rec.get("guard") or {}
            g_str = (
                f" g={g_stat['engaged_passes']}/{g_stat['total_passes']}"
                if g_stat.get("total_passes", 0) > 0 and g_stat.get("enabled", False)
                else ""
            )
            extra = ""
            if not grade["passed"]:
                if task["suite"] in ("math", "logic"):
                    extra = f" [got={grade['extracted_answer']!r} gt={grade['ground_truth']!r} en_ok={grade['english_passed']}]"
                elif task["suite"] == "code":
                    first_err = (grade.get("error") or "").splitlines()[-1] if grade.get("error") else ""
                    extra = f" [err={first_err[:70]}]"
                else:
                    extra = f" [flags={grade.get('flags')}]"
            smi_d = rec["vram"].get("nvidia_smi_delta_mib")
            smi_str = f" smi+{smi_d:.0f}" if smi_d is not None else ""
            print(
                f"  [{idx:02d}/{len(pending_ids):02d}] {tid:24s} | {status:4s} | "
                f"{rec['eff_jp_tok_s']:5.1f} jp/s (eng {rec['eng_decode_tok_s']:5.1f}, "
                f"tau={rec['mean_tau']:4.2f}, pass={pp['pass_ms']:5.1f}ms) | "
                f"L1={c.get('gpu_l1_hit_rate', 0)*100:4.1f}% T1={c['tier1_hit_rate']*100:4.1f}% "
                f"cov={c.get('mean_token_cov', 1.0):.3f} m={lm.get('mean', 0):.2f}{g_str}{smi_str} | "
                f"tok={rec['n_generated']}/{task['max_new_tokens']}{extra}",
                flush=True,
            )
            if idle_heal_s > 0:
                time.sleep(idle_heal_s)

        p_bucket["host_load_after"] = snapshot_host_load()
        summ = p_bucket["summary"]
        acc = summ["accuracy"]
        cacc = summ["completed_accuracy"]
        spd = summ["speed"]
        mem = summ["memory"]
        grd = summ["guard"]
        print(
            f"\n[eval:{preset_name}] DONE | Strict {acc['overall']['passed']}/{acc['overall']['total']} ({acc['overall']['pct']}%) | "
            f"Completed {cacc['overall']['passed']}/{cacc['overall']['total']} ({cacc['overall']['pct']}%, trunc={summ['n_truncated']}) | "
            f"Math {acc['math']['passed']}/{acc['math']['total']} | Code {acc['code_pass_at_1']['passed']}/{acc['code_pass_at_1']['total']} | "
            f"Logic {acc['logic']['passed']}/{acc['logic']['total']} | JP {acc['jp']['passed']}/{acc['jp']['total']} | "
            f"Mean {spd['mean_eff_jp_tok_s']:.2f} eff jp/s (eng {spd['mean_eng_tok_s']:.2f}, max {spd['max_eff_jp_tok_s']:.2f}) | "
            f"Guard {grd['engaged_passes']}/{grd['total_passes']} ({grd['pass_trigger_rate_pct']}%) | "
            f"VRAM {mem['peak_torch_alloc_mib']:.0f} MiB (smi +{mem['peak_smi_delta_mib']:.0f} MiB) | RSS {mem['peak_rss_gib']:.2f} GiB",
            flush=True,
        )
        save_json(out_path, results)
    finally:
        if mtp is not None:
            mtp.close()
        del ver, mtp
        eng.close()
        del eng
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="ConsteLLMation Unclipped 36-Task Intelligence x Speed Benchmark")
    parser.add_argument("--self-test", action="store_true", help="Verify graders, regex fixes & unit tests without loading GPU model")
    parser.add_argument(
        "--presets",
        type=str,
        default="balanced,turbo50,lossless,sub1gb",
        help="Comma-separated presets to run (balanced,turbo50,lossless,sub1gb)",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="default",
        help="default (36 balanced/turbo50, 12 Anchors + failures lossless, 6 sub1gb) | all | anchor | sub1gb | comma-separated IDs",
    )
    parser.add_argument(
        "--warmup",
        type=str,
        default="general",
        choices=["off", "general", "code", "math", "jp", "last"],
        help="Constellation warm-up profile before each preset (default: general)",
    )
    parser.add_argument("--output", type=str, default=str(ROOT_DIR / "reports" / "constellmation_benchmark.json"))
    parser.add_argument("--pack-dir", type=str, default=r"D:\Models\Qwen4-35B-A3B-packed")
    parser.add_argument("--ram-budget-gb", type=float, default=None)
    parser.add_argument("--idle-heal-s", type=float, default=0.50)
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing results instead of resuming")
    parser.add_argument(
        "--regrade-json",
        action="store_true",
        help="Re-run deterministic graders (and privacy sanitization) on existing output JSON without re-generating",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.regrade_json:
        out_path = Path(args.output)
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)

        # Privacy-sanitize any legacy snapshot fields (remove unrelated local process names/PIDs)
        def _clean_snap(s: Any) -> None:
            if isinstance(s, dict) and "heavy_external_procs" in s:
                procs = s.pop("heavy_external_procs") or []
                s["external_heavy_proc_count"] = len(procs)
                s["external_heavy_rss_mib"] = round(sum(float(p.get("rss_mib", 0.0)) for p in procs), 1)

        meta = results.get("meta", {})
        _clean_snap(meta.get("host_load_start"))
        _clean_snap(meta.get("host_load_end"))
        for pname, p_bucket in results.get("presets", {}).items():
            _clean_snap(p_bucket.get("host_load_before"))
            _clean_snap(p_bucket.get("host_load_after"))
            tasks_map = p_bucket.get("tasks", {})
            for tid, rec in tasks_map.items():
                task = TASKS_BY_ID[tid]
                rec["grade"] = grade_task(task, rec["output_text"], rec["english_text"], rec["resolved_lang_mode"])
            p_bucket["summary"] = summarize_preset(tasks_map)
            summ = p_bucket["summary"]
            acc = summ["accuracy"]
            cacc = summ["completed_accuracy"]
            print(
                f"[regrade:{pname}] Strict {acc['overall']['passed']}/{acc['overall']['total']} ({acc['overall']['pct']}%) | "
                f"Completed {cacc['overall']['passed']}/{cacc['overall']['total']} ({cacc['overall']['pct']}%, trunc={summ['n_truncated']}) | "
                f"Math {acc['math']['passed']}/{acc['math']['total']} | Code {acc['code_pass_at_1']['passed']}/{acc['code_pass_at_1']['total']} | "
                f"Logic {acc['logic']['passed']}/{acc['logic']['total']} | JP {acc['jp']['passed']}/{acc['jp']['total']}"
            )
        save_json(out_path, results)
        print(f"[regrade] Saved sanitized & re-graded results -> {out_path}")
        return

    from src.translator import CPUTranslatorBackend

    out_path = Path(args.output)
    if not args.no_resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"[eval] Resuming from existing {out_path}", flush=True)
    else:
        results = {
            "meta": {
                "suite_version": "constellmation_unclipped_36tasks_v5",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "model_dir": r"D:\Models\Qwen4-35B-A3B",
                "pack_dir": args.pack_dir,
                "warmup_profile": args.warmup,
                "suite_max_tokens": dict(SUITE_MAX_TOKENS),
                "anchor_ids": list(ANCHOR_IDS),
                "sub1gb_ids": list(SUB1GB_IDS),
                "task_catalog": [
                    {
                        "id": t["id"],
                        "suite": t["suite"],
                        "lang": t["lang"],
                        "max_new_tokens": t["max_new_tokens"],
                        "auto_lang_mode": resolve_lang_mode(t["prompt"], "auto"),
                    }
                    for t in ALL_TASKS
                ],
                "host_load_start": snapshot_host_load(),
            },
            "presets": {},
        }
        save_json(out_path, results)

    print("[eval] Host load snapshot:", json.dumps(results["meta"]["host_load_start"], indent=2), flush=True)

    translator = CPUTranslatorBackend(intra_threads=2)
    print(f"[eval] Loaded CPU translator: {translator.model_name} (0 MiB GPU VRAM)", flush=True)

    preset_list = [p.strip().lower() for p in args.presets.split(",") if p.strip()]
    t0 = time.perf_counter()

    for preset in preset_list:
        if args.tasks == "default":
            if preset in ("balanced", "turbo50"):
                tids = [t["id"] for t in ALL_TASKS]
            elif preset == "lossless":
                tids = list(ANCHOR_IDS)
                for src_p in ("balanced", "turbo50"):
                    p_tasks = results.get("presets", {}).get(src_p, {}).get("tasks", {})
                    for tid, rec in p_tasks.items():
                        if not rec["grade"]["passed"] and tid not in tids:
                            tids.append(tid)
                print(
                    f"[eval:lossless] Selected {len(tids)} tasks: 12 Anchors (3/suite) + "
                    f"{len(tids) - len(ANCHOR_IDS)} failure-parity tasks: {tids[len(ANCHOR_IDS):]}",
                    flush=True,
                )
            elif preset == "sub1gb":
                tids = list(SUB1GB_IDS)
            else:
                tids = [t["id"] for t in ALL_TASKS]
        elif args.tasks == "all":
            tids = [t["id"] for t in ALL_TASKS]
        elif args.tasks == "anchor":
            tids = list(ANCHOR_IDS)
        elif args.tasks == "sub1gb":
            tids = list(SUB1GB_IDS)
        else:
            tids = [x.strip() for x in args.tasks.split(",") if x.strip()]

        run_preset_eval(
            preset_name=preset,
            task_ids=tids,
            results=results,
            out_path=out_path,
            translator=translator,
            pack_dir=args.pack_dir,
            ram_budget_gb=args.ram_budget_gb,
            warmup_profile=args.warmup,
            idle_heal_s=args.idle_heal_s,
            resume=(not args.no_resume),
        )

    results["meta"]["host_load_end"] = snapshot_host_load()
    results["meta"]["total_wall_s"] = round(time.perf_counter() - t0, 2)
    save_json(out_path, results)
    print(f"\n[eval] ALL PRESETS COMPLETE in {results['meta']['total_wall_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
