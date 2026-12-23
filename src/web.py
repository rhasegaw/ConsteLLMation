"""Minimal, Authentic Big Dipper Local Web UI Server for ConsteLLMation.

100% pure Python stdlib (`http.server.ThreadingHTTPServer` + SSE streaming):
  - ZERO extra pip dependencies
  - ZERO extra GPU VRAM (0 MiB overhead over the CLI engine)
  - Localhost-only (`127.0.0.1:7860` default)

Endpoints:
  GET  /              - Self-contained offline-capable HTML/CSS/JS UI
  GET  /api/status    - Live engine, cache, guard, VRAM/RAM & configuration state
  POST /api/configure - Switch preset / language mode / max_new_tokens live
  POST /api/warmup    - Stream Constellation SSD -> Tier-1 + GPU L1 warm-up progress (SSE)
  POST /api/chat      - Stream tokens & per-turn zero-overhead telemetry (SSE)
  POST /api/reset     - Clear chat history while preserving warm constellation cache

Launch via:
  python -m src.web
  python -m src.cli serve
  constellmation serve
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import src as _constellmation_pkg  # noqa: F401 - installs clean third-party warning filters early

from src.cli import (
    IncrementalTokenDecoder,
    apply_live_preset,
    apply_preset_overrides,
    classify_degradation_tier,
    compute_degradation_telemetry,
    parse_tree_k,
)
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

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

PRESETS_META: list[dict[str, str]] = [
    {
        "id": "balanced",
        "label": "Balanced — Recommended (Fast & accurate)",
        "description": "Recommended daily driver: full Top-8 exact-512 neurons with safe cov=0.75 (~5x faster than lossless).",
    },
    {
        "id": "turbo50",
        "label": "Turbo — Max speed (2-stage auto-guard)",
        "description": "Max speed with zero-stall async decode + Two-Stage Auto-Guard (Stage 1 Soft keeps zero-stall; Stage 2 Hard prevents collapse).",
    },
    {
        "id": "lossless",
        "label": "Lossless — 100% bit-exact BF16",
        "description": "100% bit-exact raw BF16 greedy output (cov=1.0, Full Top-8, KL=0.00, 0.0% degradation).",
    },
    {
        "id": "sub1gb",
        "label": "Sub-1GB VRAM — <1 GB GPU mode",
        "description": "Strict <1,024 MiB VRAM layer-streaming mode for tight GPUs (requires startup in sub1gb for VRAM mode).",
    },
    {
        "id": "auto",
        "label": "Auto — Match this PC",
        "description": "Matches host RAM/VRAM automatically (balanced on 8 GB / 32 GB, lossless on >=56 GB RAM, sub1gb on <6.5 GB VRAM).",
    },
]


def _sse_pack(event: str, payload: dict[str, Any]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n".encode("utf-8")


class WebEngineController:
    """Thread-safe controller bridging HTTP/SSE handlers to ConsteLLMation's raw-BF16 engine."""

    def __init__(
        self,
        engine: Qwen4HybridEngine,
        verifier: SpeculativeVerifier,
        mtp: Qwen4MTPDrafter | None,
        translator_backend: CPUTranslatorBackend | None,
        requested_preset: str,
        resolved_preset: str,
        cfg: dict[str, Any],
        hw: dict[str, float],
        max_new_tokens: int = 1024,
        translator_dir: str | None = None,
        warmup_profile: str = "off",
    ):
        self.engine = engine
        self.verifier = verifier
        self.mtp = mtp
        self.translator_backend = translator_backend
        self.requested_preset = requested_preset
        self.resolved_preset = resolved_preset
        self.cfg = dict(cfg)
        self.hw = dict(hw)
        self.max_new_tokens = int(max_new_tokens)
        self.translator_dir = translator_dir
        self.warmup_profile = warmup_profile
        self.tree_k = parse_tree_k(cfg["tree_k"])

        self._lock = threading.Lock()
        self.state: str = "idle"  # idle | warming | streaming
        self.history: list[dict[str, str]] = []
        self.session_turns: list[dict[str, Any]] = []
        self.last_degradation: dict[str, Any] | None = None
        self.last_warmup: dict[str, Any] | None = None

    def _is_exact_config(self) -> bool:
        e = self.engine
        return bool(
            e.ssd_skip_cov >= 1.0 - 1e-6
            and not e.zero_stall_decode
            and e.nucleus_p >= 1.0 - 1e-6
            and e.min_k >= 8
            and e.max_k >= 8
            and e.batch_coalesce_cov >= 1.0 - 1e-6
            and e.batch_coalesce_root_cov >= 1.0 - 1e-6
            and e.neuron_top_m >= 512
        )

    def _ensure_translator(self) -> CPUTranslatorBackend | None:
        if self.translator_backend is not None:
            return self.translator_backend
        try:
            self.translator_backend = CPUTranslatorBackend(model_dir=self.translator_dir, intra_threads=2)
        except FileNotFoundError:
            self.translator_backend = None
        return self.translator_backend

    def get_status(self) -> dict[str, Any]:
        e = self.engine
        c = e.expert_cache.get_stats()
        v = e.get_vram_telemetry()
        g = e.get_guard_stats()
        l1_slots = e.gpu_l1.total_slots if e.gpu_l1 is not None else 0
        l1_filled = (
            sum(1 for row in e.gpu_l1.l1_eids_cpu for eid in row if eid >= 0)
            if e.gpu_l1 is not None
            else 0
        )
        return {
            "name": "ConsteLLMation",
            "version": "0.5.2",
            "model": "Qwen4-35B-A3B (Raw BF16 · Zero Quantization)",
            "state": self.state,
            "preset": {
                "requested": self.requested_preset,
                "resolved": self.resolved_preset,
                "vram_mode": e.vram_mode,
                "is_exact": self._is_exact_config(),
            },
            "config": {
                "lang_mode": self.cfg["lang_mode"],
                "max_new_tokens": self.max_new_tokens,
                "spec_mode": self.cfg["spec_mode"],
                "tree_k": str(self.tree_k),
                "ssd_skip_cov": round(float(e.ssd_skip_cov), 3),
                "zero_stall_decode": bool(e.zero_stall_decode),
                "zero_stall_floor": round(float(e.zero_stall_floor), 3),
                "nucleus_p": round(float(e.nucleus_p), 3),
                "min_k": int(e.min_k),
                "max_k": int(e.max_k),
                "neuron_top_m": int(e.neuron_top_m),
                "warmup_profile": self.warmup_profile,
            },
            "presets_meta": PRESETS_META,
            "hardware": self.hw,
            "cache": {
                "tier1_used": int(c["tier1_used"]),
                "tier1_cap": int(c["tier1_cap"]),
                "tier1_per_layer": int(c["tier1_per_layer"]),
                "tier2_used": int(c["tier2_used"]),
                "tier2_cap": int(c["tier2_cap"]),
                "gpu_l1_filled": int(l1_filled),
                "gpu_l1_slots": int(l1_slots),
            },
            "memory": {
                "torch_alloc_mib": v["torch_alloc_mib"],
                "torch_max_alloc_mib": v["torch_max_alloc_mib"],
                "nvidia_smi_delta_mib": v["nvidia_smi_delta_mib"],
                "nvidia_smi_total_mib": v["nvidia_smi_total_mib"],
                "process_rss_gib": v["process_rss_gib"],
            },
            "guard": g,
            "turns": len(self.history) // 2,
            "last_degradation": self.last_degradation,
            "last_warmup": self.last_warmup,
            "translator": {
                "loaded": self.translator_backend is not None,
                "model_name": self.translator_backend.model_name if self.translator_backend else None,
            },
        }

    def configure(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Engine is currently busy; wait for the active request to finish.")
        notes: list[str] = []
        try:
            preset = payload.get("preset")
            if preset is not None:
                p_str = str(preset).strip().lower()
                if p_str not in ("auto", "balanced", "turbo50", "lossless", "sub1gb"):
                    raise ValueError(f"Unknown preset: {preset!r}")
                resolved, new_cfg, note = apply_live_preset(self.engine, self.mtp, p_str, self.hw)
                self.requested_preset = p_str
                self.resolved_preset = resolved
                self.tree_k = parse_tree_k(new_cfg["tree_k"])
                # Preserve user's explicit lang_mode unless they didn't pass one and chose lossless
                prev_lang = self.cfg["lang_mode"]
                self.cfg.update(new_cfg)
                if "lang_mode" not in payload and p_str != "lossless":
                    self.cfg["lang_mode"] = prev_lang
                if note:
                    notes.append(note)

            lang_mode = payload.get("lang_mode")
            if lang_mode is not None:
                lm = normalize_lang_mode(str(lang_mode))
                self.cfg["lang_mode"] = lm
                # Lazy-load fugumt-en-ja ONLY when translation actually triggers (or forced en2ja)!
                if lm == "en2ja":
                    tr = self._ensure_translator()
                    if tr is None:
                        notes.append("CPU EN->JA translator not found; falling back to Direct (native) output.")

            max_tok = payload.get("max_new_tokens")
            if max_tok is not None:
                val = int(max_tok)
                if val < 16 or val > 4096:
                    raise ValueError("max_new_tokens must be between 16 and 4096.")
                self.max_new_tokens = val

            return {
                "ok": True,
                "note": " ".join(notes),
                "status": self.get_status(),
            }
        finally:
            self._lock.release()

    def reset(self) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Engine is currently busy; wait for the active request to finish.")
        try:
            self.history.clear()
            self.last_degradation = None
            return {"ok": True, "turns": 0, "status": self.get_status()}
        finally:
            self._lock.release()

    def warmup_stream(self, profile: str, max_stars: int | None, emit) -> None:
        prof = (profile or "general").strip().lower()
        if prof not in ("general", "code", "math", "jp", "last"):
            emit("error", {"error": f"Unknown warmup profile: {profile!r}"})
            return
        if not self._lock.acquire(blocking=False):
            emit("error", {"error": "Engine is currently busy; try again when idle."})
            return
        self.state = "warming"
        last_emit_t = 0.0
        try:
            emit("start", {"profile": prof})

            def _cb(done: int, total: int, elapsed: float) -> None:
                nonlocal last_emit_t
                now = time.perf_counter()
                if done >= total or (now - last_emit_t) >= 0.12:
                    last_emit_t = now
                    pct = round(100.0 * done / max(1, total), 1)
                    emit(
                        "progress",
                        {
                            "profile": prof,
                            "done": int(done),
                            "total": int(total),
                            "pct": pct,
                            "elapsed_s": round(float(elapsed), 2),
                        },
                    )

            stats = self.engine.warmup_constellation(
                profile=prof,
                max_stars=max_stars,
                progress_cb=_cb,
            )
            self.warmup_profile = prof
            self.last_warmup = stats
            self.state = "idle"
            emit("done", {"stats": stats, "status": self.get_status()})
        except Exception as exc:
            self.state = "idle"
            emit("error", {"error": str(exc)})
        finally:
            self.state = "idle"
            self._lock.release()

    def _build_input_ids(self, prompt: str, use_en2ja: bool):
        messages: list[dict[str, str]] = []
        if use_en2ja:
            messages.append({"role": "system", "content": EN2JA_SYSTEM_PROMPT})
        # Include recent prior turns (cap to last 6 messages = 3 turns for responsive prefill)
        if self.history:
            for m in self.history[-6:]:
                content = m["content"]
                if len(content) > 1200:
                    content = content[:1200] + "\n..."
                messages.append({"role": m["role"], "content": content})
        effective_prompt = (prompt + EN2JA_USER_SUFFIX) if use_en2ja else prompt
        messages.append({"role": "user", "content": effective_prompt})
        inp = self.engine.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            reasoning_effort="off",
        )
        return inp.input_ids

    def chat_stream(self, payload: dict[str, Any], emit) -> None:
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            emit("error", {"error": "Prompt cannot be empty."})
            return

        if not self._lock.acquire(blocking=False):
            emit("error", {"error": "Engine is currently busy; wait for the active turn to finish."})
            return

        self.state = "streaming"
        try:
            lang_req = str(payload.get("lang_mode") or self.cfg["lang_mode"]).strip().lower()
            max_tok = int(payload.get("max_new_tokens") or self.max_new_tokens)
            max_tok = max(16, min(4096, max_tok))

            resolved_lang = resolve_lang_mode(prompt, lang_req)
            if resolved_lang == "en2ja":
                self._ensure_translator()
            use_en2ja = resolved_lang == "en2ja" and self.translator_backend is not None

            is_exact = self._is_exact_config()
            emit(
                "start",
                {
                    "resolved_lang_mode": resolved_lang if use_en2ja else "native",
                    "preset": self.resolved_preset,
                    "is_exact": is_exact,
                    "max_new_tokens": max_tok,
                },
            )

            input_ids = self._build_input_ids(prompt, use_en2ja=use_en2ja)
            decoder = IncrementalTokenDecoder(self.engine.tokenizer)
            t_wall0 = time.perf_counter()
            first_out_s: float | None = None
            live_toks = 0
            live_t0: float | None = None
            live_last = 0.0

            def _emit_live_progress(batch_len: int) -> None:
                nonlocal live_toks, live_t0, live_last
                now = time.perf_counter()
                if live_t0 is None:
                    live_t0 = now
                    live_toks = batch_len
                    return
                live_toks += batch_len
                if now - live_last >= 0.35:
                    live_last = now
                    dt = max(1e-3, now - live_t0)
                    ec = self.engine.expert_cache
                    tok_cov = (ec.total_cov_sum / ec.total_cov_tokens) if ec.total_cov_tokens > 0 else 1.0
                    if self.engine.zero_stall_decode and ec.total_root_cov_tokens > 0:
                        root_cov = ec.total_root_cov_sum / ec.total_root_cov_tokens
                        cov = 0.65 * root_cov + 0.35 * tok_cov
                    else:
                        cov = tok_cov
                    drop_pct = 0.0 if is_exact else round(max(0.0, (1.0 - cov) * 100.0), 1)
                    tier = classify_degradation_tier(drop_pct, is_exact=is_exact)
                    g = self.engine.get_guard_stats()
                    emit(
                        "progress",
                        {
                            "tok_s": round(live_toks / dt, 1),
                            "tokens": int(live_toks),
                            "drop_pct": drop_pct,
                            "tier": tier,
                            "guard_active": bool(g.get("active", False)),
                            "is_exact": is_exact,
                        },
                    )

            if use_en2ja:
                assert self.translator_backend is not None
                out_q: queue.Queue[str | None] = queue.Queue()

                def _on_ja_chunk(chunk: str) -> None:
                    nonlocal first_out_s
                    if first_out_s is None:
                        first_out_s = time.perf_counter() - t_wall0
                    emit("token", {"text": chunk})

                tr_stream = StreamingEN2JATranslator(self.translator_backend, on_output=_on_ja_chunk)
                tr_stream.start()

                def _on_en_tokens(new_ids: list[int]) -> None:
                    delta = decoder.push(new_ids)
                    if delta:
                        tr_stream.feed(delta)
                    _emit_live_progress(len(new_ids))

                gen_res = self.verifier.generate(
                    input_ids,
                    max_new_tokens=max_tok,
                    spec_mode=self.cfg["spec_mode"],
                    tree_k=self.tree_k,
                    on_tokens=_on_en_tokens,
                )
                rem = decoder.flush()
                if rem:
                    tr_stream.feed(rem)
                tr_stats = tr_stream.finish()
                final_text = tr_stats["translated_text"]
                eff_ja_tokens = len(self.engine.tokenizer.encode(final_text, add_special_tokens=False))
                total_decode_plus_tail_s = gen_res["decode_s"] + tr_stats["translator_tail_wait_s"]
                eff_jp_tok_s = eff_ja_tokens / max(total_decode_plus_tail_s, 1e-6)
                ttft_s = first_out_s if first_out_s is not None else gen_res["ttft_s"]
                _ = out_q
            else:
                def _on_native_tokens(new_ids: list[int]) -> None:
                    nonlocal first_out_s
                    delta = decoder.push(new_ids)
                    if delta:
                        if first_out_s is None:
                            first_out_s = time.perf_counter() - t_wall0
                        emit("token", {"text": delta})
                    _emit_live_progress(len(new_ids))

                gen_res = self.verifier.generate(
                    input_ids,
                    max_new_tokens=max_tok,
                    spec_mode=self.cfg["spec_mode"],
                    tree_k=self.tree_k,
                    on_tokens=_on_native_tokens,
                )
                rem = decoder.flush()
                if rem:
                    emit("token", {"text": rem})
                tr_stats = None
                final_text = gen_res["generated_text"]
                eff_ja_tokens = gen_res["n_generated"]
                eff_jp_tok_s = gen_res["decode_tok_s"]
                ttft_s = first_out_s if first_out_s is not None else gen_res["ttft_s"]

            deg = compute_degradation_telemetry(self.engine, gen_res)
            vram = gen_res["vram"]
            cache = gen_res["cache"]
            guard = gen_res.get("guard") or {}

            self.last_degradation = deg
            self.history.append({"role": "user", "content": prompt})
            self.history.append({"role": "assistant", "content": final_text})

            telemetry = {
                "resolved_lang_mode": resolved_lang if use_en2ja else "native",
                "used_translation": bool(use_en2ja),
                "preset": self.resolved_preset,
                "tok_s": round(float(gen_res["decode_tok_s"]), 2),
                "eff_jp_tok_s": round(float(eff_jp_tok_s), 2),
                "eng_tok_s": round(float(gen_res["decode_tok_s"]), 2),
                "ttft_s": round(float(ttft_s), 2),
                "mean_tau": round(float(gen_res["mean_tau"]), 2),
                "n_generated": int(gen_res["n_generated"]),
                "eff_ja_tokens": int(eff_ja_tokens),
                "degradation": deg,
                "guard": guard,
                "vram": {
                    "torch_max_alloc_mib": vram["torch_max_alloc_mib"],
                    "nvidia_smi_delta_mib": vram.get("nvidia_smi_delta_mib"),
                    "nvidia_smi_total_mib": vram.get("nvidia_smi_total_mib"),
                    "process_rss_gib": vram["process_rss_gib"],
                },
                "cache": {
                    "gpu_l1_hit_rate": round(float(cache.get("gpu_l1_hit_rate", 0.0)), 4),
                    "tier1_hit_rate": round(float(cache["tier1_hit_rate"]), 4),
                    "tier2_hit_rate": round(float(cache["tier2_hit_rate"]), 4),
                    "ram_hit_rate": round(float(cache["ram_hit_rate"]), 4),
                    "ssd_miss_rate": round(float(cache["ssd_miss_rate"]), 4),
                    "mean_token_cov": round(float(cache.get("mean_token_cov", 1.0)), 4),
                    "mean_root_cov": round(float(cache.get("mean_root_cov", 1.0)), 4),
                },
                "translation_tail_s": round(float(tr_stats["translator_tail_wait_s"]), 3) if tr_stats else 0.0,
            }
            self.session_turns.append(telemetry)
            self.state = "idle"
            emit(
                "done",
                {
                    "output_text": final_text,
                    "english_text": gen_res["generated_text"],
                    "telemetry": telemetry,
                    "status": self.get_status(),
                },
            )
        except Exception as exc:
            self.state = "idle"
            emit("error", {"error": str(exc)})
        finally:
            self.state = "idle"
            self._lock.release()

    def close(self) -> None:
        if self.session_turns:
            try:
                saved = self.engine.save_session_constellation()
                if saved is not None:
                    print(f"[Web] Saved session constellation -> {saved}", flush=True)
            except Exception:
                pass
        if self.mtp is not None:
            self.mtp.close()
        self.engine.close()


class ConsteLLMationHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], controller: WebEngineController):
        self.controller = controller
        super().__init__(server_address, ConsteLLMationRequestHandler)


class ConsteLLMationRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Clean concise localhost request log
        sys.stderr.write(f"[Web] {self.address_string()} - {format % args}\n")

    @property
    def controller(self) -> WebEngineController:
        return self.server.controller  # type: ignore[attr-defined]

    def _send_security_headers(self, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if is_html:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:",
            )

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers(is_html=False)
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        length = int(raw_len)
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("Request body too large (>2 MiB).")
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed

    def _begin_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._send_security_headers(is_html=False)
        self.end_headers()

    def _make_sse_emitter(self):
        write_lock = threading.Lock()
        closed = False

        def _emit(event: str, payload: dict[str, Any]) -> None:
            nonlocal closed
            if closed:
                return
            chunk = _sse_pack(event, payload)
            with write_lock:
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    closed = True

        return _emit

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            if not INDEX_HTML_PATH.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Missing UI file: {INDEX_HTML_PATH}"})
                return
            html_bytes = INDEX_HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(is_html=True)
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.controller.get_status())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/api/configure":
            try:
                res = self.controller.configure(payload)
                self._send_json(HTTPStatus.OK, res)
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/reset":
            try:
                res = self.controller.reset()
                self._send_json(HTTPStatus.OK, res)
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            return

        if path == "/api/warmup":
            self._begin_sse()
            emit = self._make_sse_emitter()
            prof = str(payload.get("profile") or "general")
            max_stars = payload.get("max_stars")
            self.controller.warmup_stream(
                profile=prof,
                max_stars=int(max_stars) if max_stars is not None else None,
                emit=emit,
            )
            self.close_connection = True
            return

        if path == "/api/chat":
            self._begin_sse()
            emit = self._make_sse_emitter()
            self.controller.chat_stream(payload, emit=emit)
            self.close_connection = True
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})


def build_web_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.web",
        description="ConsteLLMation Local Big Dipper Web UI Server (0 MiB extra VRAM, pure stdlib)",
    )
    p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1 localhost only)")
    p.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    p.add_argument(
        "--preset",
        choices=["auto", "lossless", "balanced", "turbo50", "sub1gb"],
        default="auto",
        help="Initial hardware-adaptive accelerator preset",
    )
    p.add_argument(
        "--lang-mode",
        "--lang",
        dest="lang_mode",
        choices=["native", "direct", "auto", "en2ja"],
        default=None,
        help="Output mode: native/direct (Direct output, default), auto (optional JP tech EN->JA), en2ja (optional EN->JA)",
    )
    p.add_argument(
        "--warmup",
        choices=["off", "general", "code", "math", "last", "jp"],
        default="off",
        help="Optional startup constellation warm-up profile before opening HTTP port",
    )
    p.add_argument("--max-new-tokens", type=int, default=1024, help="Default max tokens per turn (default: 1024)")
    p.add_argument("--vram-mode", choices=["sub1gb", "resident"], default=None)
    p.add_argument("--spec-mode", choices=["tree", "linear", "off"], default=None)
    p.add_argument("--tree-k", type=str, default=None)
    p.add_argument("--ram-budget-gb", type=float, default=None)
    p.add_argument("--neuron-top-m", type=int, default=None)
    p.add_argument("--ssd-skip-cov", type=float, default=None)
    p.add_argument("--zero-stall-decode", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--zero-stall-floor", type=float, default=None)
    p.add_argument("--nucleus-p", type=float, default=None)
    p.add_argument("--min-k", type=int, default=None)
    p.add_argument("--max-k", type=int, default=None)
    p.add_argument("--batch-coalesce-cov", type=float, default=None)
    p.add_argument("--batch-coalesce-root-cov", type=float, default=None)
    p.add_argument("--gpu-l1-slots", type=str, default=None)
    p.add_argument("--gpu-mtp-slots", type=str, default=None)
    p.add_argument("--mtp-top-k", type=int, default=None)
    p.add_argument("--lm-head-mode", choices=["cpu", "gpu_stream", "gpu_resident"], default=None)
    p.add_argument("--pack-dir", type=str, default=str(DEFAULT_PACK_DIR))
    p.add_argument("--translator-dir", type=str, default=None)
    p.add_argument("--no-cuda-graphs", action="store_true")
    p.add_argument("--no-pld", action="store_true")
    p.add_argument("--no-shortlist", action="store_true")
    return p


def build_controller_from_args(args: argparse.Namespace) -> WebEngineController:
    resolved_preset, cfg, hw = apply_preset_overrides(args)
    need_mtp = cfg["spec_mode"] != "off"

    # Lazy-load fugumt-en-ja ONLY when auto/en2ja actually triggers translation!
    translator_backend: CPUTranslatorBackend | None = None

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

    controller = WebEngineController(
        engine=engine,
        verifier=verifier,
        mtp=mtp,
        translator_backend=translator_backend,
        requested_preset=args.preset,
        resolved_preset=resolved_preset,
        cfg=cfg,
        hw=hw,
        max_new_tokens=args.max_new_tokens,
        translator_dir=args.translator_dir,
        warmup_profile=args.warmup,
    )

    if args.warmup and args.warmup != "off":
        print(f"[Web] Startup Constellation warm-up: profile='{args.warmup}'...", flush=True)
        w_stats = engine.warmup_constellation(profile=args.warmup)
        controller.last_warmup = w_stats
        print(
            f"[Web] Warmed {w_stats['stars_loaded']:,} stars + {w_stats.get('gpu_l1_loaded', 0)} GPU L1 "
            f"in {w_stats['total_elapsed_s']:.2f}s ({w_stats['throughput_mb_s']:,.0f} MB/s)",
            flush=True,
        )

    # Pre-capture 40L + MTP CUDA Graphs silently before accepting HTTP requests so Turn 1 never stalls!
    if engine.use_cuda_graphs:
        cg_s = engine.warmup_cuda_graphs(mtp=mtp, tree_k=(0 if not need_mtp else controller.tree_k))
        if cg_s > 0.0:
            print(f"[Web] Pre-captured CUDA Graphs in {cg_s:.2f}s (Turn 1 ready!)", flush=True)

    return controller


def create_server(
    controller: WebEngineController,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ConsteLLMationHTTPServer:
    return ConsteLLMationHTTPServer((host, port), controller)


def main(argv: list[str] | None = None) -> None:
    args = build_web_arg_parser().parse_args(argv)
    controller = build_controller_from_args(args)
    server = create_server(controller, host=args.host, port=args.port)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"\n  ConsteLLMation Web UI ready -> http://{actual_host}:{actual_port}\n"
        f"  Preset: {controller.requested_preset} -> {controller.resolved_preset} | "
        f"VRAM mode: {controller.engine.vram_mode} | Lang: {controller.cfg['lang_mode']} | "
        f"Max tokens: {controller.max_new_tokens} | Extra GPU VRAM: 0 MiB\n"
        f"  Press Ctrl+C to save session constellation and exit.\n",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Web] Shutting down...", flush=True)
    finally:
        server.server_close()
        controller.close()


if __name__ == "__main__":
    main()
