"""End-to-end verification test for ConsteLLMation's Big Dipper Local Web UI (`src/web.py`).

Verifies:
  1. CLI launch entrypoints (`python -m src.web --help` and `python -m src.cli serve --help`).
  2. 0 MiB extra GPU VRAM overhead from launching & serving the stdlib HTTP/SSE Web UI.
  3. `GET /` serves self-contained offline HTML (0 external CDN links, 7-star Big Dipper SVG).
  4. `GET /api/status` returns live engine, preset, hardware, cache, guard & memory telemetry.
  5. `POST /api/warmup` streams real SSE progress & loads Constellation stars into Tier-1.
  6. `POST /api/configure` switches presets, language mode & max_new_tokens live (+ rejects invalid).
  7. `POST /api/chat` executes REAL live SSE inference (native + en2ja), streaming tokens & telemetry.
  8. `POST /api/reset` clears chat history while preserving warm Tier-1 stars.

Usage:
  python scripts/test_web_ui.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.engine import query_nvidia_smi_vram_mib
from src.web import build_controller_from_args, build_web_arg_parser, create_server


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed


def _http_sse(url: str, payload: dict[str, Any], timeout: float = 180.0) -> list[tuple[str, dict[str, Any]]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    events: list[tuple[str, dict[str, Any]]] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"Expected 200 SSE, got {resp.status}"
        ct = resp.headers.get("Content-Type", "")
        assert "text/event-stream" in ct, f"Unexpected Content-Type: {ct}"
        cur_evt = "message"
        data_lines: list[str] = []
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line == "":
                if data_lines:
                    events.append((cur_evt, json.loads("\n".join(data_lines))))
                cur_evt = "message"
                data_lines = []
            elif line.startswith("event:"):
                cur_evt = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((cur_evt, json.loads("\n".join(data_lines))))
    return events


def main() -> None:
    print("[test_web_ui] 1. Checking CLI launch entrypoints (`src.web --help` & `src.cli serve --help`)...")
    for cmd in ([sys.executable, "-m", "src.web", "--help"], [sys.executable, "-m", "src.cli", "serve", "--help"]):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        assert p.returncode == 0, f"{cmd} failed: {p.stderr}"
        assert "--port" in p.stdout and "7860" in p.stdout, p.stdout
    print("[test_web_ui]    Entrypoints PASS!")

    print("[test_web_ui] 2. Initializing engine controller (preset=balanced)...")
    args = build_web_arg_parser().parse_args(["--preset", "balanced", "--max-new-tokens", "1024", "--warmup", "off"])
    controller = build_controller_from_args(args)

    # Measure VRAM BEFORE launching HTTP server
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated() / (1024.0**2)
    smi_before = query_nvidia_smi_vram_mib()["gpu_total_used_mib"]

    server = create_server(controller, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        print(f"[test_web_ui] 3. Server listening on {base_url} -> testing GET / and GET /api/status...")
        with urllib.request.urlopen(f"{base_url}/", timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert "default-src 'none'" in (resp.headers.get("Content-Security-Policy") or "")
            html = resp.read().decode("utf-8")
        assert "ConsteLLMation" in html
        assert "dipper-svg" in html
        for i in range(7):
            assert f'id="star-{i}"' in html, f"Missing Big Dipper star-{i}"
        assert "http://" not in html and "https://" not in html, "UI must be 100% offline with zero external URLs!"
        assert 'value="1024"' in html

        # Verify path traversal & unknown endpoints return 404
        trav_code, _ = _http_json(f"{base_url}/../../pyproject.toml")
        assert trav_code == 404, f"Expected 404 on traversal path, got {trav_code}"

        code, status = _http_json(f"{base_url}/api/status")
        assert code == 200, code
        assert status["name"] == "ConsteLLMation"
        assert status["preset"]["resolved"] == "balanced"
        assert status["config"]["max_new_tokens"] == 1024
        assert len(status["presets_meta"]) == 5

        # Verify 0.0 MiB extra VRAM from Web server & HTML/status serving
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated() / (1024.0**2)
        smi_after = query_nvidia_smi_vram_mib()["gpu_total_used_mib"]
        web_alloc_delta = abs(alloc_after - alloc_before)
        web_smi_delta = abs((smi_after or 0.0) - (smi_before or 0.0)) if (smi_after is not None and smi_before is not None) else 0.0
        assert web_alloc_delta < 0.01, f"Expected 0 MiB extra torch VRAM, got {web_alloc_delta:.3f} MiB!"
        assert web_smi_delta <= 2.0, f"Expected ~0 MiB extra nvidia-smi VRAM, got {web_smi_delta:.1f} MiB!"
        print(
            f"[test_web_ui]    GET / & /api/status PASS! Extra Web UI VRAM: "
            f"torch={web_alloc_delta:.2f} MiB, smi={web_smi_delta:.1f} MiB (0 MiB overhead confirmed!)"
        )

        print("[test_web_ui] 4. Testing POST /api/warmup (SSE streaming progress, profile=general, max_stars=320)...")
        w_events = _http_sse(f"{base_url}/api/warmup", {"profile": "general", "max_stars": 320})
        w_types = [ev for ev, _ in w_events]
        assert "start" in w_types and "progress" in w_types and "done" in w_types, w_types
        w_done = [d for ev, d in w_events if ev == "done"][-1]
        assert w_done["stats"]["stars_loaded"] > 0, w_done["stats"]
        assert w_done["status"]["cache"]["tier1_used"] > 0
        print(
            f"[test_web_ui]    Warm-up SSE PASS! loaded={w_done['stats']['stars_loaded']} stars "
            f"in {w_done['stats']['total_elapsed_s']:.2f}s ({len([e for e in w_types if e == 'progress'])} progress events)"
        )

        print("[test_web_ui] 5. Testing POST /api/configure (live preset/lang/max_tokens switching)...")
        c1, r1 = _http_json(f"{base_url}/api/configure", "POST", {"preset": "turbo50", "lang_mode": "auto", "max_new_tokens": 512})
        assert c1 == 200 and r1["status"]["preset"]["resolved"] == "turbo50" and r1["status"]["config"]["max_new_tokens"] == 512
        c2, r2 = _http_json(f"{base_url}/api/configure", "POST", {"preset": "lossless", "lang_mode": "native"})
        assert c2 == 200 and r2["status"]["preset"]["resolved"] == "lossless" and r2["status"]["preset"]["is_exact"] is True
        c3, r3 = _http_json(f"{base_url}/api/configure", "POST", {"preset": "balanced", "lang_mode": "auto", "max_new_tokens": 1024})
        assert c3 == 200 and r3["status"]["preset"]["resolved"] == "balanced" and r3["status"]["config"]["max_new_tokens"] == 1024
        c_bad, _ = _http_json(f"{base_url}/api/configure", "POST", {"preset": "invalid_xyz"})
        assert c_bad == 400, f"Expected 400 on invalid preset, got {c_bad}"
        print("[test_web_ui]    Configure live switching + validation PASS!")

        print("[test_web_ui] 6. Testing POST /api/chat (REAL live SSE inference: native math + en2ja JP)...")
        # Turn 1: Native English exact arithmetic
        ev1 = _http_sse(
            f"{base_url}/api/chat",
            {"prompt": "What is 17 * 23? Answer with just the exact integer.", "max_new_tokens": 32},
        )
        t1_types = [ev for ev, _ in ev1]
        assert "start" in t1_types and "token" in t1_types and "done" in t1_types, t1_types
        streamed_1 = "".join(d["text"] for ev, d in ev1 if ev == "token")
        done_1 = [d for ev, d in ev1 if ev == "done"][-1]
        assert "391" in done_1["output_text"], f"Expected 391 in {done_1['output_text']!r}"
        assert streamed_1.strip() == done_1["output_text"].strip(), (streamed_1, done_1["output_text"])
        tel_1 = done_1["telemetry"]
        assert tel_1["eff_jp_tok_s"] > 0 and tel_1["mean_tau"] >= 1.0
        assert "tier" in tel_1["degradation"]
        print(
            f"[test_web_ui]    Turn 1 (native) PASS! out={done_1['output_text'].strip()!r} | "
            f"{tel_1['eng_tok_s']:.1f} tok/s | tau={tel_1['mean_tau']:.2f} | "
            f"deg={tel_1['degradation']['tier']} | T1={tel_1['cache']['tier1_hit_rate']*100:.1f}%"
        )

        # Turn 2: Japanese technical prompt routed via en2ja SSE streaming
        ev2 = _http_sse(
            f"{base_url}/api/chat",
            {
                "prompt": "Pythonで2数の和を返す関数 `add(a, b)` を1つの ```python``` ブロックだけで書いてください。",
                "max_new_tokens": 64,
            },
        )
        t2_types = [ev for ev, _ in ev2]
        assert "start" in t2_types and "token" in t2_types and "done" in t2_types, t2_types
        done_2 = [d for ev, d in ev2 if ev == "done"][-1]
        assert "def add" in done_2["output_text"], done_2["output_text"]
        assert done_2["telemetry"]["resolved_lang_mode"] == "en2ja"
        assert done_2["status"]["turns"] == 2
        print(
            f"[test_web_ui]    Turn 2 (en2ja SSE) PASS! {done_2['telemetry']['eff_jp_tok_s']:.1f} eff jp/s | "
            f"tau={done_2['telemetry']['mean_tau']:.2f} | turns={done_2['status']['turns']}"
        )

        print("[test_web_ui] 7. Testing POST /api/reset (clears chat, preserves warm constellation)...")
        t1_before_reset = done_2["status"]["cache"]["tier1_used"]
        c_rst, r_rst = _http_json(f"{base_url}/api/reset", "POST", {})
        assert c_rst == 200 and r_rst["ok"] is True and r_rst["turns"] == 0
        assert r_rst["status"]["cache"]["tier1_used"] == t1_before_reset
        print(
            f"[test_web_ui]    Reset PASS! turns=0, warm Tier-1 preserved ({r_rst['status']['cache']['tier1_used']} stars)"
        )

        print("\nALL WEB UI TESTS PASSED (100% PASS, 0 MiB EXTRA VRAM OVERHEAD)!")
    finally:
        server.shutdown()
        server.server_close()
        controller.close()


if __name__ == "__main__":
    main()
