"""Code/Math-Preserving Background-Thread Streaming EN->JA Translator & Auto Language Router.

Runs 100% on CPU via CTranslate2 INT8 (0 MB extra GPU VRAM, ~0.3-0.7 GiB RAM, 60-250+ jp tok/s):
- Preserves fenced code blocks (```...```), inline code (`...`), LaTeX display math ($$...$$,
  \\[...\\]), inline math ($...$, \\(...\\)), and Markdown structure 100% verbatim.
- Dispatches prose sentences asynchronously to a background CPU thread as English tokens stream
  out of Qwen4-35B-A3B, hiding translation latency behind LLM generation.
- Supports `--lang-mode native | direct | auto | en2ja` (default `native` / Direct — No Translation).
  In `auto` mode, casual/general Japanese stays `native`, routing to `en2ja` ONLY for clear coding,
  math, algorithm, or technical engineering prompts.
"""

from __future__ import annotations

import os
import queue
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable

warnings.filterwarnings("ignore", message=r".*sacremoses.*", category=UserWarning)

import ctranslate2
from transformers import AutoTokenizer

TRANSLATORS_ROOT = Path(r"D:\Models\Translators")
DEFAULT_FUGUMT_DIR = TRANSLATORS_ROOT / "fugumt-en-ja-ct2-int8"
DEFAULT_NLLB_DIR = TRANSLATORS_ROOT / "nllb-200-distilled-600M-ct2-int8"

EN2JA_SYSTEM_PROMPT = (
    "You MUST write your entire response strictly in English only (never write Japanese characters). "
    "Answer clearly, concisely, and accurately. Use clean Markdown formatting: keep all code inside "
    "fenced code blocks (```lang ... ```) or inline backticks (`...`), and keep all mathematical "
    "expressions inside LaTeX delimiters ($...$ or $$...$$)."
)

EN2JA_USER_SUFFIX = "\n\n[Instruction: Answer strictly in English only. Do not output Japanese text.]"

# Regex for Japanese characters (Hiragana, Katakana, CJK Unified Ideographs)
_RE_JA_CHAR = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")

# Japanese-specific writing, etiquette, creative, literary, or Japan-culture cues -> stay `native`
_RE_NATIVE_JA_CUES = re.compile(
    r"(敬語|ビジネスメール|メールを[書作]|お礼状|挨拶文|拝啓|敬具|宛名|"
    r"俳句|短歌|川柳|小説|詩を|物語を|エッセイ|作文|キャッチコピー|自己紹介|"
    r"古文|漢文|ことわざ|四字熟語|慣用句|"
    r"参勤交代|江戸時代|戦国時代|明治維新|幕府|歌舞伎|能楽|茶道|華道|武士道|日本史|"
    r"和訳|英訳|翻訳して|添削|校正|自然な日本語|日本語で書)"
)

# Technical / coding / math / engineering cues -> route JP prompts to `en2ja` in `auto` mode
_RE_TECH_CUES = re.compile(
    r"(python|cuda|c\+\+|rust|java(?:script)?|typescript|golang|sql|html|css|bash|shell|"
    r"docker|kubernetes|linux|git|api|http|tcp|udp|json|regex|正規表現|"
    r"コード|プログラム|スクリプト|実装|アルゴリズム|データ構造|クラス|関数|メソッド|"
    r"バグ|デバッグ|リファクタ|最適化|計算量|時間計算量|空間計算量|ソート|探索|再帰|"
    r"数学|確率|期待値|統計|組合せ|組み合わせ|順列|積分|微分|線形代数|行列|ベクトル|"
    r"証明|方程式|不等式|整数|素数|約数|倍数|桁|幾何|面積|体積|数列|極限|複素数|三角関数|"
    r"gpu|vram|pcie|cpu|avx|simd|llm|transformer|attention|moe|deltanet|kv\s*cache|"
    r"キャッシュ|メモリ|スレッド|非同期|asyncio|並列|分散|データベース|インデックス|"
    r"ネットワーク|暗号|ハッシュ|コンパイラ|アーキテクチャ|ベンチマーク|プロファイリング|"
    r"```|\$[^$\n]+\$)",
    re.IGNORECASE,
)


def normalize_lang_mode(requested_mode: str | None = "native") -> str:
    """Normalize user-supplied lang_mode (`direct` -> `native`)."""
    mode = (requested_mode or "native").lower().strip()
    if mode == "direct":
        return "native"
    if mode not in ("native", "auto", "en2ja"):
        raise ValueError(f"Unknown lang_mode: {requested_mode!r} (expected native|direct|auto|en2ja)")
    return mode


def resolve_lang_mode(prompt: str, requested_mode: str = "native") -> str:
    """Resolve `native | direct | auto | en2ja` for a given user prompt."""
    mode = normalize_lang_mode(requested_mode)
    if mode in ("en2ja", "native"):
        return mode

    # If the prompt has no Japanese characters at all, answer directly (e.g. English).
    if not _RE_JA_CHAR.search(prompt):
        return "native"

    # Explicit Japanese writing, keigo, creative, translation, or Japan-culture cues -> always native!
    if _RE_NATIVE_JA_CUES.search(prompt):
        return "native"

    # Route Japanese prompts to fast EN->JA ONLY when they clearly request coding, math,
    # algorithms, or technical engineering explanations. Casual/general Japanese stays native!
    if _RE_TECH_CUES.search(prompt):
        return "en2ja"

    return "native"


# Inline code (`...`) and inline/display math ($...$, \(...\)) protector regex
_RE_INLINE_PROTECT = re.compile(
    r"(`[^`\n]+`|\$\$[^$]+\$\$|\$(?!\s)(?:\\.|[^$\n\\])+(?<!\s)\$|\\\((?:\\.|[^)])+\\\))"
)

# Leading Markdown structural prefix (heading, bullet, numbered list, blockquote)
_RE_MD_PREFIX = re.compile(r"^(\s*(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s+))")


class StreamingMarkdownSegmenter:
    """Stateful incremental Markdown/Code/Math segmenter for streaming translation.

    Splits incremental English text into ordered `(kind, text)` segments:
      - `("raw", text)`   : fenced code blocks, display math blocks, blank lines, MD prefixes -> verbatim!
      - `("prose", text)` : prose sentences/clauses -> sent to EN->JA translator (with inline code/math protected)!
    """

    def __init__(self):
        self._in_code_fence = False
        self._in_display_math = False
        self._math_close_delim = "$$"
        self._buf = ""

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk:
            return []
        self._buf += chunk
        out: list[tuple[str, str]] = []

        while self._buf:
            if self._in_code_fence:
                # Stream complete lines verbatim; watch for closing ``` fence
                nl = self._buf.find("\n")
                if nl == -1:
                    # Wait for newline unless buffer clearly isn't a closing fence
                    if not self._buf.lstrip().startswith("`") and len(self._buf) >= 16:
                        out.append(("raw", self._buf))
                        self._buf = ""
                    break
                line = self._buf[: nl + 1]
                self._buf = self._buf[nl + 1 :]
                out.append(("raw", line))
                if line.lstrip().startswith("```"):
                    self._in_code_fence = False
                continue

            if self._in_display_math:
                idx = self._buf.find(self._math_close_delim)
                if idx == -1:
                    # Keep last 2 chars in case delimiter is split across chunks
                    if len(self._buf) > 4:
                        out.append(("raw", self._buf[:-2]))
                        self._buf = self._buf[-2:]
                    break
                end = idx + len(self._math_close_delim)
                out.append(("raw", self._buf[:end]))
                self._buf = self._buf[end:]
                self._in_display_math = False
                continue

            # Not in code fence or display math: inspect line by line or sentence by sentence
            # 1. Check if buffer starts with a code fence ``` or display math $$ / \[
            stripped = self._buf.lstrip(" \t")
            lead_ws_len = len(self._buf) - len(stripped)

            if stripped.startswith("```"):
                nl = self._buf.find("\n")
                if nl == -1:
                    break  # wait for full opening fence line (e.g. ```python\n)
                line = self._buf[: nl + 1]
                self._buf = self._buf[nl + 1 :]
                out.append(("raw", line))
                self._in_code_fence = True
                continue

            if stripped.startswith("$$") or stripped.startswith(r"\["):
                delim = "$$" if stripped.startswith("$$") else r"\["
                close = "$$" if delim == "$$" else r"\]"
                end_open = lead_ws_len + len(delim)
                out.append(("raw", self._buf[:end_open]))
                self._buf = self._buf[end_open:]
                self._in_display_math = True
                self._math_close_delim = close
                continue

            # 2. Check for upcoming ``` or $$ or \[ inside current buffer
            next_fence = self._buf.find("\n```")
            next_dmath = self._buf.find("$$")
            next_bmath = self._buf.find(r"\[")
            special_positions = [p for p in (next_fence, next_dmath, next_bmath) if p > 0]
            if special_positions:
                cut = min(special_positions)
                if cut == next_fence:
                    cut += 1  # include '\n' before ```
                head = self._buf[:cut]
                self._buf = self._buf[cut:]
                self._emit_prose_block(head, out)
                continue

            # 3. Emit complete lines on newline!
            nl = self._buf.find("\n")
            if nl != -1:
                # Hold back if buffer ends right with '\n' and might be followed by ```? No, emitting up to \n is safe!
                line = self._buf[: nl + 1]
                self._buf = self._buf[nl + 1 :]
                self._emit_prose_block(line, out)
                continue

            # 4. Within a long single line without newline, flush at sentence boundary (outside `...` and `$...$`)
            sent_cut = self._find_safe_sentence_boundary(self._buf)
            if sent_cut > 0:
                seg = self._buf[:sent_cut]
                self._buf = self._buf[sent_cut:]
                self._emit_prose_block(seg, out)
                continue

            break

        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        out: list[tuple[str, str]] = []
        if self._in_code_fence or self._in_display_math:
            out.append(("raw", rem))
            self._in_code_fence = False
            self._in_display_math = False
        else:
            self._emit_prose_block(rem, out)
        return out

    @staticmethod
    def _find_safe_sentence_boundary(text: str) -> int:
        """Find end index of a complete English sentence outside inline code/math."""
        in_bt = False
        in_math = False
        n = len(text)
        for i in range(n - 1):
            ch = text[i]
            if ch == "`":
                in_bt = not in_bt
                continue
            if ch == "$" and not in_bt:
                in_math = not in_math
                continue
            if not in_bt and not in_math and ch in ".!?" and text[i + 1] == " ":
                # Avoid splitting on short numbering like "1. " or decimals like "3.14"
                if ch == "." and i > 0 and text[i - 1].isdigit() and i <= 4:
                    continue
                if i >= 12:
                    return i + 2
        return 0

    @staticmethod
    def _emit_prose_block(text: str, out: list[tuple[str, str]]) -> None:
        if not text:
            return
        if not text.strip():
            out.append(("raw", text))
            return
        # Separate trailing newlines so Markdown line breaks stay exact
        stripped_r = text.rstrip("\r\n")
        trailing_nl = text[len(stripped_r) :]

        # Separate leading Markdown prefix (e.g. "### ", "- ", "1. ", "> ")
        m = _RE_MD_PREFIX.match(stripped_r)
        if m:
            prefix = m.group(1)
            body = stripped_r[len(prefix) :]
            out.append(("raw", prefix))
        else:
            # Preserve leading indentation if any
            lws = len(stripped_r) - len(stripped_r.lstrip(" \t"))
            if lws > 0:
                out.append(("raw", stripped_r[:lws]))
                body = stripped_r[lws:]
            else:
                body = stripped_r

        if body.strip():
            out.append(("prose", body))
        elif body:
            out.append(("raw", body))

        if trailing_nl:
            out.append(("raw", trailing_nl))


class CPUTranslatorBackend:
    """Fast CPU-only CTranslate2 INT8 EN->JA translator (0 MB GPU VRAM)."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        intra_threads: int = 4,
    ):
        if model_dir is None:
            if DEFAULT_FUGUMT_DIR.exists() and (DEFAULT_FUGUMT_DIR / "model.bin").exists():
                model_dir = DEFAULT_FUGUMT_DIR
            elif DEFAULT_NLLB_DIR.exists() and (DEFAULT_NLLB_DIR / "model.bin").exists():
                model_dir = DEFAULT_NLLB_DIR
            else:
                raise FileNotFoundError(
                    f"No CTranslate2 EN->JA translator found in {TRANSLATORS_ROOT}. "
                    "Run `python scripts/setup_translator.py` first."
                )
        self.model_dir = Path(model_dir)
        self.model_name = self.model_dir.name
        self.is_nllb = "nllb" in self.model_name.lower()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir / "tokenizer"))
        if self.is_nllb:
            self.tokenizer.src_lang = "eng_Latn"
        self.translator = ctranslate2.Translator(
            str(self.model_dir),
            device="cpu",
            compute_type="int8",
            intra_threads=intra_threads,
            inter_threads=1,
        )

    def _translate_plain(self, en_text: str) -> tuple[str, int]:
        if not en_text.strip():
            return en_text, 0
        src_tokens = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(en_text))
        if self.is_nllb:
            res = self.translator.translate_batch(
                [src_tokens],
                target_prefix=[["jpn_Jpan"]],
                beam_size=1,
                max_decoding_length=min(512, max(64, len(src_tokens) * 3)),
            )
            out_toks = res[0].hypotheses[0]
            if out_toks and out_toks[0] == "jpn_Jpan":
                out_toks = out_toks[1:]
        else:
            res = self.translator.translate_batch(
                [src_tokens],
                beam_size=1,
                max_decoding_length=min(512, max(64, len(src_tokens) * 3)),
            )
            out_toks = res[0].hypotheses[0]
        ja = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(out_toks), skip_special_tokens=True)
        return ja, len(out_toks)

    def _translate_span_split_fallback(self, prose: str) -> tuple[str, int]:
        """Deterministic fallback when MT drops/corrupts a sentinel: keep inline spans verbatim and translate clauses."""
        parts = _RE_INLINE_PROTECT.split(prose)
        out_parts: list[str] = []
        total_toks = 0
        for part in parts:
            if not part:
                continue
            if _RE_INLINE_PROTECT.fullmatch(part):
                out_parts.append(f" {part} " if part.startswith("$") else part)
            elif not re.search(r"[A-Za-z]{2,}", part):
                out_parts.append(part)
            else:
                stripped = part.strip()
                if stripped.lower() in ("vs", "vs."):
                    out_parts.append(" 対 ")
                else:
                    lead_sp = " " if part[:1].isspace() else ""
                    trail_sp = " " if part[-1:].isspace() else ""
                    ja_part, nt = self._translate_plain(stripped)
                    total_toks += nt
                    out_parts.append(f"{lead_sp}{ja_part.strip()}{trail_sp}")
        res = re.sub(r" {2,}", " ", "".join(out_parts)).strip()
        return res, total_toks

    def translate_preserving_inline(self, prose: str, _allow_clause_split: bool = True) -> tuple[str, int]:
        """Translate prose EN->JA while keeping inline code (`...`) and math ($...$) 100% verbatim.

        Hard guarantees:
          - Uses MT-resilient `CODE_0` / `XCODE_0` sentinels (collision-checked against input).
          - Strictly verifies EVERY sentinel appears exactly once and NO leftover sentinel token remains.
          - If `fugumt-en-ja` drops, duplicates, or corrupts any sentinel (e.g. truncating at `;`),
            automatically falls back to clause splitting (`; `) and then deterministic span-split translation
            so ZERO sentinel tokens can EVER leak into user-visible output.
        """
        # Guard: if the segment already contains Japanese characters (e.g. model echoed JA),
        # never feed Japanese into an EN->JA translator (pass through verbatim!).
        if _RE_JA_CHAR.search(prose):
            return prose, 0

        # Preserve outer Markdown bold wrapper (`**...**`) so fugumt does not choke on `**clause1; clause2**`
        bold_wrap = False
        inner = prose.strip()
        if (
            len(inner) > 4
            and inner.startswith("**")
            and inner.endswith("**")
            and inner[2:-2].count("**") == 0
        ):
            bold_wrap = True
            work = inner[2:-2].strip()
        else:
            work = prose

        protected_items: list[str] = []

        # Pick an MT-resilient sentinel prefix that does not collide with the input prose
        prefix = "CODE_"
        for cand_p in ("CODE_", "XCODE_", "ZTOK_", "MTOK_", "VTOK_"):
            if cand_p not in work:
                prefix = cand_p
                break

        def _replace(match: re.Match) -> str:
            idx = len(protected_items)
            protected_items.append(match.group(0))
            return f"{prefix}{idx}"

        masked = _RE_INLINE_PROTECT.sub(_replace, work)

        # If there are no inline code/math spans at all, translate directly (with semicolon-clause guard if bold)
        if not protected_items:
            if not re.search(r"[A-Za-z]{2,}", work):
                return prose, 0
            ja_plain, n_toks = self._translate_plain(work)
            ja_plain = ja_plain.strip()
            return (f"**{ja_plain}**" if bold_wrap else ja_plain), n_toks

        # If the entire segment is only inline code/math + punctuation, keep verbatim!
        non_placeholder = re.sub(rf"{re.escape(prefix)}\d+", "", masked)
        if not re.search(r"[A-Za-z]{2,}", non_placeholder):
            return prose, 0

        ja_masked, n_toks = self._translate_plain(masked)

        # Strict verification: EVERY sentinel must appear exactly once, and NO extra/corrupted sentinel prefix
        all_ok = True
        sentinel_pats: list[re.Pattern] = []
        for idx in range(len(protected_items)):
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(prefix)}\s*{idx}(?![0-9])")
            sentinel_pats.append(pat)
            if len(pat.findall(ja_masked)) != 1:
                all_ok = False
                break

        if all_ok:
            ja_out = ja_masked
            # Restore descending idx so e.g. CODE_10 never partially collides with CODE_1
            for idx in range(len(protected_items) - 1, -1, -1):
                orig = protected_items[idx]
                pat = sentinel_pats[idx]
                ja_out = pat.sub(lambda _, o=orig: f" {o} " if o.startswith("$") else o, ja_out, count=1)
            # Final leak check: ensure no stray sentinel prefix survived anywhere!
            if prefix not in ja_out:
                ja_out = re.sub(r" {2,}", " ", ja_out).strip()
                return (f"**{ja_out}**" if bold_wrap else ja_out), n_toks

        # Fallback 1: split multi-clause sentences (e.g. `clause1; clause2`) outside inline spans
        if _allow_clause_split:
            # Find semicolons outside backticks / $...$
            clauses: list[str] = []
            buf_chars: list[str] = []
            in_bt = False
            in_math = False
            for ch in work:
                if ch == "`":
                    in_bt = not in_bt
                elif ch == "$" and not in_bt:
                    in_math = not in_math
                if ch == ";" and not in_bt and not in_math:
                    clauses.append("".join(buf_chars).strip())
                    buf_chars = []
                else:
                    buf_chars.append(ch)
            clauses.append("".join(buf_chars).strip())
            if len(clauses) > 1 and all(c for c in clauses):
                tr_clauses: list[str] = []
                tot_nt = 0
                for cl in clauses:
                    jcl, nt = self.translate_preserving_inline(cl, _allow_clause_split=False)
                    tr_clauses.append(jcl)
                    tot_nt += nt
                joined = " ".join(tr_clauses).strip()
                return (f"**{joined}**" if bold_wrap else joined), tot_nt

        # Fallback 2: deterministic span-split translation (guaranteed 0 leaked sentinels, 100% verbatim spans!)
        ja_fb, fb_toks = self._translate_span_split_fallback(work)
        return (f"**{ja_fb}**" if bold_wrap else ja_fb), fb_toks


class StreamingEN2JATranslator:
    """Asynchronous background-thread streaming EN->JA pipeline.

    Usage:
        stream = StreamingEN2JATranslator(backend, on_output=lambda s: print(s, end="", flush=True))
        stream.start()
        for en_chunk in llm_chunks:
            stream.feed(en_chunk)
        stats = stream.finish()
    """

    def __init__(
        self,
        backend: CPUTranslatorBackend,
        on_output: Callable[[str], None] | None = None,
    ):
        self.backend = backend
        self.on_output = on_output
        self.segmenter = StreamingMarkdownSegmenter()
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._out_chunks: list[str] = []
        self._error: Exception | None = None

        self.n_en_chars = 0
        self.n_ja_chars = 0
        self.n_ja_tokens = 0
        self.n_prose_segments = 0
        self.n_raw_segments = 0
        self.translator_compute_s = 0.0
        self.translator_tail_wait_s = 0.0
        self.first_output_ts: float | None = None

    def _emit(self, text: str) -> None:
        if not text:
            return
        if self.first_output_ts is None:
            self.first_output_ts = time.perf_counter()
        self._out_chunks.append(text)
        if self.on_output is not None:
            self.on_output(text)

    def _worker(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                kind, text = item
                if kind == "raw":
                    self.n_raw_segments += 1
                    self._emit(text)
                else:
                    self.n_prose_segments += 1
                    t0 = time.perf_counter()
                    ja, n_toks = self.backend.translate_preserving_inline(text)
                    self.translator_compute_s += time.perf_counter() - t0
                    self.n_ja_tokens += n_toks
                    self.n_ja_chars += len(ja)
                    self._emit(ja)
                self._queue.task_done()
        except Exception as e:
            self._error = e

    def start(self) -> None:
        self._thread = threading.Thread(target=self._worker, name="en2ja_stream", daemon=True)
        self._thread.start()

    def feed(self, en_chunk: str) -> None:
        if not en_chunk:
            return
        self.n_en_chars += len(en_chunk)
        for seg in self.segmenter.feed(en_chunk):
            self._queue.put(seg)

    def finish(self) -> dict[str, Any]:
        t_wait0 = time.perf_counter()
        for seg in self.segmenter.flush():
            self._queue.put(seg)
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join()
        self.translator_tail_wait_s = time.perf_counter() - t_wait0
        if self._error is not None:
            raise self._error
        full_ja = "".join(self._out_chunks)
        return {
            "translated_text": full_ja,
            "model_name": self.backend.model_name,
            "n_en_chars": self.n_en_chars,
            "n_ja_chars": self.n_ja_chars,
            "n_ja_tokens": self.n_ja_tokens,
            "n_prose_segments": self.n_prose_segments,
            "n_raw_segments": self.n_raw_segments,
            "translator_compute_s": round(self.translator_compute_s, 4),
            "translator_tail_wait_s": round(self.translator_tail_wait_s, 4),
            "translator_jp_tok_s": round(self.n_ja_tokens / max(self.translator_compute_s, 1e-6), 1),
        }
