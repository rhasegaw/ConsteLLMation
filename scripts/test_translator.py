"""Unit test for Markdown/Code/Math-preserving StreamingEN2JATranslator and auto language router.

Covers:
  - Auto language routing (`en2ja` vs `native`)
  - Streaming Markdown headings, bullet lists, blockquotes, fenced Python blocks,
    inline code (`...`), inline LaTeX (`$O(n^2)$`), display LaTeX (`$$...$$`)
  - Real v4 regression cases: `jp_04` (negation heading), `jp_05` (GPU memory terms),
    `jp_06` (`git reset --hard` vs. `git reset --soft` + bold semicolon clause)
  - Hard assertion: 0 leaked sentinel/placeholder tokens (`T0`, `T1`, `CODE_`, `XCODE_`, `ZTOK_`)
    and 100% verbatim preservation of every code/LaTeX span!
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.translator import CPUTranslatorBackend, StreamingEN2JATranslator, resolve_lang_mode

_RE_LEAKED_SENTINEL = re.compile(
    r"(?<![A-Za-z0-9_])(?:CODE_|XCODE_|ZTOK_|MTOK_|VTOK_)\d+|(?<![A-Za-z0-9])対T\d+(?![0-9])"
)

SAMPLE_MD = """### Thread-Safe LRU Cache

Here is a clean implementation using `collections.OrderedDict` and `threading.RLock`. Each `get(key)` and `put(key, value)` runs in $O(1)$ amortized time.

```python
from collections import OrderedDict
from threading import RLock

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.lock = RLock()
        self.store = OrderedDict()

    def get(self, key):
        with self.lock:
            if key not in self.store:
                return None
            self.store.move_to_end(key)
            return self.store[key]
```

### Complementary Counting

The total number of 5-digit integers containing at least one digit 7 is given by:

$$N = 90000 - 8 \\times 9^4 = 90000 - 52488 = 37512$$

- Total 5-digit numbers: $9 \\times 10^4 = 90000$.
- Numbers without digit 7: $8 \\times 9^4 = 52488$.
- Naive pairwise search runs in $O(n^2)$ time.
"""

REGRESSION_CASES = [
    {
        "name": "jp_04_negation_heading",
        "en": (
            "# Why You Must Not Use `time.sleep()` in Asyncio\n\n"
            "`asyncio` runs on a single-threaded event loop. Use `asyncio.sleep(5)` or "
            "`asyncio.to_thread(fn)` instead of `time.sleep(5)`.\n\n"
            "```python\nimport asyncio\n\nasync def good():\n    await asyncio.sleep(5)\n```\n"
        ),
        "must_preserve": [
            "`time.sleep()`",
            "`asyncio`",
            "`asyncio.sleep(5)`",
            "`asyncio.to_thread(fn)`",
            "`time.sleep(5)`",
            "await asyncio.sleep(5)",
        ],
        "must_not_contain": ["Asyncio を使う必要がない理由"],
    },
    {
        "name": "jp_05_gpu_memory_terms",
        "en": (
            "## GPU Memory Bandwidth Bottleneck\n\n"
            "- During single-batch decode (`batch_size=1`), loading `BF16` weights dominates latency.\n"
            "- Increasing `batch_size` improves arithmetic intensity and amortizes weight reads, while growing the `KV cache` linearly in $O(n)$.\n"
            "- Attention score computation scales as $O(n^2)$ over sequence length $n$.\n"
        ),
        "must_preserve": [
            "`batch_size=1`",
            "`BF16`",
            "`batch_size`",
            "`KV cache`",
            "$O(n)$",
            "$O(n^2)$",
            "$n$",
        ],
        "must_not_contain": [],
    },
    {
        "name": "jp_06_git_reset_vs",
        "en": (
            "# `git reset --hard` vs. `git reset --soft`\n\n"
            "> **`--soft` keeps your changes safe; `--hard` destroys them permanently.**\n\n"
            "- `git reset --soft HEAD~1`: moves `HEAD` back and keeps changes staged.\n"
            "- `git reset --hard HEAD~1`: resets `HEAD`, index, and working tree.\n"
        ),
        "must_preserve": [
            "`git reset --hard`",
            "`git reset --soft`",
            "`--soft`",
            "`--hard`",
            "`git reset --soft HEAD~1`",
            "`git reset --hard HEAD~1`",
            "`HEAD`",
        ],
        "must_not_contain": ["対T1", "T0", "T1"],
    },
]


def _run_stream(backend: CPUTranslatorBackend, text: str, chunk_size: int = 7) -> dict:
    chunks_out: list[str] = []
    stream = StreamingEN2JATranslator(backend, on_output=lambda s: chunks_out.append(s))
    stream.start()
    for i in range(0, len(text), chunk_size):
        stream.feed(text[i : i + chunk_size])
    stats = stream.finish()
    assert "".join(chunks_out) == stats["translated_text"]
    return stats


def main():
    # 1. Test auto language router + direct alias + casual Japanese stays native
    assert resolve_lang_mode("PythonでLRUキャッシュを実装してください", "auto") == "en2ja"
    assert resolve_lang_mode("5桁の正の整数のうち7を少なくとも1回含む個数は？", "auto") == "en2ja"
    assert resolve_lang_mode("日本語のテストです。喋れる？", "auto") == "native"
    assert resolve_lang_mode("こんにちは！今日の天気はどうですか？", "auto") == "native"
    assert resolve_lang_mode("江戸時代の参勤交代制度の目的を3点で説明してください。", "auto") == "native"
    assert resolve_lang_mode("取引先へのお礼のビジネスメールを敬語で書いてください。", "auto") == "native"
    assert resolve_lang_mode("Write a Python LRU cache.", "auto") == "native"
    assert resolve_lang_mode("PythonでLRUキャッシュを実装してください", "direct") == "native"
    assert resolve_lang_mode("PythonでLRUキャッシュを実装してください", "native") == "native"
    assert resolve_lang_mode("Write a Python LRU cache.", "en2ja") == "en2ja"
    print("[test_translator] Language router tests PASS!")

    # 2. Test streaming translation + 100% verbatim code/math preservation
    backend = CPUTranslatorBackend(intra_threads=4)
    stats = _run_stream(backend, SAMPLE_MD, chunk_size=7)
    ja_out = stats["translated_text"]

    must_preserve = [
        "```python",
        "class LRUCache:",
        "self.store.move_to_end(key)",
        "```",
        "`collections.OrderedDict`",
        "`threading.RLock`",
        "`get(key)`",
        "`put(key, value)`",
        "$O(1)$",
        "$O(n^2)$",
        r"$$N = 90000 - 8 \times 9^4 = 90000 - 52488 = 37512$$",
        r"$9 \times 10^4 = 90000$",
        r"$8 \times 9^4 = 52488$",
    ]
    for snippet in must_preserve:
        assert snippet in ja_out, f"MISSING preserved snippet: {snippet!r}\n--- OUTPUT ---\n{ja_out}"
    assert not _RE_LEAKED_SENTINEL.search(ja_out), f"LEAKED SENTINEL in SAMPLE_MD:\n{ja_out}"

    print(
        f"[test_translator] Streaming code/math preservation PASS! "
        f"model={stats['model_name']} | jp_tok_s={stats['translator_jp_tok_s']} | "
        f"compute={stats['translator_compute_s']*1000:.1f} ms | tail={stats['translator_tail_wait_s']*1000:.1f} ms"
    )

    # 3. Test v4 regression cases (jp_04, jp_05, jp_06) with 0 leaked placeholders!
    for case in REGRESSION_CASES:
        c_stats = _run_stream(backend, case["en"], chunk_size=9)
        out = c_stats["translated_text"]
        assert not _RE_LEAKED_SENTINEL.search(out), f"LEAKED SENTINEL in {case['name']}:\n{out}"
        for snippet in case["must_preserve"]:
            assert snippet in out, f"MISSING {snippet!r} in {case['name']}:\n{out}"
        for bad in case["must_not_contain"]:
            assert bad not in out, f"FORBIDDEN {bad!r} found in {case['name']}:\n{out}"
        print(f"[test_translator] Regression case `{case['name']}` PASS! (0 leaks, 100% verbatim)")
        print(f"  Preview: {out.splitlines()[0]}")
        for ln in out.splitlines()[1:4]:
            if ln.strip():
                print(f"           {ln}")

    # 4. Stress-test collision avoidance & direct fallback (input already contains CODE_0!)
    coll_in = "Compare `CODE_0` and `git reset --hard` vs. `git reset --soft` with $O(n^2)$."
    coll_out, _ = backend.translate_preserving_inline(coll_in)
    assert "`CODE_0`" in coll_out and "`git reset --hard`" in coll_out and "`git reset --soft`" in coll_out
    assert "$O(n^2)$" in coll_out
    assert "XCODE_" not in coll_out and "ZTOK_" not in coll_out
    print(f"[test_translator] Collision-avoidance test PASS! => {coll_out}")

    print("\nALL TRANSLATOR TESTS PASSED (0 LEAKED PLACEHOLDERS, 100% VERBATIM CODE/LATEX)!")


if __name__ == "__main__":
    main()
