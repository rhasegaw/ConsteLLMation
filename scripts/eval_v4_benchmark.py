"""Comprehensive 36-Task Intelligence x Speed Evaluation Suite for `llm-at-home` v4.

Measures BOTH real intelligence (`pass@1`, exact numeric/logic accuracy, native JP & EN->JA quality)
AND real clean wall-clock speed / memory (`eng tok/s`, `eff jp tok/s`, `TTFT`, `pass_ms`, `tau`,
`L1%`, `T1%`, `cov`, `logit_margin`, peak VRAM, peak RSS) across all 4 production presets:
  - `turbo50`  : All 36 tasks
  - `balanced` : All 36 tasks
  - `lossless` : 12-task Anchor Subset + automatic Failure Forensics (any task failed in turbo50/balanced)
  - `sub1gb`   : 6-task Representative Subset (< 1 GB VRAM verification)

100% honest evaluation:
  - Coding tasks extract Python code from the ACTUAL FINAL user-facing output (AFTER `en2ja`
    Markdown/code passthrough!) and execute 6-8 real unit test assertions in an isolated subprocess
    with a 5s timeout (`pass@1`).
  - Math & Logic tasks are graded automatically against exact ground truth (`exact_match`).
  - Strictly read-only access to `D:\\Models\\Qwen4-35B-A3B`.

Usage:
  python scripts/eval_v4_benchmark.py --self-test
  python scripts/eval_v4_benchmark.py --presets turbo50,balanced,lossless,sub1gb --output reports/v4_eval_benchmark.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import psutil

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.translator import resolve_lang_mode

# =============================================================================
# 36-TASK DETERMINISTIC BENCHMARK SUITE
# =============================================================================

ANCHOR_IDS: tuple[str, ...] = (
    # 4 Math
    "math_01_comb_7s",
    "math_03_pipes_rate",
    "math_04_mod_pow",
    "math_07_compound_tax",
    # 4 Coding
    "code_01_lru_ttl",
    "code_03_dijkstra",
    "code_04_expr_parser",
    "code_06_topo_sort",
    # 2 Logic
    "logic_01_knights_knaves",
    "logic_02_bayes_medical",
    # 2 Japanese (1 native + 1 en2ja)
    "jp_01_keigo_email",
    "jp_04_en2ja_async_python",
)

SUB1GB_IDS: tuple[str, ...] = (
    # 2 Math
    "math_01_comb_7s",
    "math_04_mod_pow",
    # 2 Coding
    "code_01_lru_ttl",
    "code_04_expr_parser",
    # 1 Logic
    "logic_02_bayes_medical",
    # 1 Japanese
    "jp_01_keigo_email",
)

WARMUP_PROMPT = (
    "Pythonでフィボナッチ数列の第n項を反復で求める短い関数 `fib(n)` を書いてください。"
)


def _math_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "math_01_comb_7s",
            "suite": "math",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "10000から99999までの5桁の正の整数のうち、数字「7」を少なくとも1つ含むものは何個ありますか？\n"
                "簡潔に途中計算を示し、最後に必ずインラインコードで `ANSWER: <整数>` の形式で答えてください。"
            ),
            "answer_type": "number",
            "ground_truth": "37512",
        },
        {
            "id": "math_02_prob_dice",
            "suite": "math",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "Two fair 6-sided dice are rolled. What is the probability that the sum of the two dice "
                "is at least 9?\n"
                "Show concise steps and end with the exact reduced fraction in inline code as `ANSWER: a/b`."
            ),
            "answer_type": "fraction",
            "ground_truth": "5/18",
        },
        {
            "id": "math_03_pipes_rate",
            "suite": "math",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "ある水槽を、給水管Aだけで満たすと8時間、給水管Bだけで満たすと12時間かかり、"
                "排水管Cだけで満水から空にすると24時間かかります。\n"
                "最初、空の水槽に給水管Aと給水管Bだけを同時に4時間開き、その後さらに排水管Cも開いて"
                "3本すべてを同時に開いたところ、水槽が満水になりました。\n"
                "最初から満水になるまでにかかった合計時間（時間単位）を求めてください。\n"
                "簡潔に計算を示し、最後に必ずインラインコードで `ANSWER: <数値>` の形式で答えてください。"
            ),
            "answer_type": "number",
            "ground_truth": "5",
        },
        {
            "id": "math_04_mod_pow",
            "suite": "math",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "What is the remainder when 7^100 is divided by 13?\n"
                "Show concise steps using modular arithmetic and end with `ANSWER: <integer>` in inline code."
            ),
            "answer_type": "number",
            "ground_truth": "9",
        },
        {
            "id": "math_05_system_profit",
            "suite": "math",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "ある書店で、1冊24ドルのハードカバーと1冊11ドルのペーパーバックを合計45冊売り、"
                "売上合計は768ドルでした。1冊あたりの利益がハードカバーは7ドル、ペーパーバックは3ドルのとき、"
                "合計利益は何ドルですか？\n"
                "簡潔に連立方程式を解き、最後に必ずインラインコードで `ANSWER: <整数>` の形式で答えてください。"
            ),
            "answer_type": "number",
            "ground_truth": "219",
        },
        {
            "id": "math_06_trapezoid_area",
            "suite": "math",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "An isosceles trapezoid has parallel bases of lengths 10 and 26, and each of its two "
                "non-parallel legs has length 17. What is the area of the trapezoid?\n"
                "Show concise steps and end with `ANSWER: <integer>` in inline code."
            ),
            "answer_type": "number",
            "ground_truth": "270",
        },
        {
            "id": "math_07_compound_tax",
            "suite": "math",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "10,000ドルを年利10%の年複利で3年間運用しました。3年後に解約する際、"
                "元本には課税されず、増えた利息の合計額に対してのみ20%の税金がかかります。\n"
                "税引き後に手元に残る金額は何ドルですか？\n"
                "簡潔に計算を示し、最後に必ずインラインコードで `ANSWER: <整数>` の形式で答えてください。"
            ),
            "answer_type": "number",
            "ground_truth": "12648",
        },
        {
            "id": "math_08_incl_excl_sum",
            "suite": "math",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "Find the sum of all positive integers strictly less than 200 that are divisible by 3 or 5.\n"
                "Show concise steps and end with `ANSWER: <integer>` in inline code."
            ),
            "answer_type": "number",
            "ground_truth": "9168",
        },
        {
            "id": "math_09_trains_meet",
            "suite": "math",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "X駅とY駅は570km離れています。列車Aは午前8時にX駅を出発してY駅へ時速75kmで向かい、"
                "列車Bは午前9時にY駅を出発してX駅へ時速90kmで向かいます。\n"
                "2つの列車が出会う地点はX駅から何kmの地点ですか？\n"
                "簡潔に計算を示し、最後に必ずインラインコードで `ANSWER: <整数>` の形式で答えてください。"
            ),
            "answer_type": "number",
            "ground_truth": "300",
        },
        {
            "id": "math_10_salt_mixture",
            "suite": "math",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "A chemist has 40 liters of a 25% salt solution (by volume). How many liters of pure salt "
                "(100% salt) must be added to obtain a 40% salt solution?\n"
                "Show concise steps and end with `ANSWER: <number>` in inline code."
            ),
            "answer_type": "number",
            "ground_truth": "10",
        },
        {
            "id": "math_11_divisors_mult6",
            "suite": "math",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "3600の正の約数のうち、6の倍数であるものは何個ありますか？\n"
                "簡潔に素因数分解を用いて求め、最後に必ずインラインコードで `ANSWER: <整数>` の形式で答えてください。"
            ),
            "answer_type": "number",
            "ground_truth": "24",
        },
        {
            "id": "math_12_same_color_balls",
            "suite": "math",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "A bag contains 4 red balls and 6 blue balls. Two balls are drawn at random without replacement. "
                "What is the probability that both balls have the same color?\n"
                "Show concise steps and end with the exact reduced fraction in inline code as `ANSWER: a/b`."
            ),
            "answer_type": "fraction",
            "ground_truth": "7/15",
        },
    ]


def _code_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "code_01_lru_ttl",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 448,
            "prompt": (
                "Python標準ライブラリのみで、TTL付きLRUキャッシュ `class TTLLRUCache` を実装してください。\n"
                "仕様:\n"
                "- `__init__(self, capacity: int, ttl: float, clock=time.monotonic)`\n"
                "- `get(self, key)`: 存在しないか期限切れ（`clock() - ts >= ttl`）なら `None` を返し期限切れエントリを削除。有効なら最新に更新して値を返す。\n"
                "- `put(self, key, value)`: 値を挿入または更新して現在時刻を記録。容量超過時はまず期限切れを削除し、まだ超過していれば最も古く使われたエントリを削除する。\n"
                "余計な説明や使用例は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                t = [100.0]
                clk = lambda: t[0]
                c = TTLLRUCache(2, ttl=10.0, clock=clk)
                assert c.get("a") is None
                c.put("a", 1)
                c.put("b", 2)
                assert c.get("a") == 1  # b is now LRU
                c.put("c", 3)           # evicts b
                assert c.get("b") is None
                assert c.get("a") == 1
                assert c.get("c") == 3
                t[0] += 5.0
                c.put("a", 10)          # refresh a at t=105
                t[0] += 6.0             # t=111: c (t=100) expired, a (t=105) still valid!
                assert c.get("c") is None
                assert c.get("a") == 10
                c.put("d", 4)
                c.put("e", 5)           # evicts a (LRU)
                assert c.get("a") is None
                assert c.get("d") == 4 and c.get("e") == 5
                t[0] += 10.0            # exact boundary: dt == ttl -> expired
                assert c.get("d") is None
            """),
            "reference_code": textwrap.dedent("""
                import time
                from collections import OrderedDict

                class TTLLRUCache:
                    def __init__(self, capacity: int, ttl: float, clock=time.monotonic):
                        self.capacity = capacity
                        self.ttl = ttl
                        self.clock = clock
                        self._data = OrderedDict()

                    def _purge_expired(self, now: float) -> None:
                        expired = [k for k, (_, ts) in self._data.items() if now - ts >= self.ttl]
                        for k in expired:
                            del self._data[k]

                    def get(self, key):
                        if key not in self._data:
                            return None
                        val, ts = self._data[key]
                        if self.clock() - ts >= self.ttl:
                            del self._data[key]
                            return None
                        self._data.move_to_end(key)
                        return val

                    def put(self, key, value) -> None:
                        now = self.clock()
                        if key in self._data:
                            self._data[key] = (value, now)
                            self._data.move_to_end(key)
                            return
                        if len(self._data) >= self.capacity:
                            self._purge_expired(now)
                        while len(self._data) >= self.capacity and self._data:
                            self._data.popitem(last=False)
                        if self.capacity > 0:
                            self._data[key] = (value, now)
            """),
        },
        {
            "id": "code_02_merge_intervals",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 384,
            "prompt": (
                "Pythonで区間マージ関数 `def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:` を実装してください。\n"
                "仕様:\n"
                "- 閉区間 `(start, end)` のリストを受け取り、重なる区間および端点が接する区間（例 `(1, 3)` と `(3, 5)`）を統合する。\n"
                "- 開始点で昇順ソートされたタプルのリストを返す。空リストや負の座標、包含関係にも対応すること。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                assert merge_intervals([]) == []
                assert merge_intervals([(5, 10)]) == [(5, 10)]
                assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]
                assert merge_intervals([(8, 10), (1, 3), (2, 6), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
                assert merge_intervals([(1, 10), (2, 5), (3, 7)]) == [(1, 10)]
                assert merge_intervals([(-10, -5), (-6, 0), (2, 2), (2, 4)]) == [(-10, 0), (2, 4)]
                assert merge_intervals([(4, 5), (1, 2), (2, 4)]) == [(1, 5)]
            """),
            "reference_code": textwrap.dedent("""
                def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
                    if not intervals:
                        return []
                    pts = sorted(intervals, key=lambda x: (x[0], x[1]))
                    out = [pts[0]]
                    for s, e in pts[1:]:
                        ps, pe = out[-1]
                        if s <= pe:
                            out[-1] = (ps, max(pe, e))
                        else:
                            out.append((s, e))
                    return out
            """),
        },
        {
            "id": "code_03_dijkstra",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 448,
            "prompt": (
                "Python標準ライブラリ（`heapq`）でDijkstra最短経路関数 "
                "`def shortest_path(graph: dict[str, list[tuple[str, float]]], start: str, end: str) -> tuple[float, list[str]]:` "
                "を実装してください。\n"
                "仕様:\n"
                "- `graph[u]` は `(v, weight)`（非負の重み）のリストを表す有向グラフ。\n"
                "- `start` から `end` への最小コストとノード列のタプル `(total_cost, path)` を返す。\n"
                "- 到達不可能な場合は `(float('inf'), [])` を返し、`start == end` の場合は `(0.0, [start])` を返す。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                import math
                g = {
                    "A": [("B", 4), ("C", 2)],
                    "B": [("C", 5), ("D", 10)],
                    "C": [("E", 3)],
                    "D": [("F", 11)],
                    "E": [("D", 4), ("B", 1)],
                    "F": [],
                }
                cost, path = shortest_path(g, "A", "D")
                assert math.isclose(cost, 9.0) and path == ["A", "C", "E", "D"], (cost, path)
                cost, path = shortest_path(g, "A", "B")
                assert math.isclose(cost, 4.0) and path == ["A", "B"], (cost, path)
                cost, path = shortest_path(g, "A", "A")
                assert cost == 0 and path == ["A"]
                cost, path = shortest_path(g, "F", "A")
                assert math.isinf(cost) and path == []
                # Cycle and zero-weight edge
                g2 = {"S": [("X", 0), ("Y", 5)], "X": [("S", 1), ("Y", 2)], "Y": [("Z", 3)]}
                cost, path = shortest_path(g2, "S", "Z")
                assert math.isclose(cost, 5.0) and path == ["S", "X", "Y", "Z"]
                # Unlisted target
                cost, path = shortest_path({"A": [("B", 1)]}, "A", "Z")
                assert math.isinf(cost) and path == []
            """),
            "reference_code": textwrap.dedent("""
                import heapq

                def shortest_path(graph: dict[str, list[tuple[str, float]]], start: str, end: str) -> tuple[float, list[str]]:
                    if start == end:
                        return 0.0, [start]
                    dist = {start: 0.0}
                    prev = {}
                    pq = [(0.0, start)]
                    while pq:
                        d, u = heapq.heappop(pq)
                        if d > dist.get(u, float("inf")):
                            continue
                        if u == end:
                            break
                        for v, w in graph.get(u, []):
                            nd = d + w
                            if nd < dist.get(v, float("inf")):
                                dist[v] = nd
                                prev[v] = u
                                heapq.heappush(pq, (nd, v))
                    if end not in dist:
                        return float("inf"), []
                    path = []
                    cur = end
                    while cur is not None:
                        path.append(cur)
                        cur = prev.get(cur)
                    path.reverse()
                    return dist[end], path
            """),
        },
        {
            "id": "code_04_expr_parser",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 448,
            "prompt": (
                "Pythonで数式パーサ関数 `def eval_expr(expr: str) -> float:` を再帰下降構文解析などで実装してください。\n"
                "仕様:\n"
                "- 四則演算 `+`, `-`, `*`, `/`、括弧 `(...)`、単項マイナス（例 `-3 + 2`, `2 * (-4 + 1)`）、空白、整数・小数に対応。\n"
                "- 演算子の優先順位と左結合性（例 `10 - 3 - 2 == 5`, `24 / 6 / 2 == 2`）を正しく処理する。\n"
                "- `eval`, `exec`, `ast` モジュールは使用禁止。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": ["eval(", "exec(", "import ast", "from ast"],
            "test_code": textwrap.dedent("""
                import math
                assert math.isclose(eval_expr("2 + 3 * 4"), 14.0)
                assert math.isclose(eval_expr("(2 + 3) * 4"), 20.0)
                assert math.isclose(eval_expr("10 - 3 - 2"), 5.0)
                assert math.isclose(eval_expr("24 / 6 / 2"), 2.0)
                assert math.isclose(eval_expr("-3 + 5"), 2.0)
                assert math.isclose(eval_expr("2 * (-4 + 1.5)"), -5.0)
                assert math.isclose(eval_expr("((1 + 2) * (3 + 4)) / 7"), 3.0)
                assert math.isclose(eval_expr("-(2 + 3) * -4"), 20.0)
            """),
            "reference_code": textwrap.dedent("""
                def eval_expr(expr: str) -> float:
                    s = expr
                    n = len(s)
                    pos = 0

                    def skip_ws():
                        nonlocal pos
                        while pos < n and s[pos].isspace():
                            pos += 1

                    def parse_expr() -> float:
                        nonlocal pos
                        val = parse_term()
                        while True:
                            skip_ws()
                            if pos < n and s[pos] in "+-":
                                op = s[pos]
                                pos += 1
                                rhs = parse_term()
                                val = val + rhs if op == "+" else val - rhs
                            else:
                                break
                        return val

                    def parse_term() -> float:
                        nonlocal pos
                        val = parse_factor()
                        while True:
                            skip_ws()
                            if pos < n and s[pos] in "*/":
                                op = s[pos]
                                pos += 1
                                rhs = parse_factor()
                                val = val * rhs if op == "*" else val / rhs
                            else:
                                break
                        return val

                    def parse_factor() -> float:
                        nonlocal pos
                        skip_ws()
                        if pos < n and s[pos] == "+":
                            pos += 1
                            return parse_factor()
                        if pos < n and s[pos] == "-":
                            pos += 1
                            return -parse_factor()
                        if pos < n and s[pos] == "(":
                            pos += 1
                            val = parse_expr()
                            skip_ws()
                            if pos >= n or s[pos] != ")":
                                raise ValueError("Missing closing paren")
                            pos += 1
                            return val
                        start = pos
                        while pos < n and (s[pos].isdigit() or s[pos] == "."):
                            pos += 1
                        if pos == start:
                            raise ValueError(f"Unexpected char at {pos}")
                        return float(s[start:pos])

                    return parse_expr()
            """),
        },
        {
            "id": "code_05_trie_wildcard",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 448,
            "prompt": (
                "Pythonでワイルドカード検索対応のトライ木 `class WildcardTrie` を実装してください。\n"
                "仕様:\n"
                "- `insert(self, word: str) -> None`: 単語を登録。\n"
                "- `search(self, pattern: str) -> bool`: 完全一致検索。`.` は任意のちょうど1文字にマッチ。\n"
                "- `starts_with(self, prefix: str) -> bool`: `prefix` で始まる登録済み単語が存在するか（ワイルドカードなし）。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                tr = WildcardTrie()
                for w in ["bad", "dad", "mad", "pad", "badge", ""]:
                    tr.insert(w)
                assert tr.search("") is True
                assert tr.search("bad") is True
                assert tr.search("ba") is False
                assert tr.search(".ad") is True
                assert tr.search("b..") is True
                assert tr.search("b...") is False
                assert tr.search("b..g.") is True
                assert tr.starts_with("ba") is True
                assert tr.starts_with("badg") is True
                assert tr.starts_with("cat") is False
            """),
            "reference_code": textwrap.dedent("""
                class WildcardTrie:
                    def __init__(self):
                        self.root = {}

                    def insert(self, word: str) -> None:
                        node = self.root
                        for ch in word:
                            node = node.setdefault(ch, {})
                        node["#"] = True

                    def search(self, pattern: str) -> bool:
                        def dfs(node, i):
                            if i == len(pattern):
                                return "#" in node
                            ch = pattern[i]
                            if ch == ".":
                                return any(dfs(nxt, i + 1) for k, nxt in node.items() if k != "#")
                            if ch not in node:
                                return False
                            return dfs(node[ch], i + 1)
                        return dfs(self.root, 0)

                    def starts_with(self, prefix: str) -> bool:
                        node = self.root
                        for ch in prefix:
                            if ch not in node:
                                return False
                            node = node[ch]
                        return True
            """),
        },
        {
            "id": "code_06_topo_sort",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 448,
            "prompt": (
                "Pythonで閉路検出と辞書順最小出力を備えたトポロジカルソート関数 "
                "`def topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None:` を実装してください。\n"
                "仕様:\n"
                "- ノードは `0` から `num_nodes - 1` の整数。辺 `(u, v)` は `u` が `v` より先であることを表す。\n"
                "- 複数の有効な順序がある場合は最小ヒープ（Kahn法 + `heapq`）で辞書順最小の順序を返す。\n"
                "- 閉路（サイクル）が存在する場合は `None` を返す。重複辺にも対応すること。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                assert topological_sort(4, [(1, 0), (2, 0), (3, 1), (3, 2)]) == [3, 1, 2, 0]
                assert topological_sort(3, [(2, 1)]) == [0, 2, 1]
                assert topological_sort(3, [(0, 1), (1, 2), (2, 0)]) is None
                assert topological_sort(2, [(0, 0)]) is None
                assert topological_sort(0, []) == []
                # Duplicate edges should not break indegree
                assert topological_sort(3, [(0, 1), (0, 1), (1, 2)]) == [0, 1, 2]
            """),
            "reference_code": textwrap.dedent("""
                import heapq

                def topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None:
                    adj = [[] for _ in range(num_nodes)]
                    indeg = [0] * num_nodes
                    seen = set()
                    for u, v in edges:
                        if (u, v) in seen:
                            continue
                        seen.add((u, v))
                        adj[u].append(v)
                        indeg[v] += 1
                    pq = [i for i in range(num_nodes) if indeg[i] == 0]
                    heapq.heapify(pq)
                    order = []
                    while pq:
                        u = heapq.heappop(pq)
                        order.append(u)
                        for v in adj[u]:
                            indeg[v] -= 1
                            if indeg[v] == 0:
                                heapq.heappush(pq, v)
                    return order if len(order) == num_nodes else None
            """),
        },
        {
            "id": "code_07_spiral_matrix",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 384,
            "prompt": (
                "Pythonで以下の2つの行列操作関数を実装してください。\n"
                "1. `def spiral_order(matrix: list[list[int]]) -> list[int]:`: 任意の m×n 行列を時計回りの渦巻き順で1次元リストにして返す（空行列・1行・1列にも対応）。\n"
                "2. `def rotate_90_cw(matrix: list[list[int]]) -> list[list[int]]:`: n×n 正方行列を時計回りに90度回転した新しい行列を返す（入力行列を破壊しないこと）。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                assert spiral_order([]) == []
                assert spiral_order([[]]) == []
                assert spiral_order([[1, 2, 3]]) == [1, 2, 3]
                assert spiral_order([[1], [2], [3]]) == [1, 2, 3]
                assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
                assert spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]
                m = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
                m_copy = [row[:] for row in m]
                assert rotate_90_cw(m) == [[7, 4, 1], [8, 5, 2], [9, 6, 3]]
                assert m == m_copy
                assert rotate_90_cw([]) == []
            """),
            "reference_code": textwrap.dedent("""
                def spiral_order(matrix: list[list[int]]) -> list[int]:
                    if not matrix or not matrix[0]:
                        return []
                    top, bottom = 0, len(matrix) - 1
                    left, right = 0, len(matrix[0]) - 1
                    out = []
                    while top <= bottom and left <= right:
                        for c in range(left, right + 1):
                            out.append(matrix[top][c])
                        top += 1
                        for r in range(top, bottom + 1):
                            out.append(matrix[r][right])
                        right -= 1
                        if top <= bottom:
                            for c in range(right, left - 1, -1):
                                out.append(matrix[bottom][c])
                            bottom -= 1
                        if left <= right:
                            for r in range(bottom, top - 1, -1):
                                out.append(matrix[r][left])
                            left += 1
                    return out

                def rotate_90_cw(matrix: list[list[int]]) -> list[list[int]]:
                    if not matrix:
                        return []
                    return [list(row) for row in zip(*matrix[::-1])]
            """),
        },
        {
            "id": "code_08_token_bucket",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 384,
            "prompt": (
                "Python標準ライブラリのみでトークンバケット方式のレート制限クラス `class TokenBucket` を実装してください。\n"
                "仕様:\n"
                "- `__init__(self, rate: float, capacity: float, clock=time.monotonic)`: 初期状態は満タン（`capacity` トークン）。毎秒 `rate` トークン連続補充され、上限は `capacity`。\n"
                "- `available(self) -> float`: 現在時刻まで補充した残トークン数を返す。\n"
                "- `allow(self, tokens: float = 1.0) -> bool`: 残トークンが `tokens` 以上なら消費して `True`、不足なら消費せず `False` を返す。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                import math
                t = [0.0]
                b = TokenBucket(rate=2.0, capacity=5.0, clock=lambda: t[0])
                assert math.isclose(b.available(), 5.0)
                assert b.allow(3.0) is True
                assert math.isclose(b.available(), 2.0)
                assert b.allow(3.0) is False  # must NOT consume
                assert math.isclose(b.available(), 2.0)
                t[0] += 1.0  # +2.0 -> 4.0
                assert math.isclose(b.available(), 4.0)
                assert b.allow(4.0) is True
                assert math.isclose(b.available(), 0.0)
                t[0] += 10.0  # capped at 5.0
                assert math.isclose(b.available(), 5.0)
                assert b.allow(6.0) is False
            """),
            "reference_code": textwrap.dedent("""
                import time

                class TokenBucket:
                    def __init__(self, rate: float, capacity: float, clock=time.monotonic):
                        self.rate = float(rate)
                        self.capacity = float(capacity)
                        self.clock = clock
                        self._tokens = float(capacity)
                        self._last = float(clock())

                    def _refill(self) -> None:
                        now = float(self.clock())
                        dt = max(0.0, now - self._last)
                        self._tokens = min(self.capacity, self._tokens + dt * self.rate)
                        self._last = now

                    def available(self) -> float:
                        self._refill()
                        return self._tokens

                    def allow(self, tokens: float = 1.0) -> bool:
                        self._refill()
                        if self._tokens >= tokens:
                            self._tokens -= tokens
                            return True
                        return False
            """),
        },
        {
            "id": "code_09_nested_diff",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 384,
            "prompt": (
                "Pythonでネストされた辞書の再帰差分関数 `def dict_diff(old: dict, new: dict) -> dict[str, tuple]:` を実装してください。\n"
                "仕様:\n"
                "- 同じ値を持つキーは結果に含めない。\n"
                "- 両方の値が `dict` の場合はドット区切りパス（例 `'a.b'`）で再帰的に比較する。\n"
                "- 追加・削除・変更された葉キーを `path: (old_val, new_val)` の形式で返す（片方に存在しない場合は `None` とする）。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent("""
                assert dict_diff({}, {}) == {}
                assert dict_diff({"a": 1, "b": {"c": 2}}, {"a": 1, "b": {"c": 2}}) == {}
                old = {"a": 1, "b": {"x": 10, "y": 20}, "c": 3}
                new = {"a": 1, "b": {"x": 10, "y": 25, "z": 30}, "d": 4}
                assert dict_diff(old, new) == {
                    "b.y": (20, 25),
                    "b.z": (None, 30),
                    "c": (3, None),
                    "d": (None, 4),
                }
                # Type change between dict and scalar
                assert dict_diff({"k": {"sub": 1}}, {"k": 42}) == {"k": ({"sub": 1}, 42)}
                assert dict_diff({"k": 42}, {"k": {"sub": 1}}) == {"k": (42, {"sub": 1})}
            """),
            "reference_code": textwrap.dedent("""
                def dict_diff(old: dict, new: dict) -> dict[str, tuple]:
                    out = {}
                    def _walk(d1, d2, prefix):
                        for k in set(d1.keys()) | set(d2.keys()):
                            path = f"{prefix}.{k}" if prefix else str(k)
                            in1 = k in d1
                            in2 = k in d2
                            if in1 and in2:
                                v1, v2 = d1[k], d2[k]
                                if isinstance(v1, dict) and isinstance(v2, dict):
                                    _walk(v1, v2, path)
                                elif v1 != v2:
                                    out[path] = (v1, v2)
                            elif in1:
                                out[path] = (d1[k], None)
                            else:
                                out[path] = (None, d2[k])
                    _walk(old, new, "")
                    return out
            """),
        },
        {
            "id": "code_10_bracket_validator",
            "suite": "code",
            "lang": "ja",
            "max_new_tokens": 384,
            "prompt": (
                "Pythonで文字列リテラルとエスケープを考慮した括弧検証関数 "
                "`def is_valid_code_brackets(s: str) -> bool:` を実装してください。\n"
                "仕様:\n"
                "- `()`, `[]`, `{}` の対応関係が正しいかを判定する。\n"
                "- シングルクォート `'...'` およびダブルクォート `\"...\"` の文字列内部にある括弧は無視する。\n"
                "- 文字列内部のバックスラッシュエスケープ（`\\\"`, `\\'`, `\\\\` など）を正しく処理する。\n"
                "- 文字列リテラルが閉じられていない場合は `False` を返す。\n"
                "余計な説明は省き、動作するコードだけを1つの ```python ... ``` ブロックで出力してください。"
            ),
            "forbidden_substrings": [],
            "test_code": textwrap.dedent(r"""
                assert is_valid_code_brackets("") is True
                assert is_valid_code_brackets("func(a[0], {'k': [1, 2]})") is True
                assert is_valid_code_brackets("([)]") is False
                assert is_valid_code_brackets('print("unmatched ( [ {")') is True
                assert is_valid_code_brackets(r"s = 'escaped \' quote ('") is True
                assert is_valid_code_brackets(r's = "escaped backslash \\")') is False
                assert is_valid_code_brackets(r's = "escaped backslash \\" + (1)') is True
                assert is_valid_code_brackets('unclosed = "hello') is False
                assert is_valid_code_brackets('''x = 'a"b' + (1)''') is True
            """),
            "reference_code": textwrap.dedent(r"""
                def is_valid_code_brackets(s: str) -> bool:
                    stack = []
                    pairs = {")": "(", "]": "[", "}": "{"}
                    in_quote = None
                    i = 0
                    n = len(s)
                    while i < n:
                        ch = s[i]
                        if in_quote is not None:
                            if ch == "\\":
                                i += 2
                                continue
                            if ch == in_quote:
                                in_quote = None
                        else:
                            if ch in ("'", '"'):
                                in_quote = ch
                            elif ch in "([{":
                                stack.append(ch)
                            elif ch in ")]}":
                                if not stack or stack[-1] != pairs[ch]:
                                    return False
                                stack.pop()
                        i += 1
                    return in_quote is None and not stack
            """),
        },
    ]


def _logic_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "logic_01_knights_knaves",
            "suite": "logic",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "On an island, Knights always tell the truth and Knaves always lie. "
                "You meet two residents, A and B. A says: 'At least one of us is a Knave.'\n"
                "Determine what A and B are. Choose exactly one of:\n"
                "- `A=Knight, B=Knave`\n"
                "- `A=Knave, B=Knight`\n"
                "- `A=Knight, B=Knight`\n"
                "- `A=Knave, B=Knave`\n"
                "Give concise reasoning and end with `ANSWER: A=..., B=...` in inline code."
            ),
            "answer_type": "choice",
            "ground_truth": "A=Knight, B=Knave",
        },
        {
            "id": "logic_02_bayes_medical",
            "suite": "logic",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "ある希少疾患の有病率は1%（100人に1人）です。検査の感度は90%（罹患者の90%が陽性）、"
                "偽陽性率は10%（非罹患者の10%が陽性）です。\n"
                "ランダムに選んだ1人が検査で陽性だったとき、実際に罹患している確率を既約分数 `a/b` で求めてください。\n"
                "簡潔にベイズの定理で計算し、最後に必ずインラインコードで `ANSWER: a/b` の形式で答えてください。"
            ),
            "answer_type": "fraction",
            "ground_truth": "1/12",
        },
        {
            "id": "logic_03_chessboard_domino",
            "suite": "logic",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "Two diagonally opposite corners are removed from a standard 8x8 chessboard, leaving 62 squares. "
                "Can the remaining 62 squares be completely tiled by 31 non-overlapping 2x1 dominoes?\n"
                "Give a concise invariant proof and end with `ANSWER: YES` or `ANSWER: NO` in inline code."
            ),
            "answer_type": "yesno",
            "ground_truth": "NO",
        },
        {
            "id": "logic_04_deadlock_unlock",
            "suite": "logic",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "2つのスレッドT1とT2、2つのミューテックスM1とM2があります。\n"
                "T1は「M1をロック → M2をロック → 処理 → 解放」、T2は「M2をロック → M1をロック → 処理 → 解放」の順に実行します。\n"
                "ロック取得順は変えずに、T2の「解放順（unlock順）」だけを逆にするだけでデッドロックを防げますか？\n"
                "簡潔に理由を述べ、最後に必ずインラインコードで `ANSWER: YES` または `ANSWER: NO` で答えてください。"
            ),
            "answer_type": "yesno",
            "ground_truth": "NO",
        },
        {
            "id": "logic_05_bigo_string_concat",
            "suite": "logic",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "Consider a loop that builds a string of length n by executing `s = s + 'a'` inside "
                "`for _ in range(n)` under standard immutable-string semantics (every concatenation allocates "
                "a new string and copies all existing characters).\n"
                "What is the worst-case time complexity? Choose one of: `O(1)`, `O(log n)`, `O(n)`, `O(n log n)`, `O(n^2)`.\n"
                "Give a concise explanation and end with `ANSWER: <complexity>` in inline code."
            ),
            "answer_type": "bigo",
            "ground_truth": "O(n^2)",
        },
        {
            "id": "logic_06_sql_not_in_null",
            "suite": "logic",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "標準SQLのテーブル `T` にカラム `x` があり、行の値が `1`, `2`, `NULL` の合計3行だけ入っています。\n"
                "クエリ `SELECT COUNT(*) FROM T WHERE x NOT IN (1, NULL);` はどの整数値を返しますか？\n"
                "SQLの3値論理に基づいて簡潔に説明し、最後に必ずインラインコードで `ANSWER: <整数>` の形式で答えてください。"
            ),
            "answer_type": "number",
            "ground_truth": "0",
        },
        {
            "id": "logic_07_physics_ke",
            "suite": "logic",
            "lang": "en",
            "max_new_tokens": 256,
            "prompt": (
                "A 2 kg object starts from rest and accelerates at a constant 3 m/s^2 for 4 seconds. "
                "What is its kinetic energy in Joules at t = 4 s?\n"
                "Show concise steps and end with `ANSWER: <integer>` in inline code."
            ),
            "answer_type": "number",
            "ground_truth": "144",
        },
        {
            "id": "logic_08_monty_hall_4doors",
            "suite": "logic",
            "lang": "ja",
            "max_new_tokens": 256,
            "prompt": (
                "4つのドア（A, B, C, D）があり、1つの後ろに賞品、3つの後ろにハズレがあります。\n"
                "あなたがドアAを選んだ後、正解を知っている司会者が残りの3つのドアの中からハズレのドアを「1つだけ」開けました。\n"
                "あなたが最初に選んだAをやめて、残りの閉じた2つのドアのどちらか一方に乗り換えた場合、賞品が当たる確率はいくらですか？\n"
                "簡潔に確率を計算し、最後に必ずインラインコードで `ANSWER: a/b`（既約分数）の形式で答えてください。"
            ),
            "answer_type": "fraction",
            "ground_truth": "3/8",
        },
    ]


def _jp_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "jp_01_keigo_email",
            "suite": "jp",
            "lang": "ja",
            "expected_auto_mode": "native",
            "max_new_tokens": 256,
            "prompt": (
                "取引先の株式会社ABCの山田部長宛に、来週火曜日の14時に予定していた打ち合わせを、"
                "都合により来週水曜日の同じ14時へ日程変更をお願いする丁寧なビジネスメールを敬語で作成してください。"
            ),
            "checks": ["keigo", "schedule_change"],
        },
        {
            "id": "jp_02_history_meiji",
            "suite": "jp",
            "lang": "ja",
            "expected_auto_mode": "native",
            "max_new_tokens": 256,
            "prompt": (
                "明治維新における「廃藩置県」の目的と、その後の日本の近代化に与えた影響について、"
                "日本史の観点から要点を3つに絞ってわかりやすく解説してください。"
            ),
            "checks": ["three_points", "meiji_terms"],
        },
        {
            "id": "jp_03_nuanced_summary",
            "suite": "jp",
            "lang": "ja",
            "expected_auto_mode": "native",
            "max_new_tokens": 256,
            "prompt": (
                "以下の文章を自然な日本語で100字以内に要約し、やわらかく丁寧な表現に添削してください。\n"
                "「当サービスは来月末をもって旧バージョンのサポートを全面的に終了する予定であり、"
                "未移行のユーザーにおかれましてはデータ損失を防ぐため速やかに最新版へのアップデートを実施いただく必要があります。」"
            ),
            "checks": ["summary_content"],
        },
        {
            "id": "jp_04_en2ja_async_python",
            "suite": "jp",
            "lang": "ja",
            "expected_auto_mode": "en2ja",
            "max_new_tokens": 256,
            "prompt": (
                "Pythonの `asyncio` において、コルーチン内で `time.sleep(5)` のようなブロッキング処理を直接呼んではいけない理由と、"
                "正しい代替手段（`asyncio.sleep` や `asyncio.to_thread`）を短いコード例付きでわかりやすく解説してください。"
            ),
            "checks": ["code_block_intact", "asyncio_terms"],
        },
        {
            "id": "jp_05_en2ja_gpu_memory",
            "suite": "jp",
            "lang": "ja",
            "expected_auto_mode": "en2ja",
            "max_new_tokens": 256,
            "prompt": (
                "GPUのメモリ帯域幅がLLMのデコード速度（トークン生成速度）のボトルネックになる理由と、"
                "KVキャッシュやバッチサイズとの関係についてわかりやすく説明してください。"
            ),
            "checks": ["gpu_bandwidth_terms"],
        },
        {
            "id": "jp_06_en2ja_negation_git",
            "suite": "jp",
            "lang": "ja",
            "expected_auto_mode": "en2ja",
            "max_new_tokens": 256,
            "prompt": (
                "Gitの `git reset --soft HEAD~1` と `git reset --hard HEAD~1` の決定的な違い"
                "（コミット取り消し後にワーキングツリーやステージングの変更が消えるか・消えないか）を、"
                "初心者が絶対に誤解しないように簡潔に説明してください。"
            ),
            "checks": ["git_reset_terms"],
        },
    ]


ALL_TASKS: list[dict[str, Any]] = _math_tasks() + _code_tasks() + _logic_tasks() + _jp_tasks()
TASKS_BY_ID: dict[str, dict[str, Any]] = {t["id"]: t for t in ALL_TASKS}


# =============================================================================
# AUTOMATED GRADERS (100% HONEST, ZERO CHERRY-PICKING)
# =============================================================================

_RE_ANSWER_INLINE = re.compile(r"`\s*ANSWER\s*:\s*([^`\n]+?)\s*`", re.IGNORECASE)
_RE_ANSWER_PLAIN = re.compile(
    r"(?:ANSWER|Final\s+Answer|最終回答|答え)\s*[:：]\s*\*{0,2}`?([^\n`*]+)`?\*{0,2}",
    re.IGNORECASE,
)
_RE_BOXED = re.compile(r"\\boxed\{([^{}]+)\}")


def _clean_latex_num(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", s)
    # Handle \frac{a}{b} or \dfrac{a}{b}
    s = re.sub(r"\\d?frac\{\s*([^{}]+?)\s*\}\{\s*([^{}]+?)\s*\}", r"\1/\2", s)
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    return s


def _parse_fraction_or_num(raw: str) -> Fraction | None:
    s = _clean_latex_num(raw)
    # Strip trailing units like "hours", "dollars", "km", "liters", "J", "Joules", "時間", "ドル", "個"
    m = re.match(r"^(-?\d+(?:\.\d+)?(?:/-?\d+(?:\.\d+)?)?)", s)
    if not m:
        # Try finding fraction/number inside string
        m = re.search(r"(-?\d+/\d+|-?\d+(?:\.\d+)?)", s)
    if not m:
        return None
    tok = m.group(1)
    try:
        if "/" in tok:
            a, b = tok.split("/", 1)
            return Fraction(a) / Fraction(b)
        return Fraction(tok)
    except Exception:
        return None


def _extract_answer_candidate(text: str) -> tuple[str | None, str]:
    """Return (extracted_string, extraction_source)."""
    matches = _RE_ANSWER_INLINE.findall(text)
    if matches:
        return matches[-1].strip(), "inline_tag"
    matches = _RE_ANSWER_PLAIN.findall(text)
    if matches:
        return matches[-1].strip(), "plain_tag"
    matches = _RE_BOXED.findall(text)
    if matches:
        return matches[-1].strip(), "boxed"
    return None, "none"


def grade_math_or_logic(task: dict[str, Any], output_text: str, english_text: str) -> dict[str, Any]:
    """Grade math/logic answer from FINAL user-facing output_text (also inspect english_text for diagnostics)."""
    atype = task["answer_type"]
    gt = task["ground_truth"]

    cand, src = _extract_answer_candidate(output_text)
    # Fallback: if output_text had no tag (e.g., translated tag wording), check last line of output_text
    if cand is None:
        lines = [ln.strip() for ln in output_text.strip().splitlines() if ln.strip()]
        if lines:
            cand = lines[-1]
            src = "last_line"

    def _matches(candidate: str | None) -> bool:
        if not candidate:
            return False
        if atype in ("number", "fraction"):
            gt_f = _parse_fraction_or_num(gt)
            c_f = _parse_fraction_or_num(candidate)
            if gt_f is not None and c_f is not None and gt_f == c_f:
                return True
            return False
        if atype == "yesno":
            c_up = candidate.upper()
            if gt == "YES":
                return bool(re.search(r"\bYES\b", c_up)) and not bool(re.search(r"\bNO\b", c_up))
            return bool(re.search(r"\bNO\b", c_up)) and not bool(re.search(r"\bYES\b", c_up))
        if atype == "choice":
            norm_c = re.sub(r"\s+", "", candidate).lower()
            norm_gt = re.sub(r"\s+", "", gt).lower()
            return norm_gt in norm_c
        if atype == "bigo":
            norm_c = re.sub(r"\s+", "", candidate).replace("²", "^2").replace("$", "").lower()
            norm_gt = re.sub(r"\s+", "", gt).lower()
            return norm_gt in norm_c or "o(n**2)" in norm_c
        return False

    passed = _matches(cand)
    en_cand, en_src = _extract_answer_candidate(english_text)
    en_passed = _matches(en_cand)

    return {
        "passed": passed,
        "ground_truth": gt,
        "extracted_answer": cand,
        "extraction_source": src,
        "english_extracted_answer": en_cand,
        "english_passed": en_passed,
        "translator_corrupted_answer": bool(en_passed and not passed),
    }


_RE_PY_FENCE = re.compile(r"```(?:python|py)\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RE_ANY_FENCE = re.compile(r"```\s*\r?\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> tuple[str | None, str]:
    """Extract Python code from the FINAL user-facing output_text."""
    m = _RE_PY_FENCE.findall(text)
    if m:
        # Join multiple blocks if helper + main, or pick largest/all
        return "\n\n".join(blk.strip() for blk in m), "python_fence"
    m2 = _RE_ANY_FENCE.findall(text)
    if m2:
        return "\n\n".join(blk.strip() for blk in m2), "generic_fence"
    # Unclosed python fence (if truncated at max_new_tokens)
    m3 = re.search(r"```(?:python|py)\s*\r?\n(.*)$", text, re.DOTALL | re.IGNORECASE)
    if m3:
        return m3.group(1).strip(), "unclosed_python_fence"
    return None, "none"


def grade_code(task: dict[str, Any], output_text: str, english_text: str) -> dict[str, Any]:
    """Extract Python code from FINAL output_text and run real unit tests in an isolated subprocess."""
    code, extract_src = extract_python_code(output_text)
    en_code, _ = extract_python_code(english_text)
    passthrough_preserved = (code is not None and en_code is not None and code.strip() == en_code.strip())

    if not code:
        return {
            "passed": False,
            "extract_source": extract_src,
            "syntax_ok": False,
            "forbidden_violation": None,
            "passthrough_preserved": passthrough_preserved,
            "error": "No Python code block found in output_text",
        }

    for forb in task.get("forbidden_substrings", []):
        if forb in code:
            return {
                "passed": False,
                "extract_source": extract_src,
                "syntax_ok": True,
                "forbidden_violation": forb,
                "passthrough_preserved": passthrough_preserved,
                "error": f"Forbidden construct used: {forb}",
            }

    # Check syntax first
    try:
        compile(code, "<generated>", "exec")
        syntax_ok = True
    except SyntaxError as e:
        return {
            "passed": False,
            "extract_source": extract_src,
            "syntax_ok": False,
            "forbidden_violation": None,
            "passthrough_preserved": passthrough_preserved,
            "error": f"SyntaxError: {e}",
        }

    # Run tests in isolated subprocess with 5s timeout
    harness = (
        code
        + "\n\n# --- UNIT TESTS ---\n"
        + task["test_code"]
        + "\nprint('__ALL_TESTS_PASSED__')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(harness)
        tmp_path = tf.name

    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        ok = proc.returncode == 0 and "__ALL_TESTS_PASSED__" in proc.stdout
        err = ""
        if not ok:
            err = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}").strip()[-600:]
        return {
            "passed": ok,
            "extract_source": extract_src,
            "syntax_ok": syntax_ok,
            "forbidden_violation": None,
            "passthrough_preserved": passthrough_preserved,
            "error": err if not ok else "",
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "extract_source": extract_src,
            "syntax_ok": syntax_ok,
            "forbidden_violation": None,
            "passthrough_preserved": passthrough_preserved,
            "error": "TimeoutExpired (>5.0s)",
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


_RE_JP_SCRIPT = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
# Strictly simplified-Chinese-only characters (NEVER Japanese Joyo kanji!)
_RE_SC_LEAK = re.compile(r"[这为说们对进经动现过关样种军备个没还从给让与实际问题么发长]")


def _has_repetition_loop(text: str) -> bool:
    """Detect degenerate repetition loops (any 18+ char non-whitespace span repeated >= 4 times)."""
    cleaned = re.sub(r"\s+", " ", text)
    if len(cleaned) < 80:
        return False
    for step in (18, 30):
        counts: dict[str, int] = {}
        for i in range(0, len(cleaned) - step + 1, 6):
            sub = cleaned[i : i + step]
            if len(sub.strip()) < step // 2:
                continue
            counts[sub] = counts.get(sub, 0) + 1
            if counts[sub] >= 4:
                return True
    return False


def grade_jp_quality(task: dict[str, Any], output_text: str, resolved_lang_mode: str) -> dict[str, Any]:
    """Automated structural, linguistic & accuracy sanity checks for Japanese tasks."""
    flags: list[str] = []
    # Strip both closed AND unclosed (truncated) fenced code blocks when computing Japanese character ratio
    prose_only = _RE_ANY_FENCE.sub("", output_text)
    prose_only = re.sub(r"```[a-zA-Z0-9_+-]*\s*\r?\n.*$", "", prose_only, flags=re.DOTALL)
    non_ws = re.sub(r"\s+", "", prose_only)
    jp_chars = len(_RE_JP_SCRIPT.findall(non_ws))
    jp_ratio = jp_chars / max(1, len(non_ws))

    if len(output_text.strip()) < 45:
        flags.append("TOO_SHORT")
    if "\ufffd" in output_text:
        flags.append("UTF8_REPLACEMENT_CHAR")
    if _has_repetition_loop(output_text):
        flags.append("REPETITION_LOOP")
    if jp_ratio < 0.30:
        flags.append(f"LOW_JP_RATIO({jp_ratio:.2f})")
    sc_hits = _RE_SC_LEAK.findall(prose_only)
    if len(sc_hits) >= 1:
        flags.append(f"SIMPLIFIED_CN_LEAK({''.join(sc_hits[:4])})")

    checks = task.get("checks", [])
    if "keigo" in checks:
        if not any(w in output_text for w in ("お世話になっております", "申し上げます", "いただけますでしょうか", "申し訳", "恐れ入りますが", "何卒", "よろしく")):
            flags.append("MISSING_KEIGO_MARKERS")
    if "schedule_change" in checks:
        if not ("水曜" in output_text and ("変更" in output_text or "調整" in output_text or "延期" in output_text)):
            flags.append("MISSING_SCHEDULE_CHANGE")
    if "three_points" in checks:
        # Expect numbered or bulleted points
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
        return grade_jp_quality(task, output_text, resolved_lang_mode)
    raise ValueError(f"Unknown suite: {suite}")


# =============================================================================
# SELF-TEST (VERIFY ALL 36 TASKS, ROUTING & GRADERS BEFORE GPU EXECUTION)
# =============================================================================

def run_self_test() -> None:
    print(f"[self-test] Verifying {len(ALL_TASKS)} tasks (12 math + 10 code + 8 logic + 6 jp)...")
    counts = {}
    for t in ALL_TASKS:
        counts[t["suite"]] = counts.get(t["suite"], 0) + 1
    assert counts == {"math": 12, "code": 10, "logic": 8, "jp": 6}, counts
    assert len(ANCHOR_IDS) == 12 and all(tid in TASKS_BY_ID for tid in ANCHOR_IDS)
    assert len(SUB1GB_IDS) == 6 and all(tid in TASKS_BY_ID for tid in SUB1GB_IDS)

    # Verify auto-routing for JP tasks & coding tasks
    for t in ALL_TASKS:
        auto_mode = resolve_lang_mode(t["prompt"], "auto")
        if t["suite"] == "jp":
            assert auto_mode == t["expected_auto_mode"], (
                f"{t['id']}: expected auto={t['expected_auto_mode']}, got {auto_mode}"
            )
        elif t["suite"] == "code":
            assert auto_mode == "en2ja", f"{t['id']}: expected code auto=en2ja, got {auto_mode}"

    # Verify all 10 coding reference solutions pass unit tests in isolated subprocess!
    for t in ALL_TASKS:
        if t["suite"] == "code":
            fenced = f"こちらが実装です。\n```python\n{t['reference_code'].strip()}\n```\n"
            res = grade_code(t, fenced, fenced)
            assert res["passed"], f"Reference solution FAILED for {t['id']}: {res}"
            print(f"  [code PASS] {t['id']}")
        elif t["suite"] in ("math", "logic"):
            fake = f"Step 1... Therefore `ANSWER: {t['ground_truth']}`."
            res = grade_math_or_logic(t, fake, fake)
            assert res["passed"], f"Grader FAILED for {t['id']}: {res}"

    # Verify math ground truths programmatically!
    assert 90000 - 8 * (9**4) == 37512
    assert Fraction(sum(1 for a in range(1, 7) for b in range(1, 7) if a + b >= 9), 36) == Fraction(5, 18)
    assert Fraction(4) * (Fraction(1, 8) + Fraction(1, 12)) + Fraction(1) * (Fraction(1, 8) + Fraction(1, 12) - Fraction(1, 24)) == 1
    assert pow(7, 100, 13) == 9
    assert 21 * 24 + 24 * 11 == 768 and 21 * 7 + 24 * 3 == 219
    assert (10 + 26) // 2 * 15 == 270 and 8**2 + 15**2 == 17**2
    assert 10000 * 1331 // 1000 - (3310 * 20 // 100) == 12648
    assert sum(x for x in range(1, 200) if x % 3 == 0 or x % 5 == 0) == 9168
    assert 75 + 3 * 75 == 300 and 75 + 3 * (75 + 90) == 570
    assert Fraction(10 + 10, 40 + 10) == Fraction(40, 100)
    assert sum(1 for d in range(1, 3601) if 3600 % d == 0 and d % 6 == 0) == 24
    assert Fraction(6 + 15, 45) == Fraction(7, 15)
    assert Fraction(9, 108) == Fraction(1, 12)
    assert Fraction(3, 4) * Fraction(1, 2) == Fraction(3, 8)
    print("[self-test] ALL 36 tasks, routing checks, math proofs, and 10/10 code unit-test harnesses PASSED!")


# =============================================================================
# HOST TELEMETRY & EXECUTION HARNESS
# =============================================================================

def snapshot_host_load() -> dict[str, Any]:
    import torch

    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=0.5)
    top_procs = []
    for p in psutil.process_iter(["pid", "name", "memory_info", "num_threads"]):
        try:
            mi = p.info["memory_info"]
            if mi is not None and mi.rss > 300 * 1024 * 1024:
                top_procs.append({
                    "pid": p.info["pid"],
                    "name": p.info["name"],
                    "rss_mib": round(mi.rss / (1024**2), 1),
                    "threads": p.info["num_threads"],
                })
        except Exception:
            pass
    top_procs.sort(key=lambda x: x["rss_mib"], reverse=True)

    gpu_info = {}
    if torch.cuda.is_available():
        free_b, tot_b = torch.cuda.mem_get_info(0)
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "total_vram_mib": round(tot_b / (1024**2), 1),
            "free_vram_mib": round(free_b / (1024**2), 1),
        }

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_load_pct": round(cpu_pct, 1),
        "ram_total_gib": round(vm.total / (1024**3), 2),
        "ram_avail_gib": round(vm.available / (1024**3), 2),
        "ram_used_pct": round(vm.percent, 1),
        "gpu": gpu_info,
        "heavy_external_procs": top_procs[:6],
    }


def compact_turn_record(task: dict[str, Any], res: dict[str, Any], grade: dict[str, Any]) -> dict[str, Any]:
    g = res["generation"]
    tr = res["translation"]
    n_passes = max(1, g["timing"].get("forward_passes", 1))
    n_ver = max(1, g.get("n_verify_passes", n_passes))
    cache = g["cache"]
    timing = g["timing"]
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

    eff_speeds = [v["eff_jp_tok_s"] for v in vals]
    eng_speeds = [v["eng_decode_tok_s"] for v in vals]
    pass_ms = [v["per_pass_ms"]["pass_ms"] for v in vals]
    taus = [v["mean_tau"] for v in vals]
    covs = [v["cache"].get("mean_token_cov", 1.0) for v in vals]
    margins = [v["logit_margin"]["mean"] for v in vals if v.get("logit_margin")]
    low_m1 = [v["logit_margin"]["low_lt_1_rate"] for v in vals if v.get("logit_margin")]
    low_m15 = [v["logit_margin"]["low_lt_1_5_rate"] for v in vals if v.get("logit_margin")]

    return {
        "n_tasks": len(vals),
        "accuracy": {
            "overall": _acc(vals),
            "math": _acc(by_suite["math"]),
            "code_pass_at_1": _acc(by_suite["code"]),
            "logic": _acc(by_suite["logic"]),
            "jp": _acc(by_suite["jp"]),
        },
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


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_preset_eval(
    preset_name: str,
    task_ids: list[str],
    results: dict[str, Any],
    out_path: Path,
    translator: Any,
    pack_dir: str,
    ram_budget_gb: float | None,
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

    print("\n" + "=" * 92, flush=True)
    print(
        f"[eval] PRESET `{preset_name}` ({len(pending_ids)}/{len(task_ids)} tasks to run) | "
        f"vram={cfg['vram_mode']} m={cfg['neuron_top_m']} cov={cfg['ssd_skip_cov']} "
        f"zs={cfg['zero_stall_decode']}({cfg['zero_stall_floor']}) "
        f"nuc={cfg['nucleus_p']}({cfg['min_k']}..{cfg['max_k']}) "
        f"coal=({cfg['batch_coalesce_cov']}/{cfg['batch_coalesce_root_cov']}) lang={cfg['lang_mode']}",
        flush=True,
    )
    print("=" * 92, flush=True)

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
        "tier2_cap": eng.expert_cache.tier2_cap,
    }

    try:
        # 1-turn brief warm-up so CUDA graphs & Tier-1/L1 caches are active before Task 1
        print(f"[eval:{preset_name}] Running 1-turn warm-up (32 tokens)...", flush=True)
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
            extra = ""
            if not grade["passed"]:
                if task["suite"] in ("math", "logic"):
                    extra = f" [got={grade['extracted_answer']!r} gt={grade['ground_truth']!r} en_ok={grade['english_passed']}]"
                elif task["suite"] == "code":
                    first_err = (grade.get("error") or "").splitlines()[-1] if grade.get("error") else ""
                    extra = f" [err={first_err[:70]}]"
                else:
                    extra = f" [flags={grade.get('flags')}]"
            print(
                f"  [{idx:02d}/{len(pending_ids):02d}] {tid:24s} | {status:4s} | "
                f"{rec['eff_jp_tok_s']:5.1f} jp/s (eng {rec['eng_decode_tok_s']:5.1f}, "
                f"tau={rec['mean_tau']:4.2f}, pass={pp['pass_ms']:5.1f}ms) | "
                f"L1={c.get('gpu_l1_hit_rate', 0)*100:4.1f}% T1={c['tier1_hit_rate']*100:4.1f}% "
                f"cov={c.get('mean_token_cov', 1.0):.3f} m={lm.get('mean', 0):.2f} | "
                f"tok={rec['n_generated']}/{task['max_new_tokens']}{extra}",
                flush=True,
            )
            if idle_heal_s > 0:
                time.sleep(idle_heal_s)

        summ = p_bucket["summary"]
        acc = summ["accuracy"]
        spd = summ["speed"]
        mem = summ["memory"]
        print(
            f"\n[eval:{preset_name}] DONE | Overall {acc['overall']['passed']}/{acc['overall']['total']} ({acc['overall']['pct']}%) | "
            f"Math {acc['math']['passed']}/{acc['math']['total']} | Code {acc['code_pass_at_1']['passed']}/{acc['code_pass_at_1']['total']} | "
            f"Logic {acc['logic']['passed']}/{acc['logic']['total']} | JP {acc['jp']['passed']}/{acc['jp']['total']} | "
            f"Mean {spd['mean_eff_jp_tok_s']:.2f} eff jp/s (eng {spd['mean_eng_tok_s']:.2f}, max {spd['max_eff_jp_tok_s']:.2f}) | "
            f"VRAM {mem['peak_torch_alloc_mib']:.0f} MiB (smi +{mem['peak_smi_delta_mib']:.0f} MiB) | RSS {mem['peak_rss_gib']:.2f} GiB",
            flush=True,
        )
    finally:
        del ver, mtp
        eng.close()
        del eng
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="v4 Comprehensive 36-Task Intelligence x Speed Benchmark")
    parser.add_argument("--self-test", action="store_true", help="Verify graders & unit tests without loading GPU model")
    parser.add_argument(
        "--presets",
        type=str,
        default="turbo50,balanced,lossless,sub1gb",
        help="Comma-separated presets to run (turbo50,balanced,lossless,sub1gb)",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="default",
        help="default (preset-specific: 36 for turbo50/balanced, anchor+failures for lossless, 6 for sub1gb) | all | anchor | sub1gb | comma-separated task IDs",
    )
    parser.add_argument("--output", type=str, default=str(ROOT_DIR / "reports" / "v4_eval_benchmark.json"))
    parser.add_argument("--pack-dir", type=str, default=r"D:\Models\Qwen4-35B-A3B-packed")
    parser.add_argument("--ram-budget-gb", type=float, default=None)
    parser.add_argument("--idle-heal-s", type=float, default=0.50)
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing results instead of resuming")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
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
                "suite_version": "v4_eval_36tasks_v1",
                "model_dir": r"D:\Models\Qwen4-35B-A3B",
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
            if preset in ("turbo50", "balanced"):
                tids = [t["id"] for t in ALL_TASKS]
            elif preset == "lossless":
                # 12-task Anchor Subset + ANY task that failed in turbo50 or balanced!
                tids = list(ANCHOR_IDS)
                for src_p in ("turbo50", "balanced"):
                    p_tasks = results.get("presets", {}).get(src_p, {}).get("tasks", {})
                    for tid, rec in p_tasks.items():
                        if not rec["grade"]["passed"] and tid not in tids:
                            tids.append(tid)
                print(
                    f"[eval:lossless] Selected {len(tids)} tasks: 12 Anchor + "
                    f"{len(tids) - len(ANCHOR_IDS)} failure-forensics tasks: {tids[len(ANCHOR_IDS):]}",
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
            idle_heal_s=args.idle_heal_s,
            resume=(not args.no_resume),
        )

    results["meta"]["host_load_end"] = snapshot_host_load()
    results["meta"]["total_wall_s"] = round(time.perf_counter() - t0, 2)
    save_json(out_path, results)
    print(f"\n[eval] ALL REQUESTED PRESETS COMPLETE in {results['meta']['total_wall_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
