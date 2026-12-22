"""Download (strictly to D:\\Models\\Translators\\), convert to CTranslate2 INT8, and benchmark CPU EN->JA translators.

Compares `staka/fugumt-en-ja` vs `facebook/nllb-200-distilled-600M` on 3 real technical/coding/math
paragraphs, measuring:
  - CPU-only execution (0 MB GPU VRAM)
  - Process RSS memory footprint
  - Japanese token/char throughput (jp tok/s)
  - Actual translated Japanese output quality for human inspection!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TRANSLATORS_ROOT = Path(r"D:\Models\Translators")
HF_CACHE_DIR = TRANSLATORS_ROOT / "_hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")

import ctranslate2
import psutil
from transformers import AutoTokenizer

TEST_PARAGRAPHS = [
    (
        "coding_lru",
        "Here is a thread-safe LRU cache implementation in Python using OrderedDict and RLock. "
        "Every get and put operation acquires the reentrant lock to prevent race conditions across concurrent threads, "
        "and evicts the least recently used entry in O(1) time once capacity is exceeded.",
    ),
    (
        "math_combinatorics",
        "To count how many 5-digit positive integers contain the digit 7 at least once, we use complementary counting. "
        "First, there are 90,000 total 5-digit integers from 10,000 to 99,999. "
        "Next, we count the 5-digit integers that contain no digit 7 at all: the leading digit has 8 choices (1 through 9 excluding 7), "
        "and each of the remaining four digits has 9 choices, giving 8 times 9 to the fourth power equals 52,488.",
    ),
    (
        "tech_hybrid_attn",
        "Hybrid attention architectures combine Gated DeltaNet linear-time recurrent layers with periodic full-attention layers. "
        "This design keeps recurrent memory strictly constant across long contexts while preserving exact random-access retrieval "
        "through a small number of sparse full-attention KV caches.",
    ),
]


def convert_to_ct2(hf_repo: str, out_dir: Path, quantization: str = "int8") -> Path:
    if (out_dir / "model.bin").exists():
        print(f"[setup_translator] Already converted: {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    converter = Path(sys.executable).parent / "ct2-transformers-converter.exe"
    if not converter.exists():
        cmd = [
            sys.executable,
            "-m",
            "ctranslate2.converters.transformers",
            "--model",
            hf_repo,
            "--output_dir",
            str(out_dir),
            "--quantization",
            quantization,
            "--force",
        ]
    else:
        cmd = [
            str(converter),
            "--model",
            hf_repo,
            "--output_dir",
            str(out_dir),
            "--quantization",
            quantization,
            "--force",
        ]
    print(f"[setup_translator] Converting {hf_repo} -> {out_dir} ({quantization}) ...")
    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"CT2 conversion failed for {hf_repo}")
    # Also save tokenizer cleanly inside out_dir/tokenizer so runtime needs zero HF cache access!
    tok = AutoTokenizer.from_pretrained(hf_repo)
    tok.save_pretrained(str(out_dir / "tokenizer"))
    print(f"[setup_translator] Saved model + tokenizer to {out_dir}")
    return out_dir


def bench_model(name: str, model_dir: Path, is_nllb: bool = False, intra_threads: int = 4) -> dict:
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024**3)
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
    translator = ctranslate2.Translator(
        str(model_dir),
        device="cpu",
        compute_type="int8",
        intra_threads=intra_threads,
        inter_threads=1,
    )
    t_load = time.perf_counter() - t_load0
    rss_after = proc.memory_info().rss / (1024**3)

    # Warmup
    def translate_one(text: str) -> tuple[str, int]:
        if is_nllb:
            tok.src_lang = "eng_Latn"
            src_tokens = tok.convert_ids_to_tokens(tok.encode(text))
            res = translator.translate_batch(
                [src_tokens],
                target_prefix=[["jpn_Jpan"]],
                beam_size=1,
                max_decoding_length=256,
            )
            out_toks = res[0].hypotheses[0]
            if out_toks and out_toks[0] == "jpn_Jpan":
                out_toks = out_toks[1:]
            ja = tok.decode(tok.convert_tokens_to_ids(out_toks), skip_special_tokens=True)
            return ja, len(out_toks)
        else:
            src_tokens = tok.convert_ids_to_tokens(tok.encode(text))
            res = translator.translate_batch([src_tokens], beam_size=1, max_decoding_length=256)
            out_toks = res[0].hypotheses[0]
            ja = tok.decode(tok.convert_tokens_to_ids(out_toks), skip_special_tokens=True)
            return ja, len(out_toks)

    _ = translate_one("Hello world.")

    outputs = {}
    total_toks = 0
    total_chars = 0
    total_s = 0.0
    for pid, para in TEST_PARAGRAPHS:
        t0 = time.perf_counter()
        ja, n_toks = translate_one(para)
        dt = time.perf_counter() - t0
        total_toks += n_toks
        total_chars += len(ja)
        total_s += dt
        outputs[pid] = {
            "en": para,
            "ja": ja,
            "n_ja_toks": n_toks,
            "n_ja_chars": len(ja),
            "latency_ms": round(dt * 1000.0, 2),
            "jp_tok_s": round(n_toks / max(dt, 1e-6), 1),
        }
        print(f"\n[{name} | {pid}] {dt*1000:.1f} ms ({n_toks/dt:.1f} jp tok/s):\n  JA: {ja}")

    del translator
    return {
        "name": name,
        "model_dir": str(model_dir),
        "load_s": round(t_load, 3),
        "ram_delta_gib": round(max(0.0, rss_after - rss_before), 3),
        "intra_threads": intra_threads,
        "mean_jp_tok_s": round(total_toks / max(total_s, 1e-6), 1),
        "mean_jp_char_s": round(total_chars / max(total_s, 1e-6), 1),
        "outputs": outputs,
    }


def main():
    TRANSLATORS_ROOT.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    fugu_dir = TRANSLATORS_ROOT / "fugumt-en-ja-ct2-int8"
    try:
        convert_to_ct2("staka/fugumt-en-ja", fugu_dir, quantization="int8")
        results["fugumt_en_ja_ct2_int8"] = bench_model("fugumt-en-ja", fugu_dir, is_nllb=False, intra_threads=4)
    except Exception as e:
        print(f"[setup_translator] fugumt failed: {e}", file=sys.stderr)
        results["fugumt_error"] = str(e)

    nllb_dir = TRANSLATORS_ROOT / "nllb-200-distilled-600M-ct2-int8"
    try:
        convert_to_ct2("facebook/nllb-200-distilled-600M", nllb_dir, quantization="int8")
        results["nllb_600m_ct2_int8"] = bench_model("nllb-200-600M", nllb_dir, is_nllb=True, intra_threads=4)
    except Exception as e:
        print(f"[setup_translator] nllb failed: {e}", file=sys.stderr)
        results["nllb_error"] = str(e)

    # Clean up temporary raw HF download cache on D: to keep disk tidy!
    if HF_CACHE_DIR.exists():
        shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)

    out_path = Path(__file__).resolve().parent.parent / "reports" / "translator_selection_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved translator benchmark to {out_path}")


if __name__ == "__main__":
    main()
