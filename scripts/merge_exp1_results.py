"""Merge Experiment 1a, Experiment 1b, and Part 4 sub-1GB VRAM audit into reports/exp1_results.json
and print key summary tables for verification.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def main():
    with open(REPORTS_DIR / "exp1a_analysis.json", "r", encoding="utf-8") as f:
        exp1a = json.load(f)
    with open(REPORTS_DIR / "exp1b_results.json", "r", encoding="utf-8") as f:
        exp1b = json.load(f)
    with open(REPORTS_DIR / "exp1_sub1gb_audit.json", "r", encoding="utf-8") as f:
        sub1gb = json.load(f)

    # Compute mean prefill coverage decay curve across all 12 prompts by token bin
    bins = ["1_16", "17_32", "33_48", "49_64", "65_96"]
    decay_curve = {}
    for mode in ("prefill_top8", "prefill_top16", "prefill_top8_plus_loo32"):
        decay_curve[mode] = {}
        for b in bins:
            acts, masses = [], []
            for row in exp1a["prefill_overlap"]:
                bb = row[mode]["by_bin"]
                # Match exact bin or 65_95 (since 96 gen tokens gives 95 traced decode steps)
                key = b if b in bb else (b.replace("_96", "_95") if b.replace("_96", "_95") in bb else None)
                if key is not None:
                    acts.append(bb[key]["act_cov"])
                    masses.append(bb[key]["mass_cov"])
            decay_curve[mode][b] = {
                "mean_act_cov": round(float(np.mean(acts)), 4),
                "mean_mass_cov": round(float(np.mean(masses)), 4),
            }

    exp1a["prefill_decay_by_bin"] = decay_curve

    # Strip huge per-token mass_cov_curve lists from combined JSON? No, keep compact (only 12*95 floats = ~10 KB!)
    combined = {
        "experiment": "exp1-constellation",
        "model_path": r"D:\Models\Qwen4-35B-A3B",
        "hardware": {
            "cpu": "Intel Core Ultra 7 265 (20C/20T)",
            "ram_gib": 31.38,
            "gpu": "NVIDIA GeForce RTX 5060 (8151 MiB VRAM, native BF16)",
            "storage_d": "KOOTION X1 Max 1 TB USB SSD (1846.5 MB/s 6MiB QD=4, 46399 IOPS 4KiB QD=32)",
        },
        "exp1a": exp1a,
        "exp1b": exp1b,
        "sub1gb_vram_audit": sub1gb,
    }

    out_path = REPORTS_DIR / "exp1_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote unified {out_path} ({size_kb:.1f} KiB)")
    print("\nPrefill -> Gen coverage decay curve:")
    print(json.dumps(decay_curve, indent=2))
    print("\nBandwidth tradeoffs (<1 GB VRAM mode):")
    for r in sub1gb["bandwidth_tradeoffs_ram_resident_experts"]:
        print(
            f"  {r['link']:38s} | B={r['batch_or_mtp']} | raw={r['pcie_tok_s_raw']:5.2f} t/s | "
            f"rot_gpu_decomp={r['pcie_tok_s_rot_gpu_decompress']:5.2f} t/s"
        )


if __name__ == "__main__":
    main()
