"""Experiment 2 - Part 1: Checkpoint Integrity & Exact Byte Breakdown for Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_MODEL_DIR,
    DTYPE_NBYTES,
    format_bytes_gb,
    format_bytes_gib,
    load_config,
    load_index,
    read_safetensors_header,
)


def classify_tensor(name: str) -> tuple[str, str]:
    """Return (top_component, sub_component) for every tensor in Qwen4-35B-A3B."""
    if name.startswith("model.visual."):
        return "vision", "vision"
    if name.startswith("mtp."):
        if ".mlp.experts." in name:
            return "mtp", "mtp_routed_experts"
        return "mtp", "mtp_skeleton"
    if name == "model.language_model.embed_tokens.weight":
        return "embed_lm_head", "embed_tokens"
    if name == "lm_head.weight":
        return "embed_lm_head", "lm_head"
    if ".ple." in name:
        if "ngram_embedding.shard_" in name:
            return "ngram_ple", "ngram_embedding_table"
        return "ngram_ple", "ple_projections_and_meta"
    if name.startswith("model.language_model.layers.") and ".mlp.experts." in name:
        return "routed_experts", "gate_up_proj" if name.endswith("gate_up_proj") else "down_proj"
    if name.startswith("model.language_model."):
        if ".linear_attn." in name:
            return "core_skeleton", "linear_attention_deltanet"
        if ".self_attn." in name:
            return "core_skeleton", "full_attention"
        if ".mlp.shared_expert" in name:
            return "core_skeleton", "shared_experts"
        if ".mlp.gate." in name:
            return "core_skeleton", "moe_routers"
        if "hyper_connection" in name:
            return "core_skeleton", "hyper_connections"
        if "norm" in name:
            return "core_skeleton", "norms"
        return "core_skeleton", "other_lm"
    raise ValueError(f"Unclassified tensor name: {name}")


def audit_checkpoint(model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any]:
    config = load_config(model_dir)
    index = load_index(model_dir)
    weight_map: dict[str, str] = index["weight_map"]
    index_total_size = int(index.get("metadata", {}).get("total_size", 0))

    expected_shards = sorted(set(weight_map.values()))
    disk_shards = sorted(p.name for p in model_dir.glob("model-*-of-*.safetensors"))

    missing_shards = sorted(set(expected_shards) - set(disk_shards))
    extra_shards = sorted(set(disk_shards) - set(expected_shards))

    shard_reports: list[dict[str, Any]] = []
    header_tensors: dict[str, dict[str, Any]] = {}
    total_file_bytes = 0
    total_header_bytes = 0
    total_tensor_bytes = 0
    integrity_errors: list[str] = []

    for shard_name in expected_shards:
        shard_path = model_dir / shard_name
        if not shard_path.exists():
            integrity_errors.append(f"Missing shard: {shard_name}")
            continue
        file_size = shard_path.stat().st_size
        total_file_bytes += file_size
        data_start, header = read_safetensors_header(shard_path)
        total_header_bytes += data_start

        max_end = 0
        shard_tensor_count = 0
        shard_tensor_bytes = 0
        for tname, meta in header.items():
            if tname == "__metadata__":
                continue
            shard_tensor_count += 1
            dtype = meta["dtype"]
            shape = meta["shape"]
            start, end = meta["data_offsets"]
            nbytes = end - start
            expected_nbytes = math.prod(shape) * DTYPE_NBYTES[dtype]
            if nbytes != expected_nbytes:
                integrity_errors.append(
                    f"Byte mismatch for {tname} in {shard_name}: offset diff {nbytes} != expected {expected_nbytes}"
                )
            if end > max_end:
                max_end = end
            shard_tensor_bytes += nbytes
            header_tensors[tname] = {
                "shard": shard_name,
                "dtype": dtype,
                "shape": shape,
                "nbytes": nbytes,
                "data_offsets": [start, end],
                "file_data_offset": data_start + start,
            }

        expected_file_size = data_start + max_end
        size_ok = file_size == expected_file_size
        if not size_ok:
            integrity_errors.append(
                f"Shard {shard_name} size {file_size} != header+data {expected_file_size}"
            )
        total_tensor_bytes += shard_tensor_bytes
        shard_reports.append(
            {
                "shard": shard_name,
                "file_bytes": file_size,
                "header_bytes": data_start,
                "tensor_bytes": shard_tensor_bytes,
                "num_tensors": shard_tensor_count,
                "size_ok": size_ok,
            }
        )

    # Cross-check weight_map vs actual shard headers
    wm_keys = set(weight_map.keys())
    hdr_keys = set(header_tensors.keys())
    missing_in_headers = sorted(wm_keys - hdr_keys)
    extra_in_headers = sorted(hdr_keys - wm_keys)
    shard_mismatch = [
        k for k in (wm_keys & hdr_keys) if weight_map[k] != header_tensors[k]["shard"]
    ]
    if missing_in_headers:
        integrity_errors.append(f"{len(missing_in_headers)} tensors in index missing from headers")
    if extra_in_headers:
        integrity_errors.append(f"{len(extra_in_headers)} tensors in headers missing from index")
    if shard_mismatch:
        integrity_errors.append(f"{len(shard_mismatch)} tensors mapped to wrong shard")

    # Component breakdown
    comp_bytes: dict[str, int] = defaultdict(int)
    comp_params: dict[str, int] = defaultdict(int)
    comp_tensors: dict[str, int] = defaultdict(int)
    sub_bytes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    sub_params: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    dtype_bytes: dict[str, int] = defaultdict(int)

    routed_per_layer: dict[int, dict[str, Any]] = {}
    layer_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")

    ngram_shards_info: list[dict[str, Any]] = []

    for tname, info in header_tensors.items():
        comp, sub = classify_tensor(tname)
        nbytes = info["nbytes"]
        nparams = math.prod(info["shape"])
        comp_bytes[comp] += nbytes
        comp_params[comp] += nparams
        comp_tensors[comp] += 1
        sub_bytes[comp][sub] += nbytes
        sub_params[comp][sub] += nparams
        dtype_bytes[info["dtype"]] += nbytes

        m = layer_re.match(tname)
        if m:
            layer_idx = int(m.group(1))
            proj_name = m.group(2)
            entry = routed_per_layer.setdefault(layer_idx, {})
            entry[proj_name] = {
                "shape": info["shape"],
                "dtype": info["dtype"],
                "nbytes": nbytes,
                "shard": info["shard"],
            }

        if "ngram_embedding.shard_" in tname:
            ngram_shards_info.append(
                {
                    "name": tname,
                    "shape": info["shape"],
                    "dtype": info["dtype"],
                    "nbytes": nbytes,
                    "shard": info["shard"],
                }
            )

    # Summarize per-expert byte sizes from layer 0 (and assert identical across all 40 layers)
    num_layers = config["text_config"]["num_hidden_layers"]
    num_experts = config["text_config"]["num_experts"]
    layer0 = routed_per_layer[0]
    gate_up_shape = layer0["gate_up_proj"]["shape"]
    down_shape = layer0["down_proj"]["shape"]
    all_layers_uniform = all(
        routed_per_layer[L]["gate_up_proj"]["shape"] == gate_up_shape
        and routed_per_layer[L]["down_proj"]["shape"] == down_shape
        and routed_per_layer[L]["gate_up_proj"]["dtype"] == "BF16"
        and routed_per_layer[L]["down_proj"]["dtype"] == "BF16"
        for L in range(num_layers)
    )
    per_expert_gate_up_bytes = layer0["gate_up_proj"]["nbytes"] // num_experts
    per_expert_down_bytes = layer0["down_proj"]["nbytes"] // num_experts
    per_expert_total_bytes = per_expert_gate_up_bytes + per_expert_down_bytes
    per_layer_routed_bytes = layer0["gate_up_proj"]["nbytes"] + layer0["down_proj"]["nbytes"]

    # Check N-gram entry size
    ngram_shapes = sorted({tuple(x["shape"]) for x in ngram_shards_info})
    ngram_total_rows = sum(x["shape"][0] for x in ngram_shards_info)
    ngram_dim = ngram_shards_info[0]["shape"][1] if ngram_shards_info else 0
    ngram_row_bytes = ngram_dim * DTYPE_NBYTES[ngram_shards_info[0]["dtype"]] if ngram_shards_info else 0

    components_summary = {}
    for comp in ["ngram_ple", "routed_experts", "core_skeleton", "embed_lm_head", "mtp", "vision"]:
        b = comp_bytes[comp]
        components_summary[comp] = {
            "bytes": b,
            "gb": round(format_bytes_gb(b), 6),
            "gib": round(format_bytes_gib(b), 6),
            "pct_of_total": round(100.0 * b / total_tensor_bytes, 4),
            "params": comp_params[comp],
            "num_tensors": comp_tensors[comp],
            "subcomponents": {
                sub: {
                    "bytes": sb,
                    "gb": round(format_bytes_gb(sb), 6),
                    "gib": round(format_bytes_gib(sb), 6),
                    "params": sub_params[comp][sub],
                }
                for sub, sb in sorted(sub_bytes[comp].items())
            },
        }

    result = {
        "model_dir": str(model_dir),
        "integrity": {
            "expected_shard_count": len(expected_shards),
            "disk_shard_count": len(disk_shards),
            "missing_shards": missing_shards,
            "extra_shards": extra_shards,
            "missing_in_headers": missing_in_headers,
            "extra_in_headers": extra_in_headers,
            "shard_mismatch_count": len(shard_mismatch),
            "all_shards_verified": len(integrity_errors) == 0 and len(missing_shards) == 0,
            "errors": integrity_errors,
        },
        "totals": {
            "total_file_bytes": total_file_bytes,
            "total_header_bytes": total_header_bytes,
            "total_tensor_bytes": total_tensor_bytes,
            "index_metadata_total_size": index_total_size,
            "tensor_bytes_matches_index": total_tensor_bytes == index_total_size,
            "total_tensor_gb": round(format_bytes_gb(total_tensor_bytes), 6),
            "total_tensor_gib": round(format_bytes_gib(total_tensor_bytes), 6),
            "total_tensors": len(header_tensors),
            "dtype_bytes": dict(sorted(dtype_bytes.items())),
        },
        "components": components_summary,
        "routed_experts_detail": {
            "num_layers": num_layers,
            "num_experts_per_layer": num_experts,
            "all_layers_uniform": all_layers_uniform,
            "gate_up_proj_shape": gate_up_shape,
            "down_proj_shape": down_shape,
            "per_expert_gate_up_bytes": per_expert_gate_up_bytes,
            "per_expert_down_bytes": per_expert_down_bytes,
            "per_expert_total_bytes": per_expert_total_bytes,
            "per_expert_total_mib": round(per_expert_total_bytes / (1024 ** 2), 4),
            "per_layer_routed_bytes": per_layer_routed_bytes,
            "per_layer_routed_gib": round(format_bytes_gib(per_layer_routed_bytes), 6),
            "total_routed_bytes": comp_bytes["routed_experts"],
            "total_routed_gib": round(format_bytes_gib(comp_bytes["routed_experts"]), 6),
            "active_experts_per_tok": config["text_config"]["num_experts_per_tok"],
            "active_expert_bytes_per_layer_per_tok": per_expert_total_bytes * config["text_config"]["num_experts_per_tok"],
            "active_expert_bytes_all_layers_per_tok": per_expert_total_bytes * config["text_config"]["num_experts_per_tok"] * num_layers,
            "per_layer_map": {str(k): routed_per_layer[k] for k in sorted(routed_per_layer)},
        },
        "ngram_detail": {
            "num_ngram_shards": len(ngram_shards_info),
            "unique_shard_shapes": [list(s) for s in ngram_shapes],
            "total_rows": ngram_total_rows,
            "embed_dim": ngram_dim,
            "bytes_per_entry": ngram_row_bytes,
            "total_ngram_table_bytes": sub_bytes["ngram_ple"]["ngram_embedding_table"],
            "total_ngram_table_gib": round(format_bytes_gib(sub_bytes["ngram_ple"]["ngram_embedding_table"]), 6),
        },
        "shards": shard_reports,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = audit_checkpoint(args.model_dir)
    print(f"All 33 shards verified: {res['integrity']['all_shards_verified']} (errors={len(res['integrity']['errors'])})")
    t = res["totals"]
    print(f"Total tensor bytes: {t['total_tensor_bytes']:,} ({t['total_tensor_gb']:.3f} GB / {t['total_tensor_gib']:.3f} GiB), matches index: {t['tensor_bytes_matches_index']}")
    print(f"Total disk bytes (incl. headers): {t['total_file_bytes']:,} ({format_bytes_gib(t['total_file_bytes']):.3f} GiB)")
    print(f"Dtypes: {t['dtype_bytes']}")
    print("\nComponent Breakdown:")
    for comp, info in res["components"].items():
        print(f"  {comp:16s}: {info['bytes']:15,d} B | {info['gb']:7.3f} GB | {info['gib']:7.3f} GiB | {info['pct_of_total']:6.2f}% | tensors={info['num_tensors']}")
        for sub, sinfo in info["subcomponents"].items():
            print(f"      - {sub:28s}: {sinfo['bytes']:15,d} B ({sinfo['gib']:7.4f} GiB)")

    rd = res["routed_experts_detail"]
    print("\nRouted Experts Detail:")
    print(f"  Uniform across {rd['num_layers']} layers: {rd['all_layers_uniform']}")
    print(f"  gate_up_proj shape: {rd['gate_up_proj_shape']} -> {rd['per_expert_gate_up_bytes']:,} B/expert ({rd['per_expert_gate_up_bytes']/1024/1024:.2f} MiB)")
    print(f"  down_proj    shape: {rd['down_proj_shape']} -> {rd['per_expert_down_bytes']:,} B/expert ({rd['per_expert_down_bytes']/1024/1024:.2f} MiB)")
    print(f"  Total per expert  : {rd['per_expert_total_bytes']:,} B ({rd['per_expert_total_mib']:.2f} MiB)")
    print(f"  Per layer (256 ex): {rd['per_layer_routed_bytes']:,} B ({rd['per_layer_routed_gib']:.4f} GiB)")
    print(f"  Active per tok (top-{rd['active_experts_per_tok']} x {rd['num_layers']}L): {rd['active_expert_bytes_all_layers_per_tok']:,} B ({rd['active_expert_bytes_all_layers_per_tok']/1024**3:.4f} GiB)")

    nd = res["ngram_detail"]
    print("\nN-gram Table Detail:")
    print(f"  {nd['num_ngram_shards']} shards, unique shapes={nd['unique_shard_shapes']}, total_rows={nd['total_rows']:,}, bytes/entry={nd['bytes_per_entry']} B")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
