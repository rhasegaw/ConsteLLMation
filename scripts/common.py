"""Shared helpers for Qwen4-35B-A3B Experiment 2 (read-only safetensors access & BF16 bit math)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL_DIR = Path(r"D:\Models\Qwen4-35B-A3B")

DTYPE_NBYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def read_safetensors_header(shard_path: Path) -> tuple[int, dict[str, Any]]:
    """Read only the JSON header of a .safetensors file (returns (data_start_offset, header_dict))."""
    with shard_path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {shard_path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {shard_path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return 8 + header_len, header


def load_index(model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any]:
    with (model_dir / "model.safetensors.index.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_config(model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any]:
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_tensor_raw_u16(
    model_dir: Path,
    weight_map: dict[str, str],
    tensor_name: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a BF16 tensor directly as raw uint16 without any dtype conversion."""
    shard_name = weight_map[tensor_name]
    shard_path = model_dir / shard_name
    data_start, header = read_safetensors_header(shard_path)
    meta = header[tensor_name]
    if meta["dtype"] != "BF16":
        raise ValueError(f"Expected BF16 for {tensor_name}, got {meta['dtype']}")
    start, end = meta["data_offsets"]
    nbytes = end - start
    with shard_path.open("rb") as f:
        f.seek(data_start + start)
        buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise IOError(f"Short read for {tensor_name}: got {len(buf)} of {nbytes} bytes")
    arr = np.frombuffer(buf, dtype="<u2").reshape(meta["shape"]).copy()
    return arr, meta


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Bit-exact conversion of BF16 uint16 array to IEEE-754 float32."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16_rne(f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even conversion from float32 to BF16 uint16."""
    u32 = f32.astype(np.float32, copy=False).view(np.uint32)
    # Round-to-nearest-even: add 0x7FFF + lsb_of_bf16 (for finite values)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs by turning signaling NaN into quiet NaN if needed
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, ((u32 >> 16) | np.uint32(0x0040)).astype(np.uint16), rounded)
    return rounded


def format_bytes_gib(nbytes: int) -> float:
    return nbytes / (1024.0 ** 3)


def format_bytes_gb(nbytes: int) -> float:
    return nbytes / 1e9
