"""Compile csrc/bf16_moe_cpu.cpp into csrc/bf16_moe_cpu.dll using MSVC 2022 BuildTools."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CSRC_DIR = ROOT_DIR / "csrc"
SRC_FILE = CSRC_DIR / "bf16_moe_cpu.cpp"
OUT_DLL = CSRC_DIR / "bf16_moe_cpu.dll"

VCVARS_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
]


def find_vcvars() -> str:
    for p in VCVARS_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "Could not locate MSVC vcvars64.bat! Searched: " + ", ".join(VCVARS_CANDIDATES)
    )


def build_dll(force: bool = False) -> Path:
    if not SRC_FILE.exists():
        raise FileNotFoundError(f"Missing C++ source file: {SRC_FILE}")
    if (
        not force
        and OUT_DLL.exists()
        and OUT_DLL.stat().st_mtime >= SRC_FILE.stat().st_mtime
    ):
        print(f"[build_cpu_kernel] Up-to-date: {OUT_DLL}")
        return OUT_DLL

    vcvars = find_vcvars()
    cmd = (
        f'call "{vcvars}" >nul && '
        f'cl.exe /nologo /O2 /arch:AVX2 /fp:fast /std:c++17 /EHsc /LD '
        f'"{SRC_FILE}" /Fe:"{OUT_DLL}" /Fo:"{CSRC_DIR}\\bf16_moe_cpu.obj" '
        f'/link /IMPLIB:"{CSRC_DIR}\\bf16_moe_cpu.lib"'
    )
    print(f"[build_cpu_kernel] Compiling {SRC_FILE.name} -> {OUT_DLL.name} ...")
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip())
    if res.stderr.strip():
        print(res.stderr.strip(), file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"cl.exe failed with exit code {res.returncode}")

    # Clean up intermediate .obj / .lib / .exp scratch artifacts
    for ext in (".obj", ".lib", ".exp"):
        p = CSRC_DIR / f"bf16_moe_cpu{ext}"
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass

    print(f"[build_cpu_kernel] Built successfully: {OUT_DLL} ({OUT_DLL.stat().st_size:,} bytes)")
    return OUT_DLL


if __name__ == "__main__":
    force = "--force" in sys.argv
    build_dll(force=force)
