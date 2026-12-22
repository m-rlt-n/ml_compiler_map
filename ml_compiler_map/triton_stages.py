"""The inside of a Triton kernel: TTIR, TTGIR, LLVM IR, PTX and SASS, each
line attributed to a line of the kernel's Python source.

Stage texts come from Triton's own compile record (the files its compilation
listener names); SASS comes from disassembling that compile's cubin with
nvdisasm. Nothing is recompiled.
"""

import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ml_compiler_map.locations import (
    Chain,
    kernel_line,
    llvm_locations,
    mlir_locations,
    ptx_locations,
    sass_instructions,
    sass_locations,
)
from ml_compiler_map.scrub import Scrubber

STAGES: dict[str, tuple[str, Callable[[str], dict[int, Chain | None]], str]] = {
    # stage: (file suffix in Triton's record, location reader, what a counted line is)
    "ttir": ("ttir", mlir_locations, "operations"),
    "ttgir": ("ttgir", mlir_locations, "operations"),
    "llir": ("llir", llvm_locations, "instructions"),
    "ptx": ("ptx", ptx_locations, "instructions"),
    "sass": ("cubin", sass_locations, "instructions"),
}
LAYOUT_RE = re.compile(r"^#(\w+) = #ttg\.(\w+)<(.*)>\s*$")
REGISTERS_RE = re.compile(r"SHI_REGISTERS=(\d+)")


def nvdisasm_path() -> str | None:
    """Triton ships nvdisasm; prefer its copy, then one on PATH."""
    try:
        from triton import knobs

        path = knobs.nvidia.nvdisasm.path
        if path and Path(path).exists():
            return path
    except ImportError:
        pass
    return shutil.which("nvdisasm")


def disassemble_cubin(cubin: Path) -> str:
    tool = nvdisasm_path()
    if tool is None:
        raise RuntimeError("nvdisasm not found (it ships with Triton)")
    r = subprocess.run([tool, "-gi", "-c", str(cubin)], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"nvdisasm failed: {r.stderr.strip()[:300]}")
    return r.stdout


def analyze_stage(text: str, read: Callable[[str], dict[int, Chain | None]], kernel_file: str) -> dict[str, Any]:
    """Counted lines of one stage, each mapped to a kernel source line."""
    locations = read(text)
    lines = {str(i): kernel_line(chain, kernel_file) if chain else None for i, chain in locations.items()}
    by_line = Counter(v for v in lines.values() if v is not None)
    return {
        "count": len(lines),
        "attributed": sum(by_line.values()),
        "lines": {k: v for k, v in lines.items() if v is not None},
        "by_line": {str(k): v for k, v in sorted(by_line.items())},
    }


def layouts(ttgir: str) -> list[dict[str, str]]:
    """Layout attributes TTGIR assigns (#blocked = #ttg.blocked<{sizePerThread = ...}>)."""
    return [
        {"name": m.group(1), "kind": m.group(2), "spec": m.group(3)}
        for line in ttgir.splitlines()
        if (m := LAYOUT_RE.match(line))
    ]


def analyze_compile(stage_files: dict[str, Path], kernel_file: str, scrub: Scrubber) -> dict[str, Any]:
    """stage_files: suffix (ttir, ttgir, llir, ptx, cubin) -> path in Triton's cache."""
    out: dict[str, Any] = {"stages": {}}
    for stage, (suffix, read, unit) in STAGES.items():
        path = stage_files.get(suffix)
        if path is None:
            out["stages"][stage] = {"status": f"Triton recorded no .{suffix} file"}
            continue
        text = disassemble_cubin(path) if stage == "sass" else path.read_text(encoding="utf-8")
        entry = {"status": "ok", "unit": unit, "text": scrub.text(text), **analyze_stage(text, read, kernel_file)}
        if stage == "sass":
            entry["opcodes"] = _opcodes_by_line(text, kernel_file)
            if m := REGISTERS_RE.search(text):
                out["registers_per_thread"] = int(m.group(1))
        if stage == "ttgir":
            out["layouts"] = layouts(text)
        out["stages"][stage] = entry
    return out


def _opcodes_by_line(sass: str, kernel_file: str) -> dict[str, dict[str, int]]:
    """Kernel source line -> opcode -> count, from the disassembly."""
    chains = sass_locations(sass)
    per: dict[str, Counter[str]] = {}
    for line, _addr, insn in sass_instructions(sass):
        chain = chains.get(line)
        ln = kernel_line(chain, kernel_file) if chain else None
        if ln is not None:
            opcode = insn.split()[0] if not insn.startswith("@") else insn.split()[1]
            per.setdefault(str(ln), Counter())[opcode.split(".")[0]] += 1
    return {k: dict(v.most_common()) for k, v in sorted(per.items(), key=lambda kv: int(kv[0]))}
