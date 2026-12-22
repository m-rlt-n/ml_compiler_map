"""A hand-written CUDA kernel registered as a PyTorch op, and its machine code.

build() compiles a .cu file with PyTorch's extension loader, adding nvcc's
-lineinfo (line info in the machine code) and --keep (nvcc leaves the PTX and
cubin it produced in a folder). analyze_build() reads those exact files, so
the PTX and SASS in a trace are the ones that were linked into the op.
nvcc's own stages before PTX (NVVM IR) are not saved in a readable form.
"""

from pathlib import Path
from typing import Any

import attrs

from ml_compiler_map.scrub import Scrubber
from ml_compiler_map.triton_stages import REGISTERS_RE, STAGES, analyze_stage, disassemble_cubin

NVCC_FLAGS = ["-lineinfo", "--keep"]
_BUILT: dict[str, "CudaBuild"] = {}  # op -> its build; PyTorch aborts if an op library is registered twice


@attrs.frozen
class CudaBuild:
    op: str  # the op Inductor calls, such as mylib::ln_gelu
    source: Path  # the .cu file
    keep_dir: Path  # where nvcc left its intermediate files
    nvcc_flags: tuple[str, ...]


def build(op: str, source: Path, build_dir: Path) -> CudaBuild:
    """Compile and load a .cu file that registers `op` (with TORCH_LIBRARY).
    In one process an op is built once; later calls return that build."""
    if op in _BUILT:
        return _BUILT[op]
    from torch.utils.cpp_extension import load

    keep_dir = build_dir / "nvcc"
    keep_dir.mkdir(parents=True, exist_ok=True)
    flags = [*NVCC_FLAGS, "--keep-dir", str(keep_dir)]
    load(
        name=source.stem + "_ext",
        sources=[str(source)],
        extra_cuda_cflags=flags,
        build_directory=str(build_dir),
        is_python_module=False,
    )
    _BUILT[op] = CudaBuild(op=op, source=source.resolve(), keep_dir=keep_dir, nvcc_flags=tuple(flags))
    return _BUILT[op]


def _kept(keep_dir: Path, stem: str, suffix: str) -> Path | None:
    """nvcc names kept files by target when it builds for more than one
    (ln_gelu.sm_75.cubin); for one target, without it (ln_gelu.cubin)."""
    found = sorted(keep_dir.glob(f"{stem}*.{suffix}"))
    if len(found) <= 1:
        return found[0] if found else None
    arch = _device_arch()
    preferred = [f for f in found if arch and arch in f.name]
    return preferred[0] if preferred else None


def _device_arch() -> str | None:
    import torch

    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return f"{major}{minor}"


def analyze_build(cuda_build: CudaBuild, scrub: Scrubber) -> dict[str, Any]:
    """PTX and SASS of the kept build, each line attributed to a line of the .cu file."""
    stem = cuda_build.source.stem
    files = {suffix: _kept(cuda_build.keep_dir, stem, suffix) for suffix in ("ptx", "cubin")}
    out: dict[str, Any] = {
        "kind": "cuda",
        "source": {"path": scrub.path(cuda_build.source), "text": cuda_build.source.read_text(encoding="utf-8")},
        "nvcc_flags": list(cuda_build.nvcc_flags),
        "not_saved": "nvcc's stages before PTX (NVVM IR) are internal to nvcc",
        "stages": {},
    }
    for stage in ("ptx", "sass"):
        suffix, read, unit = STAGES[stage]
        path = files[suffix]
        if path is None:
            kept = ", ".join(sorted(f.name for f in cuda_build.keep_dir.iterdir())) or "nothing"
            out["stages"][stage] = {"status": f"no single .{suffix} for this GPU among nvcc's kept files: {kept}"}
            continue
        text = disassemble_cubin(path) if stage == "sass" else path.read_text(encoding="utf-8")
        result = analyze_stage(text, read, str(cuda_build.source))
        out["stages"][stage] = {"status": "ok", "unit": unit, "file": path.name, "text": scrub.text(text), **result}
        if stage == "sass" and (m := REGISTERS_RE.search(text)):
            out["registers_per_thread"] = int(m.group(1))
    out["status"] = "ok" if all(s.get("status") == "ok" for s in out["stages"].values()) else "partial"
    return out
