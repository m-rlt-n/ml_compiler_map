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
from ml_compiler_map.triton_stages import STAGES, analyze_stage, disassemble_cubin

NVCC_FLAGS = ["-lineinfo", "--keep"]


@attrs.frozen
class CudaBuild:
    op: str  # the op Inductor calls, such as mylib::ln_gelu
    source: Path  # the .cu file
    keep_dir: Path  # where nvcc left its intermediate files
    nvcc_flags: tuple[str, ...]


def build(op: str, source: Path, build_dir: Path) -> CudaBuild:
    """Compile and load a .cu file that registers `op` (with TORCH_LIBRARY)."""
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
    return CudaBuild(op=op, source=source.resolve(), keep_dir=keep_dir, nvcc_flags=tuple(flags))


def analyze_build(cuda_build: CudaBuild, scrub: Scrubber) -> dict[str, Any]:
    """PTX and SASS of the kept build, each line attributed to a line of the .cu file."""
    stem = cuda_build.source.stem
    files = {"ptx": cuda_build.keep_dir / f"{stem}.ptx", "cubin": cuda_build.keep_dir / f"{stem}.cubin"}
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
        if not path.exists():
            out["stages"][stage] = {"status": f"nvcc left no {path.name} in {scrub.path(cuda_build.keep_dir)}"}
            continue
        text = disassemble_cubin(path) if stage == "sass" else path.read_text(encoding="utf-8")
        result = analyze_stage(text, read, str(cuda_build.source))
        out["stages"][stage] = {"status": "ok", "unit": unit, "text": scrub.text(text), **result}
    out["status"] = "ok" if all(s.get("status") == "ok" for s in out["stages"].values()) else "partial"
    return out
