"""GPU capture pieces that run without a GPU: launch matching, and the inside
of a real Triton compile for sm_75 (Triton compiles for a named GPU offline)."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from ml_compiler_map.gpu import Profile, attach_launches, profiler_op, source_offset, triton_machine
from ml_compiler_map.scrub import Scrubber


def _kernel(name: str, kind: str, line: int) -> dict[str, Any]:
    return {"id": f"k:{name}", "name": name, "kind": kind, "call_lines": [line]}


def test_library_calls_get_what_their_op_launched() -> None:
    """The CUDA-op run on a T4: no Triton kernel to anchor launch order, so each
    library call takes the kernels its own op launched, in call order."""
    a = _kernel("extern_kernels.addmm", "extern", 10)
    op = _kernel("torch.ops.mylib.ln_gelu.default", "extern", 20)
    b = _kernel("extern_kernels.addmm", "extern", 30)
    gemm = ("Memset (Device)", "volta_sgemm_128x64_tn")
    prof = Profile(
        launches=(*gemm, "ln_gelu_kernel", *gemm),
        by_op=(("aten::addmm", gemm), ("mylib::ln_gelu", ("ln_gelu_kernel",)), ("aten::addmm", gemm)),
    )
    assert attach_launches([b, op, a], prof) == []
    assert a["launched"] == list(gemm) and a["launched_by"] == "aten::addmm"
    assert op["launched"] == ["ln_gelu_kernel"] and op["launched_by"] == "mylib::ln_gelu"
    assert b["launched"] == list(gemm)


def test_triton_kernels_launch_under_their_own_name() -> None:
    t = _kernel("triton_per_fused_0", "triton", 20)
    m = _kernel("extern_kernels.mm", "extern", 10)
    prof = Profile(launches=("gemm", "triton_per_fused_0", "stray"), by_op=(("aten::mm", ("gemm",)),))
    assert attach_launches([t, m], prof) == ["stray"]
    assert t["launched"] == ["triton_per_fused_0"] and m["launched"] == ["gemm"]


def test_profiler_op_names() -> None:
    assert profiler_op("extern_kernels.addmm") == "aten::addmm"
    assert profiler_op("torch.ops.mylib.ln_gelu.default") == "mylib::ln_gelu"


KERNEL_SOURCE = """
import triton
import triton.language as tl


@triton.jit
def triton_per_fused_ln_gelu_0(in_ptr0, out_ptr0, XBLOCK: tl.constexpr):
    r0 = tl.arange(0, 2048)[None, :]
    x0 = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    tmp0 = tl.load(in_ptr0 + (r0 + 2048 * x0))
    tmp1 = tl.sum(tmp0, 1)[:, None] / 2048.0
    tmp2 = tmp0 - tmp1
    tmp3 = tl.extra.cuda.libdevice.erf(tmp2)
    tl.store(out_ptr0 + (r0 + 2048 * x0), tmp3)
"""


@pytest.fixture(scope="module")
def offline_compile(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """Compile a kernel the way Inductor's autotuner would, for a T4, and
    record it through Triton's own compilation listener."""
    triton = pytest.importorskip("triton")
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    path = tmp_path_factory.mktemp("kernel") / "c_abc.py"
    path.write_text(KERNEL_SOURCE)
    spec = importlib.util.spec_from_file_location("c_abc", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records: list[dict[str, Any]] = []

    def listener(*, src: Any, metadata: dict[str, Any], metadata_group: dict[str, str], **kw: Any) -> None:
        records.append(
            {
                "name": metadata["name"],
                "hash": metadata["hash"],
                "files": {Path(f).suffix.lstrip("."): p for f, p in metadata_group.items()},
                "metadata": {k: metadata.get(k) for k in ("num_warps", "num_stages", "shared")},
            }
        )

    previous, previous_cache = knobs.compilation.listener, knobs.cache.dir
    knobs.compilation.listener = listener
    # a fresh cache: a cached compile's locations name the file it was first compiled from
    knobs.cache.dir = str(tmp_path_factory.mktemp("triton_cache"))
    try:
        src = ASTSource(
            fn=module.triton_per_fused_ln_gelu_0,
            signature={"in_ptr0": "*fp32", "out_ptr0": "*fp32", "XBLOCK": "constexpr"},
            constexprs={"XBLOCK": 1},
        )
        triton.compile(src, target=GPUTarget("cuda", 75, 32), options={"num_warps": 8})
    finally:
        knobs.compilation.listener = previous
        knobs.cache.dir = previous_cache
    (record,) = records
    return record, path


def test_triton_machine_reads_every_stage(offline_compile: tuple[dict[str, Any], Path]) -> None:
    record, path = offline_compile
    kernel = {"name": "triton_per_fused_ln_gelu_0", "source": KERNEL_SOURCE}
    res = triton_machine(kernel, None, [record], Scrubber.for_root(path.parent))
    assert res["status"] == "ok", res
    assert res["compile"]["chosen"] == "the only compile Triton recorded for this kernel"
    assert set(res["stages"]) == {"ttir", "ttgir", "llir", "ptx", "sass"}
    lines = KERNEL_SOURCE.splitlines()
    erf_line = 1 + next(i for i, t in enumerate(lines) if "erf" in t)
    sum_line = 1 + next(i for i, t in enumerate(lines) if "tl.sum" in t)
    for name, stage in res["stages"].items():
        assert stage["status"] == "ok", name
        assert stage["by_line"].get(str(sum_line), 0) > 0, name
        assert all(1 <= v <= len(lines) for v in stage["lines"].values()), name
    sass = res["stages"]["sass"]
    assert sass["by_line"][str(erf_line)] > 50  # libdevice's erf is a long polynomial
    assert res["registers_per_thread"] > 0
    assert any(layout["kind"] == "blocked" for layout in res["layouts"])
    assert str(path) not in repr(res)  # the kernel's path is scrubbed


def test_two_compiles_without_an_autotuner_are_not_guessed(offline_compile: tuple[dict[str, Any], Path]) -> None:
    record, path = offline_compile
    other = {**record, "hash": "another"}
    res = triton_machine(
        {"name": record["name"], "source": KERNEL_SOURCE}, None, [record, other], Scrubber.for_root(path)
    )
    assert res["status"].startswith("2 compiles recorded")


def test_source_offset_with_and_without_the_decorators() -> None:
    source = "@heuristics(x=1)\n@triton.jit\ndef k(a):\n    b = a + 1\n"
    in_wrapper = "import triton\n\n" + source
    assert source_offset(in_wrapper, source) == 2
    # a kernel file with other decorator text: matched from the def line down
    in_kernel_file = "import triton\n@triton.jit\ndef k(a):\n    b = a + 1\n"
    assert source_offset(in_kernel_file, source) == 0  # the def is line 3 of both
    assert source_offset("nothing here\n", source) is None
