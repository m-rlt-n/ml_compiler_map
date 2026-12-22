"""Machine-code analysis, including the macOS path, on real Mach-O ARM64
binaries built by clang (natively on a Mac, cross-compiled on Linux)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ml_compiler_map import machine

KERNEL_SOURCE = """
#include "helper.h"
extern "C" void kernel(const float* in_ptr0, float* out_ptr0)
{
    #pragma omp parallel for
    for(long x0=0; x0<64; x0++)
    {
        float acc = 0;
        for(long x1=0; x1<2048; x1++)
        {
            auto tmp0 = in_ptr0[x1 + 2048*x0];
            auto tmp1 = sq(tmp0);
            acc = acc + tmp1;
        }
        out_ptr0[x0] = acc;
    }
}
"""
HELPER = "static inline float sq(float x) { return x * x; }\n"


def test_rename_local_labels_uses_the_symbol_at_that_address() -> None:
    functions = {"ltmp0": [(0, "ret")], "_kernel.omp_outlined": [(0x44, "ret")]}
    symbols = {0: ["ltmp0", "_kernel"], 0x44: ["_kernel.omp_outlined"]}
    assert set(machine.rename_local_labels(functions, symbols)) == {"_kernel", "_kernel.omp_outlined"}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("kernel", True),
        ("kernel._omp_fn.0", True),
        ("kernel.cold", True),
        ("kernel.omp_outlined", True),
        ("kernel_py", False),
        ("PyInit_kernel", False),
    ],
)
def test_kernel_symbols(name: str, expected: bool) -> None:
    assert machine.is_kernel_symbol(name, "kernel") is expected


def test_comparing_nothing_is_not_a_match() -> None:
    check = machine.compare_rebuild({"functions": []}, {"kernel": 10})
    assert check == {"functions_compared": 0, "mismatches": [], "matches_loaded_library": False}


def test_demangle_keeps_the_leading_underscore() -> None:
    tools = machine.Tools.find()
    if tools.demangler is None:
        pytest.skip("needs c++filt")
    name = "_ZN13WelfordHelperIfLy4096EEC1Ey"
    assert machine.demangle([name], tools)[name].startswith("WelfordHelper<float")


def test_branch_detection() -> None:
    assert machine.is_branch("bl 0x34 <_kernel.omp_outlined>")
    assert machine.is_branch("call 24c0 <foo@plt>")
    assert machine.is_branch("b.ne 0x80 <x+0x10>")
    assert not machine.is_branch("lea 0x5f20(%rip),%rdi # 8040 <weight_recps>")


def _clang_for_mach_o() -> list[str] | None:
    clang = shutil.which("clang++")
    if clang is None:
        return None
    base = [clang, "-target", "arm64-apple-macos13"]
    if sys.platform != "darwin":
        base.append("-fuse-ld=lld")  # clang finds ld64.lld beside itself
    return base


@pytest.fixture
def mach_o_kernel(tmp_path: Path) -> tuple[Path, str]:
    """A kernel library linked the way Inductor links one on macOS."""
    clang = _clang_for_mach_o()
    if clang is None:
        pytest.skip("needs clang++")
    (tmp_path / "helper.h").write_text(HELPER)
    cpp = tmp_path / "k.main.cpp"
    cpp.write_text(KERNEL_SOURCE)
    so = tmp_path / "k.main.so"
    flags = [
        "-O3",
        "-DNDEBUG",
        "-gline-tables-only",
        "-Xclang",
        "-fopenmp",
        "-std=c++20",
        "-shared",
        "-fPIC",
        "-undefined",
        "dynamic_lookup",
    ]
    if sys.platform != "darwin":
        flags.append("-nostdlib")  # cross-building: there is no macOS libSystem to link against here
    cmd = [*clang, str(cpp), *flags, "-o", str(so)]
    built = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
    if built.returncode != 0:
        pytest.skip(f"clang could not build a macOS library here: {built.stderr.strip()[:200]}")
    return so, " ".join(cmd)


def _no_symbolizer(monkeypatch: pytest.MonkeyPatch) -> None:
    real = machine.Tools.find

    def find() -> machine.Tools:
        t = real()
        return machine.Tools(t.objdumps, t.nm, None, "none", t.demangler)

    monkeypatch.setattr(machine.Tools, "find", find)


def test_mach_o_without_symbolizer_still_counts_kernel_functions(
    mach_o_kernel: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    so, cmd = mach_o_kernel
    _no_symbolizer(monkeypatch)
    res = machine.analyze_kernel(so, KERNEL_SOURCE, "kernel", cmd)
    assert res["status"] == "ok" and res["format"] == "Mach-O"
    kernels = {f["symbol"]: f for f in res["functions"] if f["role"] == "kernel"}
    assert {"kernel", "kernel.omp_outlined"} <= set(kernels)
    assert all(f["identified_by"] == "symbol" for f in kernels.values())
    assert res["totals"]["kernel_functions"] > 0
    assert res["totals"]["attributed_to_kernel_lines"] == 0
    assert res["attribution"].startswith("none: no llvm-symbolizer")
    # calls through Mach-O stubs are named by the stub table, not the nearest symbol
    assert {"__kmpc_fork_call", "__kmpc_for_static_init_8"} <= set(res["external_calls"])
    assert "dyld_stub_binder" not in res["external_calls"]


@pytest.fixture
def symbolizer() -> None:
    if machine.find_tool(["llvm-symbolizer"]) is None:
        pytest.skip("needs llvm-symbolizer")


@pytest.mark.usefixtures("symbolizer")
def test_mach_o_dsym_gives_line_attribution(mach_o_kernel: tuple[Path, str]) -> None:
    so, cmd = mach_o_kernel
    if not Path(f"{so}.dSYM").exists():
        pytest.skip("this clang did not write a .dSYM")
    res = machine.analyze_kernel(so, KERNEL_SOURCE, "kernel", cmd)
    assert res["attribution"] == "debug line info in the loaded library's .dSYM"
    # the squared load sits inside the inlined helper; it is credited to the kernel's own line
    line_of_sq = 1 + KERNEL_SOURCE.splitlines().index("            auto tmp1 = sq(tmp0);")
    assert res["by_line"].get(str(line_of_sq), 0) > 0


@pytest.mark.usefixtures("symbolizer")
def test_mach_o_rebuild_when_the_library_has_no_line_info(mach_o_kernel: tuple[Path, str]) -> None:
    so, cmd = mach_o_kernel
    shutil.rmtree(f"{so}.dSYM", ignore_errors=True)
    res = machine.analyze_kernel(so, KERNEL_SOURCE, "kernel", cmd)
    assert res["rebuild_check"]["functions_compared"] > 0
    assert res["rebuild_check"]["matches_loaded_library"], res["rebuild_check"]
    assert res["attribution"].startswith("debug line info from a rebuild")
    assert "ltmp0" not in {f["symbol"] for f in res["functions"]}
    assert res["totals"]["attributed_to_kernel_lines"] > 0
