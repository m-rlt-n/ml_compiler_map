"""Location readers on real Triton output: a LayerNorm + GELU kernel written in
Inductor's style, compiled by Triton 3.9 for sm_75 (a T4), with paths
rewritten to /kernels/ln_gelu.py."""

from pathlib import Path

import pytest

from ml_compiler_map import locations as loc
from ml_compiler_map.triton_stages import STAGES, analyze_stage

FIXTURES = Path(__file__).parent / "fixtures" / "triton_ln_gelu_sm75"
KERNEL = "/kernels/ln_gelu.py"
SOURCE = (FIXTURES / "ln_gelu.py.txt").read_text().splitlines()
LINE_OF = {text.strip().split(" = ")[0]: i for i, text in enumerate(SOURCE, 1) if " = " in text}


def _read(stage: str) -> str:
    return (FIXTURES / f"k.{stage}").read_text()


@pytest.mark.parametrize("stage", ["ttir", "ttgir", "llir", "ptx", "sass"])
def test_every_stage_attributes_most_lines_to_the_kernel(stage: str) -> None:
    read = STAGES[stage][1]
    result = analyze_stage(_read(stage), read, KERNEL)
    assert result["count"] > 40
    # hoisted constants keep no location (loc(unknown)); everything else is attributed
    assert result["attributed"] / result["count"] > 0.85, result
    kernel_lines = {int(k) for k in result["by_line"]}
    assert kernel_lines <= set(range(1, len(SOURCE) + 1))


@pytest.mark.parametrize("stage", ["ttir", "ttgir", "llir", "ptx", "sass"])
def test_inlined_reductions_are_credited_to_the_calling_line(stage: str) -> None:
    """tl.sum's body lives in triton/language/standard.py; its code counts for
    the kernel lines that call tl.sum."""
    result = analyze_stage(_read(stage), STAGES[stage][1], KERNEL)
    assert result["by_line"].get(str(LINE_OF["tmp3"]), 0) > 0
    assert result["by_line"].get(str(LINE_OF["tmp10"]), 0) > 0


def test_sass_chain_reads_outward() -> None:
    text = """
	//## File "/site/triton/language/standard.py", line 287 inlined at "/site/triton/language/standard.py", line 314
	//## File "/site/triton/language/standard.py", line 314 inlined at "/kernels/ln_gelu.py", line 15
	//## File "/kernels/ln_gelu.py", line 15
        /*01e0*/                   FADD R18, R9, R20 ;
"""
    (chain,) = loc.sass_locations(text).values()
    assert chain is not None
    assert [f.line for f in chain] == [287, 314, 15]
    assert loc.kernel_line(chain, KERNEL) == 15


def test_mlir_callsite_resolves_to_the_caller() -> None:
    text = """
    %0 = arith.addf %a, %b : f32 loc(#loc3)
#loc1 = loc("/site/triton/language/standard.py":287:12)
#loc2 = loc("/kernels/ln_gelu.py":15:12)
#loc3 = loc(callsite(#loc1 at #loc2))
"""
    (chain,) = loc.mlir_locations(text).values()
    assert chain is not None
    assert loc.kernel_line(chain, KERNEL) == 15
