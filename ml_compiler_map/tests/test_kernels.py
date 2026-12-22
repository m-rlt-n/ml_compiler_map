"""Parsing a real output_code.py (saved from a capture of the MLP on CPU)."""

from pathlib import Path

from ml_compiler_map.kernels import parse_output_code, source_line_owners

FIXTURE = Path(__file__).parent / "fixtures" / "output_code_mlp_cpu.txt"


def test_parse_real_output_code() -> None:
    parsed = parse_output_code(FIXTURE.read_text(encoding="utf-8"))
    (kernel,) = parsed.defs.values()
    assert kernel.name == "cpp_fused_gelu_native_layer_norm_0"
    assert kernel.method == "cpp_pybinding"
    assert kernel.entry_function == "kernel"
    kinds = [e.kind for e in parsed.events]
    assert kinds.count("extern_call") == 2
    assert kinds.count("kernel_call") == 1
    assert {e.buffer for e in parsed.events if e.kind == "alloc"} >= {"buf0", "buf1", "buf2"}
    calls = [e for e in parsed.events if e.kind == "extern_call"]
    assert [c.out for c in calls] == ["buf0", "buf6"]
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    for e in parsed.events:
        if e.kind == "kernel_call":
            assert kernel.name in lines[e.lines[0] - 1]


def test_braces_are_never_credited() -> None:
    source = "{\n    auto tmp0 = x;\n}\n"
    emitted = {"{": ["op1"], "auto tmp0 = x;": ["op1", "op4"], "}": ["op1"]}
    assert source_line_owners(source, emitted, {"op1", "op4"}) == {"2": ["op1", "op4"]}


WRAPPER = """
def call(args):
    buf0 = empty_strided_cpu((64, 2048), (2048, 1), torch.float32)
    # Topologically Sorted Source Nodes: [h], Original ATen: [aten.t, aten.addmm]
    # [Provenance debug handles] extern_kernels.addmm:1
    extern_kernels.addmm(arg1_1, arg2_1, arg0_1, alpha=1, beta=1, out=buf0)
    assert_size_stride(arg3_1, (2048, ), (1, ))
    # [Provenance debug handles] cpp_fused_gelu_native_layer_norm_0:2
    cpp_fused_gelu_native_layer_norm_0(buf0, arg3_1)
    return (buf0, )


cpp_fused_gelu_native_layer_norm_0 = async_compile.cpp_pybinding(["float*"], 'extern "C" void kernel(float* p) {}')
"""


def test_comment_blocks_of_one_or_two_lines() -> None:
    parsed = parse_output_code(WRAPPER)
    extern, kernel = (e for e in parsed.events if e.kind in ("extern_call", "kernel_call"))
    assert extern.comment is not None and kernel.comment is not None
    assert extern.comment.provenance_handle == "extern_kernels.addmm:1"
    assert extern.comment.original_aten == ("aten.t", "aten.addmm")
    assert (extern.comment.line, extern.comment.end_line) == (4, 5)
    assert kernel.comment.provenance_handle == "cpp_fused_gelu_native_layer_norm_0:2"
    assert (kernel.comment.line, kernel.comment.end_line) == (8, 8)
