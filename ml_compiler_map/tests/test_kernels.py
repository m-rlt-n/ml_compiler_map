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


GPU_FIXTURE = Path(__file__).parent / "fixtures" / "output_code_mlp_gpu_triton.txt"


def test_triton_kernel_written_into_the_wrapper() -> None:
    """torch 2.16 on a T4: the Triton kernel is a decorated def in the wrapper
    itself, not a source string handed to async_compile.triton."""
    code = GPU_FIXTURE.read_text(encoding="utf-8")
    parsed = parse_output_code(code)
    kernel = parsed.defs["triton_red_fused_gelu_native_layer_norm_0"]
    assert kernel.method == "triton.jit"
    assert kernel.entry_function == "triton_red_fused_gelu_native_layer_norm_0"
    assert kernel.source is not None
    source = kernel.source.splitlines()
    assert source[0].startswith("@triton_heuristics.reduction(")
    assert any(line.startswith("def triton_red_fused_gelu_native_layer_norm_0(") for line in source)
    assert code.splitlines()[kernel.lines[0] - 1 : kernel.lines[1]] == source
    (call,) = [e for e in parsed.events if e.kind == "kernel_call"]
    assert call.kernel == kernel.name
    assert call.comment is not None
    assert call.comment.provenance_handle == "triton_red_fused_gelu_native_layer_norm_0:2"
    assert [e.out for e in parsed.events if e.kind == "extern_call"] == ["buf0", "buf6"]


def test_kernels_level_on_the_t4_wrapper() -> None:
    """The kernels level built from the real T4 wrapper and the Inductor ops of
    that capture: the fused group belongs to the Triton kernel, and every
    group is in exactly one kernel."""
    import json

    from ml_compiler_map.capture import _kernels_level
    from ml_compiler_map.hooks import Recording
    from ml_compiler_map.scrub import Scrubber

    data = json.loads((Path(__file__).parent / "fixtures" / "inductor_mlp_gpu_triton.json").read_text())
    inductor = {**data, "buffers": {b["name"]: b for b in data["buffers"]}}
    fused = next(g for g in data["groups"] if len(g["members"]) > 1)
    rec = Recording()
    rec.kernels.append(
        {
            "backend": "triton",
            "name": "triton_red_fused_gelu_native_layer_norm_0",
            "nodes": [m.removeprefix("ind:") for m in fused["members"]],
            "emitted": {},
        }
    )
    level = _kernels_level(rec, inductor, GPU_FIXTURE.read_text(encoding="utf-8"), Scrubber(pairs=()))
    kinds = {k["name"]: (k["kind"], k["groups"]) for k in level["kernels"]}
    assert kinds["triton_red_fused_gelu_native_layer_norm_0"] == ("triton", [fused["id"]])
    claimed = [g for k in level["kernels"] for g in k["groups"]]
    assert sorted(claimed) == sorted(g["id"] for g in data["groups"])
    triton = next(k for k in level["kernels"] if k["kind"] == "triton")
    assert triton["provenance_handle"] == "triton_red_fused_gelu_native_layer_norm_0:2"
