"""End-to-end GPU captures of the MLP block: torch.compile's Triton kernels,
and the hand-written CUDA op. Skipped without a CUDA GPU."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from ml_compiler_map.capture import capture  # noqa: E402
from ml_compiler_map.cuda_ops import build  # noqa: E402
from ml_compiler_map.validate import validate  # noqa: E402

EXAMPLES = Path(__file__).parents[2] / "examples"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def triton_trace() -> dict[str, Any]:
    torch.manual_seed(0)
    return capture(_load("mlp").MLPBlock().cuda(), torch.randn(64, 512, device="cuda"))


def test_triton_trace_is_valid(triton_trace: dict[str, Any]) -> None:
    assert validate(triton_trace) == []
    assert triton_trace["meta"]["device"] == "cuda"
    assert triton_trace["meta"]["max_abs_diff_vs_eager"] < 1e-3


def test_triton_kernels_and_launches(triton_trace: dict[str, Any]) -> None:
    g = triton_trace["graphs"][0]
    assert g["provenance_check"]["status"] == "agree", g["provenance_check"]
    kernels = g["kernels"]["kernels"]
    triton_kernels = [k for k in kernels if k["kind"] == "triton"]
    assert triton_kernels, [k["kind"] for k in kernels]
    for k in triton_kernels:
        assert k["launched"] == [k["name"]]
        assert k["source_lines"], "the code-generation hook credited no lines"
    for k in kernels:
        if k["kind"] == "extern":
            assert k.get("launched") or k.get("launched_among"), k


def test_triton_stages(triton_trace: dict[str, Any]) -> None:
    for m in triton_trace["graphs"][0]["machine"]["kernels"]:
        assert m["kind"] == "triton" and m["status"] == "ok", m.get("status")
        assert set(m["stages"]) == {"ttir", "ttgir", "llir", "ptx", "sass"}
        for name, stage in m["stages"].items():
            assert stage["status"] == "ok", name
            assert stage["attributed"] / stage["count"] > 0.8, name
        assert m["registers_per_thread"] > 0


@pytest.fixture(scope="module")
def cuda_trace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from torch.utils.cpp_extension import CUDA_HOME

    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin" / "nvcc").exists():
        pytest.skip("needs a CUDA toolkit: CUDA_HOME=$(python scripts/cuda_toolkit.py)")
    cuda_build = build("mylib::ln_gelu", EXAMPLES / "ln_gelu.cu", tmp_path_factory.mktemp("ln_gelu"))
    torch.library.register_fake("mylib::ln_gelu")(lambda h, w, b: torch.empty_like(h))
    torch.manual_seed(0)
    model = _load("mlp_cuda").MLPBlockCUDA().cuda()
    return capture(model, torch.randn(64, 512, device="cuda"), cuda_builds=(cuda_build,))


def test_cuda_op_trace(cuda_trace: dict[str, Any]) -> None:
    assert validate(cuda_trace) == []
    g = cuda_trace["graphs"][0]
    (op,) = [k for k in g["kernels"]["kernels"] if "ln_gelu" in k["name"]]
    assert op["kind"] == "extern"
    assert any("ln_gelu_kernel" in name for name in op.get("launched", []))
    (m,) = [m for m in g["machine"]["kernels"] if m["kernel"] == op["id"]]
    assert m["kind"] == "cuda" and m["status"] == "ok"
    assert set(m["stages"]) == {"ptx", "sass"}
