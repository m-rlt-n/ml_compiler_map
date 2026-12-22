"""End-to-end checks on a real capture of the MLP block on CPU."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from ml_compiler_map import machine  # noqa: E402
from ml_compiler_map.capture import capture  # noqa: E402
from ml_compiler_map.validate import validate  # noqa: E402

ROOT = Path(__file__).parents[2]


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mlp", ROOT / "examples" / "mlp.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["mlp"] = module
    spec.loader.exec_module(module)
    return module


MLP = _load_example()


def _capture(**kwargs: Any) -> dict[str, Any]:
    torch.manual_seed(0)
    return capture(MLP.MLPBlock(), torch.randn(64, 512), **kwargs)


@pytest.fixture(scope="module")
def trace() -> dict[str, Any]:
    return _capture()


def test_every_link_resolves(trace: dict[str, Any]) -> None:
    assert validate(trace) == []


def test_compiled_matches_eager(trace: dict[str, Any]) -> None:
    assert trace["meta"]["max_abs_diff_vs_eager"] < 1e-4


def test_python_level(trace: dict[str, Any]) -> None:
    assert [v["code"] for v in trace["python"]["values"]] == [
        "def forward(self, x):",
        "h = self.fc1(x)",
        "h = self.norm(h)",
        "h = F.gelu(h)",
        "return self.fc2(h)",
    ]


def test_no_machine_paths_in_the_trace(trace: dict[str, Any]) -> None:
    blob = repr(trace)
    assert str(ROOT) not in blob
    assert f"{Path.home()}/" not in blob


def test_fx_and_aten(trace: dict[str, Any]) -> None:
    g = trace["graphs"][0]
    assert sum(n["op"] == "call_function" for n in g["fx"]["nodes"]) == 4
    aten = [n for n in g["aten"]["nodes"] if n["op"] == "call_function"]
    assert {n["target"] for n in aten} >= {"aten.addmm.default", "aten.var_mean.correction", "aten.erf.default"}
    assert all(n["from_fx"] for n in aten)


def test_inductor_and_kernels(trace: dict[str, Any]) -> None:
    g = trace["graphs"][0]
    assert [k["kind"] for k in g["kernels"]["kernels"]] == ["extern", "cpp", "extern"]
    fused = g["kernels"]["kernels"][1]
    assert len(fused["ops"]) == 4
    assert {o for owners in fused["source_lines"].values() for o in owners} == set(fused["ops"])
    storage = {b["name"]: b["storage"] for b in g["inductor"]["buffers"]}
    assert storage["buf0"] == "allocated"
    assert "removed" in storage.values()


def test_links_agree_with_inductors_own_provenance(trace: dict[str, Any]) -> None:
    g = trace["graphs"][0]
    check = g["provenance_check"]
    assert check["status"] == "agree", check
    assert check["kernel_to_aten"]["compared"] == 3
    computes = {o["name"]: o["computes"] for o in g["inductor"]["ops"]}
    # a library matmul computes exactly its origin_node, not the GELU that fed it
    assert computes["op6"] == ["aten:addmm_1"]
    assert computes["op0"] == ["aten:addmm"]


def test_machine_code(trace: dict[str, Any]) -> None:
    m = trace["graphs"][0]["machine"]["kernels"][0]
    assert m["status"] == "ok"
    kernel_fns = [f for f in m["functions"] if f["role"] == "kernel"]
    assert any(f["symbol"] == "kernel" for f in kernel_fns)
    assert m["totals"]["kernel_functions"] > 100
    if machine.Tools.find().symbolizer is not None:
        assert m["totals"]["attributed_to_kernel_lines"] / m["totals"]["kernel_functions"] > 0.9


@pytest.mark.skipif(machine.find_tool(["llvm-symbolizer"]) is None, reason="needs llvm-symbolizer")
def test_rebuild_path_matches_loaded_library() -> None:
    """The rebuild-and-compare path, forced even where the library has line info."""
    m = _capture(force_rebuild=True)["graphs"][0]["machine"]["kernels"][0]
    assert m["rebuild_check"]["functions_compared"] > 0
    assert m["rebuild_check"]["matches_loaded_library"], m["rebuild_check"]
