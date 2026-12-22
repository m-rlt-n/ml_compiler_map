"""The validator catches broken links and checks that compared nothing."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from ml_compiler_map.validate import validate

REFERENCE = Path(__file__).parents[2] / "traces" / "reference_linux_x86_64.json"


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def test_reference_trace_is_clean(reference: dict[str, Any]) -> None:
    assert validate(reference) == []


def test_dangling_link_is_reported(reference: dict[str, Any]) -> None:
    trace = copy.deepcopy(reference)
    trace["graphs"][0]["inductor"]["ops"][0]["origins"].append("aten:nonexistent")
    assert any("aten:nonexistent" in e for e in validate(trace))


def test_provenance_disagreement_is_reported(reference: dict[str, Any]) -> None:
    trace = copy.deepcopy(reference)
    trace["graphs"][0]["provenance_check"]["status"] = "differ"
    assert any("provenance" in e for e in validate(trace))


def test_empty_rebuild_check_is_reported(reference: dict[str, Any]) -> None:
    trace = copy.deepcopy(reference)
    m = trace["graphs"][0]["machine"]["kernels"][0]
    m["rebuild_check"] = {"functions_compared": 0, "mismatches": [], "matches_loaded_library": True}
    assert any("compared no functions" in e for e in validate(trace))


def test_no_kernel_functions_is_reported(reference: dict[str, Any]) -> None:
    trace = copy.deepcopy(reference)
    m = trace["graphs"][0]["machine"]["kernels"][0]
    m["functions"], m["asm"], m["by_line"] = [], [], {}
    m["totals"].update(kernel_functions=0, attributed_to_kernel_lines=0)
    assert any("no kernel functions" in e for e in validate(trace))
