"""GPU-specific parts of a capture: the device, the kernels a run launches
(from torch.profiler), and the inside of each Triton kernel that ran."""

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ml_compiler_map.machine import kernel_span
from ml_compiler_map.scrub import Scrubber
from ml_compiler_map.triton_stages import analyze_compile

FUNCTION_LOC_RE = re.compile(r'^#loc\d* = loc\("([^"]+)":\d+:\d+\)', re.M)


def device_info(example_inputs: Sequence[Any]) -> dict[str, Any]:
    import torch

    device = next((x.device for x in example_inputs if isinstance(x, torch.Tensor)), torch.device("cpu"))
    if device.type != "cuda":
        return {"device": "cpu", "cpu_capability": torch.backends.cpu.get_cpu_capability()}
    import triton

    props = torch.cuda.get_device_properties(device)
    return {
        "device": "cuda",
        "gpu": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
    }


def profile_launches(fn: Callable[..., Any], example_inputs: Sequence[Any]) -> list[str]:
    """Names of the GPU kernels (and memsets/copies) one run launches, in launch order."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(*example_inputs)
        torch.cuda.synchronize()
    device_events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return [e.name for e in sorted(device_events, key=lambda e: e.time_range.start)]


def attach_launches(kernels: list[dict[str, Any]], launches: list[str]) -> None:
    """Match profiled launches to the wrapper's calls by launch order.

    A generated kernel launches under its own name, which anchors the order;
    the launches between two anchors belong to the library calls between them.
    When more than one library call sits between two anchors, which launch is
    whose is not known, and is recorded as such."""
    calls = sorted(((line, k) for k in kernels for line in k["call_lines"]), key=lambda c: c[0])
    pos, pending = 0, []

    def give(names: list[str]) -> None:
        if len(pending) == 1:
            pending[0].setdefault("launched", []).extend(names)
        elif pending and names:
            for k in pending:
                k["launched_among"] = names  # shared by several library calls; split unknown
        pending.clear()

    for _line, k in calls:
        if k["kind"] == "triton":
            j = next((i for i in range(pos, len(launches)) if launches[i] == k["name"]), None)
            if j is None:
                k["launched"] = []
                k["launch_note"] = "not found in the profile"
                continue
            give(launches[pos:j])
            k.setdefault("launched", []).append(launches[j])
            pos = j + 1
        else:
            pending.append(k)
    give(launches[pos:])


def _chosen_compile(
    name: str, wrapper_module: Any, compiles: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str]:
    """The compile of a Triton kernel that actually ran. After a run, Inductor's
    autotuner keeps only the winning compile; its hash names the record."""
    candidates = [c for c in compiles if c["name"] == name]
    autotuner = getattr(wrapper_module, name, None)
    kept = {
        getattr(getattr(r, "kernel", None), "hash", None) for r in getattr(autotuner, "compile_results", None) or []
    }
    kept.discard(None)
    if len(kept) == 1:
        h = next(iter(kept))
        if match := [c for c in candidates if c["hash"] == h]:
            return match[-1], "the compile Inductor's autotuner kept (matched by hash)"
    if len({c["hash"] for c in candidates}) == 1:
        return candidates[-1], "the only compile Triton recorded for this kernel"
    return None, f"{len({c['hash'] for c in candidates})} compiles recorded; could not tell which one ran"


def _shift(entry: dict[str, Any], offset: int) -> None:
    """File lines -> kernel source lines (the source sits at offset in the file)."""
    entry["lines"] = {k: v - offset for k, v in entry["lines"].items()}
    entry["by_line"] = {str(int(k) - offset): v for k, v in entry["by_line"].items()}
    if "opcodes" in entry:
        entry["opcodes"] = {str(int(k) - offset): v for k, v in entry["opcodes"].items()}


def triton_machine(
    kernel: dict[str, Any], wrapper_module: Any, compiles: list[dict[str, Any]], scrub: Scrubber
) -> dict[str, Any]:
    compile_record, how = _chosen_compile(kernel["name"], wrapper_module, compiles)
    if compile_record is None:
        return {"kind": "triton", "status": how}
    files = {k: Path(v) for k, v in compile_record["files"].items()}
    ttir = files.get("ttir")
    found = FUNCTION_LOC_RE.search(ttir.read_text(encoding="utf-8")) if ttir else None
    kernel_file = Path(found.group(1)) if found else None
    if kernel_file is None or not kernel_file.exists():
        return {"kind": "triton", "status": "the kernel's source file named in TTIR was not found"}
    offset = kernel_span(kernel_file.read_text(encoding="utf-8"), kernel["source"])
    if offset is None:
        return {"kind": "triton", "status": "the file TTIR names does not contain the kernel source"}
    result = analyze_compile(files, str(kernel_file), scrub)
    for entry in result["stages"].values():
        if entry.get("status") == "ok":
            _shift(entry, offset)
    return {
        "kind": "triton",
        "status": "ok",
        "compile": {"hash": compile_record["hash"], "chosen": how, **compile_record["metadata"]},
        "kernel_file": scrub.path(kernel_file),
        **result,
    }
