"""GPU-specific parts of a capture: the device, the kernels a run launches
(from torch.profiler), and the inside of each Triton kernel that ran."""

import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import attrs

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


@attrs.frozen
class Profile:
    """One profiled run of the compiled model."""

    launches: tuple[str, ...]  # every GPU event (kernels, memsets, copies) in start order
    by_op: tuple[tuple[str, tuple[str, ...]], ...]  # (CPU op, the GPU work it launched), in start order


def profile_launches(fn: Callable[..., Any], example_inputs: Sequence[Any]) -> Profile:
    """The profiler links each GPU kernel to the CPU-side op that launched it
    (by correlation id) and lists it on that op."""
    import torch
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(*example_inputs)
        torch.cuda.synchronize()
    events = sorted(prof.events(), key=lambda e: e.time_range.start)
    return Profile(
        launches=tuple(e.name for e in events if e.device_type == DeviceType.CUDA),
        by_op=tuple(
            (e.name, tuple(k.name for k in e.kernels))
            for e in events
            if e.device_type == DeviceType.CPU and e.kernels and not getattr(e, "is_legacy", False)
        ),
    )


def profiler_op(function: str) -> str:
    """The op the profiler names for a library call:
    extern_kernels.addmm -> aten::addmm, torch.ops.mylib.ln_gelu.default -> mylib::ln_gelu"""
    if function.startswith("extern_kernels."):
        return "aten::" + function.removeprefix("extern_kernels.")
    return "::".join(function.removeprefix("torch.ops.").split(".")[:2])


def attach_launches(kernels: list[dict[str, Any]], prof: Profile) -> list[str]:
    """Give each call the GPU work it launched. A library call's work is what its
    op launched (the n-th aten::addmm call gets the n-th aten::addmm op's
    kernels); a Triton kernel launches under its own name. Returns the launches
    no call accounts for."""
    queues: dict[str, deque[tuple[str, ...]]] = defaultdict(deque)
    for op, names in prof.by_op:
        queues[op].append(names)
    unclaimed = Counter(prof.launches)
    calls = sorted(((line, kernel) for kernel in kernels for line in kernel["call_lines"]), key=lambda c: c[0])
    for _line, k in calls:
        if k["kind"] == "triton":
            k.setdefault("launched", [])
            if unclaimed[k["name"]] > 0:
                k["launched"].append(k["name"])
                unclaimed[k["name"]] -= 1
            else:
                k["launch_note"] = "not found in the profile"
        elif k["kind"] == "extern":
            op = profiler_op(k["name"])
            k.setdefault("launched", [])
            if queues[op]:
                names = queues[op].popleft()
                k["launched"].extend(names)
                k["launched_by"] = op
                unclaimed.subtract(names)
            else:
                k["launch_note"] = f"no {op} op with GPU work in the profile"
    return sorted(name for name, n in unclaimed.items() for _ in range(n) if n > 0)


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


def source_offset(file_text: str, source: str) -> int | None:
    """Where the kernel source sits in the file Triton compiled from (file line =
    offset + source line). The whole source if it is there; otherwise from its
    `def` line down, since the decorators above it carry no locations."""
    whole = kernel_span(file_text, source)
    if whole is not None:
        return whole
    lines = source.splitlines()
    at = next((i for i, line in enumerate(lines) if line.startswith("def ")), None)
    if at is None:
        return None
    body = kernel_span(file_text, "\n".join(lines[at:]))
    return None if body is None else body - at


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
    offset = source_offset(kernel_file.read_text(encoding="utf-8"), kernel["source"])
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
