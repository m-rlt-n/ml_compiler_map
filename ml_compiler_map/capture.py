"""capture(): compile a model with torch.compile while recording every level,
and return one trace (JSON-ready dict) the viewer can draw.

Levels, top to bottom:
  python    the user's source lines that produced values
  fx        Dynamo's FX graph
  aten      the post-grad ATen graph Inductor lowers
  inductor  Inductor's post-fusion scheduler nodes and buffers
  kernels   the generated wrapper (output_code.py) and its kernels
  machine   instructions in the compiled kernel libraries, per kernel line
"""

import datetime as dt
import importlib.metadata
import inspect
import json
import os
import platform
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import attrs

from ml_compiler_map.cuda_ops import CudaBuild, analyze_build
from ml_compiler_map.gpu import Profile, attach_launches, device_info, profile_launches, triton_machine
from ml_compiler_map.graphs import (
    is_user_file,
    link_aten_to_fx,
    parse_stack,
    python_level,
    read_user_files,
    serialize_graph,
    tensor_meta,
)
from ml_compiler_map.hooks import Recording, recording
from ml_compiler_map.kernels import Event, parse_output_code, source_line_owners
from ml_compiler_map.machine import analyze_kernel, kernel_span
from ml_compiler_map.provenance import computes, cross_check
from ml_compiler_map.scrub import Scrubber


@attrs.frozen
class Options:
    machine_code: bool = True
    force_rebuild: bool = False
    cuda_builds: tuple[CudaBuild, ...] = ()


@attrs.frozen
class Run:
    """What running the compiled model produced."""

    got: Any
    want: Any
    profile: Profile | None  # what the compiled model launched on the GPU (torch.profiler)


SCHEMA = "ml-compiler-map-trace"
SCHEMA_VERSION = 0
# The only Inductor settings a capture changes: compile in this process (so the
# hooks see it) and never reuse cached results (so compilation actually runs).
# Provenance tracking adds comment lines to the wrapper and nothing to the kernels (checked on torch 2.16).
CAPTURE_CONFIG = {
    "compile_threads": 1,
    "force_disable_caches": True,
    "fx_graph_cache": False,
    "trace.provenance_tracking_level": 1,
}
GROUP_LINE_RE = re.compile(r"^(?P<name>op\d+(?:_op\d+)*)[.:]")


def _has_setting(config: Any, dotted: str) -> bool:
    """Whether an Inductor setting such as trace.provenance_tracking_level exists in this torch."""
    obj = config
    for part in dotted.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


def tool_version() -> str:
    try:
        return importlib.metadata.version("ml-compiler-map")
    except importlib.metadata.PackageNotFoundError:  # running from a source checkout without installing
        return "source"


def _max_abs_diff(a: Any, b: Any) -> float | None:
    import torch

    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return float((a.float() - b.float()).abs().max())
    if isinstance(a, list | tuple):
        diffs = [_max_abs_diff(x, y) for x, y in zip(a, b, strict=True)]
        return max((d for d in diffs if d is not None), default=None)
    return None


def _compiler_version(commands: list[str]) -> str | None:
    if not commands:
        return None
    cxx = shlex.split(commands[-1])[0]
    r = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=30)
    return r.stdout.splitlines()[0] if r.returncode == 0 and r.stdout else Path(cxx).name


def _environment(rec: Recording, example_inputs: tuple[Any, ...], run: Run, config: dict[str, Any]) -> dict[str, Any]:
    import torch

    m = re.search(r"BLAS_INFO=([^,\s]+)", torch.__config__.show())
    return {
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": f"ml-compiler-map {tool_version()}",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        **device_info(example_inputs),
        "threads": torch.get_num_threads(),
        "blas": m.group(1) if m else None,
        "compiler": _compiler_version(rec.compile_commands),
        "compile": {"backend": "inductor", "mode": "default", "dynamic": False, "grad": False},
        "capture_config": config,
        "inputs": [tensor_meta(x) for x in example_inputs],
        "max_abs_diff_vs_eager": _max_abs_diff(run.got, run.want),
    }


def _inductor_level(low: dict[str, Any], aten: dict[str, Any]) -> dict[str, Any]:
    aten_ids = {n["name"]: n["id"] for n in aten["nodes"]}
    removed = set(low.get("removed_buffers", []))
    groups, ops, buffers = [], [], {}
    text_lines: list[str] = []
    line_map: dict[str, list[str]] = {}
    for sn in low["scheduler"]["nodes"]:
        gid = f"grp:{sn['name']}"
        members = []
        for s in sn["operations"]:
            oid = f"ind:{s['name']}"
            members.append(oid)
            op = {
                "id": oid,
                "name": s["name"],
                "group": gid,
                "type": s["type"],
                "ir": s["ir"],
                "origins": [aten_ids[o] for o in s["origins"] if o in aten_ids],
                "origin_node": aten_ids.get(s.get("origin_node") or ""),
                "is_reduction": s["is_reduction"],
                "is_extern": s["is_extern"],
                "outputs": [f"buf:{b['name']}" for b in s["outputs"]],
                **{k: s[k] for k in ("extern_kernel", "iteration") if k in s},
            }
            op["computes"] = computes(op)
            if unknown := [o for o in s["origins"] if o not in aten_ids]:
                op["origins_not_in_aten_graph"] = unknown
            ops.append(op)
            for b in s["outputs"]:
                buffers[b["name"]] = {
                    "id": f"buf:{b['name']}",
                    "name": b["name"],
                    "producer": oid,
                    **{k: b[k] for k in ("shape", "stride", "dtype", "layout") if k in b},
                    "removed": b["name"] in removed,
                }
        start = len(text_lines) + 1
        for line in sn["debug_str"].rstrip("\n").splitlines():
            text_lines.append(line)
            m = GROUP_LINE_RE.match(line)
            sub = f"ind:{m['name']}" if m else None
            line_map[str(len(text_lines))] = [sub] if sub in members and m and m["name"] != sn["name"] else [gid]
        groups.append(
            {
                "id": gid,
                "name": sn["name"],
                "type": sn["type"],
                "members": members,
                "text_lines": [start, len(text_lines)],
            }
        )
        text_lines += ["", ""]
    return {
        "text": "\n".join(text_lines),
        "lines": line_map,
        "groups": groups,
        "ops": ops,
        "buffers": buffers,  # a dict while kernels fill in storage; listed at the end
        "removed_buffers": sorted(removed),
    }


def _kernels_level(rec: Recording, inductor: dict[str, Any], wrapper_text: str, scrub: Scrubber) -> dict[str, Any]:
    parsed = parse_output_code(wrapper_text)
    ops, groups, buffers = inductor["ops"], inductor["groups"], inductor["buffers"]
    op_group = {o["name"]: o["group"] for o in ops}
    kernels: dict[str, dict[str, Any]] = {}
    out_lines: dict[str, list[str]] = {}

    def mark(span: tuple[int, int] | list[int], ids: list[str]) -> None:
        for i in range(span[0], span[1] + 1):
            entry = out_lines.setdefault(str(i), [])
            entry += [x for x in ids if x not in entry]

    for k in rec.kernels:
        d = parsed.defs.get(k["name"])
        if d is None:
            continue
        kid = f"k:{k['name']}"
        source = d.source or ""
        owners = source_line_owners(source, k["emitted"], set(k["nodes"]))
        kernels[kid] = {
            "id": kid,
            "name": k["name"],
            "kind": k["backend"],
            "groups": sorted({op_group[n] for n in k["nodes"] if n in op_group}),
            "ops": [f"ind:{n}" for n in k["nodes"]],
            "def_lines": list(d.lines),
            "entry_function": d.entry_function,
            "source": source,
            "source_first_line": d.source_first_line,
            "source_lines": {ln: [f"ind:{n}" for n in v] for ln, v in owners.items()},
            "call_lines": [],
        }
        mark(d.lines, [kid])

    extern_by_out: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for g in groups:
        members = [o for o in ops if o["group"] == g["id"]]
        if members and all(o["is_extern"] for o in members):
            for o in members:
                for b in o["outputs"]:
                    extern_by_out[b.removeprefix("buf:")] = (g, o)

    def event_ids(ev: Event) -> list[str]:
        if ev.kind == "kernel_call" and f"k:{ev.kernel}" in kernels:
            kernels[f"k:{ev.kernel}"]["call_lines"].append(ev.lines[0])
            return [f"k:{ev.kernel}"]
        if ev.kind == "extern_call" and ev.out in extern_by_out:
            g, o = extern_by_out[ev.out]
            kid = f"k:{g['name']}"
            k = kernels.setdefault(
                kid,
                {
                    "id": kid,
                    "name": ev.function,
                    "kind": "extern",
                    "groups": [g["id"]],
                    "ops": [o["id"]],
                    "call_lines": [],
                    "library": ev.function,
                },
            )
            k["call_lines"].append(ev.lines[0])
            return [kid]
        if ev.kind == "alloc" and ev.buffer in buffers:
            buffers[ev.buffer].update(storage="allocated", alloc_line=ev.lines[0])
            return [f"buf:{ev.buffer}"]
        if ev.kind == "reuse" and ev.buffer in buffers:
            buffers[ev.buffer].update(storage=f"reuses {ev.source_buffer}", alloc_line=ev.lines[0])
            return [f"buf:{x}" for x in (ev.buffer, ev.source_buffer) if x in buffers]
        if ev.kind == "free":
            return [f"buf:{x}" for x in ev.buffers if x in buffers]
        return []

    for ev in parsed.events:
        if ids := event_ids(ev):
            mark(ev.lines, ids)
            if ev.comment:
                mark((ev.comment.line, ev.comment.end_line), ids)
                for kid in ids:
                    if kid in kernels and ev.comment.source_nodes:
                        kernels[kid]["inductor_comment"] = {
                            "source_nodes": list(ev.comment.source_nodes),
                            "original_aten": list(ev.comment.original_aten),
                        }
                    if kid in kernels and ev.comment.provenance_handle:
                        kernels[kid]["provenance_handle"] = ev.comment.provenance_handle

    for b in buffers.values():
        b.setdefault("storage", "removed" if b["removed"] else "not allocated in call()")
    ordered = sorted(kernels.values(), key=lambda k: (k["call_lines"] or [10**9])[0])
    return {"code": scrub.text(wrapper_text), "lines": out_lines, "kernels": ordered}


def _op_name(function: str) -> str:
    """torch.ops.mylib.ln_gelu.default -> mylib::ln_gelu"""
    parts = function.removeprefix("torch.ops.").split(".")
    return "::".join(parts[:2]) if len(parts) >= 2 else function


def _machine_level(
    kernels: list[dict[str, Any]],
    rec: Recording,
    wrapper_module: Any,
    scrub: Scrubber,
    options: Options,
    warnings: list[str],
) -> dict[str, Any]:
    out = []
    builds = {b.op: b for b in options.cuda_builds}
    for k in kernels:
        if k["kind"] == "triton":
            res = triton_machine(k, wrapper_module, rec.triton_compiles, scrub)
            res["kernel"] = k["id"]
            if res["status"] != "ok":
                warnings.append(f"{k['name']} machine code: {res['status']}")
            out.append(res)
            continue
        if k["kind"] == "extern" and (b := builds.get(_op_name(k["name"]))):
            res = analyze_build(b, scrub)
            res["kernel"] = k["id"]
            if res["status"] != "ok":
                warnings.append(f"{k['name']} machine code: {res['status']}")
            out.append(res)
            continue
        if k["kind"] != "cpp":
            continue
        so = next(
            (
                Path(p)
                for p in rec.loaded_libraries
                if Path(p).with_suffix(".cpp").exists()
                and kernel_span(Path(p).with_suffix(".cpp").read_text(encoding="utf-8", errors="replace"), k["source"])
                is not None
            ),
            None,
        )
        if so is None or not k.get("entry_function"):
            reason = "compiled library not found" if so is None else 'no extern "C" entry function in the source'
            warnings.append(f"{k['name']}: {reason}")
            out.append({"kernel": k["id"], "status": reason})
            continue
        cmd = next((c for c in rec.compile_commands if str(so) in shlex.split(c)), None)
        res = analyze_kernel(so, k["source"], k["entry_function"], cmd, force_rebuild=options.force_rebuild)
        res.update(
            kind="cpp", kernel=k["id"], binary=scrub.path(so), **({"compile_command": scrub.text(cmd)} if cmd else {})
        )
        if res["status"] != "ok":
            warnings.append(f"{k['name']} machine code: {res['status']}")
        elif res["attribution"].startswith("none"):
            warnings.append(
                f"{k['name']} machine code has no line attribution: {res['attribution'].removeprefix('none: ')}"
            )
        out.append(res)
    return {"kernels": out}


def _is_wrapper(path: str) -> bool:
    return "def call(" in Path(path).read_text(encoding="utf-8")


def _user_files(rec: Recording, model: Any) -> tuple[set[Path], tuple[Path, int] | None]:
    paths = {
        Path(fr.file).resolve()
        for gm in rec.dynamo_graphs
        for n in gm.graph.nodes
        for fr in parse_stack(n.meta.get("stack_trace"))
        if is_user_file(fr.file)
    }
    forward_def = None
    src_file = inspect.getsourcefile(type(model))
    if src_file and is_user_file(src_file):
        paths.add(Path(src_file).resolve())
        forward_def = (Path(src_file).resolve(), inspect.getsourcelines(type(model).forward)[1])
    return paths, forward_def


def build_trace(
    rec: Recording,
    model: Any,
    example_inputs: tuple[Any, ...],
    run: Run,
    config: dict[str, Any],
    options: Options,
) -> dict[str, Any]:
    meta = _environment(rec, example_inputs, run, config)
    paths, forward_def = _user_files(rec, model)
    root = Path(os.path.commonpath([p.parent for p in paths])) if paths else Path.cwd()
    scrub = Scrubber.for_root(root)
    files = {scrub.path(p): t for p, t in read_user_files(paths).items()}
    fwd = (scrub.path(forward_def[0]), forward_def[1]) if forward_def else None

    warnings = list(rec.warnings)
    if len(rec.dynamo_graphs) != 1:
        warnings.append(f"{len(rec.dynamo_graphs)} Dynamo graphs (graph breaks?); each is a separate entry in graphs")
    wrappers = [p for p in rec.output_code_paths if _is_wrapper(p)]
    if len(wrappers) != len(rec.lowerings):
        warnings.append(f"{len(wrappers)} wrapper modules for {len(rec.lowerings)} lowerings; paired by order")

    graphs, python = [], None
    for gi, gm in enumerate(rec.dynamo_graphs):
        fx = serialize_graph(gm, "fx", scrub)
        python = python or python_level(fx, files, fwd)
        g: dict[str, Any] = {"fx": fx}
        if gi < len(rec.lowerings):
            low = rec.lowerings[gi]
            g["aten"] = serialize_graph(low["graph_module"], "aten", scrub)
            g["notes"] = link_aten_to_fx(g["aten"], fx)
            if low["error"]:
                warnings.append(f"scheduler snapshot: {low['error']}")
            if low["scheduler"]:
                inductor = _inductor_level(low, g["aten"])
                g["inductor"] = inductor
                if gi < len(wrappers):
                    text = Path(wrappers[gi]).read_text(encoding="utf-8")
                    g["kernels"] = _kernels_level(rec, inductor, text, scrub)
                    if run.profile is not None and gi == 0:
                        unclaimed = attach_launches(g["kernels"]["kernels"], run.profile)
                        g["kernels"]["launches"] = list(run.profile.launches)
                        g["kernels"]["unclaimed_launches"] = unclaimed
                        g["kernels"]["launch_source"] = (
                            "torch.profiler: a library call's GPU work is what its op launched "
                            "(by correlation id); a Triton kernel launches under its own name"
                        )
                    if options.machine_code:
                        module = rec.modules.get(wrappers[gi])
                        g["machine"] = _machine_level(g["kernels"]["kernels"], rec, module, scrub, options, warnings)
                    mapping = rec.provenance[gi] if gi < len(rec.provenance) else None
                    g["inductor_provenance"] = mapping
                    g["provenance_check"] = cross_check(g, mapping)
                    if g["provenance_check"]["status"] != "agree":
                        warnings.append(f"graph {gi} provenance cross-check: {g['provenance_check']['status']}")
                else:
                    warnings.append("no wrapper module recorded; kernels level missing")
                inductor["buffers"] = list(inductor["buffers"].values())
        graphs.append(g)

    for v in (python or {}).get("values", []):
        for g in graphs:
            for n in g["fx"]["nodes"]:
                if n["id"] in v["fx"]:
                    n["python"] = v["id"]

    meta["hooks"] = rec.hooks
    meta["warnings"] = warnings
    return {"schema": SCHEMA, "version": SCHEMA_VERSION, "meta": meta, "python": python, "graphs": graphs}


def capture(
    model: Any,
    *example_inputs: Any,
    out: str | Path | None = None,
    machine_code: bool = True,
    force_rebuild: bool = False,
    cuda_builds: tuple[CudaBuild, ...] = (),
) -> dict[str, Any]:
    """Compile `model` on its example inputs with torch.compile (Inductor,
    default mode, static shapes, inference) and return the trace.

    out:            also write the trace to this JSON path
    machine_code:   disassemble compiled C++ kernels and attribute instructions
    force_rebuild:  attribute instructions from a rebuild even when the loaded
                    library has line info (to exercise the rebuild path anywhere)
    cuda_builds:    custom CUDA ops built with ml_compiler_map.cuda_ops.build, whose
                    PTX and SASS to include
    """
    import torch
    import torch._dynamo
    from torch._inductor import config as inductor_config
    from torch._inductor.compile_fx import compile_fx

    rec = Recording()
    model = model.eval()

    def backend(gm: Any, inputs: list[Any]) -> Any:
        rec.dynamo_graphs.append(gm)
        return compile_fx(gm, inputs)

    config = {k: v for k, v in CAPTURE_CONFIG.items() if _has_setting(inductor_config, k)}
    torch._dynamo.reset()
    try:
        with inductor_config.patch(config), recording(rec), torch.no_grad():
            compiled = torch.compile(model, backend=backend, dynamic=False)
            got = compiled(*example_inputs)
        with torch.no_grad():
            want = model(*example_inputs)
        on_gpu = any(isinstance(x, torch.Tensor) and x.is_cuda for x in example_inputs)
        profile = profile_launches(compiled, example_inputs) if on_gpu else None
    finally:
        torch._dynamo.reset()

    options = Options(machine_code=machine_code, force_rebuild=force_rebuild, cuda_builds=tuple(cuda_builds))
    trace = build_trace(rec, model, example_inputs, Run(got=got, want=want, profile=profile), config, options)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(trace, indent=1), encoding="utf-8")
    return trace
