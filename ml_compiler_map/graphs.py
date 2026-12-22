"""Serialize torch.fx graphs (Dynamo's and the post-grad ATen graph) and the
user's Python source into plain data, with line maps for the code panels."""

import os
import re
from pathlib import Path
from typing import Any

import attrs

from ml_compiler_map.inductor import dim
from ml_compiler_map.scrub import Scrubber

FRAME_RE = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+), in (?P<fn>[^\n]+)\n(?P<code>[^\n]*)')
FILE_COMMENT_RE = re.compile(r"#\s*File:\s*(?P<file>.+?):(?P<line>\d+) in (?P<fn>[\w<>]+)")
ASSIGN_RE = re.compile(r"^\s*(?P<name>[A-Za-z_]\w*)\s*(?::\s*\"[^\"]*\")?\s*=(?!=)")
RETURN_RE = re.compile(r"^\s*return\b")
DEF_RE = re.compile(r"^\s*def forward\(")
PACKAGE_DIR = Path(__file__).resolve().parent
STDLIB_DIR = Path(os.__file__).resolve().parent


@attrs.frozen
class Frame:
    file: str
    line: int
    fn: str
    code: str


def tensor_meta(v: Any) -> Any:
    """Shape, stride, dtype and device of a (fake) tensor; lists for tuples."""
    if v is None:
        return None
    if isinstance(v, list | tuple):
        return [tensor_meta(x) for x in v]
    shape, dtype = getattr(v, "shape", None), getattr(v, "dtype", None)
    if shape is not None and dtype is not None:
        stride = v.stride() if callable(getattr(v, "stride", None)) else None
        return {
            "shape": [dim(s) for s in shape],
            "stride": [dim(s) for s in stride] if stride is not None else None,
            "dtype": str(dtype).removeprefix("torch."),
            "device": str(getattr(v, "device", "")),
        }
    if isinstance(v, int | float | bool):
        return {"scalar": v}
    return {"type": type(v).__name__}


def target_name(node: Any) -> str:
    import torch
    from torch.fx.node import _get_qualified_name

    t = node.target
    if node.op != "call_function" or isinstance(t, torch._ops.OpOverload | torch._ops.OpOverloadPacket):
        return str(t)
    return _get_qualified_name(t)


def is_user_file(path: str) -> bool:
    if not path or path.startswith("<"):
        return False
    p = Path(path).resolve()
    if "site-packages" in p.parts or "dist-packages" in p.parts:
        return False
    if p.is_relative_to(STDLIB_DIR) or p.is_relative_to(PACKAGE_DIR):
        return False
    return p.exists()


def parse_stack(stack_trace: str | None) -> list[Frame]:
    if not stack_trace:
        return []
    return [
        Frame(file=m["file"], line=int(m["line"]), fn=m["fn"].strip(), code=m["code"].strip())
        for m in FRAME_RE.finditer(stack_trace)
    ]


def user_frame(stack_trace: str | None) -> Frame | None:
    frames = [f for f in parse_stack(stack_trace) if is_user_file(f.file)]
    return frames[-1] if frames else None


def _source_ref(node: Any) -> str | None:
    """Where Dynamo says a graph input came from, such as L['x']."""
    source = getattr(node.meta.get("grapharg"), "source", None)
    if source is None:
        return None
    name = getattr(source, "name", None)
    return name() if callable(name) else str(name if name is not None else source)


def _from_node_chains(node: Any) -> list[list[str]]:
    """Every name on each from_node chain, nearest first."""
    chains: list[list[str]] = []

    def walk(sources: Any, acc: list[str]) -> None:
        for s in sources or []:
            name = getattr(s, "name", None)
            here = [*acc, name] if isinstance(name, str) else acc
            if getattr(s, "from_node", None):
                walk(s.from_node, here)
            else:
                chains.append(here)

    walk(node.meta.get("from_node"), [])
    return chains


def code_line_map(code: str, prefix: str, nodes: list[dict[str, Any]]) -> dict[str, list[str]]:
    """1-based line number -> object ids, for readable FX code."""
    names = {n["name"] for n in nodes}
    placeholders = [n["id"] for n in nodes if n["op"] == "placeholder"]
    outputs = [n["id"] for n in nodes if n["op"] == "output"]
    out: dict[str, list[str]] = {}
    for i, line in enumerate(code.splitlines(), 1):
        if (m := ASSIGN_RE.match(line)) and m["name"] in names:
            out[str(i)] = [f"{prefix}:{m['name']}"]
        elif m := FILE_COMMENT_RE.search(line):
            out[str(i)] = [f"py:{m['file']}:{m['line']}"]
        elif DEF_RE.match(line) and placeholders:
            out[str(i)] = placeholders
        elif RETURN_RE.match(line) and outputs:
            out[str(i)] = outputs
    return out


def _node(n: Any, prefix: str, scrub: Scrubber) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": f"{prefix}:{n.name}",
        "name": n.name,
        "op": n.op,
        "target": target_name(n),
        "tensor": tensor_meta(n.meta.get("val", n.meta.get("example_value"))),
        "inputs": [f"{prefix}:{a.name}" for a in n.all_input_nodes],
        "users": [f"{prefix}:{u.name}" for u in n.users],
        "source": None,
    }
    if frame := user_frame(n.meta.get("stack_trace")):
        entry["source"] = {"file": scrub.path(frame.file), "line": frame.line, "code": frame.code}
    if n.op == "placeholder" and (ref := _source_ref(n)):
        entry["source_ref"] = ref
    if stack := n.meta.get("nn_module_stack"):
        path, typ = list(stack.values())[-1]
        entry["module"] = {"path": str(path), "type": getattr(typ, "__name__", str(typ))}
    if n.meta.get("original_aten") is not None:
        entry["original_aten"] = str(n.meta["original_aten"])
    if chains := _from_node_chains(n):
        entry["from_node"] = chains
    return entry


def serialize_graph(gm: Any, prefix: str, scrub: Scrubber) -> dict[str, Any]:
    nodes = [_node(n, prefix, scrub) for n in gm.graph.nodes]
    code = scrub.text(gm.print_readable(print_output=False))
    return {"code": code, "nodes": nodes, "lines": code_line_map(code, prefix, nodes)}


def python_level(dynamo: dict[str, Any], files: dict[str, str], forward_def: tuple[str, int] | None) -> dict[str, Any]:
    """Group Dynamo nodes by the user source line that produced them."""
    values: dict[str, dict[str, Any]] = {}
    for n in dynamo["nodes"]:
        src: dict[str, Any] | None = n.get("source")
        if n["op"] == "placeholder":
            ref = n.get("source_ref") or ""
            if "_parameters" in ref or "_buffers" in ref or forward_def is None:
                continue  # weights are not values the source computes
            src = {"file": forward_def[0], "line": forward_def[1]}
        if not src or n["op"] == "output":
            continue
        vid = f"py:{src['file']}:{src['line']}"
        v = values.setdefault(vid, {"id": vid, "file": src["file"], "line": src["line"], "code": None, "fx": []})
        v["fx"].append(n["id"])
        v["kind"] = "input" if n["op"] == "placeholder" else "computed"
        v["tensor"] = n["tensor"]  # the last node on a line is the line's result
        lines = files.get(src["file"], "").splitlines()
        if 0 < src["line"] <= len(lines):
            v["code"] = lines[src["line"] - 1].strip()
    return {
        "files": [{"path": p, "text": t} for p, t in files.items()],
        "values": sorted(values.values(), key=lambda v: (v["file"], v["line"])),
    }


def link_aten_to_fx(aten: dict[str, Any], dynamo: dict[str, Any]) -> list[str]:
    """Fill each ATen node's from_fx from its from_node chains, and graph
    inputs by position. Returns notes on how links were made."""
    notes = []
    fx_ids = {n["name"]: n["id"] for n in dynamo["nodes"]}
    unresolved = 0
    for n in aten["nodes"]:
        if n["op"] in ("placeholder", "output"):
            continue
        hits = set()
        for chain in n.get("from_node", []):
            root_most = next((name for name in reversed(chain) if name in fx_ids), None)
            if root_most:
                hits.add(fx_ids[root_most])
        n["from_fx"] = sorted(hits)
        unresolved += not hits
    if unresolved:
        notes.append(f"{unresolved} ATen nodes have no from_node link to a Dynamo node")

    a_in = [n for n in aten["nodes"] if n["op"] == "placeholder"]
    d_in = [n for n in dynamo["nodes"] if n["op"] == "placeholder"]
    same = len(a_in) == len(d_in) and all(
        (a.get("tensor") or {}).get("shape") == (d.get("tensor") or {}).get("shape")
        for a, d in zip(a_in, d_in, strict=True)
    )
    if same:
        for a, d in zip(a_in, d_in, strict=True):
            a["from_fx"] = [d["id"]]
        notes.append("graph inputs linked by position (counts and shapes match)")
    else:
        notes.append("graph inputs not linked: counts or shapes differ between Dynamo and ATen graphs")
    return notes


def read_user_files(paths: set[Path]) -> dict[Path, str]:
    return {p: p.read_text(encoding="utf-8") for p in sorted(paths)}
