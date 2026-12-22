"""Check that every link in a trace points at something that exists, so the
viewer never draws a connection the capture did not record. A check that
compared nothing is reported as a problem, not a pass."""

from collections.abc import Callable
from typing import Any

Report = Callable[[str], None]


def _check_lines(err: Report, where: str, code: str, lines: dict[str, list[str]], ids: set[str]) -> None:
    n = len(code.splitlines())
    for ln, targets in lines.items():
        if not 1 <= int(ln) <= n:
            err(f"{where}: line {ln} beyond {n} lines")
        for t in targets:
            if t not in ids:
                err(f"{where}: line {ln} links to unknown {t}")


def _check_python(err: Report, py: dict[str, Any]) -> None:
    files = {f["path"]: f["text"] for f in py.get("files", [])}
    for v in py["values"]:
        text = files.get(v["file"])
        if text is None:
            err(f"{v['id']}: file not in trace")
        elif not 1 <= v["line"] <= len(text.splitlines()):
            err(f"{v['id']}: line out of range")


def _check_aten(err: Report, g: dict[str, Any], fx_ids: set[str], py_ids: set[str]) -> set[str]:
    aten_ids = {n["id"] for n in g["aten"]["nodes"]}
    for n in g["aten"]["nodes"]:
        for fid in n.get("from_fx", []):
            if fid not in fx_ids:
                err(f"{n['id']}: from_fx {fid} missing")
        if n["op"] == "call_function" and not n.get("from_fx"):
            err(f"{n['id']}: no link to an FX node")
    _check_lines(err, "aten", g["aten"]["code"], g["aten"]["lines"], aten_ids | py_ids)
    return aten_ids


def _check_inductor(err: Report, g: dict[str, Any], aten_ids: set[str]) -> None:
    ind = g["inductor"]
    op_ids = {o["id"] for o in ind["ops"]}
    grp_ids = {x["id"] for x in ind["groups"]}
    buf_ids = {b["id"] for b in ind["buffers"]}
    for o in ind["ops"]:
        if o["group"] not in grp_ids:
            err(f"{o['id']}: group missing")
        for a in o["origins"]:
            if a not in aten_ids:
                err(f"{o['id']}: origin {a} missing")
        for b in o["outputs"]:
            if b not in buf_ids:
                err(f"{o['id']}: output {b} missing")
        for a in o.get("computes", []):
            if a not in aten_ids:
                err(f"{o['id']}: computes {a}, which is not in the ATen graph")
    covered = {a for o in ind["ops"] for a in o["origins"]}
    compute = {
        n["id"]
        for n in g["aten"]["nodes"]
        if n["op"] == "call_function" and n["target"] not in ("_operator.getitem", "getitem")
    }
    for a in sorted(compute - covered):
        err(f"{a}: not an origin of any Inductor op")
    _check_lines(err, "inductor", ind["text"], ind["lines"], op_ids | grp_ids)


def _check_kernels(err: Report, g: dict[str, Any]) -> None:
    ks, ind = g["kernels"], g["inductor"]
    grp_ids = {x["id"] for x in ind["groups"]}
    code_lines = ks["code"].splitlines()
    in_kernel: dict[str, str] = {}
    for k in ks["kernels"]:
        for gid in k["groups"]:
            if gid not in grp_ids:
                err(f"{k['id']}: group {gid} missing")
            if gid in in_kernel:
                err(f"{gid} is in two kernels")
            in_kernel[gid] = k["id"]
        if not k["call_lines"]:
            err(f"{k['id']}: never called")
        needle = k["name"].split(".")[-1]
        for ln in k["call_lines"]:
            if not 1 <= ln <= len(code_lines) or needle not in code_lines[ln - 1]:
                err(f"{k['id']}: call line {ln} does not mention {needle}")
        if k["kind"] != "extern":
            n_src = len(k["source"].splitlines())
            for ln, owners in k["source_lines"].items():
                if not 1 <= int(ln) <= n_src:
                    err(f"{k['id']}: source line {ln} out of range")
                for o in owners:
                    if o not in k["ops"]:
                        err(f"{k['id']}: line {ln} owner {o} not in kernel")
    for gid in sorted(grp_ids - set(in_kernel)):
        err(f"{gid}: not in any kernel")
    ids = {k["id"] for k in ks["kernels"]} | {b["id"] for b in ind["buffers"]}
    _check_lines(err, "kernels", ks["code"], ks["lines"], ids)


def _check_machine(err: Report, g: dict[str, Any]) -> None:
    kernels = {k["id"]: k for k in g["kernels"]["kernels"]}
    for m in g.get("machine", {}).get("kernels", []):
        k = kernels.get(m["kernel"])
        if k is None:
            err(f"machine entry for unknown kernel {m['kernel']}")
            continue
        if m.get("status") not in ("ok", "partial"):
            continue
        if m.get("kind") in ("triton", "cuda"):
            _check_gpu_stages(err, m, k)
            continue
        if not m["functions"] or m["totals"]["kernel_functions"] == 0:
            err(f"{m['kernel']}: no kernel functions found in the binary")
        n_src = len(k["source"].splitlines())
        rows = [r for fn in m["asm"] for r in fn["rows"]]
        for r in rows:
            if r["line"] is not None and not 1 <= r["line"] <= n_src:
                err(f"{m['kernel']}: instruction at {r['a']} has line {r['line']} out of range")
        if len(rows) != sum(f["instructions"] for f in m["functions"]):
            err(f"{m['kernel']}: asm rows and function counts differ")
        if sum(m["by_line"].values()) != m["totals"]["attributed_to_kernel_lines"]:
            err(f"{m['kernel']}: by_line does not add up")
        check = m.get("rebuild_check")
        if check and not m["attribution"].startswith("none") and not check["matches_loaded_library"]:
            err(f"{m['kernel']}: attribution uses a rebuild that does not match the loaded library")
        if check and check["functions_compared"] == 0 and check["matches_loaded_library"]:
            err(f"{m['kernel']}: rebuild check compared no functions but reports a match")


def _check_gpu_stages(err: Report, m: dict[str, Any], kernel: dict[str, Any]) -> None:
    """Every attributed line of every stage points inside the source it names."""
    source = m["source"]["text"] if m["kind"] == "cuda" else kernel["source"]
    n_src = len(source.splitlines())
    ok = [s for s in m["stages"].values() if s.get("status") == "ok"]
    if not ok:
        err(f"{m['kernel']}: no stage was read")
    for name, s in m["stages"].items():
        if s.get("status") != "ok":
            continue
        n_text = len(s["text"].splitlines())
        for ln, src_line in s["lines"].items():
            if not 1 <= int(ln) <= n_text:
                err(f"{m['kernel']} {name}: line {ln} beyond the stage's {n_text} lines")
            if not 1 <= src_line <= n_src:
                err(f"{m['kernel']} {name}: line {ln} attributed to source line {src_line} of {n_src}")
        if sum(s["by_line"].values()) != s["attributed"] or s["attributed"] > s["count"]:
            err(f"{m['kernel']} {name}: counts do not add up")


def validate(trace: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    err = errors.append
    if trace.get("schema") != "ml-compiler-map-trace":
        err("schema is not ml-compiler-map-trace")
    py = trace.get("python") or {"values": [], "files": []}
    _check_python(err, py)
    py_ids = {v["id"] for v in py["values"]}
    for gi, g in enumerate(trace.get("graphs", [])):
        missing = [level for level in ("fx", "aten", "inductor", "kernels") if level not in g]
        if missing:
            err(f"graph {gi}: missing levels {', '.join(missing)} (see meta.warnings for why)")
        if "fx" not in g:
            continue
        fx_ids = {n["id"] for n in g["fx"]["nodes"]}
        if gi == 0:
            for v in py["values"]:
                for fid in v["fx"]:
                    if fid not in fx_ids:
                        err(f"{v['id']}: fx node {fid} missing")
        _check_lines(err, "fx", g["fx"]["code"], g["fx"]["lines"], fx_ids | py_ids)
        if "aten" not in g:
            continue
        aten_ids = _check_aten(err, g, fx_ids, py_ids)
        if "inductor" not in g:
            continue
        _check_inductor(err, g, aten_ids)
        if "kernels" not in g:
            continue
        _check_kernels(err, g)
        _check_machine(err, g)
        check = g.get("provenance_check", {})
        if check.get("status") == "differ":
            err(f"graph {gi}: links differ from Inductor's provenance mapping: {check}")
    return errors
