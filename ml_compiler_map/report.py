"""A plain-text summary of a trace, one line per level."""

from typing import Any


def _gpu_lines(m: dict[str, Any]) -> list[str]:
    head = f"  machine   {m['kernel']} ({m['kind']}"
    if c := m.get("compile"):
        head += f", {c.get('num_warps')} warps, {c.get('shared')} B shared; {c['chosen']}"
    if "registers_per_thread" in m:
        head += f", {m['registers_per_thread']} registers/thread"
    out = [head + ")"]
    for name, s in m["stages"].items():
        if s.get("status") != "ok":
            out.append(f"            {name:<6} {s.get('status')}")
            continue
        out.append(
            f"            {name:<6} {s['count']:>5} {s['unit']}, {s['attributed']} attributed to "
            f"{len(s['by_line'])} source lines"
        )
    if m.get("not_saved"):
        out.append(f"            not shown: {m['not_saved']}")
    return out


def _machine_lines(g: dict[str, Any]) -> list[str]:
    out = []
    for m in g.get("machine", {}).get("kernels", []):
        if m.get("kind") in ("triton", "cuda") and m.get("status") in ("ok", "partial"):
            out += _gpu_lines(m)
            continue
        if m.get("status") != "ok":
            out.append(f"  machine   {m['kernel']}: {m.get('status')}")
            continue
        t = m["totals"]
        out.append(
            f"  machine   {m['kernel']}: {t['kernel_functions']} instructions in kernel functions, "
            f"{t['helper_functions']} in helpers ({m['format']}, {m['symbolizer']})"
        )
        out.append(
            f"            {t['attributed_to_kernel_lines']} attributed to {len(m['by_line'])} kernel lines; "
            f"attribution: {m['attribution']}"
        )
        for f in m["functions"]:
            how = f" (found by {f['identified_by']})" if "identified_by" in f else ""
            out.append(f"            {f['role']:<7}{f['instructions']:>6}  {f['name'][:70]}{how}")
        if calls := m.get("external_calls"):
            more = f" … and {len(calls) - 8} more in the trace" if len(calls) > 8 else ""
            out.append(f"            calls out to {len(calls)} functions: {', '.join(calls[:8])}{more}")
    return out


def summary(trace: dict[str, Any]) -> str:
    m = trace["meta"]
    if m.get("device") == "cuda":
        device = (
            f"{m['gpu']} (sm {m['compute_capability']}, {m['sm_count']} SMs) · CUDA {m['cuda']} · Triton {m['triton']}"
        )
    else:
        device = f"{m['machine']} · {m.get('cpu_capability')} · BLAS {m.get('blas')}"
    out = [
        f"torch {m['torch']} · python {m['python']} · {device}",
        *([f"compiler: {m['compiler']}"] if m.get("compiler") else []),
        f"compiled vs eager, max abs diff: {m.get('max_abs_diff_vs_eager')}",
    ]
    py = trace.get("python") or {"values": []}
    out.append(f"python    {len(py['values'])} values")
    out += [f"            {v['file']}:{v['line']:<4} {v['code']}" for v in py["values"]]
    for gi, g in enumerate(trace["graphs"]):
        out.append(f"graph {gi}")
        out.append(f"  fx        {sum(n['op'].startswith('call') for n in g['fx']['nodes'])} nodes")
        if "aten" in g:
            out.append(f"  aten      {sum(n['op'] == 'call_function' for n in g['aten']['nodes'])} nodes")
        if "inductor" in g:
            ind = g["inductor"]
            in_memory = sum(b["storage"] == "allocated" or b["storage"].startswith("reuses") for b in ind["buffers"])
            out.append(
                f"  inductor  {len(ind['ops'])} ops in {len(ind['groups'])} groups · "
                f"{in_memory} buffers in memory · {len(ind['buffers']) - in_memory} not allocated"
            )
        for k in g.get("kernels", {}).get("kernels", []):
            extra = f" · {len(k['source_lines'])} source lines linked to ops" if k["kind"] != "extern" else ""
            out.append(f"  kernel    {k['kind']:<7}{k['name']}  ({', '.join(k['ops'])}){extra}")
            if names := k.get("launched"):
                by = f" (by {k['launched_by']})" if "launched_by" in k else ""
                out.append(f"            launched{by}: {', '.join(n[:70] for n in names)}")
            elif note := k.get("launch_note"):
                out.append(f"            launched: {note}")
        out += _machine_lines(g)
        if check := g.get("provenance_check"):
            if check["status"] == "agree":
                n_fx, n_k = check["fx_to_aten"]["compared"], check["kernel_to_aten"]["compared"]
                out.append(f"  provenance links agree with Inductor's own mapping ({n_fx} FX nodes, {n_k} kernels)")
            else:
                out.append(f"  provenance {check['status']}")
    if m.get("warnings"):
        out.append("warnings:")
        out += [f"  - {w}" for w in m["warnings"]]
    return "\n".join(out)
