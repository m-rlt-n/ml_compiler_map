"""Cross-check our links against Inductor's own provenance mapping.

Inductor can record which ATen nodes came from each FX node, and which ATen
nodes each kernel computes (provenance tracking). The capture turns it on and
compares it with the links our hooks recorded. Agreement is an independent
check that the links are right; any difference is reported and fails
validation.
"""

from typing import Any


def computes(op: dict[str, Any]) -> list[str]:
    """ATen nodes an Inductor op computes. A library call computes exactly its
    origin_node when Inductor knows it; its other origins only fed its inputs.
    A generated op computes all its origins, which it inlined."""
    if op["is_extern"] and op.get("origin_node"):
        return [op["origin_node"]]
    return op["origins"]


def _differences(ours: dict[str, set[str]], theirs: dict[str, set[str]]) -> list[dict[str, Any]]:
    return [
        {
            "key": k,
            "only_ours": sorted(ours.get(k, set()) - theirs.get(k, set())),
            "only_inductor": sorted(theirs.get(k, set()) - ours.get(k, set())),
        }
        for k in sorted(set(ours) | set(theirs))
        if ours.get(k, set()) != theirs.get(k, set())
    ]


def cross_check(graph: dict[str, Any], mapping: dict[str, Any] | None) -> dict[str, Any]:
    if not mapping or "preToPost" not in mapping:
        return {"status": "not available: Inductor recorded no provenance mapping"}

    fx_ours: dict[str, set[str]] = {}
    for n in graph["aten"]["nodes"]:
        if n["op"] == "call_function":
            for fx in n.get("from_fx", []):
                fx_ours.setdefault(fx.removeprefix("fx:"), set()).add(n["name"])
    fx_theirs = {k: set(v) for k, v in mapping["preToPost"].items()}

    ops = {o["id"]: o for o in graph["inductor"]["ops"]}
    code_to_post = {k: set(v) for key, part in mapping.items() if key.endswith("CodeToPost") for k, v in part.items()}
    k_ours, k_theirs, unmatched = {}, {}, []
    for k in graph["kernels"]["kernels"]:
        handle = k.get("provenance_handle")
        if handle is None or handle not in code_to_post:
            unmatched.append(k["id"])
            continue
        k_ours[handle] = {a.removeprefix("aten:") for o in k["ops"] for a in computes(ops[o])}
        k_theirs[handle] = code_to_post[handle]

    fx_diff, k_diff = _differences(fx_ours, fx_theirs), _differences(k_ours, k_theirs)
    agree = not fx_diff and not k_diff and not unmatched
    return {
        "status": "agree" if agree else "differ",
        "fx_to_aten": {"compared": len(set(fx_ours) | set(fx_theirs)), "differences": fx_diff},
        "kernel_to_aten": {"compared": len(k_ours), "differences": k_diff, "kernels_without_handle": unmatched},
    }
