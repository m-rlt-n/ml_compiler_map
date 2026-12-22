"""Read Inductor's post-fusion scheduler state into plain data.

Called from inside Scheduler.codegen, before code is generated, so the node
list is exactly the one Inductor is about to turn into kernels.
"""

from typing import Any


def dim(x: Any) -> int | str:
    """A size or stride entry: an int when concrete, its text when symbolic."""
    return int(x) if getattr(x, "is_number", True) and str(x).lstrip("-").isdigit() else str(x)


def _call(obj: Any, method: str) -> bool:
    fn = getattr(obj, method, None)
    return bool(fn()) if callable(fn) else False


def layout_info(layout: Any) -> dict[str, Any]:
    size = getattr(layout, "size", None)
    if size is None:
        return {"layout": type(layout).__name__}
    stride = getattr(layout, "stride", None)
    dtype = getattr(layout, "dtype", None)
    return {
        "layout": type(layout).__name__,
        "shape": [dim(s) for s in size],
        "stride": [dim(s) for s in stride] if stride is not None else None,
        "dtype": str(dtype).removeprefix("torch.") if dtype is not None else None,
    }


def _buffer(sbuf: Any) -> dict[str, Any]:
    node = getattr(sbuf, "node", sbuf)
    return {"name": sbuf.get_name(), "ir": type(node).__name__, **layout_info(node.get_layout())}


def _operation(s: Any) -> dict[str, Any]:
    node = getattr(s, "node", None)
    info: dict[str, Any] = {
        "name": s.get_name(),
        "type": type(s).__name__,
        "ir": type(node).__name__ if node is not None else None,
        "outputs": [_buffer(b) for b in s.get_outputs()],
        "origins": sorted({o.name for o in getattr(node, "origins", None) or ()}),
        # the ATen node whose output this op's buffer equals exactly, when Inductor knows it
        "origin_node": getattr(getattr(node, "origin_node", None), "name", None),
        "is_reduction": _call(s, "is_reduction"),
        "is_extern": _call(s, "is_extern"),
        "is_template": _call(s, "is_template"),
    }
    kernel = getattr(node, "python_kernel_name", None)
    if kernel:
        info["extern_kernel"] = str(kernel)
    group = getattr(s, "group", None)
    if group is not None and len(group) == 2:
        # CPU: ((sizes...), (reduction sizes...)); GPU: (numel, reduction numel)
        info["iteration"] = [
            [dim(d) for d in part] if isinstance(part, tuple | list) else dim(part) for part in group[1]
        ]
    return info


def _debug_str(sn: Any) -> str:
    try:
        return sn.debug_str()
    except Exception as e:  # one node's text failing must not drop the whole snapshot
        return f"(debug_str failed: {type(e).__name__}: {e})"


def snapshot_scheduler(scheduler: Any) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "name": sn.get_name(),
                "type": type(sn).__name__,
                "is_extern": _call(sn, "is_extern"),
                "is_reduction": _call(sn, "is_reduction"),
                "operations": [_operation(s) for s in sn.get_nodes()],
                "debug_str": _debug_str(sn),
            }
            for sn in scheduler.nodes
        ]
    }
