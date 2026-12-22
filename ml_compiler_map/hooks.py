"""Hooks that record what torch.compile does, while it does it.

Every hook wraps a real Inductor function, records its inputs or outputs, and
calls the original. Nothing here changes what gets compiled.

torch internals drift between versions. Each hook is installed on its own; if
its hook point is missing, the hook is skipped and the reason is recorded, so
a missing hook shows up in the trace as missing data, never as invented data.
Hook points were read from torch 2.16.

This module holds the project's one standing broad `except`: a hook must never
break compilation, so a failure inside a hook is recorded and compilation
continues.
"""

import contextlib
import functools
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import attrs


@attrs.define
class Recording:
    """Raw facts collected during one capture, appended to by the hooks."""

    dynamo_graphs: list[Any] = attrs.field(factory=list)  # torch.fx.GraphModule handed to the backend
    lowerings: list[dict[str, Any]] = attrs.field(factory=list)  # one per Inductor GraphLowering
    output_code_paths: list[str] = attrs.field(factory=list)  # modules Inductor loaded
    modules: dict[str, Any] = attrs.field(factory=dict)  # path -> the loaded module object
    loaded_libraries: list[str] = attrs.field(factory=list)  # compiled kernel libraries
    compile_commands: list[str] = attrs.field(factory=list)  # exact compiler command lines
    kernels: list[dict[str, Any]] = attrs.field(factory=list)  # define_kernel calls, in order
    provenance: list[dict[str, Any]] = attrs.field(factory=list)  # Inductor's own mapping, one per lowering
    triton_compiles: list[dict[str, Any]] = attrs.field(factory=list)  # every Triton compile, from its listener
    warnings: list[str] = attrs.field(factory=list)
    hooks: dict[str, str] = attrs.field(factory=dict)  # hook name -> "installed" | why it was skipped
    node_stack: list[str] = attrs.field(factory=list)  # scheduler nodes being generated right now
    emitted: dict[str, set[str]] = attrs.field(factory=dict)  # stripped line -> nodes that wrote it

    def skip(self, name: str, error: BaseException) -> None:
        self.hooks[name] = f"skipped: {type(error).__name__}: {error}"
        self.warnings.append(f"hook {name} not installed ({error}); that part of the trace will be missing")


def plain(value: Any) -> Any:
    """A JSON-ready copy of a value from a library's metadata. Triton's
    GPUTarget(backend='cuda', arch=75, warp_size=32) becomes a dict of its fields;
    anything else unknown becomes its text."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [plain(v) for v in value]
    if hasattr(value, "__dict__"):
        return {k: plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)


def _line_text(line: Any) -> str | None:
    if isinstance(line, str):
        return line
    inner = getattr(line, "line", None)  # DeferredLine and friends
    return inner if isinstance(inner, str) else None


@attrs.define
class _Patcher:
    """Installs replacements on classes or modules and restores them."""

    rec: Recording
    undo: list[Callable[[], None]] = attrs.field(factory=list)

    def patch(self, name: str, owner: Any, attr: str, make: Callable[[Callable[..., Any]], Callable[..., Any]]) -> None:
        original = owner.__dict__.get(attr) if hasattr(owner, "__dict__") else None
        if original is None:
            original = getattr(owner, attr)
        raw = original.__func__ if isinstance(original, classmethod | staticmethod) else original
        replacement: Any = make(raw)
        if isinstance(original, classmethod):
            replacement = classmethod(replacement)
        elif isinstance(original, staticmethod):
            replacement = staticmethod(replacement)
        setattr(owner, attr, replacement)
        self.undo.append(lambda: setattr(owner, attr, original))
        self.rec.hooks[name] = "installed"

    def guarded(self, name: str, install: Callable[["_Patcher", str], None]) -> None:
        try:
            install(self, name)
        except Exception as e:  # a hook point missing in this torch version
            self.rec.skip(name, e)

    def restore(self) -> None:
        for fn in reversed(self.undo):
            fn()


def _scheduler_hook(p: _Patcher, name: str) -> None:
    """The post-fusion node list, the post-grad ATen graph, removed buffers."""
    from torch._inductor import scheduler as sched
    from torch._inductor.virtualized import V

    from ml_compiler_map.inductor import snapshot_scheduler

    rec = p.rec

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def codegen(self: Any, *args: Any, **kwargs: Any) -> Any:
            entry: dict[str, Any] = {"graph_module": V.graph.module, "scheduler": None, "error": None}
            try:
                entry["scheduler"] = snapshot_scheduler(self)
            except Exception as e:  # never break compilation; record what failed
                entry["error"] = f"{type(e).__name__}: {e}"
            rec.lowerings.append(entry)
            result = orig(self, *args, **kwargs)
            entry["removed_buffers"] = sorted(V.graph.removed_buffers)
            return result

        return codegen

    p.patch(name, sched.Scheduler, "codegen", make)


def _current_node_hook(p: _Patcher, name: str) -> None:
    """Which scheduler node is being generated right now."""
    from torch._inductor.codegen import common

    stack = p.rec.node_stack

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @contextlib.contextmanager
        def set_current_node(self: Any, node: Any) -> Generator[None, None, None]:
            stack.append(node.get_name())
            try:
                with orig(self, node):
                    yield
            finally:
                stack.pop()

        return set_current_node

    p.patch(name, common.Kernel, "set_current_node", make)


def _writeline_hook(p: _Patcher, name: str) -> None:
    """Every line written while a node is current is credited to that node."""
    from torch._inductor.utils import IndentedBuffer

    rec = p.rec

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def writeline(self: Any, line: Any) -> Any:
            if rec.node_stack:
                text = _line_text(line)
                if text is not None and text.strip():
                    rec.emitted.setdefault(text.strip(), set()).add(rec.node_stack[-1])
            return orig(self, line)

        return writeline

    p.patch(name, IndentedBuffer, "writeline", make)


def _cpp_define_kernel_hook(p: _Patcher, name: str) -> None:
    """Kernel name, the scheduler nodes in it, and the lines each node wrote."""
    from torch._inductor.codegen import cpp

    rec = p.rec

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def define_kernel(self: Any, src_code: str, nodes: list[Any], *args: Any, **kwargs: Any) -> Any:
            kernel_name = orig(self, src_code, nodes, *args, **kwargs)
            rec.kernels.append(
                {
                    "backend": "cpp",
                    "name": kernel_name,
                    "nodes": [n.get_name() for n in nodes],
                    "emitted": {line: sorted(owners) for line, owners in rec.emitted.items()},
                }
            )
            rec.emitted = {}
            return kernel_name

        return define_kernel

    p.patch(name, cpp.CppScheduling, "define_kernel", make)


def _triton_define_kernel_hook(p: _Patcher, name: str) -> None:
    """Triton kernels: name, the scheduler nodes in it, the lines each node wrote."""
    from torch._inductor.codegen.triton import TritonScheduling

    rec = p.rec

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def define_kernel(self: Any, src_code: str, node_schedule: Any, *args: Any, **kwargs: Any) -> Any:
            kernel_name = orig(self, src_code, node_schedule, *args, **kwargs)
            rec.kernels.append(
                {
                    "backend": "triton",
                    "name": kernel_name,
                    # node_schedule also holds reduction markers, which have no name
                    "nodes": [n.get_name() for n in node_schedule if hasattr(n, "get_name")],
                    "emitted": {line: sorted(owners) for line, owners in rec.emitted.items()},
                }
            )
            rec.emitted = {}
            return kernel_name

        return define_kernel

    p.patch(name, TritonScheduling, "define_kernel", make)


def _triton_listener_hook(p: _Patcher, name: str) -> None:
    """Every Triton compile: its hash and the files of each stage (Triton's own listener)."""
    try:
        from triton import knobs
    except ImportError:  # no Triton here (macOS): nothing to record, and nothing missing
        p.rec.hooks[name] = "not applicable: Triton is not installed"
        return

    compiles = p.rec.triton_compiles
    previous = knobs.compilation.listener

    def listener(*, src: Any, metadata: dict[str, Any], metadata_group: dict[str, str], **kwargs: Any) -> None:
        compiles.append(
            {
                "name": metadata.get("name"),
                "hash": metadata.get("hash"),
                "files": {Path(f).suffix.lstrip("."): str(path) for f, path in metadata_group.items()},
                "metadata": {
                    k: plain(metadata.get(k)) for k in ("num_warps", "num_stages", "num_ctas", "shared", "target")
                },
                "cache_hit": kwargs.get("cache_hit"),
            }
        )
        if previous is not None:
            previous(src=src, metadata=metadata, metadata_group=metadata_group, **kwargs)

    knobs.compilation.listener = listener
    p.undo.append(lambda: setattr(knobs.compilation, "listener", previous))
    p.rec.hooks[name] = "installed"


def _output_code_hook(p: _Patcher, name: str) -> None:
    """The generated wrapper module (output_code.py) as Inductor loads it."""
    from torch._inductor.codecache import PyCodeCache

    paths, modules = p.rec.output_code_paths, p.rec.modules

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def load_by_key_path(cls: Any, key: str, path: str, *args: Any, **kwargs: Any) -> Any:
            paths.append(path)
            module = orig(cls, key, path, *args, **kwargs)
            modules[path] = module
            return module

        return load_by_key_path

    p.patch(name, PyCodeCache, "load_by_key_path", make)


def _library_hook(p: _Patcher, name: str) -> None:
    """Compiled kernel libraries as Inductor loads them."""
    from torch._inductor.codecache import CppPythonBindingsCodeCache

    libs = p.rec.loaded_libraries

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _load_library_inner(cls: Any, path: str, key: str) -> Any:
            libs.append(path)
            return orig(cls, path, key)

        return _load_library_inner

    p.patch(name, CppPythonBindingsCodeCache, "_load_library_inner", make)


def _compile_command_hook(p: _Patcher, name: str) -> None:
    """The exact compiler command lines Inductor runs."""
    from torch._inductor import cpp_builder

    commands = p.rec.compile_commands

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _run_compile_cmd(cmd_line: str, cwd: str, *args: Any, **kwargs: Any) -> Any:
            commands.append(cmd_line)
            return orig(cmd_line, cwd, *args, **kwargs)

        return _run_compile_cmd

    p.patch(name, cpp_builder, "_run_compile_cmd", make)


def _provenance_hook(p: _Patcher, name: str) -> None:
    """Inductor's own provenance mapping (FX <-> ATen <-> kernel), as it dumps it."""
    from torch._inductor import debug

    maps = p.rec.provenance

    def make(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def dump_inductor_provenance_info(*args: Any, **kwargs: Any) -> Any:
            result = orig(*args, **kwargs)
            maps.append(result)
            return result

        return dump_inductor_provenance_info

    p.patch(name, debug, "dump_inductor_provenance_info", make)


HOOKS: dict[str, Callable[[_Patcher, str], None]] = {
    "Scheduler.codegen": _scheduler_hook,
    "Kernel.set_current_node": _current_node_hook,
    "IndentedBuffer.writeline": _writeline_hook,
    "CppScheduling.define_kernel": _cpp_define_kernel_hook,
    "TritonScheduling.define_kernel": _triton_define_kernel_hook,
    "triton.knobs.compilation.listener": _triton_listener_hook,
    "PyCodeCache.load_by_key_path": _output_code_hook,
    "CppPythonBindingsCodeCache._load_library_inner": _library_hook,
    "cpp_builder._run_compile_cmd": _compile_command_hook,
    "debug.dump_inductor_provenance_info": _provenance_hook,
}


@contextlib.contextmanager
def recording(rec: Recording) -> Generator[Recording, None, None]:
    """Install every hook for the duration of the block, then restore."""
    patcher = _Patcher(rec)
    for name, install in HOOKS.items():
        patcher.guarded(name, install)
    try:
        yield rec
    finally:
        patcher.restore()
