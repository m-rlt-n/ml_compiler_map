"""Read Inductor's generated wrapper module (output_code.py) with the Python
parser: kernel definitions, the calls in call(), buffer allocations, reuses
and frees. Line numbers come straight from the parse."""

import ast
import re

import attrs

ALLOC_FUNCS = {"empty_strided_cpu", "empty_strided_cuda", "empty_strided", "empty_strided_xpu", "empty_strided_mps"}
COMPILE_METHODS = {"cpp_pybinding", "cpp", "triton", "cuda", "rocm", "halide", "mps"}
PROVENANCE_RE = re.compile(
    r"#\s*Topologically Sorted Source Nodes:\s*\[(?P<src>[^\]]*)\],\s*Original ATen:\s*\[(?P<aten>[^\]]*)\]"
)
STREAM_RE = re.compile(r"^\s*\w+\s*=\s*get_raw_stream\(")
HANDLE_RE = re.compile(r"#\s*\[Provenance debug handles\]\s*(?P<handle>\S+:\d+)")
STRUCTURAL_RE = re.compile(r"^[\s{}();]*$")  # braces belong to whichever node opened the loop
ENTRY_RE = re.compile(r'extern\s+"C"[^(]*?\b(?P<name>\w+)\s*\(|^def (?P<pyname>\w+)\(', re.M)


@attrs.frozen
class KernelDef:
    name: str
    method: str
    lines: tuple[int, int]
    source: str | None
    source_first_line: int | None

    @property
    def entry_function(self) -> str | None:
        """The function the kernel source defines: the extern "C" function of a
        C++ kernel (Inductor names it `kernel`), or the def of a Triton kernel."""
        m = ENTRY_RE.search(self.source or "")
        return (m["name"] or m["pyname"]) if m else None


@attrs.frozen
class Comment:
    """Inductor's comments right above a call in call()."""

    line: int  # first line of the comment block
    end_line: int
    text: str
    source_nodes: tuple[str, ...]
    original_aten: tuple[str, ...]
    provenance_handle: str | None  # "kernel_name:N" when provenance tracking is on


@attrs.frozen
class Event:
    """One statement in call(): a kernel call, a library call, or a buffer event."""

    kind: str  # kernel_call | extern_call | alloc | reuse | free | return
    lines: tuple[int, int]
    kernel: str | None = None
    function: str | None = None
    out: str | None = None
    buffer: str | None = None
    source_buffer: str | None = None
    buffers: tuple[str, ...] = ()
    comment: Comment | None = None


@attrs.frozen
class OutputCode:
    defs: dict[str, KernelDef]
    events: tuple[Event, ...]


def _dotted(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _dotted(func.value)
        return f"{base}.{func.attr}" if base else func.attr
    return None


def _keyword_name(call: ast.Call, name: str) -> str | None:
    for k in call.keywords:
        if k.arg == name and isinstance(k.value, ast.Name):
            return k.value.id
    return None


def _kernel_def(stmt: ast.stmt) -> KernelDef | None:
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr in COMPILE_METHODS
    ):
        return None
    args = stmt.value.args
    # the kernel source is the multi-line string argument (Triton's first argument is the kernel's name)
    strings = [(a, a.value) for a in args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    source_arg, source = max(strings, key=lambda pair: pair[1].count("\n"), default=(None, None))
    return KernelDef(
        name=stmt.targets[0].id,
        method=stmt.value.func.attr,
        lines=(stmt.lineno, stmt.end_lineno or stmt.lineno),
        source=source,
        source_first_line=source_arg.lineno if source_arg else None,
    )


def _comment_above(lines: list[str], lineno: int) -> Comment | None:
    """The contiguous block of comment lines directly above a statement (1-based
    line numbers). On GPU, Inductor fetches the stream between its comments and
    the launch (raw_stream0 = get_raw_stream(0)); that line is stepped over."""
    while lineno > 1 and STREAM_RE.match(lines[lineno - 2]):
        lineno -= 1
    start = lineno
    while start > 1 and lines[start - 2].strip().startswith("#"):
        start -= 1
    if start == lineno:
        return None
    block = lines[start - 1 : lineno - 1]
    prov = next((m for line in block if (m := PROVENANCE_RE.search(line))), None)
    handle = next((m["handle"] for line in block if (m := HANDLE_RE.search(line))), None)
    if prov is None and handle is None:
        return None
    return Comment(
        line=start,
        end_line=lineno - 1,
        text="\n".join(line.strip() for line in block),
        source_nodes=tuple(x.strip() for x in prov["src"].split(",") if x.strip()) if prov else (),
        original_aten=tuple(x.strip() for x in prov["aten"].split(",") if x.strip()) if prov else (),
        provenance_handle=handle,
    )


def _event(stmt: ast.stmt, defs: dict[str, KernelDef], comment: Comment | None) -> Event | None:
    lines = (stmt.lineno, stmt.end_lineno or stmt.lineno)
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        name = _dotted(stmt.value.func) or ""
        if name in defs:
            return Event(kind="kernel_call", lines=lines, comment=comment, kernel=name)
        if name.endswith(".run") and name.removesuffix(".run") in defs:  # Triton: kernel.run(...)
            return Event(kind="kernel_call", lines=lines, comment=comment, kernel=name.removesuffix(".run"))
        if name.startswith(("extern_kernels.", "torch.ops.")):
            out = _keyword_name(stmt.value, "out")
            return Event(kind="extern_call", lines=lines, comment=comment, function=name, out=out)
        return None
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        target, value = stmt.targets[0].id, stmt.value
        if isinstance(value, ast.Call):
            name = _dotted(value.func) or ""
            if name in ALLOC_FUNCS:
                return Event(kind="alloc", lines=lines, comment=comment, buffer=target)
            if name.startswith(("extern_kernels.", "torch.ops.")):
                return Event(kind="extern_call", lines=lines, comment=comment, function=name, out=target)
        if isinstance(value, ast.Name):
            return Event(kind="reuse", lines=lines, comment=comment, buffer=target, source_buffer=value.id)
        return None
    if isinstance(stmt, ast.Delete):
        names = tuple(t.id for t in stmt.targets if isinstance(t, ast.Name))
        return Event(kind="free", lines=lines, comment=comment, buffers=names) if names else None
    if isinstance(stmt, ast.Return):
        return Event(kind="return", lines=lines, comment=comment)
    return None


def _jit_def(stmt: ast.stmt, lines: list[str]) -> KernelDef | None:
    """A Triton kernel written directly into the wrapper (torch 2.16 on GPU):
    a module-level def decorated with @triton.jit, under Inductor's heuristics
    decorator. Its source is the text from the first decorator to the end."""
    if not isinstance(stmt, ast.FunctionDef) or not any(
        (_dotted(d.func) if isinstance(d, ast.Call) else _dotted(d)) == "triton.jit" for d in stmt.decorator_list
    ):
        return None
    start, end = stmt.decorator_list[0].lineno, stmt.end_lineno or stmt.lineno
    return KernelDef(
        name=stmt.name,
        method="triton.jit",
        lines=(start, end),
        source="\n".join(lines[start - 1 : end]) + "\n",
        source_first_line=start,
    )


def parse_output_code(code: str) -> OutputCode:
    tree = ast.parse(code)
    lines = code.splitlines()
    defs = {d.name: d for stmt in tree.body if (d := _kernel_def(stmt) or _jit_def(stmt, lines))}
    events = []
    for fn in ast.walk(tree):
        if not (isinstance(fn, ast.FunctionDef) and fn.name == "call"):
            continue
        for stmt in ast.walk(fn):
            if isinstance(stmt, ast.stmt) and (event := _event(stmt, defs, _comment_above(lines, stmt.lineno))):
                events.append(event)
    return OutputCode(defs=defs, events=tuple(sorted(events, key=lambda e: e.lines[0])))


def source_line_owners(source: str, emitted: dict[str, list[str]], allowed: set[str]) -> dict[str, list[str]]:
    """Kernel source line (1-based, within the source string) -> scheduler
    nodes whose code generation wrote that exact line."""
    out: dict[str, list[str]] = {}
    for i, line in enumerate(source.splitlines(), 1):
        if STRUCTURAL_RE.match(line):
            continue
        owners = sorted(o for o in emitted.get(line.strip(), ()) if o in allowed)
        if owners:
            out[str(i)] = owners
    return out
