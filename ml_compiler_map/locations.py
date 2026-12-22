"""Source locations in each stage of a GPU kernel, resolved through inlining.

Every stage records where each operation or instruction came from, as a
chain of inlined frames (innermost first). We keep the outermost frame in the
kernel's own source file, so code inlined from a library (tl.sum's body in
triton/language/standard.py, libdevice's erf) is credited to the kernel line
that called it, as on CPU.

  TTIR, TTGIR  MLIR locations: loc("file":line:col), callsite(callee at caller)
  LLVM IR      !DILocation(line, scope, inlinedAt)
  PTX          .loc file line col [, inlined_at file line col]: one level per
               line; the caller's own chain is taken from the nearest preceding
               .loc of the caller's location
  SASS         nvdisasm -gi: '//## File "a", line n inlined at "b", line m'
"""

import re
from collections.abc import Iterator
from pathlib import Path

import attrs


@attrs.frozen
class Frame:
    file: str
    line: int


Chain = tuple[Frame, ...]  # innermost first


def kernel_line(chain: Chain, kernel_file: str) -> int | None:
    """Line in the kernel's own file of the outermost frame there, if any.
    Line 0 marks code the compiler generated with no source line."""
    for frame in reversed(chain):
        if _same_file(frame.file, kernel_file):
            return frame.line or None
    return None


def _same_file(a: str, b: str) -> bool:
    return a == b or (Path(a).name == Path(b).name and (not a.startswith("/") or not b.startswith("/")))


# ---------------------------------------------------------------- MLIR (TTIR, TTGIR)

MLIR_DEF_RE = re.compile(r"^#(loc\d*) = loc\((.*)\)\s*$")
MLIR_OP_RE = re.compile(r"^\s+(?:%[^=]+=\s*)?\"?(?P<op>[a-z_]+\.[a-z_.]+)")
NOT_COUNTED_OPS = {"tt.func", "builtin.module"}


def _split_top(s: str, sep: str) -> list[str]:
    """Split on sep where not inside parentheses, brackets or quotes."""
    parts, depth, quoted, start = [], 0, False, 0
    i = 0
    while i < len(s):
        c = s[i]
        if c == '"':
            quoted = not quoted
        elif not quoted:
            if c in "([<":
                depth += 1
            elif c in ")]>":
                depth -= 1
            elif depth == 0 and s.startswith(sep, i):
                parts.append(s[start:i])
                start = i + len(sep)
                i += len(sep)
                continue
        i += 1
    parts.append(s[start:])
    return [p.strip() for p in parts]


def _mlir_chain(expr: str, defs: dict[str, str], seen: frozenset[str] = frozenset()) -> Chain:
    expr = expr.strip()
    if expr.startswith("#loc"):
        name = expr[1:]
        return () if name in seen or name not in defs else _mlir_chain(defs[name], defs, seen | {name})
    if m := re.fullmatch(r'"([^"]*)":(\d+):\d+(?:\s+to\s+.*)?', expr):
        return (Frame(m.group(1), int(m.group(2))),)
    if expr.startswith("callsite(") and expr.endswith(")"):
        callee, caller = _split_top(expr[len("callsite(") : -1], " at ")
        return _mlir_chain(callee, defs, seen) + _mlir_chain(caller, defs, seen)
    if expr.startswith("fused") and "[" in expr:
        inner = expr[expr.index("[") + 1 : expr.rindex("]")]
        for part in _split_top(inner, ","):
            if chain := _mlir_chain(part, defs, seen):
                return chain
        return ()
    if m := re.fullmatch(r'"[^"]*"\((.*)\)', expr):  # a named location wrapping another
        return _mlir_chain(m.group(1), defs, seen)
    return ()  # unknown


def _trailing_loc(line: str) -> str | None:
    i = line.rfind(" loc(")
    if i < 0:
        return None
    body, depth = line[i + 5 :], 1
    for j, c in enumerate(body):
        depth += c == "("
        depth -= c == ")"
        if depth == 0:
            return body[:j]
    return None


def mlir_locations(text: str) -> dict[int, Chain | None]:
    """Operation line (1-based) -> its chain (None when it has no location)."""
    lines = text.splitlines()
    defs = {m.group(1): m.group(2) for line in lines if (m := MLIR_DEF_RE.match(line))}
    out: dict[int, Chain | None] = {}
    for i, line in enumerate(lines, 1):
        m = MLIR_OP_RE.match(line)
        if not m or m["op"] in NOT_COUNTED_OPS:
            continue
        loc = _trailing_loc(line) or _region_close_loc(lines, i)
        out[i] = _mlir_chain(loc, defs) if loc else None
    return out


def _region_close_loc(lines: list[str], start: int) -> str | None:
    """An op with a region (tt.reduce) puts its location on the line that
    closes the region: '}) : (...) -> ... loc(#loc9)'."""
    if not lines[start - 1].rstrip().endswith("{"):
        return None
    depth = 0
    for line in lines[start - 1 :]:
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            return _trailing_loc(line)
    return None


# ---------------------------------------------------------------- LLVM IR

LL_META_RE = re.compile(r"^!(\d+) = (?:distinct )?!(\w+)\((.*)\)\s*$")
LL_DBG_RE = re.compile(r"!dbg !(\d+)")
LL_INSN_RE = re.compile(r"^\s+(?:%[\w.]+ = )?[a-z]")
LL_LABEL_RE = re.compile(r"^[\w.$]+:")


def _fields(body: str) -> dict[str, str]:
    return {k.strip(): v.strip() for k, _, v in (p.partition(":") for p in _split_top(body, ","))}


def llvm_locations(text: str) -> dict[int, Chain | None]:
    """Instruction line (1-based) -> its chain (None without !dbg)."""
    lines = text.splitlines()
    meta: dict[str, tuple[str, dict[str, str]]] = {}
    for line in lines:
        if m := LL_META_RE.match(line):
            meta[m.group(1)] = (m.group(2), _fields(m.group(3)))

    def file_of(ref: str, depth: int = 0) -> str:
        kind, f = meta.get(ref.lstrip("!"), ("", {}))
        if kind == "DIFile":
            name, directory = f.get("filename", '""').strip('"'), f.get("directory", '""').strip('"')
            return name if name.startswith("/") or not directory else f"{directory}/{name}"
        if "file" in f and depth < 20:
            return file_of(f["file"], depth + 1)
        if "scope" in f and depth < 20:
            return file_of(f["scope"], depth + 1)
        return ""

    def chain(ref: str, depth: int = 0) -> Chain:
        kind, f = meta.get(ref, ("", {}))
        if kind != "DILocation" or depth > 50:
            return ()
        here = (Frame(file_of(f.get("scope", "")), int(f.get("line", "0"))),)
        inlined = f.get("inlinedAt")
        return here + (chain(inlined.lstrip("!"), depth + 1) if inlined else ())

    out: dict[int, Chain | None] = {}
    in_body = False
    for i, line in enumerate(lines, 1):
        if line.startswith("define "):
            in_body = True
            continue
        if in_body and line.startswith("}"):
            in_body = False
            continue
        if not in_body or not LL_INSN_RE.match(line) or LL_LABEL_RE.match(line.strip()):
            continue
        m = LL_DBG_RE.search(line)
        out[i] = chain(m.group(1)) if m else None
    return out


# ---------------------------------------------------------------- PTX

PTX_FILE_RE = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]+)"')
PTX_LOC_RE = re.compile(r"^\s*\.loc\s+(\d+)\s+(\d+)\s+(\d+)(?:,.*?inlined_at\s+(\d+)\s+(\d+)\s+(\d+))?")
PTX_SKIP_RE = re.compile(r"^\s*(?:$|\.|//|\$|\{|\}|\)|\()")


def ptx_locations(text: str) -> dict[int, Chain | None]:
    """Instruction line (1-based) -> its chain (None before any .loc)."""
    lines = text.splitlines()
    files = {m.group(1): m.group(2) for line in lines if (m := PTX_FILE_RE.match(line))}
    out: dict[int, Chain | None] = {}
    last_chain_at: dict[tuple[str, int, int], Chain] = {}  # location -> the chain last seen for it
    current: Chain | None = None
    in_body = False
    for i, line in enumerate(lines, 1):
        if m := PTX_LOC_RE.match(line):
            f, ln, col = m.group(1), int(m.group(2)), int(m.group(3))
            here = Frame(files.get(f, f), ln)
            if m.group(4):
                caller_key = (m.group(4), int(m.group(5)), int(m.group(6)))
                caller = last_chain_at.get(caller_key) or (Frame(files.get(caller_key[0], ""), caller_key[1]),)
                current = (here, *caller)
            else:
                current = (here,)
            last_chain_at[(f, ln, col)] = current
            continue
        if line.startswith("{") or line.strip() == "{":
            in_body = True
        if not in_body or PTX_SKIP_RE.match(line) or line.strip().endswith(":"):
            continue
        out[i] = current
    return out


# ---------------------------------------------------------------- SASS (nvdisasm -gi)

SASS_FILE_RE = re.compile(r'^\s*//## File "([^"]+)", line (\d+)(?: inlined at "([^"]+)", line (\d+))?')
SASS_INSN_RE = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;?\s*(?:/\*.*)?$")


def sass_locations(text: str) -> dict[int, Chain | None]:
    """Instruction line (1-based) -> its chain. A run of '//## File' lines
    states the chain for the instructions below it: the first line is the
    innermost frame, and each 'inlined at' names the next one out."""
    out: dict[int, Chain | None] = {}
    pending: list[Frame] = []
    current: Chain | None = None
    for i, line in enumerate(text.splitlines(), 1):
        if m := SASS_FILE_RE.match(line):
            if not pending:
                pending.append(Frame(m.group(1), int(m.group(2))))
            if m.group(3):
                pending.append(Frame(m.group(3), int(m.group(4))))
            current = tuple(pending)
            continue
        if SASS_INSN_RE.match(line):
            pending = []
            out[i] = current
    return out


def sass_instructions(text: str) -> Iterator[tuple[int, str, str]]:
    """(line, address, instruction text) for each instruction in nvdisasm output."""
    for i, line in enumerate(text.splitlines(), 1):
        if m := SASS_INSN_RE.match(line):
            yield i, m.group(1), m.group(2).rstrip(" ;")
