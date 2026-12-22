"""Machine code for compiled C++ kernels.

Disassemble the library Inductor actually loaded, find the kernel's functions
by their symbols, and attribute each instruction to a kernel source line with
debug line info, following inlined calls back out to the kernel's own line.

Where the line info comes from, in order:
1. the loaded library itself (Linux keeps it), or the .dSYM bundle clang
   writes next to it on macOS;
2. a rebuild of the kernel with Inductor's exact compiler command, used only
   if its instruction counts match the loaded library function by function.
Without a symbolizer (llvm-symbolizer, or GNU addr2line), instruction counts
are still reported, with no per-line attribution.
"""

import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import attrs

FUNC_RE = re.compile(r"^([0-9a-fA-F]+) <(.+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.*?)\s*$")
SYM_REF_RE = re.compile(r"<([^>+]+)(?:\+0x[0-9a-fA-F]+)?>")
LOCAL_LABEL_RE = re.compile(r"^(ltmp\d+|l_|L)")
BRANCHES = {"call", "callq", "jmp", "jmpq", "bl", "b", "blr", "br", "cbz", "cbnz", "tbz", "tbnz"}
TIMEOUT_S = 600


def find_tool(names: list[str]) -> str | None:
    for name in names:
        if path := shutil.which(name):
            return path
    if sys.platform == "darwin":
        for name in names:
            found = subprocess.run(["xcrun", "--find", name], capture_output=True, text=True, timeout=30)
            if found.returncode == 0 and Path(found.stdout.strip()).exists():
                return found.stdout.strip()
        for d in ("/opt/homebrew/opt/llvm/bin", "/usr/local/opt/llvm/bin"):  # brew install llvm (keg-only)
            for name in names:
                if (p := Path(d) / name).exists():
                    return str(p)
    return None


@attrs.frozen
class Tools:
    objdumps: tuple[str, ...]
    nm: str | None
    symbolizer: str | None
    symbolizer_kind: str  # llvm-symbolizer | addr2line | none
    demangler: str | None

    @classmethod
    def find(cls) -> "Tools":
        objdumps = tuple(p for p in (find_tool(["objdump"]), find_tool(["llvm-objdump"])) if p)
        llvm = find_tool(["llvm-symbolizer"])
        gnu = find_tool(["addr2line"]) if sys.platform != "darwin" else None
        return cls(
            objdumps=objdumps,
            nm=find_tool(["llvm-nm", "nm"]),
            symbolizer=llvm or gnu,
            symbolizer_kind="llvm-symbolizer" if llvm else "addr2line" if gnu else "none",
            demangler=find_tool(["c++filt", "llvm-cxxfilt"]),
        )


@attrs.frozen
class Disassembly:
    mach_o: bool
    functions: dict[str, list[tuple[int, str]]]  # symbol (Mach-O underscore removed) -> instructions


BRANCH_TARGET_RE = re.compile(r"^\S+\s+(?:0x)?([0-9a-fA-F]+)\b")


def mach_o_stubs(path: Path, tools: Tools) -> dict[int, str]:
    """Stub address -> the external symbol it jumps to. objdump labels a call
    through a Mach-O stub with the nearest symbol (dyld_stub_binder+0x700);
    the indirect symbol table names the real target."""
    for objdump in tools.objdumps:
        r = subprocess.run(
            [objdump, "--macho", "--indirect-symbols", str(path)], capture_output=True, text=True, timeout=TIMEOUT_S
        )
        if r.returncode != 0:
            continue
        stubs, in_stubs = {}, False
        for line in r.stdout.splitlines():
            if line.startswith("Indirect symbols for"):
                in_stubs = "__stubs" in line
            elif in_stubs and (parts := line.split()) and parts[0].startswith("0x") and len(parts) >= 3:
                stubs[int(parts[0], 16)] = parts[-1].removeprefix("_")
        return stubs
    return {}


def _run_objdump(path: Path, tools: Tools) -> str:
    errors = []
    for objdump in tools.objdumps:
        r = subprocess.run(
            [objdump, "-d", "--no-show-raw-insn", str(path)], capture_output=True, text=True, timeout=TIMEOUT_S
        )
        if r.returncode == 0 and "file format" in r.stdout:
            return r.stdout
        errors.append(f"{Path(objdump).name}: {r.stderr.strip()[:200]}")
    raise RuntimeError(f"no objdump could read {path.name}: {'; '.join(errors) or 'none found'}")


def _symbols_by_address(path: Path, tools: Tools) -> dict[int, list[str]]:
    if not tools.nm:
        return {}
    r = subprocess.run([tools.nm, "-n", str(path)], capture_output=True, text=True, timeout=TIMEOUT_S)
    out: dict[int, list[str]] = defaultdict(list)
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in "Tt":
            out[int(parts[0], 16)].append(parts[2])
    return out


def rename_local_labels(
    functions: dict[str, list[tuple[int, str]]], symbols: dict[int, list[str]]
) -> dict[str, list[tuple[int, str]]]:
    """In an object file, llvm-objdump can head a function with a section label
    (ltmp0) instead of its symbol (_kernel). Use the symbol at that address."""
    renamed = {}
    for name, insns in functions.items():
        if LOCAL_LABEL_RE.match(name) and insns:
            better = [s for s in symbols.get(insns[0][0], []) if not LOCAL_LABEL_RE.match(s)]
            name = better[0] if better else name
        renamed[name] = insns
    return renamed


def disassemble(path: Path, tools: Tools) -> Disassembly:
    text = _run_objdump(path, tools)
    mach_o = "mach-o" in text[:400].lower()
    functions: dict[str, list[tuple[int, str]]] = {}
    current = None
    for line in text.splitlines():
        if m := FUNC_RE.match(line):
            current = m.group(2)
            functions.setdefault(current, [])
        elif current is not None and (m := INSN_RE.match(line)) and m.group(2) and m.group(2) != "...":
            functions[current].append((int(m.group(1), 16), re.sub(r"\s+", " ", m.group(2)).strip()))
    functions = rename_local_labels({k: v for k, v in functions.items() if v}, _symbols_by_address(path, tools))
    if mach_o:  # Mach-O prefixes every symbol with an underscore
        functions = {k.removeprefix("_"): v for k, v in functions.items()}
    return Disassembly(mach_o=mach_o, functions=functions)


def _llvm_symbolize(path: Path, addrs: list[int], tool: str) -> dict[int, list[dict[str, Any]]]:
    r = subprocess.run(
        [tool, f"--obj={path}", "--inlining", "--output-style=JSON", "--demangle"],
        input="\n".join(hex(a) for a in addrs) + "\n",
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    out = {}
    for line in r.stdout.splitlines():
        if line.strip():
            d = json.loads(line)
            out[int(d["Address"], 16)] = [
                {"file": f.get("FileName") or "", "line": f.get("Line") or 0, "function": f.get("FunctionName") or ""}
                for f in d.get("Symbol", [])
            ]
    return out


def _addr2line(path: Path, addrs: list[int], tool: str) -> dict[int, list[dict[str, Any]]]:
    r = subprocess.run(
        [tool, "-e", str(path), "-a", "-i", "-f", "-C", *(hex(a) for a in addrs)],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    out: dict[int, list[dict[str, Any]]] = {}
    lines = r.stdout.splitlines()
    current, i = None, 0
    while i < len(lines):
        if lines[i].startswith("0x"):
            current = int(lines[i], 16)
            out[current] = []
            i += 1
            continue
        file, _, num = (lines[i + 1] if i + 1 < len(lines) else "??:0").rpartition(":")
        num = num.split(" ")[0]
        if current is not None:
            out[current].append(
                {"file": "" if file == "??" else file, "line": int(num) if num.isdigit() else 0, "function": lines[i]}
            )
        i += 2
    return out


def symbolize(path: Path, addrs: list[int], tools: Tools) -> dict[int, list[dict[str, Any]]]:
    """Address -> inline frames, innermost first."""
    if tools.symbolizer is None or not addrs:
        return {}
    if tools.symbolizer_kind == "llvm-symbolizer":
        return _llvm_symbolize(path, addrs, tools.symbolizer)
    return _addr2line(path, addrs, tools.symbolizer)


def demangle(names: list[str], tools: Tools) -> dict[str, str]:
    if not tools.demangler or not names:
        return {n: n for n in names}
    # -n: keep the leading underscore (macOS c++filt strips one by default, so _Z... would not demangle)
    r = subprocess.run(
        [tools.demangler, "-n"], input="\n".join(names) + "\n", capture_output=True, text=True, timeout=60
    )
    out = r.stdout.splitlines()
    return dict(zip(names, out, strict=True)) if len(out) == len(names) else {n: n for n in names}


def kernel_span(cpp_text: str, kernel_source: str) -> int | None:
    """Line offset of kernel_source inside the compiled .cpp (file line =
    offset + source line), or None if the source is not in the file."""
    src, lines = kernel_source.splitlines(), cpp_text.splitlines()
    first = next((i for i, line in enumerate(src) if line.strip()), None)
    if first is None:
        return None
    for j, line in enumerate(lines):
        off = j - first
        if line == src[first] and 0 <= off and off + len(src) <= len(lines):
            if all(lines[off + i] == src[i] for i in range(len(src))):
                return off
    return None


def is_branch(text: str) -> bool:
    op = text.split(" ", 1)[0].lower()
    return op in BRANCHES or (op.startswith("j") and len(op) <= 4) or op.startswith("b.")


def _is_stub(name: str) -> bool:
    return name.endswith("@plt") or name in (".plt", ".plt.got", ".plt.sec") or name.startswith("__stub")


def is_kernel_symbol(name: str, entry: str) -> bool:
    """The entry function and the pieces the compiler splits off it:
    kernel._omp_fn.0 and kernel.cold (gcc), kernel.omp_outlined (clang)."""
    return name == entry or name.startswith(entry + ".")


def _classify(
    frames: list[dict[str, Any]], cpp_name: str, offset: int, n_src: int
) -> tuple[str, int | None, str | None]:
    if not frames or not frames[-1]["file"]:
        return "unknown", None, None
    outer = frames[-1]
    if Path(outer["file"]).name == cpp_name:
        line = outer["line"] - offset
        return ("kernel", line, None) if 1 <= line <= n_src else ("glue", None, None)
    inner = frames[0]
    return "header", None, f"{Path(inner['file']).name}:{inner['line']}"


def analyze_binary(binary: Path, cpp_path: Path, kernel_source: str, entry: str, tools: Tools) -> dict[str, Any]:
    offset = kernel_span(cpp_path.read_text(encoding="utf-8", errors="replace"), kernel_source)
    if offset is None:
        return {"status": "kernel source not found in the compiled .cpp"}
    n_src = len(kernel_source.splitlines())
    dis = disassemble(binary, tools)
    funcs = dis.functions
    frames = symbolize(binary, [a for insns in funcs.values() for a, _ in insns], tools)

    stubs = mach_o_stubs(binary, tools) if dis.mach_o else {}
    stub_calls: dict[str, set[str]] = defaultdict(set)
    per_fn: dict[str, Counter[str]] = {}
    rows: dict[str, list[dict[str, Any]]] = {}
    refs: dict[str, set[str]] = defaultdict(set)
    for fn, insns in funcs.items():
        counts: Counter[str] = Counter()
        rows[fn] = []
        for a, text in insns:
            kind, line, where = _classify(frames.get(a, []), cpp_path.name, offset, n_src)
            counts[kind] += 1
            rows[fn].append(
                {"a": f"{a:x}", "t": text, "line": line, "kind": kind, **({"from": where} if where else {})}
            )
            if is_branch(text):
                target = BRANCH_TARGET_RE.match(text)
                if target and int(target.group(1), 16) in stubs:
                    stub_calls[fn].add(stubs[int(target.group(1), 16)])
                else:
                    refs[fn].update(m.group(1) for m in SYM_REF_RE.finditer(text))
        per_fn[fn] = counts

    by_symbol = {fn for fn in funcs if is_kernel_symbol(fn, entry)}
    by_lines = {fn for fn, c in per_fn.items() if c["kernel"]}
    kernel_fns = by_symbol | by_lines
    reach, todo, externals = set(kernel_fns), list(kernel_fns), set()
    while todo:
        current = todo.pop()
        externals |= stub_calls.get(current, set())
        for ref in refs.get(current, ()):
            if (_is_stub(ref) and "@" not in ref) or LOCAL_LABEL_RE.match(ref) or ref.startswith("."):
                continue  # a stub section or a local label, not a function
            base = ref.split("@")[0]  # a PLT call may land in this same library
            if dis.mach_o:
                base = base.removeprefix("_")
            if base in funcs:
                if base not in reach:
                    reach.add(base)
                    todo.append(base)
            else:
                externals.add(base)

    order = sorted(reach, key=lambda f: funcs[f][0][0])
    names = demangle(list(funcs), tools)
    functions: list[dict[str, Any]] = []
    for fn in order:
        how = (
            "symbol and line info"
            if fn in by_symbol and fn in by_lines
            else "symbol"
            if fn in by_symbol
            else "line info"
        )
        functions.append(
            {
                "name": names[fn],
                "symbol": fn,
                "role": "kernel" if fn in kernel_fns else "helper",
                **({"identified_by": how} if fn in kernel_fns else {}),
                "instructions": len(funcs[fn]),
                "by_kind": dict(per_fn[fn]),
            }
        )
    by_line: Counter[int] = Counter(r["line"] for fn in order for r in rows[fn] if r["line"])
    with_info = sum(c[k] for c in per_fn.values() for k in ("kernel", "glue", "header"))
    total = sum(len(v) for v in funcs.values())
    others: list[dict[str, Any]] = [
        {"name": names[fn], "instructions": len(funcs[fn])}
        for fn in sorted(funcs, key=lambda f: funcs[f][0][0])
        if fn not in reach
    ]
    return {
        "status": "ok",
        "format": "Mach-O" if dis.mach_o else "ELF",
        "symbolizer": tools.symbolizer_kind,
        "line_info_coverage": round(with_info / total, 4) if total else 0.0,
        "source_offset_in_cpp": offset,
        "functions": functions,
        "asm": [{"fn": names[fn], "rows": rows[fn]} for fn in order],
        "by_line": {str(k): v for k, v in sorted(by_line.items())},
        "external_calls": sorted(set(demangle(sorted(externals), tools).values())),
        "other_functions": others,
        "totals": {
            "kernel_functions": sum(f["instructions"] for f in functions if f["role"] == "kernel"),
            "helper_functions": sum(f["instructions"] for f in functions if f["role"] == "helper"),
            "attributed_to_kernel_lines": sum(by_line.values()),
            "other_functions": sum(o["instructions"] for o in others),
        },
        "_counts": {fn: len(v) for fn, v in funcs.items()},
    }


def rebuild(cmd_line: str, workdir: Path, mach_o: bool) -> Path:
    """Rerun Inductor's compile command with debug line info, into workdir.

    Mach-O keeps DWARF only in object files, so stop before linking (-c);
    ELF keeps it through linking, so build the same library again."""
    toks = shlex.split(cmd_line)
    i = toks.index("-o")
    out = workdir / ("kernel_debug.o" if mach_o else "kernel_debug.so")
    toks[i + 1] = str(out)
    if mach_o:
        toks = [t for t in toks if t not in ("-shared", "-bundle", "-dynamiclib")]
        toks.insert(1, "-c")
    if not any(t in ("-g", "-g1", "-g2", "-g3", "-gline-tables-only") for t in toks):
        toks.append("-g1")
    r = subprocess.run(toks, cwd=workdir, capture_output=True, text=True, timeout=TIMEOUT_S)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"rebuild failed: {(r.stderr or r.stdout).strip()[:500]}")
    return out


def compare_rebuild(rebuilt: dict[str, Any], loaded_counts: dict[str, int]) -> dict[str, Any]:
    """A rebuild is used only if every kernel and helper function it contains
    has the same instruction count in the loaded library. Comparing nothing
    is a failure."""
    compared = rebuilt.get("functions", [])
    mismatches = [
        {"function": f["name"], "rebuilt": f["instructions"], "loaded": loaded_counts.get(f["symbol"])}
        for f in compared
        if loaded_counts.get(f["symbol"]) != f["instructions"]
    ]
    return {
        "functions_compared": len(compared),
        "mismatches": mismatches,
        "matches_loaded_library": bool(compared) and not mismatches,
    }


def _finish(result: dict[str, Any], attribution: str) -> dict[str, Any]:
    result.pop("_counts", None)
    result["attribution"] = attribution
    return result


def analyze_kernel(
    so_path: Path, kernel_source: str, entry: str, compile_cmd: str | None, force_rebuild: bool = False
) -> dict[str, Any]:
    tools = Tools.find()
    if not tools.objdumps:
        return {"status": "no objdump found"}
    cpp_path = so_path.with_suffix(".cpp")
    if not cpp_path.exists():
        return {"status": "compiled .cpp not found next to the library"}
    loaded = analyze_binary(so_path, cpp_path, kernel_source, entry, tools)
    if loaded["status"] != "ok":
        return loaded
    if tools.symbolizer is None:
        hint = " (on macOS: brew install llvm)" if sys.platform == "darwin" else ""
        return _finish(loaded, f"none: no llvm-symbolizer or addr2line found{hint}")
    if not force_rebuild and loaded["line_info_coverage"] >= 0.5:
        dsym = Path(f"{so_path}.dSYM").exists()
        return _finish(loaded, "debug line info in the loaded library" + ("'s .dSYM" if dsym else ""))
    if not compile_cmd:
        return _finish(loaded, "none: the loaded library has no line info and no compile command was recorded")
    with tempfile.TemporaryDirectory() as td:
        try:
            obj = rebuild(compile_cmd, Path(td), mach_o=loaded["format"] == "Mach-O")
        except (RuntimeError, ValueError) as e:  # ValueError: no -o in the command
            return _finish(loaded, f"none: {e}")
        rebuilt = analyze_binary(obj, cpp_path, kernel_source, entry, tools)
    check = compare_rebuild(rebuilt, loaded["_counts"])
    if not check["matches_loaded_library"]:
        loaded["rebuild_check"] = check
        return _finish(loaded, "none: a rebuild with line info did not match the loaded library")
    rebuilt["rebuild_check"] = check
    return _finish(rebuilt, "debug line info from a rebuild of the same command, checked against the loaded library")
