"""Build site/index.html: the viewer with the traces in traces/ written into the page.

The page needs no server and no other files, so it can be opened from disk or
deployed as is (for example to Netlify).

    uv run python scripts/build_site.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIEWER = ROOT / "viewer" / "index.html"
TRACES = ROOT / "traces"
OUT = ROOT / "site" / "index.html"
# The viewer's captures, in its order. Where a capture lists several files, the first that exists is used: one CPU
# capture is enough, since every level above the machine code is the same on any CPU.
CAPTURES = [["mlp_gpu_triton.json"], ["mlp_gpu_cuda.json"], ["mlp_cpu.json", "reference_linux_x86_64.json"]]


def trace_files() -> list[Path]:
    """The traces to include, one per capture."""
    picked = (next((TRACES / name for name in names if (TRACES / name).exists()), None) for names in CAPTURES)
    return [path for path in picked if path is not None]


def script_block(path: Path) -> str:
    """One trace as a JSON script element. Every '<' is escaped so no text in the trace can end the element."""
    data = json.loads(path.read_text())
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return f'<script type="application/json" data-trace="{path.name}">{text}</script>\n'


def main() -> None:
    page = VIEWER.read_text()
    marker = "<script>\n{"
    if page.count(marker) != 1:
        raise SystemExit(f"{VIEWER} changed: expected exactly one main script starting with {marker!r}")
    files = trace_files()
    if not files:
        raise SystemExit(f"no traces in {TRACES}")
    blocks = "".join(script_block(path) for path in files)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page.replace(marker, blocks + marker))
    size = OUT.stat().st_size / 1_048_576
    print(f"wrote {OUT.relative_to(ROOT)} ({size:.1f} MB) with {', '.join(path.name for path in files)}")


if __name__ == "__main__":
    main()
