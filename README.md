# ML Compiler Map

Record how `torch.compile` turns a model into machine code, one level at a time,
and write it as a trace (JSON) that the viewer draws as a stack.

<img width="1613" height="920" alt="image" src="https://github.com/user-attachments/assets/3e6a494a-8395-4ba9-bae8-41618fe32331" />

| Level | What it is | Where the trace gets it |
|---|---|---|
| Python | your source lines that produce values | Dynamo node stack traces + your file |
| FX graph | Dynamo's graph | the `GraphModule` handed to the backend |
| ATen | post-grad ATen graph Inductor lowers | `V.graph.module` inside the scheduler; `from_node` links back to FX |
| Inductor | fused scheduler nodes and buffers | `Scheduler.nodes` just before code generation; `origins` link back to ATen |
| Kernels | the generated wrapper (`output_code.py`) and each kernel | the module Inductor loads, read with Python's parser |
| Kernel lines | which node wrote each line of a fused kernel | a hook on code generation (`set_current_node` + `writeline`) |
| Machine code (CPU) | instructions per kernel source line | the library Inductor loaded, its symbols, and debug line info followed through inlined calls |
| Inside a Triton kernel (GPU) | TTIR, TTGIR, LLVM IR, PTX, SASS, each line credited to a kernel line | Triton's own compile record (its compilation listener) for the compile Inductor's autotuner kept; SASS by `nvdisasm` of that compile's cubin |
| Inside a CUDA op (GPU) | PTX and SASS of your `.cu`, per line | the PTX and cubin nvcc kept while building the op (`-lineinfo --keep`) |
| Library kernels (GPU) | which cuBLAS kernels a matmul launched | one `torch.profiler` run: the GPU kernels each op launched, linked by correlation id |

Nothing in a trace is written by hand, and `validate` checks every link before
anything is drawn. See `docs/style-guide.md` for how the code is written and
`docs/trace-format.md` for the trace.

## Set up (Mac)

```bash
cd ~/.../ml_compiler_map
uv sync                       # creates .venv with torch, attrs, typer, numpy and the dev tools
xcode-select --install        # C++ compiler, if you don't have it already
brew install llvm             # llvm-symbolizer: machine code attributed to kernel lines
```

If compiling fails with a message about OpenMP (`omp.h` not found), run
`brew install libomp`.

## Run

```bash
uv run python examples/mlp.py                    # capture -> traces/mlp_cpu.json, prints a summary
uv run ml-compiler-map validate traces/mlp_cpu.json
uv run ml-compiler-map summary  traces/mlp_cpu.json
uv run pytest                                    # tests live beside each module
uv run ruff check && uv run ruff format --check && uv run ty check
```

To capture your own model:

```python
from ml_compiler_map.capture import capture

trace = capture(model, example_input, out="traces/my_model.json")
```

## GPU (Colab)

Two paths of the same MLP block, captured on a CUDA GPU:

- **Triton:** `torch.compile` as is; Inductor writes Triton kernels. `traces/mlp_gpu_triton.json`
- **CUDA op:** LayerNorm + GELU as the hand-written kernel in `examples/ln_gelu.cu`, registered as
  `mylib::ln_gelu`; Inductor calls it as a library op. `traces/mlp_gpu_cuda.json`

Open `colab/capture_gpu.ipynb` in Colab with a T4 runtime and run the cells: it clones this repository (with a
read-only token from Colab Secrets), installs it, assembles a CUDA toolkit matching PyTorch's CUDA if the system one
doesn't, runs `examples/capture_gpu.py` and the tests, and downloads the traces.

Everything inside a kernel is attributed to the kernel's own lines through inlined calls, as on CPU: `tl.sum`'s
body (in Triton's library) counts for the line that calls `tl.sum`, and `block_sum`'s for the line in the `.cu`
that calls it. Constants Triton hoists to the top of a kernel have no location and stay unattributed. nvcc's own
stages before PTX (NVVM IR) are internal to nvcc and are not shown.

## Machine code on macOS

Inductor links each kernel into a library. Line info comes from, in order:

1. the library itself (Linux), or the `.dSYM` bundle clang writes next to it on macOS;
2. a rebuild with Inductor's exact compiler command, used only if every function's
   instruction count matches the loaded library.

Both need `llvm-symbolizer` (`brew install llvm`; it is found in Homebrew's
`llvm` folder without changing your PATH). Without it the trace still has the
kernel's functions and instruction counts, found by symbol name, and says that
line attribution is missing.

## View

The viewer is one page, `viewer/index.html`. It reads the traces in `traces/`
(`mlp_gpu_triton.json`, `mlp_gpu_cuda.json`, and one CPU capture: `mlp_cpu.json`,
or `reference_linux_x86_64.json` if you haven't captured one; every level above
the machine code is the same on any CPU), so serve the repository root:

```bash
uv run python -m http.server 8000      # then open http://localhost:8000/viewer/
```

Opened straight from disk, a browser won't let the page read `traces/`. For a
page that works anywhere, build one with the traces inside it:

```bash
uv run python scripts/build_site.py    # -> site/index.html, one file, no server needed
```

That file is what to deploy (for example, drag the `site/` folder onto Netlify).
Rebuild it after a new capture or a change to the viewer.

- Left: your Python. Middle: the stack. Right: the selected level's code, with
  the selected block's facts and where each fact came from.
- Click any block, line or tab; lines across all three panes light up with
  everything linked to the selection. Drag the dividers between the columns to
  resize them (double-click one to reset).
- The kernel steps start closed, showing only the machine code; open them to
  see every stage (TTIR, TTGIR, LLVM IR, PTX, SASS for Triton; PTX and SASS for
  a CUDA op).

## Status

- Tested end to end on torch 2.16, Linux x86-64 (gcc 13): `traces/reference_linux_x86_64.json`.
- The macOS path is tested on real Mach-O ARM64 binaries built by clang, and
  ran once on an Apple Silicon Mac before this version.
- CPU, inference, static shapes, default mode.
- GPU: captured end to end on a Tesla T4 on Colab (torch 2.16, CUDA 13.2, Triton 3.9):
  `traces/mlp_gpu_triton.json` and `traces/mlp_gpu_cuda.json`. The parts that run without a GPU are also
  tested on real Triton and nvcc output for sm_75; the end-to-end tests
  (`ml_compiler_map/tests/test_capture_gpu.py`) run only on a GPU.

## Layout

```
ml_compiler_map/          capture library: hooks, levels, machine code, validate, CLI
ml_compiler_map/tests/    tests, beside the modules they test
examples/mlp.py         the MLP block; run it to capture on CPU
examples/mlp_cuda.py    the same block calling the CUDA op in examples/ln_gelu.cu
examples/capture_gpu.py captures both GPU paths
colab/                  the Colab notebook
scripts/cuda_toolkit.py a CUDA toolkit matching PyTorch's CUDA, for building the op
scripts/build_site.py   builds site/index.html: the viewer with the traces inside it
traces/                 captured traces
docs/                   style guide, trace format
viewer/index.html       the viewer: draws any trace in traces/
site/index.html         the built, self-contained viewer (from scripts/build_site.py)
viewer/mock.html        the design mock it started from (sample data)
```
