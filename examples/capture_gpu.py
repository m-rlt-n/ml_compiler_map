"""Capture both GPU paths of the MLP block. Run on a machine with a CUDA GPU
(Colab: Runtime > Change runtime type > T4 GPU):

    python examples/capture_gpu.py

writes traces/mlp_gpu_triton.json (torch.compile's Triton kernels) and
traces/mlp_gpu_cuda.json (LayerNorm + GELU as the CUDA kernel in ln_gelu.cu).
"""

import sys
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the example models live beside this script

from mlp import MLPBlock  # noqa: E402
from mlp_cuda import MLPBlockCUDA  # noqa: E402

from ml_compiler_map.capture import capture  # noqa: E402
from ml_compiler_map.cuda_ops import build  # noqa: E402
from ml_compiler_map.report import summary  # noqa: E402
from ml_compiler_map.validate import validate  # noqa: E402

TRACES = HERE.parent / "traces"


def capture_and_report(name: str, model: torch.nn.Module, x: torch.Tensor, **kwargs: Any) -> bool:
    trace = capture(model, x, out=TRACES / f"{name}.json", **kwargs)
    problems = validate(trace)
    print(f"\n===== {name} =====\n{summary(trace)}")
    print("\n".join(problems) if problems else "ok: every link resolves")
    return not problems


def main() -> int:
    if not torch.cuda.is_available():
        print("needs a CUDA GPU")
        return 1
    torch.manual_seed(0)
    x = torch.randn(64, 512, device="cuda")
    ok = capture_and_report("mlp_gpu_triton", MLPBlock().cuda(), x)

    cuda_build = build("mylib::ln_gelu", HERE / "ln_gelu.cu", HERE.parent / "build" / "ln_gelu")
    torch.library.register_fake("mylib::ln_gelu")(lambda h, w, b: torch.empty_like(h))
    torch.manual_seed(0)
    ok &= capture_and_report("mlp_gpu_cuda", MLPBlockCUDA().cuda(), x, cuda_builds=(cuda_build,))
    print(f"\nwrote {TRACES / 'mlp_gpu_triton.json'} and {TRACES / 'mlp_gpu_cuda.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
