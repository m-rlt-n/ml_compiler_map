"""Building the example CUDA op and reading the PTX and SASS nvcc kept.
Needs a CUDA toolkit (nvcc); no GPU is needed to build."""

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ml_compiler_map.cuda_ops import CudaBuild, analyze_build, build  # noqa: E402
from ml_compiler_map.scrub import Scrubber  # noqa: E402

SOURCE = Path(__file__).parents[2] / "examples" / "ln_gelu.cu"


@pytest.fixture(scope="module")
def kept(tmp_path_factory: pytest.TempPathFactory) -> CudaBuild:
    from torch.utils.cpp_extension import CUDA_HOME as home

    if not home or not (Path(home) / "bin" / "nvcc").exists():
        pytest.skip("needs a CUDA toolkit (CUDA_HOME with bin/nvcc)")
    if not torch.cuda.is_available():
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")  # no GPU to ask: build for a T4
    return build("mylib::ln_gelu", SOURCE, tmp_path_factory.mktemp("ln_gelu_build"))


def test_build_keeps_ptx_and_cubin(kept: CudaBuild) -> None:
    from ml_compiler_map.cuda_ops import _kept

    assert _kept(kept.keep_dir, "ln_gelu", "ptx") is not None
    assert _kept(kept.keep_dir, "ln_gelu", "cubin") is not None  # ln_gelu.cubin or ln_gelu.sm_75.cubin
    assert "-lineinfo" in kept.nvcc_flags


def test_ptx_and_sass_are_attributed_to_the_cu_file(kept: CudaBuild) -> None:
    res = analyze_build(kept, Scrubber.for_root(SOURCE.parent))
    assert res["status"] == "ok", res
    lines = SOURCE.read_text().splitlines()
    erf = str(1 + next(i for i, t in enumerate(lines) if "erff" in t))
    mean = str(1 + next(i for i, t in enumerate(lines) if "const float mean" in t))
    for name in ("ptx", "sass"):
        stage = res["stages"][name]
        assert stage["attributed"] / stage["count"] > 0.9
        assert stage["by_line"][erf] > 50  # erff is a long polynomial
        assert stage["by_line"][mean] > 5  # block_sum, inlined at its call
    assert res["source"]["path"] == "ln_gelu.cu"


def test_kept_files_named_by_target(tmp_path: Path) -> None:
    """Built for more than one target, nvcc names the cubin by target (as on Colab)."""
    from ml_compiler_map.cuda_ops import _kept

    for name in ("ln_gelu.ptx", "ln_gelu.sm_75.cubin", "ln_gelu.cudafe1.cpp"):
        (tmp_path / name).write_text("")
    assert _kept(tmp_path, "ln_gelu", "cubin") == tmp_path / "ln_gelu.sm_75.cubin"
    assert _kept(tmp_path, "ln_gelu", "ptx") == tmp_path / "ln_gelu.ptx"
