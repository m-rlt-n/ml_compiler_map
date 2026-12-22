"""Find or assemble a CUDA toolkit whose nvcc matches PyTorch's CUDA version,
for building the example CUDA op. Prints the CUDA_HOME to use.

PyTorch refuses to build an extension with an nvcc whose major version
differs from the CUDA it was built with. If the system toolkit matches, it is
used as is. Otherwise nvcc, NVVM and their headers are taken from NVIDIA's
pip packages at PyTorch's exact CUDA version and put together in one folder.

    python scripts/cuda_toolkit.py [DEST]      (default DEST: build/cuda)
"""

import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

PACKAGES = ["nvidia-cuda-nvcc", "nvidia-nvvm", "nvidia-cuda-crt", "nvidia-cuda-cccl"]


def system_nvcc_version(home: Path) -> str | None:
    nvcc = home / "bin" / "nvcc"
    if not nvcc.exists():
        return None
    out = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True).stdout
    m = re.search(r"release (\d+\.\d+)", out)
    return m.group(1) if m else None


def runtime_dir(cuda: str) -> Path:
    """Headers and libraries of the CUDA runtime PyTorch installed (nvidia/cuNN)."""
    import nvidia

    major = cuda.split(".")[0]
    for base in map(Path, nvidia.__path__):
        if (base / f"cu{major}" / "include" / "cuda_runtime.h").exists():
            return base / f"cu{major}"
    raise RuntimeError(f"no CUDA {major} runtime headers among PyTorch's nvidia packages")


def exact_version(package: str, cuda: str) -> str:
    """The newest release of a package for this CUDA major.minor (13.2 -> 13.2.86)."""
    out = subprocess.run([sys.executable, "-m", "pip", "index", "versions", package], capture_output=True, text=True)
    versions = re.findall(r"\b(\d+\.\d+\.\d+)\b", out.stdout)
    matching = sorted((v for v in versions if v.startswith(cuda + ".")), key=lambda v: [int(p) for p in v.split(".")])
    if not matching:
        raise RuntimeError(f"no {package} release for CUDA {cuda}")
    return matching[-1]


def assemble(dest: Path, cuda: str) -> Path:
    major = cuda.split(".")[0]
    with tempfile.TemporaryDirectory() as td:
        wheels, unpacked = Path(td) / "wheels", Path(td) / "unpacked"
        specs = [f"{p}=={exact_version(p, cuda)}" for p in PACKAGES]
        subprocess.run(
            [sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", str(wheels), *specs], check=True
        )
        for wheel in wheels.glob("*.whl"):
            zipfile.ZipFile(wheel).extractall(unpacked)
        tree = unpacked / "nvidia" / f"cu{major}"
        shutil.rmtree(dest, ignore_errors=True)
        (dest / "include").mkdir(parents=True)
        for part in ("bin", "nvvm"):
            shutil.copytree(tree / part, dest / part)
        shutil.copytree(tree / "include", dest / "include", dirs_exist_ok=True)
    runtime = runtime_dir(cuda)
    shutil.copytree(runtime / "include", dest / "include", dirs_exist_ok=True)
    shutil.copytree(runtime / "lib", dest / "lib64")
    if not (dest / "lib64" / "libcudart.so").exists():  # the linker looks for the unversioned name
        (dest / "lib64" / "libcudart.so").symlink_to(next((dest / "lib64").glob("libcudart.so.*")).name)
    for tool in [*(dest / "bin").rglob("*"), *(dest / "nvvm" / "bin").rglob("*")]:
        if tool.is_file():
            tool.chmod(0o755)
    return dest


def main() -> int:
    cuda = ".".join(torch.version.cuda.split(".")[:2]) if torch.version.cuda else None
    if cuda is None:
        print("this PyTorch was built without CUDA", file=sys.stderr)
        return 1
    system = Path("/usr/local/cuda")
    found = system_nvcc_version(system)
    if found and found.split(".")[0] == cuda.split(".")[0]:
        print(system)
        return 0
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "build/cuda").resolve()
    print(f"system nvcc is {found or 'missing'}; PyTorch uses CUDA {cuda}: assembling {dest}", file=sys.stderr)
    print(assemble(dest, cuda))
    return 0


if __name__ == "__main__":
    sys.exit(main())
