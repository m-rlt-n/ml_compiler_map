from pathlib import Path

import pytest

pytest.importorskip("torch")

from ml_compiler_map.scrub import Scrubber  # noqa: E402


def test_user_home_and_cache_paths_are_removed(tmp_path: Path) -> None:
    scrub = Scrubber.for_root(tmp_path)
    text = f'File "{tmp_path}/model.py" · {Path.home()}/notes · /var/x/T/torchinductor_me/ab/cdef.main.cpp'
    assert scrub.text(text) == 'File "model.py" · ~/notes · <cache>/cdef.main.cpp'


def test_paths_under_the_working_folder_become_relative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "repo"
    (project / "examples").mkdir(parents=True)
    monkeypatch.chdir(project)
    scrub = Scrubber.for_root(project / "examples")
    assert scrub.text(f"--keep-dir {project}/build/ln_gelu/nvcc") == "--keep-dir build/ln_gelu/nvcc"
    assert scrub.text(f"{project}/examples/mlp.py") == "mlp.py"
