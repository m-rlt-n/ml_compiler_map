from pathlib import Path

import pytest

pytest.importorskip("torch")

from ml_compiler_map.scrub import Scrubber  # noqa: E402


def test_user_home_and_cache_paths_are_removed(tmp_path: Path) -> None:
    scrub = Scrubber.for_root(tmp_path)
    text = f'File "{tmp_path}/model.py" · {Path.home()}/notes · /var/x/T/torchinductor_me/ab/cdef.main.cpp'
    assert scrub.text(text) == 'File "model.py" · ~/notes · <cache>/cdef.main.cpp'
