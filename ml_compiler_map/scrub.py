"""Remove machine-specific absolute paths from text before it goes into a trace.

Traces are meant to be shared (the viewer is a public web page), so a path like
/Users/<you>/projects/model.py becomes model.py, a file inside the torch
package becomes torch/..., a path under the folder the capture runs from
becomes relative to it, the home directory becomes ~/, and Inductor's compile
cache becomes <cache>/.
"""

import re
from pathlib import Path

import attrs

# Inductor's compile cache lives under the temp dir: /tmp/torchinductor_<user>/...
CACHE_RE = re.compile(r"(?:/[^\s'\"]*)?/torchinductor_[^/\s'\"]+/(?:[^\s'\"]*/)?")


def _prefixes(user_root: Path) -> list[tuple[str, str]]:
    import torch

    torch_dir = Path(torch.__file__).resolve().parent
    pairs = [
        (f"{user_root.resolve()}/", ""),
        (f"{Path.cwd().resolve()}/", ""),  # build output beside the project, such as build/ln_gelu
        (f"{torch_dir}/", "torch/"),
        (f"{torch_dir.parent}/", ""),  # site-packages
    ]
    home = Path.home()
    if home != Path(home.anchor):
        pairs.append((f"{home}/", "~/"))
    return pairs


@attrs.frozen
class Scrubber:
    """Replaces known absolute prefixes, longest first, then the cache path."""

    pairs: tuple[tuple[str, str], ...]

    @classmethod
    def for_root(cls, user_root: Path) -> "Scrubber":
        return cls(pairs=tuple(_prefixes(user_root)))

    def text(self, text: str) -> str:
        for prefix, replacement in self.pairs:
            text = text.replace(prefix, replacement)
        return CACHE_RE.sub("<cache>/", text)

    def path(self, path: str | Path) -> str:
        return self.text(str(path))
