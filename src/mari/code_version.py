"""Which program produced a result. The download has no git history, so the source files themselves are hashed."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from . import __version__

_ROOT = Path(__file__).parent
#: These read finished runs or show them. A change here must not make the stored answers look outdated.
_LEFT_OUT = ("evaluation", "api")


@lru_cache
def code_version() -> str:
    """For example '0.1.0+3f9a1c2b7d10'. Line endings do not count, because Windows tools may change them."""
    digest = hashlib.sha256()
    for path in sorted(p for p in _ROOT.rglob("*") if p.suffix in (".py", ".md", ".html", ".yaml")):
        if path.relative_to(_ROOT).parts[0] in _LEFT_OUT:
            continue
        digest.update(path.relative_to(_ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return f"{__version__}+{digest.hexdigest()[:12]}"
