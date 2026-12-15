"""Code of the SwissCrop25 case study.

Upstream's code (SwissCrop25-main/src) is reused unmodified. Its modules import each
other as `src.<module>` (e.g. `from src.utae.ltae import LTAE2d`), the same package name as ours. So
upstream's src folder is added to this package's search path, after our own folder: `import
src.dataset` or `import src.utae.utae` then loads upstream's file. Module names must never be shared
between the two folders; that is checked here.
"""
from pathlib import Path

from src.common import REPO, load_config

_UPSTREAM_SRC = REPO / load_config("configs/base.yaml")["paths"]["upstream"] / "src"


def _module_names(folder):
    return {p.stem for p in folder.iterdir()
            if (p.suffix == ".py" or p.is_dir()) and p.name not in ("__init__.py", "__pycache__")}


_shared = _module_names(Path(__file__).parent) & _module_names(_UPSTREAM_SRC)
if _shared:
    raise ImportError(f"module names used both here and in upstream's src/: {sorted(_shared)}")
__path__.append(str(_UPSTREAM_SRC))
