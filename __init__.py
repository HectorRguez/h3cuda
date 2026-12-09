"""ComfyUI custom node entrypoint for `h3cuda`.

Clone this repository into `ComfyUI/custom_nodes/h3cuda` to register the
MiniMax-H3 Blackwell T2V, I2V (FL2VA), and Ref2VA lip-sync nodes automatically.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_PKG_DIR = _REPO_ROOT / "h3cuda"
if _PKG_DIR.is_dir():
    if __name__ == "h3cuda":
        # ComfyUI loads custom_nodes/h3cuda/__init__.py as sys.modules["h3cuda"];
        # point __path__ at the inner package directory so `h3cuda.comfyui` resolves.
        __path__ = [str(_PKG_DIR)]  # type: ignore[name-defined]
    elif str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from h3cuda.comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
