"""ComfyUI custom node entrypoint for `minimax-h3-blackwell`.

Clone this repository into `ComfyUI/custom_nodes/minimax-h3-blackwell` to register the
MiniMax-H3 Blackwell T2V, I2V (FL2VA), and Ref2VA lip-sync nodes automatically.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from minimax_h3_blackwell.comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
