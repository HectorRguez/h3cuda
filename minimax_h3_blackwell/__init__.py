"""PyTorch-less Blackwell (sm_120) CUDA inference engine for MiniMax-H3."""

from minimax_h3_blackwell.engine import H3Server, ServerConfig
from minimax_h3_blackwell.presets import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    KNOTS_8STEP_SHIFT6,
    ModeBPreset,
    frame_count,
    mode_b_options,
)

__all__ = [
    "DEFAULT_HEIGHT",
    "DEFAULT_WIDTH",
    "H3Server",
    "KNOTS_8STEP_SHIFT6",
    "ModeBPreset",
    "ServerConfig",
    "frame_count",
    "mode_b_options",
]
__version__ = "0.1.0"
