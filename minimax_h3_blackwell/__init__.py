"""Standalone MIT-licensed RTX Blackwell (sm_120a) CUDA inference engine for MiniMax-H3."""

from minimax_h3_blackwell.engine import H3Server, ServerConfig
from minimax_h3_blackwell.presets import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    KNOTS_8STEP_SHIFT6,
    RenderPreset,
    frame_count,
    render_options,
)

__all__ = [
    "DEFAULT_HEIGHT",
    "DEFAULT_WIDTH",
    "H3Server",
    "KNOTS_8STEP_SHIFT6",
    "RenderPreset",
    "ServerConfig",
    "frame_count",
    "render_options",
]
__version__ = "0.2.0"
