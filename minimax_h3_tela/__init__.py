"""PyTorch-less CUDA MiniMax-H3 Mode B orchestrator powered by sfumato-ai/tela."""

from minimax_h3_tela.engine import ServerConfig, TelaServer
from minimax_h3_tela.presets import (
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
    "KNOTS_8STEP_SHIFT6",
    "ModeBPreset",
    "ServerConfig",
    "TelaServer",
    "frame_count",
    "mode_b_options",
]
__version__ = "0.1.0"
