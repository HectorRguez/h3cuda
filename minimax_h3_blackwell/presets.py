"""Default MiniMax-H3 Blackwell inference preset and schedule constants (8-bit INT8, 36L Video VAE)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Partition = Literal["fl2va", "ref2va"]
RenderMode = Literal["broll", "fl2va", "presenter"]

DEFAULT_WIDTH = 1344
DEFAULT_HEIGHT = 768
DEFAULT_FPS = 24

# Exact 8-step LightX2V v1.1 Turbo knot schedule (9 sigma knots from 1.0 -> 0.0, shift=6/3, cfg=1.0, Euler).
KNOTS_8STEP_SHIFT6 = "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"

# Canonical relative filenames inside the mounted models directory (/models).
DEFAULT_CHECKPOINTS: dict[Partition, str] = {
    "fl2va": "diffusion_models/minimax-h3-fl2va-v11-8step-int8.safetensors",
    "ref2va": "diffusion_models/minimax-h3-ref2va-v11-8step-int8.safetensors",
}

VIDEO_VAE_36L = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE_FP32 = "vae/minimax_h3_audio_vae_fp32.safetensors"
TEXT_ENCODER_INT8 = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"


def frame_count(seconds: float, fps: int = DEFAULT_FPS) -> int:
    """Return the exact MiniMax-H3 latent-aligned frame count (17k + 5) for a target duration."""
    if seconds <= 0:
        raise ValueError(f"seconds must be positive, got {seconds}")
    return 17 * max(0, math.ceil((seconds * fps - 5) / 17)) + 5


@dataclass(frozen=True)
class RenderPreset:
    """Stock 2-dense-step Spark attention (20% top-k), VRAM routing reuse, and full 8/8 steps (0 skips)."""

    spark: str = "on"
    spark_warmup: float = 0.25
    spark_topk: float = 0.20
    reblock_reuse_all: str = "on"
    step_cache: str = "taylor"
    taylor_skips: int = 0
    step_cache_alpha: float = 0.0

    def request_options(
        self,
        mode: RenderMode = "broll",
        *,
        checkpoint: str | None = None,
        step_skips: int | None = None,
    ) -> list[str]:
        """Build per-request `options` list for POST /render."""
        if mode not in ("broll", "fl2va", "presenter"):
            raise ValueError(f"Unsupported render mode: {mode!r}")

        skips = self.taylor_skips if step_skips is None else step_skips
        if not (0 <= skips <= 3):
            raise ValueError(f"step_skips must be between 0 and 3, got {skips}")

        opts: list[str] = []
        if checkpoint:
            opts.append(f"checkpoint={checkpoint}")

        opts.extend([
            f"spark={self.spark}",
            f"spark-warmup={self.spark_warmup}",
            f"spark-topk={self.spark_topk}",
            f"reblock-reuse-all={self.reblock_reuse_all}",
        ])
        if skips == 0:
            opts.append("step-cache=off")
        else:
            opts.extend([
                f"step-cache={self.step_cache}",
                f"taylor-skips={skips}",
                f"step-cache-alpha={self.step_cache_alpha}",
            ])
        return opts


DEFAULT_PRESET = RenderPreset()


def render_options(
    mode: RenderMode = "broll",
    *,
    checkpoint: str | None = None,
    step_skips: int | None = None,
) -> list[str]:
    """Return the default inference options for a render mode."""
    return DEFAULT_PRESET.request_options(mode=mode, checkpoint=checkpoint, step_skips=step_skips)
