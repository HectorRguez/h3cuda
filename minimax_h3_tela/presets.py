"""Locked Mode B inference presets and MiniMax-H3 schedule constants."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Partition = Literal["fl2va", "ref2va"]
RenderMode = Literal["broll", "fl2va", "presenter"]
Track = Literal["int8", "nvfp4"]

DEFAULT_WIDTH = 1344
DEFAULT_HEIGHT = 768
DEFAULT_FPS = 24

# Exact 8-step LightX2V v1.1 Turbo knot schedule (shift=6/3, cfg=1.0, Euler).
KNOTS_8STEP_SHIFT6 = (
    "1.0,0.9765423834323883,0.9462666511535645,0.9056666493415833,"
    "0.848292887210846,0.7606341242790222,0.6089079976081848,0.25818008184432983"
)

# Canonical relative filenames inside the mounted models directory (/models).
DEFAULT_CHECKPOINTS: dict[tuple[Partition, Track], str] = {
    ("fl2va", "int8"): "diffusion_models/minimax-h3-fl2va-v11-8step-int8.safetensors",
    ("ref2va", "int8"): "diffusion_models/minimax-h3-ref2va-v11-8step-int8.safetensors",
    ("fl2va", "nvfp4"): "diffusion_models/minimax-h3-fl2va-v11-8step-nvfp4.safetensors",
    ("ref2va", "nvfp4"): "diffusion_models/minimax-h3-ref2va-v11-8step-nvfp4.safetensors",
}

VIDEO_VAE_36L = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
VIDEO_VAE_LIGHT12L = "vae/minimax_h3_lightvae_12layer_int8_convrot.safetensors"
AUDIO_VAE_FP32 = "vae/minimax_h3_audio_vae_fp32.safetensors"
TEXT_ENCODER_INT8 = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"


def frame_count(seconds: float, fps: int = DEFAULT_FPS) -> int:
    """Return the exact MiniMax-H3 latent-aligned frame count (17k + 5) for a target duration."""
    if seconds <= 0:
        raise ValueError(f"seconds must be positive, got {seconds}")
    return 17 * max(0, math.ceil((seconds * fps - 5) / 17)) + 5


@dataclass(frozen=True)
class ModeBPreset:
    """Verified Mode B sparse-attention, TaylorSeer, and TileShare parameters."""

    spark: str = "on"
    spark_warmup: float = 0.125
    spark_topk: float = 0.12
    spark_topk_late: float = 0.08
    radial_warmup: int = 4
    reblock_reuse_all: str = "on"
    taylor_skips: int = 3
    step_cache_alpha: float = 0.0
    pv_tau: float = -9.0
    reuse_blocks_presenter: int = 45

    def request_options(
        self,
        mode: RenderMode = "broll",
        *,
        lightvae: bool = True,
        checkpoint: str | None = None,
    ) -> list[str]:
        """Build per-request `options` list for `tela serve` POST /render."""
        opts: list[str] = []
        if checkpoint:
            opts.append(f"checkpoint={checkpoint}")

        opts.extend([
            f"spark={self.spark}",
            f"spark-warmup={self.spark_warmup}",
            f"spark-topk={self.spark_topk}",
            f"spark-topk-late={self.spark_topk_late}",
            f"radial-warmup={self.radial_warmup}",
            f"reblock-reuse-all={self.reblock_reuse_all}",
        ])

        if mode == "broll":
            opts.append("step-cache=taylor")
        elif mode == "fl2va":
            opts.append("step-cache=reuse+taylor")
        elif mode == "presenter":
            opts.append("step-cache=reuse+taylor")
            opts.append(f"reuse-blocks={self.reuse_blocks_presenter}")
        else:
            raise ValueError(f"Unsupported render mode: {mode!r}")

        tileshare = 4 if lightvae else 6
        opts.extend([
            f"taylor-skips={self.taylor_skips}",
            f"step-cache-alpha={self.step_cache_alpha}",
            f"pv-tau={self.pv_tau}",
            f"vae-tileshare={tileshare}",
        ])
        return opts


MODE_B = ModeBPreset()


def mode_b_options(
    mode: RenderMode = "broll",
    *,
    lightvae: bool = True,
    checkpoint: str | None = None,
) -> list[str]:
    """Convenience wrapper returning the locked Mode B options for a render mode."""
    return MODE_B.request_options(mode=mode, lightvae=lightvae, checkpoint=checkpoint)
