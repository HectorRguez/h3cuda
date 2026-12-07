"""Default MiniMax-H3 Blackwell FP8 inference preset and schedule constants (native `h3cuda` engine)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Partition = Literal["fl2va", "ref2va"]
RenderMode = Literal["broll", "fl2va", "ref2va", "presenter"]
AudioMode = Literal["none", "generate", "forced"]
AttentionMode = Literal["spark", "dense"]

DEFAULT_WIDTH = 1344
DEFAULT_HEIGHT = 768
DEFAULT_FPS = 24

# Exact 8-step LightX2V v1.1 Turbo knot schedule (9 sigma knots from 1.0 -> 0.0, shift=6/3, cfg=1.0, Euler).
KNOTS_8STEP_SHIFT6 = "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"

# Canonical filenames produced by `h3cuda bake` inside the mounted models directory (/models).
DEFAULT_CHECKPOINTS: dict[Partition, str] = {
    "fl2va": "dit_fl2va_fp8.safetensors",
    "ref2va": "dit_ref2va_fp8.safetensors",
}

VIDEO_VAE_36L = "video_vae_fp8.safetensors"
AUDIO_VAE_FP32 = "audio_vae_fp32.safetensors"
TEXT_ENCODER_FP8 = "qwen3vl_50l_fp8.safetensors"
TOKENIZER_JSON = "tokenizer.json"


def frame_count(seconds: float, fps: int = DEFAULT_FPS) -> int:
    """Return the exact MiniMax-H3 latent-aligned frame count (17k + 5) for a target duration."""
    if seconds <= 0:
        raise ValueError(f"seconds must be positive, got {seconds}")
    return 17 * max(0, math.ceil((seconds * fps - 5) / 17)) + 5


@dataclass(frozen=True)
class RenderPreset:
    """Blackwell FP8 default preset: 2 dense warmup + 20% Spark (cached mask), 6/8 Taylor skips, VRAM attn cache."""

    attention: AttentionMode = "spark"
    spark_warmup: float = 0.25
    spark_topk: float = 0.20
    spark_reuse_mask: bool = True
    step_skips: int = 2
    attn_cache_skips: int = 1

    def request_options(
        self,
        mode: RenderMode = "broll",
        *,
        checkpoint: str | None = None,
        attention: AttentionMode | None = None,
        step_skips: int | None = None,
        attn_cache_skips: int | None = None,
    ) -> list[str]:
        """Build per-request `options` list for `POST /render` on the `h3cuda` HTTP server."""
        if mode not in ("broll", "fl2va", "ref2va", "presenter"):
            raise ValueError(f"Unsupported render mode: {mode!r}")

        attn = self.attention if attention is None else attention
        if attn not in ("spark", "dense"):
            raise ValueError(f"Unsupported attention mode: {attn!r}")

        skips = self.step_skips if step_skips is None else step_skips
        if not (0 <= skips <= 3):
            raise ValueError(f"step_skips must be between 0 and 3, got {skips}")

        ac_skips = self.attn_cache_skips if attn_cache_skips is None else attn_cache_skips
        if not (0 <= ac_skips <= 2):
            raise ValueError(f"attn_cache_skips must be between 0 and 2, got {ac_skips}")

        opts: list[str] = []
        if checkpoint:
            opts.append(f"checkpoint={checkpoint}")

        opts.append(f"attention={attn}")
        if attn == "spark":
            opts.extend([
                f"spark-warmup={self.spark_warmup}",
                f"spark-topk={self.spark_topk}",
                f"spark-reuse-mask={'on' if self.spark_reuse_mask else 'off'}",
            ])
        opts.append(f"step-skips={skips}")
        opts.append(f"attn-cache-skips={ac_skips}")
        return opts


DEFAULT_PRESET = RenderPreset()


def render_options(
    mode: RenderMode = "broll",
    *,
    checkpoint: str | None = None,
    attention: AttentionMode | None = None,
    step_skips: int | None = None,
    attn_cache_skips: int | None = None,
) -> list[str]:
    """Return the default inference options for a render mode."""
    return DEFAULT_PRESET.request_options(
        mode=mode,
        checkpoint=checkpoint,
        attention=attention,
        step_skips=step_skips,
        attn_cache_skips=attn_cache_skips,
    )
