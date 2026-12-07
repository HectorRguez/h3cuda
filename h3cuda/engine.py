"""Process and HTTP client wrapper around the standalone `h3cuda` Blackwell CUDA server."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from h3cuda.presets import (
    DEFAULT_CHECKPOINTS,
    DEFAULT_HEIGHT,
    DEFAULT_PRESET,
    DEFAULT_WIDTH,
    KNOTS_8STEP_SHIFT6,
    AttentionMode,
    Partition,
    RenderMode,
    frame_count,
    render_options,
)


@dataclass
class ServerConfig:
    models_dir: Path = Path("/models")
    cache_dir: Path = Path("/cache")
    engine_bin: Path = Path(os.environ.get("H3CUDA_BIN", "/opt/h3cuda/bin/h3cuda"))
    partition: Partition = "fl2va"
    listen: str = "127.0.0.1:8765"
    checkpoint: str | None = None
    attention: AttentionMode = DEFAULT_PRESET.attention
    cuda_graph: str = "on"
    knots: str = KNOTS_8STEP_SHIFT6
    step_skips: int = DEFAULT_PRESET.step_skips
    attn_cache_skips: int = DEFAULT_PRESET.attn_cache_skips
    cuda_cache_path: Path | None = None
    extra_args: tuple[str, ...] = ()

    def resolve_checkpoint(self, partition: Partition | None = None) -> Path:
        if self.checkpoint and (partition is None or partition == self.partition):
            p = Path(self.checkpoint)
            return p if p.is_absolute() else self.models_dir / p
        part = partition or self.partition
        return self.models_dir / DEFAULT_CHECKPOINTS[part]

    def build_command(self) -> list[str]:
        if self.attention not in ("spark", "dense"):
            raise ValueError(f"attention must be 'spark' or 'dense', got {self.attention!r}")
        if not (0 <= self.step_skips <= 3):
            raise ValueError(f"step_skips must be between 0 and 3, got {self.step_skips}")
        if not (0 <= self.attn_cache_skips <= 2):
            raise ValueError(f"attn_cache_skips must be between 0 and 2, got {self.attn_cache_skips}")
        ckpt = self.resolve_checkpoint()
        cmd = [
            str(self.engine_bin),
            "serve",
            "--models", str(self.models_dir),
            "--partition", self.partition,
            "--checkpoint", str(ckpt),
            "--attention", self.attention,
            "--spark-warmup", str(DEFAULT_PRESET.spark_warmup),
            "--spark-topk", str(DEFAULT_PRESET.spark_topk),
            "--spark-reuse-mask", "on" if DEFAULT_PRESET.spark_reuse_mask else "off",
            "--step-skips", str(self.step_skips),
            "--attn-cache-skips", str(self.attn_cache_skips),
            "--knots", self.knots,
            "--cuda-graph", self.cuda_graph,
            "--listen", self.listen,
        ]
        cmd.extend(self.extra_args)
        return cmd

    def build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["H3CUDA_MODELS"] = str(self.models_dir)
        env["H3CUDA_CACHE"] = str(self.cache_dir)
        cache_path = self.cuda_cache_path or (self.cache_dir / "nv_compute_cache_sm120")
        env.setdefault("CUDA_CACHE_PATH", str(cache_path))
        env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
        return env


class H3Server:
    """Lifecycle manager and typed `/render` client for the standalone `h3cuda` CUDA server."""

    def __init__(self, config: ServerConfig):
        self.config = config
        self._proc: subprocess.Popen[str] | None = None
        self._client: httpx.Client | None = None

    @property
    def base_url(self) -> str:
        host_port = self.config.listen
        if host_port.startswith("0.0.0.0:"):
            host_port = "127.0.0.1:" + host_port.split(":", 1)[1]
        return f"http://{host_port}"

    def start(self, ready_timeout: float = 300.0) -> dict[str, Any]:
        if self._proc is not None:
            raise RuntimeError("H3Server is already running")
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        env = self.config.build_env()
        Path(env["CUDA_CACHE_PATH"]).mkdir(parents=True, exist_ok=True)
        cmd = self.config.build_command()
        self._proc = subprocess.Popen(cmd, env=env, start_new_session=True)
        self._client = httpx.Client(base_url=self.base_url, timeout=600.0)
        return self.wait_ready(timeout=ready_timeout)

    def wait_ready(self, timeout: float = 300.0) -> dict[str, Any]:
        assert self._client is not None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"h3cuda server exited prematurely with code {self._proc.returncode}")
            try:
                resp = self._client.get("/health", timeout=2.0)
                if resp.status_code == 200:
                    return resp.json()
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise TimeoutError(f"h3cuda server did not pass /health within {timeout:.1f}s")

    def render(
        self,
        *,
        prompt: str,
        out: Path | str,
        seconds: float | None = None,
        frames: int | None = None,
        mode: RenderMode = "broll",
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int = 42,
        first_frame: Path | str | None = None,
        refs: list[Path | str] | None = None,
        audio: str | None = None,
        crf: int = 18,
        pix_fmt: str = "yuv420p",
        checkpoint: str | None = None,
        attention: AttentionMode | None = None,
        step_skips: int | None = None,
        attn_cache_skips: int | None = None,
        extra_options: list[str] | None = None,
    ) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("H3Server is not started")

        if frames is not None and seconds is not None:
            raise ValueError("Pass either `frames` or `seconds`, not both")
        resolved_frames = frames if frames is not None else frame_count(seconds if seconds is not None else 10.0)

        target_ckpt = checkpoint
        if target_ckpt is None and mode in ("ref2va", "presenter") and self.config.partition != "ref2va":
            target_ckpt = str(self.config.resolve_checkpoint("ref2va"))
        elif target_ckpt is None and mode in ("broll", "fl2va") and self.config.partition != "fl2va":
            target_ckpt = str(self.config.resolve_checkpoint("fl2va"))

        resolved_attn = self.config.attention if attention is None else attention
        resolved_skips = self.config.step_skips if step_skips is None else step_skips
        resolved_ac = self.config.attn_cache_skips if attn_cache_skips is None else attn_cache_skips
        options = render_options(
            mode=mode,
            checkpoint=target_ckpt,
            attention=resolved_attn,
            step_skips=resolved_skips,
            attn_cache_skips=resolved_ac,
        )
        if extra_options:
            options.extend(extra_options)

        audio_exts = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".aif")
        has_audio_ref = bool(refs) and any(str(r).lower().endswith(audio_exts) for r in refs)
        if audio is not None:
            resolved_audio = audio
        elif mode == "presenter":
            resolved_audio = "forced" if has_audio_ref else "generate"
        elif mode == "ref2va":
            resolved_audio = "generate"
        else:
            resolved_audio = "none"

        payload: dict[str, Any] = {
            "prompt": prompt,
            "mode": mode,
            "size": f"{width}x{height}",
            "frames": resolved_frames,
            "seed": seed,
            "audio": resolved_audio,
            "crf": crf,
            "pix_fmt": pix_fmt,
            "out": str(out),
            "options": options,
        }
        if first_frame is not None:
            payload["first_frame"] = str(first_frame)
        if refs:
            payload["refs"] = [str(r) for r in refs]

        resp = self._client.post("/render", json=payload)
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._proc is not None:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self._proc = None

    def __enter__(self) -> H3Server:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
