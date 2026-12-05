"""Process and HTTP client wrapper around `tela serve`."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from minimax_h3_tela.presets import (
    DEFAULT_CHECKPOINTS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    KNOTS_8STEP_SHIFT6,
    VIDEO_VAE_36L,
    VIDEO_VAE_LIGHT12L,
    Partition,
    RenderMode,
    Track,
    mode_b_options,
)


@dataclass
class ServerConfig:
    models_dir: Path = Path("/models")
    cache_dir: Path = Path("/cache")
    tela_bin: Path = Path(os.environ.get("TELA_BIN", "/opt/tela/bin/tela"))
    partition: Partition = "fl2va"
    track: Track = "int8"
    lightvae: bool = True
    listen: str = "127.0.0.1:8765"
    checkpoint: str | None = None
    cuda_graph: str = "auto"
    knots: str = KNOTS_8STEP_SHIFT6
    cuda_cache_path: Path | None = None
    extra_args: tuple[str, ...] = ()

    def resolve_checkpoint(self, partition: Partition | None = None) -> Path:
        if self.checkpoint and (partition is None or partition == self.partition):
            p = Path(self.checkpoint)
            return p if p.is_absolute() else self.models_dir / p
        part = partition or self.partition
        return self.models_dir / DEFAULT_CHECKPOINTS[(part, self.track)]

    def build_command(self) -> list[str]:
        ckpt = self.resolve_checkpoint()
        quant_dit = "nvfp4" if self.track == "nvfp4" else "int8"
        cmd = [
            str(self.tela_bin),
            "serve",
            "--models", str(self.models_dir),
            "--checkpoint", str(ckpt),
            "--quant", f"dit={quant_dit}",
            "--quant", "vae-video-dec=int8",
            "--quant", "text=int8",
            "--sampler", "euler",
            "--cfg", "1.0",
            "--shift", "6/3",
            "--knots", self.knots,
            "--spark", "on",
            "--spark-warmup", "0.125",
            "--spark-topk", "0.12",
            "--spark-topk-late", "0.08",
            "--radial-warmup", "4",
            "--reblock-reuse-all", "on",
            "--step-cache", "taylor",
            "--taylor-skips", "3",
            "--step-cache-alpha", "0.0",
            "--pv-tau", "-9.0",
            "--vae-tileshare", "4" if self.lightvae else "6",
            "--cuda-graph", self.cuda_graph,
            "--lora", "none",
            "--listen", self.listen,
        ]
        if self.lightvae:
            cmd.extend([
                "--video-vae", str(self.models_dir / VIDEO_VAE_36L),
                "--video-vae-decode", str(self.models_dir / VIDEO_VAE_LIGHT12L),
            ])
        cmd.extend(self.extra_args)
        return cmd

    def build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["TELA_MODELS"] = str(self.models_dir)
        env["TELA_CACHE"] = str(self.cache_dir)
        env["TELA_OVERWRITE"] = "1"
        cache_path = self.cuda_cache_path or (self.cache_dir / "nv_compute_cache_sm120")
        env.setdefault("CUDA_CACHE_PATH", str(cache_path))
        env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
        return env


class TelaServer:
    """Lifecycle manager and typed `/render` client for a local `tela serve` process."""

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
            raise RuntimeError("TelaServer is already running")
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
                raise RuntimeError(f"tela serve exited prematurely with code {self._proc.returncode}")
            try:
                resp = self._client.get("/health", timeout=2.0)
                if resp.status_code == 200:
                    return resp.json()
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise TimeoutError(f"tela serve did not pass /health within {timeout:.1f}s")

    def render(
        self,
        *,
        prompt: str,
        out: Path | str,
        frames: int = 243,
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
        extra_options: list[str] | None = None,
    ) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("TelaServer is not started")

        target_ckpt = checkpoint
        if target_ckpt is None and mode == "presenter" and self.config.partition != "ref2va":
            target_ckpt = str(self.config.resolve_checkpoint("ref2va"))
        elif target_ckpt is None and mode in ("broll", "fl2va") and self.config.partition != "fl2va":
            target_ckpt = str(self.config.resolve_checkpoint("fl2va"))

        options = mode_b_options(mode=mode, lightvae=self.config.lightvae, checkpoint=target_ckpt)
        if extra_options:
            options.extend(extra_options)

        resolved_audio = audio if audio is not None else ("forced" if mode == "presenter" else "none")
        payload: dict[str, Any] = {
            "prompt": prompt,
            "size": f"{width}x{height}",
            "frames": frames,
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

    def __enter__(self) -> TelaServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
