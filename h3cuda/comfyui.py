"""Minimal ComfyUI custom nodes for the standalone `h3cuda` MiniMax-H3 Blackwell CUDA server.

Install by cloning this repo into `ComfyUI/custom_nodes/h3cuda` and pointing
`server_url` at a running `h3cuda serve` (or Docker container) endpoint.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path, PurePosixPath
from typing import Any

from h3cuda.presets import DEFAULT_HEIGHT, DEFAULT_WIDTH, frame_count, render_options

DEFAULT_SERVER_URL = os.environ.get("H3CUDA_SERVER_URL", "http://127.0.0.1:8765")


def _post_render(server_url: str, payload: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/render"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body).get("error", body)
        except json.JSONDecodeError:
            detail = body or exc.reason
        raise RuntimeError(f"h3cuda server error (HTTP {exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach h3cuda server at {url}: {exc.reason}") from exc
    if isinstance(result, dict) and result.get("ok") is False:
        raise RuntimeError(f"h3cuda render failed: {result.get('error', result)}")
    return result


def _save_comfy_image_png(image_tensor: Any, dst: Path) -> None:
    """Save a ComfyUI IMAGE tensor [B, H, W, C] float32 in [0, 1] to PNG using ffmpeg (no PIL needed)."""
    import numpy as np

    first = image_tensor[0]
    arr = first.detach().float().cpu().numpy() if hasattr(first, "detach") else np.asarray(first, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    rgb = np.clip(np.rint(arr[..., :3] * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = rgb.shape
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-i", "pipe:0", "-frames:v", "1", str(dst),
        ],
        input=np.ascontiguousarray(rgb).tobytes(),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _save_comfy_audio_wav(audio_dict: dict[str, Any], dst: Path) -> None:
    """Save a ComfyUI AUDIO dict {'waveform': [B, C, N], 'sample_rate': int} to 16-bit PCM WAV."""
    import numpy as np

    wf = audio_dict["waveform"]
    sr = int(audio_dict["sample_rate"])
    first = wf[0]
    arr = first.detach().float().cpu().numpy() if hasattr(first, "detach") else np.asarray(first, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    pcm = np.ascontiguousarray(np.clip(np.rint(arr.T * 32767.0), -32768, 32767).astype("<i2"))
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(arr.shape[0])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _decode_mp4_to_comfy_image(mp4_path: Path, width: int, height: int) -> Any:
    """Decode MP4 frames into a ComfyUI IMAGE tensor [F, H, W, 3] float32 in [0, 1]."""
    import numpy as np
    import torch

    if not mp4_path.is_file():
        raise FileNotFoundError(
            f"Rendered MP4 not found at {mp4_path}. If h3cuda runs in Docker, mount a shared folder "
            f"(e.g. -v <host_dir>:/outputs) and set H3CUDA_COMFY_SHARED_DIR=<host_dir> "
            f"and H3CUDA_SERVER_SHARED_DIR=/outputs."
        )

    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(mp4_path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    frame_bytes = width * height * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames <= 0:
        raise RuntimeError(f"Decoded 0 frames ({width}x{height}) from {mp4_path}")
    arr = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, height, width, 3)
    return torch.from_numpy(arr.astype(np.float32) / 255.0)


def _decode_mp4_audio_to_comfy(mp4_path: Path, sample_rate: int = 32000) -> dict[str, Any]:
    """Decode stereo audio track from MP4 into a ComfyUI AUDIO dict (returns empty stereo buffer if silent)."""
    import numpy as np
    import torch

    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(mp4_path),
            "-vn", "-ac", "2", "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0 or not proc.stdout:
        return {"waveform": torch.zeros((1, 2, 0), dtype=torch.float32), "sample_rate": sample_rate}
    samples = np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2).T.copy()
    return {"waveform": torch.from_numpy(samples).unsqueeze(0), "sample_rate": sample_rate}


def build_comfy_payload(
    *,
    prompt: str,
    out_path: Path | str,
    mode: str,
    seconds: float,
    width: int,
    height: int,
    seed: int,
    attention: str,
    step_skips: int,
    first_frame: Path | str | None = None,
    last_frame: Path | str | None = None,
    refs: list[Path | str] | None = None,
    audio: str = "none",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": prompt,
        "mode": mode,
        "size": f"{width}x{height}",
        "frames": frame_count(seconds),
        "seed": int(seed),
        "audio": audio,
        "crf": 18,
        "pix_fmt": "yuv420p",
        "out": str(out_path),
        "options": render_options(mode=mode, attention=attention, step_skips=int(step_skips)),  # type: ignore[arg-type]
    }
    if first_frame is not None:
        payload["first_frame"] = str(first_frame)
    if last_frame is not None:
        payload["last_frame"] = str(last_frame)
    if refs:
        payload["refs"] = [str(p) for p in refs]
    return payload


def _common_inputs() -> dict[str, Any]:
    return {
        "prompt": ("STRING", {"multiline": True, "default": ""}),
        "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 10.0, "step": 0.5}),
        "width": ("INT", {"default": DEFAULT_WIDTH, "min": 256, "max": 1920, "step": 32}),
        "height": ("INT", {"default": DEFAULT_HEIGHT, "min": 256, "max": 1920, "step": 32}),
        "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
        "attention": (["spark", "dense"], {"default": "spark"}),
        "step_skips": ("INT", {"default": 2, "min": 0, "max": 3}),
        "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
    }


def _shared_host_dir() -> Path:
    env_dir = os.environ.get("H3CUDA_COMFY_SHARED_DIR") or os.environ.get("H3CUDA_COMFY_OUTPUT_DIR")
    if env_dir:
        out_dir = Path(env_dir)
    else:
        try:
            import folder_paths  # type: ignore[import-not-found]

            out_dir = Path(folder_paths.get_output_directory())
        except Exception:
            out_dir = Path(tempfile.gettempdir())
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _to_server_path(host_path: Path, host_root: Path) -> str:
    server_root = os.environ.get("H3CUDA_SERVER_SHARED_DIR", "").strip()
    if not server_root:
        return str(host_path)
    rel = host_path.resolve().relative_to(host_root.resolve())
    return str(PurePosixPath(server_root) / rel.as_posix())


def _output_mp4_path(prefix: str, seed: int, host_root: Path | None = None) -> Path:
    out_dir = host_root if host_root is not None else _shared_host_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{prefix}_{seed}_{os.getpid()}_{uuid.uuid4().hex[:8]}.mp4"


class MiniMaxH3BlackwellT2V:
    """Text-to-Video node backed by the standalone `h3cuda` Blackwell CUDA server."""

    CATEGORY = "MiniMax-H3 Blackwell"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "video_path")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": _common_inputs()}

    def generate(
        self,
        prompt: str,
        seconds: float,
        width: int,
        height: int,
        seed: int,
        attention: str,
        step_skips: int,
        server_url: str,
    ) -> tuple[Any, str]:
        shared_dir = _shared_host_dir()
        out_mp4 = _output_mp4_path("h3cuda_t2v", seed, shared_dir)
        payload = build_comfy_payload(
            prompt=prompt, out_path=_to_server_path(out_mp4, shared_dir), mode="broll",
            seconds=seconds, width=width, height=height, seed=seed,
            attention=attention, step_skips=step_skips,
        )
        resp = _post_render(server_url, payload)
        out_w = int(resp.get("width", width))
        out_h = int(resp.get("height", height))
        return (_decode_mp4_to_comfy_image(out_mp4, out_w, out_h), str(out_mp4))


class MiniMaxH3BlackwellI2V:
    """First/Last-Frame Image-to-Video (FL2VA) node backed by `h3cuda`."""

    CATEGORY = "MiniMax-H3 Blackwell"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "video_path")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        req = {"first_frame": ("IMAGE",)}
        req.update(_common_inputs())
        return {"required": req, "optional": {"last_frame": ("IMAGE",)}}

    def generate(
        self,
        first_frame: Any,
        prompt: str,
        seconds: float,
        width: int,
        height: int,
        seed: int,
        attention: str,
        step_skips: int,
        server_url: str,
        last_frame: Any = None,
    ) -> tuple[Any, str]:
        shared_dir = _shared_host_dir()
        out_mp4 = _output_mp4_path("h3cuda_i2v", seed, shared_dir)
        with tempfile.TemporaryDirectory(prefix=".h3cuda_tmp_", dir=str(shared_dir)) as tmp:
            ff_path = Path(tmp) / "first_frame.png"
            _save_comfy_image_png(first_frame, ff_path)
            lf_server_path: str | None = None
            if last_frame is not None:
                lf_path = Path(tmp) / "last_frame.png"
                _save_comfy_image_png(last_frame, lf_path)
                lf_server_path = _to_server_path(lf_path, shared_dir)
            payload = build_comfy_payload(
                prompt=prompt, out_path=_to_server_path(out_mp4, shared_dir), mode="fl2va",
                seconds=seconds, width=width, height=height, seed=seed,
                attention=attention, step_skips=step_skips,
                first_frame=_to_server_path(ff_path, shared_dir),
                last_frame=lf_server_path,
            )
            resp = _post_render(server_url, payload)
        out_w = int(resp.get("width", width))
        out_h = int(resp.get("height", height))
        return (_decode_mp4_to_comfy_image(out_mp4, out_w, out_h), str(out_mp4))


class MiniMaxH3BlackwellRef2VA:
    """Reference-to-Video (Ref2VA) node backed by `h3cuda` — works with or without lip-sync audio."""

    CATEGORY = "MiniMax-H3 Blackwell"
    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "video_path")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        req: dict[str, Any] = {
            "ref_image": ("IMAGE",),
            "audio_mode": (["generate", "forced", "none"], {"default": "generate"}),
        }
        req.update(_common_inputs())
        opt: dict[str, Any] = {
            "ref_audio": ("AUDIO",),
            "ref_image_2": ("IMAGE",),
            "ref_image_3": ("IMAGE",),
        }
        return {"required": req, "optional": opt}

    def generate(
        self,
        ref_image: Any,
        audio_mode: str,
        prompt: str,
        seconds: float,
        width: int,
        height: int,
        seed: int,
        attention: str,
        step_skips: int,
        server_url: str,
        ref_audio: dict[str, Any] | None = None,
        ref_image_2: Any = None,
        ref_image_3: Any = None,
    ) -> tuple[Any, dict[str, Any], str]:
        if audio_mode == "forced" and ref_audio is None:
            raise ValueError(
                "audio_mode='forced' (lip-sync) requires ref_audio; use audio_mode='generate' or 'none' for Ref2VA without lip-sync"
            )
        shared_dir = _shared_host_dir()
        out_mp4 = _output_mp4_path("h3cuda_ref2va", seed, shared_dir)
        with tempfile.TemporaryDirectory(prefix=".h3cuda_tmp_", dir=str(shared_dir)) as tmp:
            refs: list[Path | str] = []
            for idx, img in enumerate((ref_image, ref_image_2, ref_image_3), start=1):
                if img is not None:
                    img_path = Path(tmp) / f"ref_image_{idx}.png"
                    _save_comfy_image_png(img, img_path)
                    refs.append(_to_server_path(img_path, shared_dir))
            if ref_audio is not None:
                wav_path = Path(tmp) / "ref_audio.wav"
                _save_comfy_audio_wav(ref_audio, wav_path)
                refs.append(_to_server_path(wav_path, shared_dir))
            payload = build_comfy_payload(
                prompt=prompt,
                out_path=_to_server_path(out_mp4, shared_dir),
                mode="presenter" if audio_mode == "forced" else "ref2va",
                seconds=seconds,
                width=width,
                height=height,
                seed=seed,
                attention=attention,
                step_skips=step_skips,
                refs=refs,
                audio=audio_mode,
            )
            resp = _post_render(server_url, payload)
        out_w = int(resp.get("width", width))
        out_h = int(resp.get("height", height))
        return (
            _decode_mp4_to_comfy_image(out_mp4, out_w, out_h),
            _decode_mp4_audio_to_comfy(out_mp4),
            str(out_mp4),
        )


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3BlackwellT2V": MiniMaxH3BlackwellT2V,
    "MiniMaxH3BlackwellI2V": MiniMaxH3BlackwellI2V,
    "MiniMaxH3BlackwellRef2VA": MiniMaxH3BlackwellRef2VA,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3BlackwellT2V": "MiniMax-H3 Blackwell (T2V)",
    "MiniMaxH3BlackwellI2V": "MiniMax-H3 Blackwell (I2V / FL2VA)",
    "MiniMaxH3BlackwellRef2VA": "MiniMax-H3 Blackwell (Ref2VA / Lip-Sync)",
}
