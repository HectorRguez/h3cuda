"""Minimal ComfyUI custom nodes for the standalone `h3cuda` MiniMax-H3 Blackwell CUDA server.

Install by cloning this repo into `ComfyUI/custom_nodes/h3cuda` and pointing
`server_url` at a running `h3cuda serve` (or Docker container) endpoint.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import urllib.request
import wave
from pathlib import Path
from typing import Any

from h3cuda.presets import DEFAULT_HEIGHT, DEFAULT_WIDTH, frame_count, render_options

DEFAULT_SERVER_URL = os.environ.get("H3CUDA_SERVER_URL", "http://127.0.0.1:8765")


def _post_render(server_url: str, payload: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/render"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _save_comfy_image_png(image_tensor: Any, dst: Path) -> None:
    """Save a ComfyUI IMAGE tensor [B, H, W, C] float32 in [0, 1] to PNG using ffmpeg (no PIL needed)."""
    import numpy as np

    arr = image_tensor[0].detach().cpu().numpy() if hasattr(image_tensor, "detach") else np.asarray(image_tensor[0])
    rgb = np.clip(np.rint(arr[..., :3] * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = rgb.shape
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-i", "pipe:0", "-frames:v", "1", str(dst),
        ],
        input=rgb.tobytes(),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _save_comfy_audio_wav(audio_dict: dict[str, Any], dst: Path) -> None:
    """Save a ComfyUI AUDIO dict {'waveform': [B, C, N], 'sample_rate': int} to 16-bit PCM WAV."""
    import numpy as np

    wf = audio_dict["waveform"]
    sr = int(audio_dict["sample_rate"])
    arr = wf[0].detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf[0])
    if arr.ndim == 1:
        arr = arr[None, :]
    pcm = np.clip(np.rint(arr.T * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(arr.shape[0])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _decode_mp4_to_comfy_image(mp4_path: Path, width: int, height: int) -> Any:
    """Decode MP4 frames into a ComfyUI IMAGE tensor [F, H, W, 3] float32 in [0, 1]."""
    import numpy as np
    import torch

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
    out_path: Path,
    mode: str,
    seconds: float,
    width: int,
    height: int,
    seed: int,
    attention: str,
    step_skips: int,
    first_frame: Path | None = None,
    refs: list[Path] | None = None,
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


def _output_mp4_path(prefix: str, seed: int) -> Path:
    out_dir = Path(os.environ.get("H3CUDA_COMFY_OUTPUT_DIR", tempfile.gettempdir()))
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{prefix}_{seed}_{os.getpid()}.mp4"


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
        out_mp4 = _output_mp4_path("h3cuda_t2v", seed)
        payload = build_comfy_payload(
            prompt=prompt, out_path=out_mp4, mode="broll",
            seconds=seconds, width=width, height=height, seed=seed,
            attention=attention, step_skips=step_skips,
        )
        _post_render(server_url, payload)
        return (_decode_mp4_to_comfy_image(out_mp4, width, height), str(out_mp4))


class MiniMaxH3BlackwellI2V:
    """First-Frame Image-to-Video (FL2VA) node backed by `h3cuda`."""

    CATEGORY = "MiniMax-H3 Blackwell"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "video_path")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        req = {"first_frame": ("IMAGE",)}
        req.update(_common_inputs())
        return {"required": req}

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
    ) -> tuple[Any, str]:
        out_mp4 = _output_mp4_path("h3cuda_i2v", seed)
        with tempfile.TemporaryDirectory(prefix="h3cuda_comfy_") as tmp:
            ff_path = Path(tmp) / "first_frame.png"
            _save_comfy_image_png(first_frame, ff_path)
            payload = build_comfy_payload(
                prompt=prompt, out_path=out_mp4, mode="fl2va",
                seconds=seconds, width=width, height=height, seed=seed,
                attention=attention, step_skips=step_skips, first_frame=ff_path,
            )
            _post_render(server_url, payload)
        return (_decode_mp4_to_comfy_image(out_mp4, width, height), str(out_mp4))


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
        out_mp4 = _output_mp4_path("h3cuda_ref2va", seed)
        with tempfile.TemporaryDirectory(prefix="h3cuda_comfy_") as tmp:
            refs: list[Path] = []
            for idx, img in enumerate((ref_image, ref_image_2, ref_image_3), start=1):
                if img is not None:
                    img_path = Path(tmp) / f"ref_image_{idx}.png"
                    _save_comfy_image_png(img, img_path)
                    refs.append(img_path)
            if ref_audio is not None:
                wav_path = Path(tmp) / "ref_audio.wav"
                _save_comfy_audio_wav(ref_audio, wav_path)
                refs.append(wav_path)
            payload = build_comfy_payload(
                prompt=prompt,
                out_path=out_mp4,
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
            _post_render(server_url, payload)
        return (
            _decode_mp4_to_comfy_image(out_mp4, width, height),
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
