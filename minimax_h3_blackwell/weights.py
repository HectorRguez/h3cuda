"""Weight download and offline 8-step v1.1 LoRA folding (zero PyTorch)."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LIGHTX2V_REV = "30f485ed874aa44c8183348ad361c5eabad318da"


@dataclass(frozen=True)
class WeightSpec:
    repo: str
    filename: str
    dest_rel: str
    revision: str | None = None


BASE_DOWNLOADS: tuple[WeightSpec, ...] = (
    WeightSpec(
        "Comfy-Org/MiniMax-H3",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ),
    WeightSpec(
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
    ),
    WeightSpec(
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    ),
    WeightSpec(
        "Comfy-Org/MiniMax-H3",
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    ),
    WeightSpec(
        "Comfy-Org/MiniMax-H3",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    ),
    WeightSpec(
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        "loras/minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        revision=LIGHTX2V_REV,
    ),
    WeightSpec(
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        revision=LIGHTX2V_REV,
    ),
)

BAKE_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "loras/minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        "diffusion_models/minimax-h3-fl2va-v11-8step-int8.safetensors",
    ),
    (
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        "diffusion_models/minimax-h3-ref2va-v11-8step-int8.safetensors",
    ),
)


def prepare_weights(
    models_dir: Path,
    *,
    engine_bin: Path = Path("/opt/tela/bin/tela"),
    bake_int8: bool = True,
) -> dict[str, Any]:
    """Download pinned base INT8 weights from HuggingFace and pre-fold 8-step v1.1 Turbo LoRAs."""
    from huggingface_hub import hf_hub_download

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    for spec in BASE_DOWNLOADS:
        dst = models_dir / spec.dest_rel
        if dst.is_file() and dst.stat().st_size > 1_000_000:
            continue
        local = hf_hub_download(spec.repo, spec.filename, revision=spec.revision, local_dir="/tmp/hf_h3_dl")
        shutil.move(local, str(dst))
        downloaded.append(spec.dest_rel)

    baked: list[str] = []
    if bake_int8:
        for base_rel, lora_rel, out_rel in BAKE_PAIRS:
            out_path = models_dir / out_rel
            if out_path.is_file():
                continue
            subprocess.run(
                [
                    str(engine_bin), "quantize",
                    "--checkpoint", str(models_dir / base_rel),
                    "--lora", f"{models_dir / lora_rel}:1.0",
                    "--format", "int8",
                    "--out", str(out_path),
                ],
                check=True,
            )
            baked.append(out_path.name)

    return {"downloaded": downloaded, "baked": baked}
