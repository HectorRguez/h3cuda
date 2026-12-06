"""Download official MiniMaxAI/MiniMax-H3 + LightX2V Turbo LoRAs and bake native Blackwell FP8 weights (zero PyTorch)."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minimax_h3_blackwell.presets import (
    AUDIO_VAE_FP32,
    DEFAULT_CHECKPOINTS,
    TEXT_ENCODER_FP8,
    TOKENIZER_JSON,
    VIDEO_VAE_36L,
)

OFFICIAL_H3_REPO = "MiniMaxAI/MiniMax-H3"
LIGHTX2V_REPO = "lightx2v/Minimax-h3-Turbo"
LIGHTX2V_REV = "30f485ed874aa44c8183348ad361c5eabad318da"


@dataclass(frozen=True)
class LoraSpec:
    partition: str
    repo: str
    filename: str
    revision: str | None = None


TURBO_LORAS: tuple[LoraSpec, ...] = (
    LoraSpec(
        partition="fl2va",
        repo=LIGHTX2V_REPO,
        filename="minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors",
        revision=LIGHTX2V_REV,
    ),
    LoraSpec(
        partition="ref2va",
        repo=LIGHTX2V_REPO,
        filename="minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors",
        revision=LIGHTX2V_REV,
    ),
)

BAKED_ARTIFACTS: tuple[str, ...] = (
    DEFAULT_CHECKPOINTS["fl2va"],
    DEFAULT_CHECKPOINTS["ref2va"],
    TEXT_ENCODER_FP8,
    VIDEO_VAE_36L,
    AUDIO_VAE_FP32,
    TOKENIZER_JSON,
)


def _find_tokenizer_in_snapshot(snapshot_dir: Path) -> Path | None:
    for rel in (
        "FL2VA/tokenizer/tokenizer.json",
        "FL2VA/text_encoder/tokenizer.json",
        "tokenizer/tokenizer.json",
        "text_encoder/tokenizer.json",
        "tokenizer.json",
    ):
        p = snapshot_dir / rel
        if p.is_file():
            return p
    return None


def prepare_weights(
    models_dir: Path,
    *,
    engine_bin: Path = Path(os.environ.get("H3CUDA_BIN", "/opt/h3cuda/bin/h3cuda")),
    hf_dir: Path | None = None,
    bake_fp8: bool = True,
) -> dict[str, Any]:
    """Download official MiniMaxAI/MiniMax-H3 checkpoints + LightX2V Turbo LoRAs and run `h3cuda bake`."""
    models_dir.mkdir(parents=True, exist_ok=True)

    missing_baked = [name for name in BAKED_ARTIFACTS if not (models_dir / name).is_file()]
    if bake_fp8 and not missing_baked:
        return {"downloaded": [], "baked": [], "status": "up_to_date"}

    from huggingface_hub import hf_hub_download, snapshot_download

    downloaded: list[str] = []
    if hf_dir is not None and hf_dir.is_dir():
        snapshot_dir = hf_dir
    else:
        snapshot_dir = Path(
            snapshot_download(
                repo_id=OFFICIAL_H3_REPO,
                local_dir=str(hf_dir) if hf_dir is not None else None,
            )
        )
        downloaded.append(OFFICIAL_H3_REPO)

    lora_dir = models_dir / "_loras"
    lora_dir.mkdir(parents=True, exist_ok=True)
    lora_paths: dict[str, Path] = {}
    for spec in TURBO_LORAS:
        dst = lora_dir / spec.filename
        if not (dst.is_file() and dst.stat().st_size > 1_000_000):
            local = hf_hub_download(
                spec.repo,
                spec.filename,
                revision=spec.revision,
                local_dir=str(lora_dir),
            )
            if Path(local).resolve() != dst.resolve():
                shutil.move(local, str(dst))
            downloaded.append(spec.filename)
        lora_paths[spec.partition] = dst

    baked: list[str] = []
    if bake_fp8:
        cmd = [
            str(engine_bin),
            "bake",
            "--hf-dir", str(snapshot_dir),
            "--out-dir", str(models_dir),
            "--fl2va-lora", str(lora_paths["fl2va"]),
            "--ref2va-lora", str(lora_paths["ref2va"]),
        ]
        subprocess.run(cmd, check=True)

        tok_dst = models_dir / TOKENIZER_JSON
        if not tok_dst.is_file():
            tok_src = _find_tokenizer_in_snapshot(snapshot_dir)
            if tok_src is not None:
                shutil.copy2(tok_src, tok_dst)

        baked = [name for name in BAKED_ARTIFACTS if (models_dir / name).is_file()]

    return {"downloaded": downloaded, "baked": baked}
