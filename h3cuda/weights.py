"""Download MiniMaxAI/MiniMax-H3 + LightX2V Turbo LoRAs and bake FP8 weights."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from h3cuda.presets import (
    AUDIO_VAE_FP32,
    DEFAULT_CHECKPOINTS,
    TEXT_ENCODER_FP8,
    TOKENIZER_JSON,
    VIDEO_VAE_36L,
)

OFFICIAL_H3_REPO = "MiniMaxAI/MiniMax-H3"
LIGHTX2V_REPO = "lightx2v/Minimax-h3-Turbo"
LIGHTX2V_REV = "30f485ed874aa44c8183348ad361c5eabad318da"

PartitionSelection = Literal["both", "fl2va", "ref2va"]

HF_COMPONENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "video_vae": (
        "FL2VA/video_vae/*.safetensors",
        "FL2VA/video_vae/source/*.safetensors",
        "FL2VA/video_vae/**/*.json",
        "FL2VA/video_vae/*.json",
    ),
    "audio_vae": (
        "FL2VA/audio_vae/*.safetensors",
        "FL2VA/audio_vae/*.json",
    ),
    "text_encoder": (
        "FL2VA/text_encoder/*.safetensors",
        "FL2VA/text_encoder/*.json",
        "FL2VA/tokenizer/tokenizer.json",
    ),
    "fl2va": (
        "FL2VA/transformer/*.safetensors",
        "FL2VA/transformer/*.json",
    ),
    "ref2va": (
        "Ref2VA/transformer/*.safetensors",
        "Ref2VA/transformer/*.json",
    ),
}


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


def required_artifacts(partitions: PartitionSelection = "both") -> tuple[str, ...]:
    if partitions not in ("both", "fl2va", "ref2va"):
        raise ValueError(f"partitions must be 'both', 'fl2va', or 'ref2va', got {partitions!r}")
    out: list[str] = []
    if partitions in ("both", "fl2va"):
        out.append(DEFAULT_CHECKPOINTS["fl2va"])
    if partitions in ("both", "ref2va"):
        out.append(DEFAULT_CHECKPOINTS["ref2va"])
    out.extend([TEXT_ENCODER_FP8, VIDEO_VAE_36L, AUDIO_VAE_FP32, TOKENIZER_JSON])
    return tuple(out)


def _download_lora(
    spec: LoraSpec,
    lora_dir: Path,
    hf_hub_download: Any,
    downloaded: list[str],
    *,
    cache_dir: Path | None = None,
) -> Path:
    lora_dir.mkdir(parents=True, exist_ok=True)
    dst = lora_dir / spec.filename
    if not (dst.is_file() and dst.stat().st_size > 1_000_000):
        kwargs: dict[str, Any] = {"revision": spec.revision, "local_dir": str(lora_dir)}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        local = hf_hub_download(spec.repo, spec.filename, **kwargs)
        if Path(local).resolve() != dst.resolve():
            shutil.move(local, str(dst))
        downloaded.append(spec.filename)
    return dst


def _prepare_weights_low_disk(
    models_dir: Path,
    *,
    engine_bin: Path,
    partitions: PartitionSelection,
    hf_hub_download: Any,
    snapshot_download: Any,
) -> dict[str, Any]:
    """Download, bake, and clean up one component at a time to fit ~200 GB disks (e.g. Colab)."""
    downloaded: list[str] = []
    stage_root = models_dir / "_hf_stage"
    lora_specs = {s.partition: s for s in TURBO_LORAS}

    def run_stage(
        label: str,
        patterns: list[str],
        bake_flags: list[str],
        *,
        copy_tokenizer: bool = False,
        lora_spec: LoraSpec | None = None,
        lora_flag: str | None = None,
    ) -> None:
        if stage_root.exists():
            shutil.rmtree(stage_root)
        snap_dir = stage_root / "snap"
        cache_dir = stage_root / "cache"
        snap_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=OFFICIAL_H3_REPO,
                local_dir=str(snap_dir),
                cache_dir=str(cache_dir),
                allow_patterns=patterns,
            )
            downloaded.append(f"{OFFICIAL_H3_REPO}:{label}")
            cmd = [str(engine_bin), "bake", "--hf-dir", str(snap_dir), "--out-dir", str(models_dir)]
            if lora_spec is not None and lora_flag is not None:
                lora_path = _download_lora(
                    lora_spec, stage_root / "loras", hf_hub_download, downloaded, cache_dir=cache_dir
                )
                cmd.extend([lora_flag, str(lora_path)])
            cmd.extend(bake_flags)
            subprocess.run(cmd, check=True)
            if copy_tokenizer:
                tok_dst = models_dir / TOKENIZER_JSON
                if not tok_dst.is_file():
                    tok_src = _find_tokenizer_in_snapshot(snap_dir)
                    if tok_src is not None:
                        shutil.copy2(tok_src, tok_dst)
        finally:
            if stage_root.exists():
                shutil.rmtree(stage_root)

    # 1. Smallest components first (Video VAE ~10.4 GB + Audio VAE ~0.6 GB)
    need_vvae = not (models_dir / VIDEO_VAE_36L).is_file()
    need_avae = not (models_dir / AUDIO_VAE_FP32).is_file()
    if need_vvae or need_avae:
        pats: list[str] = []
        flags = ["--no-fl2va", "--no-ref2va", "--no-text"]
        if need_vvae:
            pats.extend(HF_COMPONENT_PATTERNS["video_vae"])
        else:
            flags.append("--no-video-vae")
        if need_avae:
            pats.extend(HF_COMPONENT_PATTERNS["audio_vae"])
        else:
            flags.append("--no-audio-vae")
        run_stage("vaes", pats, flags)

    # 2. Text encoder (~66.7 GB -> ~31.5 GB baked)
    if not (models_dir / TEXT_ENCODER_FP8).is_file() or not (models_dir / TOKENIZER_JSON).is_file():
        run_stage(
            "text_encoder",
            list(HF_COMPONENT_PATTERNS["text_encoder"]),
            ["--no-fl2va", "--no-ref2va", "--no-video-vae", "--no-audio-vae"],
            copy_tokenizer=True,
        )

    # 3. FL2VA DiT (~66.3 GB -> ~21.2 GB baked)
    if partitions in ("both", "fl2va") and not (models_dir / DEFAULT_CHECKPOINTS["fl2va"]).is_file():
        run_stage(
            "fl2va",
            list(HF_COMPONENT_PATTERNS["fl2va"]),
            ["--no-ref2va", "--no-text", "--no-video-vae", "--no-audio-vae"],
            lora_spec=lora_specs["fl2va"],
            lora_flag="--fl2va-lora",
        )

    # 4. Ref2VA DiT (~66.3 GB -> ~21.2 GB baked)
    if partitions in ("both", "ref2va") and not (models_dir / DEFAULT_CHECKPOINTS["ref2va"]).is_file():
        run_stage(
            "ref2va",
            list(HF_COMPONENT_PATTERNS["ref2va"]),
            ["--no-fl2va", "--no-text", "--no-video-vae", "--no-audio-vae"],
            lora_spec=lora_specs["ref2va"],
            lora_flag="--ref2va-lora",
        )

    expected = required_artifacts(partitions)
    baked = [name for name in expected if (models_dir / name).is_file()]
    return {"downloaded": downloaded, "baked": baked}


def prepare_weights(
    models_dir: Path,
    *,
    engine_bin: Path = Path(os.environ.get("H3CUDA_BIN", "/opt/h3cuda/bin/h3cuda")),
    hf_dir: Path | None = None,
    bake_fp8: bool = True,
    partitions: PartitionSelection = "both",
    low_disk: bool = False,
) -> dict[str, Any]:
    """Download official MiniMaxAI/MiniMax-H3 checkpoints + LightX2V Turbo LoRAs and run `h3cuda bake`."""
    models_dir.mkdir(parents=True, exist_ok=True)
    expected = required_artifacts(partitions)

    missing_baked = [name for name in expected if not (models_dir / name).is_file()]
    if bake_fp8 and not missing_baked:
        return {"downloaded": [], "baked": [], "status": "up_to_date"}

    from huggingface_hub import hf_hub_download, snapshot_download

    if low_disk and bake_fp8 and (hf_dir is None or not hf_dir.is_dir()):
        return _prepare_weights_low_disk(
            models_dir,
            engine_bin=engine_bin,
            partitions=partitions,
            hf_hub_download=hf_hub_download,
            snapshot_download=snapshot_download,
        )

    allow_patterns: list[str] = [
        *HF_COMPONENT_PATTERNS["video_vae"],
        *HF_COMPONENT_PATTERNS["audio_vae"],
        *HF_COMPONENT_PATTERNS["text_encoder"],
    ]
    if partitions in ("both", "fl2va"):
        allow_patterns.extend(HF_COMPONENT_PATTERNS["fl2va"])
    if partitions in ("both", "ref2va"):
        allow_patterns.extend(HF_COMPONENT_PATTERNS["ref2va"])

    downloaded: list[str] = []
    if hf_dir is not None and hf_dir.is_dir():
        snapshot_dir = hf_dir
    else:
        snapshot_dir = Path(
            snapshot_download(
                repo_id=OFFICIAL_H3_REPO,
                local_dir=str(hf_dir) if hf_dir is not None else None,
                allow_patterns=allow_patterns,
            )
        )
        downloaded.append(OFFICIAL_H3_REPO)

    lora_dir = models_dir / "_loras"
    lora_paths: dict[str, Path] = {}
    for spec in TURBO_LORAS:
        if partitions != "both" and spec.partition != partitions:
            continue
        lora_paths[spec.partition] = _download_lora(spec, lora_dir, hf_hub_download, downloaded)

    baked: list[str] = []
    if bake_fp8:
        cmd = [
            str(engine_bin),
            "bake",
            "--hf-dir", str(snapshot_dir),
            "--out-dir", str(models_dir),
        ]
        if "fl2va" in lora_paths:
            cmd.extend(["--fl2va-lora", str(lora_paths["fl2va"])])
        else:
            cmd.append("--no-fl2va")
        if "ref2va" in lora_paths:
            cmd.extend(["--ref2va-lora", str(lora_paths["ref2va"])])
        else:
            cmd.append("--no-ref2va")
        subprocess.run(cmd, check=True)

        tok_dst = models_dir / TOKENIZER_JSON
        if not tok_dst.is_file():
            tok_src = _find_tokenizer_in_snapshot(snapshot_dir)
            if tok_src is not None:
                shutil.copy2(tok_src, tok_dst)

        baked = [name for name in expected if (models_dir / name).is_file()]

    return {"downloaded": downloaded, "baked": baked}
