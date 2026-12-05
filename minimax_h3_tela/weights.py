"""Weight preparation and pure-NumPy LightVAE-12L ConvRot-256 INT8 converter (zero PyTorch)."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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


def convrot256_matrix() -> np.ndarray:
    """Return the symmetric orthogonal 256x256 ConvRot-256 matrix (R4^⊗4)."""
    r4 = 0.5 * np.array(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    h16 = np.kron(r4, r4)
    return np.kron(h16, h16).astype(np.float32, copy=False)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE bfloat16 (round-to-nearest-even) stored as uint16."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 bfloat16 buffer to float32."""
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _read_safetensors_raw(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def _load_tensor_f32(fp, info: dict[str, Any], data_start: int) -> np.ndarray:
    dtype = info["dtype"]
    shape = tuple(info["shape"])
    off0, off1 = info["data_offsets"]
    fp.seek(data_start + off0)
    raw = fp.read(off1 - off0)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "BF16":
        return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(shape)
    if dtype == "I8":
        return np.frombuffer(raw, dtype=np.int8).reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def _write_safetensors_typed(
    path: Path,
    tensors: dict[str, tuple[str, np.ndarray]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a safetensors file supporting F32, F16, BF16 (as uint16), and I8 with zero PyTorch."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata

    offset = 0
    ordered_chunks: list[bytes] = []
    for name in sorted(tensors.keys()):
        st_dtype, arr = tensors[name]
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        ordered_chunks.append(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in ordered_chunks:
            f.write(chunk)


def quantize_convrot_int8(w_f32: np.ndarray, h256: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate weight rows by ConvRot-256 and quantize symmetrically per-row to INT8."""
    rows, cols = w_f32.shape
    if cols % 256 != 0:
        raise ValueError(f"Weight cols={cols} is not divisible by 256")
    w_rot = (w_f32.reshape(rows, cols // 256, 256) @ h256).reshape(rows, cols)
    peak = np.maximum(np.max(np.abs(w_rot), axis=1), 1e-30).astype(np.float32)
    scale = (peak / 127.0).astype(np.float32)
    codes = np.clip(np.rint(w_rot / scale[:, None]), -127, 127).astype(np.int8)
    return codes, scale


def convert_lightvae_to_convrot_int8(
    src_path: Path,
    dst_path: Path,
    *,
    swap_w1: bool = True,
) -> dict[str, Any]:
    """Convert a 12-layer LightVAE BF16/FP16 safetensors decoder into `tela` ConvRot-256 INT8.

    Pure NumPy implementation (zero PyTorch):
      - Head-interleaves `to_q`/`to_k`/`to_v` into `to_qkv` (`[32, 3, 64, 2048] -> [6144, 2048]`)
      - Swaps `[up, gate] -> [gate, up]` on `ff.w1` (verified 0.993-1.000 cosine vs 36L reference)
      - Applies orthogonal ConvRot-256 (R4^⊗4) + per-row INT8 quantization on all linear layers
    """
    header, data_start = _read_safetensors_raw(src_path)
    h256 = convrot256_matrix()
    out: dict[str, tuple[str, np.ndarray]] = {}

    with src_path.open("rb") as fp:
        def get(key: str) -> np.ndarray:
            if key not in header:
                raise KeyError(f"Missing expected LightVAE tensor {key!r} in {src_path}")
            return _load_tensor_f32(fp, header[key], data_start)

        static_f32 = [
            ("latents_mean", "latents_mean"),
            ("latents_std", "latents_std"),
            ("post_quant_conv.weight", "post_quant_conv.weight"),
            ("post_quant_conv.bias", "post_quant_conv.bias"),
            ("decoder.x_embedder.weight", "decoder.proj_in.weight"),
            ("decoder.x_embedder.bias", "decoder.proj_in.bias"),
            ("decoder.register_tokens", "decoder.register_tokens"),
            ("decoder.norm_out.weight", "decoder.norm_out.weight"),
            ("decoder.norm_out.bias", "decoder.norm_out.bias"),
            ("decoder.proj_out.bias", "decoder.proj_out.bias"),
        ]
        for dst_k, src_k in static_f32:
            out[dst_k] = ("F32", get(src_k).astype(np.float32))
        out["decoder.proj_out.weight"] = ("F16", get("decoder.proj_out.weight").astype(np.float16))

        n_layers = 0
        while f"decoder.transformer_blocks.{n_layers}.norm1.weight" in header:
            n_layers += 1
        if n_layers == 0:
            raise ValueError(f"No decoder.transformer_blocks.* found in {src_path}")

        for layer in range(n_layers):
            sp = f"decoder.transformer_blocks.{layer}"
            for k in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
                out[f"{sp}.{k}"] = ("F32", get(f"{sp}.{k}").astype(np.float32))

            qw, kw, vw = get(f"{sp}.attn.to_q.weight"), get(f"{sp}.attn.to_k.weight"), get(f"{sp}.attn.to_v.weight")
            qb, kb, vb = get(f"{sp}.attn.to_q.bias"), get(f"{sp}.attn.to_k.bias"), get(f"{sp}.attn.to_v.bias")
            d_out, d_in = qw.shape
            heads = 32
            head_dim = d_out // heads
            qkv_w = np.stack(
                [qw.reshape(heads, head_dim, d_in), kw.reshape(heads, head_dim, d_in), vw.reshape(heads, head_dim, d_in)],
                axis=1,
            ).reshape(3 * d_out, d_in)
            qkv_b = np.stack(
                [qb.reshape(heads, head_dim), kb.reshape(heads, head_dim), vb.reshape(heads, head_dim)],
                axis=1,
            ).reshape(3 * d_out)
            c_qkv, s_qkv = quantize_convrot_int8(qkv_w, h256)
            out[f"{sp}.attn.to_qkv.weight"] = ("I8", c_qkv)
            out[f"{sp}.attn.to_qkv.weight_scale"] = ("F32", s_qkv)
            out[f"{sp}.attn.to_qkv.bias"] = ("BF16", f32_to_bf16_u16(qkv_b))

            c_out, s_out = quantize_convrot_int8(get(f"{sp}.attn.to_out.0.weight"), h256)
            out[f"{sp}.attn.to_out.weight"] = ("I8", c_out)
            out[f"{sp}.attn.to_out.weight_scale"] = ("F32", s_out)
            out[f"{sp}.attn.to_out.bias"] = ("BF16", f32_to_bf16_u16(get(f"{sp}.attn.to_out.0.bias")))

            w1_w = get(f"{sp}.ff.net.0.proj.weight")
            w1_b = get(f"{sp}.ff.net.0.proj.bias")
            if swap_w1:
                half = w1_w.shape[0] // 2
                w1_w = np.concatenate([w1_w[half:], w1_w[:half]], axis=0)
                w1_b = np.concatenate([w1_b[half:], w1_b[:half]], axis=0)
            c_w1, s_w1 = quantize_convrot_int8(w1_w, h256)
            out[f"{sp}.ff.w1.weight"] = ("I8", c_w1)
            out[f"{sp}.ff.w1.weight_scale"] = ("F32", s_w1)
            out[f"{sp}.ff.w1.bias"] = ("BF16", f32_to_bf16_u16(w1_b))

            c_w2, s_w2 = quantize_convrot_int8(get(f"{sp}.ff.net.2.weight"), h256)
            out[f"{sp}.ff.w2.weight"] = ("I8", c_w2)
            out[f"{sp}.ff.w2.weight_scale"] = ("F32", s_w2)
            out[f"{sp}.ff.w2.bias"] = ("BF16", f32_to_bf16_u16(get(f"{sp}.ff.net.2.bias")))

    _write_safetensors_typed(
        dst_path,
        out,
        metadata={
            "source": src_path.name,
            "num_layers": str(n_layers),
            "format": "int8_convrot",
        },
    )
    return {
        "path": str(dst_path),
        "layers": n_layers,
        "tensors": len(out),
        "bytes": dst_path.stat().st_size,
    }


def prepare_weights(
    models_dir: Path,
    *,
    tela_bin: Path = Path("/opt/tela/bin/tela"),
    bake_int8: bool = True,
    bake_nvfp4: bool = False,
    lightvae_src: Path | None = None,
) -> dict[str, Any]:
    """Download pinned base weights from HuggingFace and pre-fold 8-step v1.1 Turbo LoRAs."""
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
    pairs = [
        (
            "fl2va",
            models_dir / "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            models_dir / "loras/minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
            models_dir / "diffusion_models/minimax-h3-fl2va-v11-8step-int8.safetensors",
            models_dir / "diffusion_models/minimax-h3-fl2va-v11-8step-nvfp4.safetensors",
        ),
        (
            "ref2va",
            models_dir / "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            models_dir / "loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
            models_dir / "diffusion_models/minimax-h3-ref2va-v11-8step-int8.safetensors",
            models_dir / "diffusion_models/minimax-h3-ref2va-v11-8step-nvfp4.safetensors",
        ),
    ]

    for _, base_ckpt, lora_path, int8_out, nvfp4_out in pairs:
        if bake_int8 and not int8_out.is_file():
            subprocess.run(
                [
                    str(tela_bin), "quantize",
                    "--checkpoint", str(base_ckpt),
                    "--lora", f"{lora_path}:1.0",
                    "--format", "int8",
                    "--out", str(int8_out),
                ],
                check=True,
            )
            baked.append(int8_out.name)
        if bake_nvfp4 and not nvfp4_out.is_file():
            subprocess.run(
                [
                    str(tela_bin), "quantize",
                    "--checkpoint", str(base_ckpt),
                    "--lora", f"{lora_path}:1.0",
                    "--format", "nvfp4",
                    "--hadamard", "none",
                    "--out", str(nvfp4_out),
                ],
                check=True,
            )
            baked.append(nvfp4_out.name)

    lightvae_res = None
    if lightvae_src is not None:
        dst_lv = models_dir / "vae/minimax_h3_lightvae_12layer_int8_convrot.safetensors"
        if not dst_lv.is_file():
            lightvae_res = convert_lightvae_to_convrot_int8(lightvae_src, dst_lv)

    return {"downloaded": downloaded, "baked": baked, "lightvae": lightvae_res}
