from pathlib import Path

import numpy as np

from minimax_h3_blackwell.weights import (
    _read_safetensors_raw,
    _write_safetensors_typed,
    bf16_u16_to_f32,
    convert_lightvae_to_convrot_int8,
    convrot256_matrix,
    f32_to_bf16_u16,
    quantize_convrot_int8,
)


def test_convrot256_is_symmetric_orthogonal():
    h = convrot256_matrix()
    assert h.shape == (256, 256)
    np.testing.assert_allclose(h, h.T, atol=1e-6)
    np.testing.assert_allclose(h @ h, np.eye(256, dtype=np.float32), atol=1e-5)


def test_bf16_roundtrip_and_quantize():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 256)).astype(np.float32)
    rt = bf16_u16_to_f32(f32_to_bf16_u16(x))
    np.testing.assert_allclose(rt, x, rtol=1e-2, atol=1e-2)

    h = convrot256_matrix()
    codes, scale = quantize_convrot_int8(x, h)
    assert codes.dtype == np.int8
    assert scale.shape == (16,)
    deq = (codes.astype(np.float32) * scale[:, None]) @ h
    cos = float(np.dot(x.ravel(), deq.ravel()) / (np.linalg.norm(x) * np.linalg.norm(deq)))
    assert cos > 0.999


def test_convert_lightvae_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(42)
    d = 256
    ff = 512
    tensors = {
        "latents_mean": ("F32", rng.standard_normal(16).astype(np.float32)),
        "latents_std": ("F32", np.ones(16, dtype=np.float32)),
        "post_quant_conv.weight": ("F32", rng.standard_normal((16, 16, 1, 1, 1)).astype(np.float32)),
        "post_quant_conv.bias": ("F32", np.zeros(16, dtype=np.float32)),
        "decoder.proj_in.weight": ("F32", rng.standard_normal((d, 16)).astype(np.float32)),
        "decoder.proj_in.bias": ("F32", np.zeros(d, dtype=np.float32)),
        "decoder.register_tokens": ("F32", np.zeros((1, 4, d), dtype=np.float32)),
        "decoder.norm_out.weight": ("F32", np.ones(d, dtype=np.float32)),
        "decoder.norm_out.bias": ("F32", np.zeros(d, dtype=np.float32)),
        "decoder.proj_out.weight": ("F32", rng.standard_normal((12, d)).astype(np.float32)),
        "decoder.proj_out.bias": ("F32", np.zeros(12, dtype=np.float32)),
    }
    for layer in range(2):
        sp = f"decoder.transformer_blocks.{layer}"
        for k in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            tensors[f"{sp}.{k}"] = ("F32", np.ones(d, dtype=np.float32))
        for proj in ("to_q", "to_k", "to_v"):
            tensors[f"{sp}.attn.{proj}.weight"] = ("BF16", f32_to_bf16_u16(rng.standard_normal((d, d))))
            tensors[f"{sp}.attn.{proj}.bias"] = ("BF16", f32_to_bf16_u16(rng.standard_normal(d)))
        tensors[f"{sp}.attn.to_out.0.weight"] = ("BF16", f32_to_bf16_u16(rng.standard_normal((d, d))))
        tensors[f"{sp}.attn.to_out.0.bias"] = ("BF16", f32_to_bf16_u16(rng.standard_normal(d)))
        tensors[f"{sp}.ff.net.0.proj.weight"] = ("BF16", f32_to_bf16_u16(rng.standard_normal((2 * ff, d))))
        tensors[f"{sp}.ff.net.0.proj.bias"] = ("BF16", f32_to_bf16_u16(rng.standard_normal(2 * ff)))
        tensors[f"{sp}.ff.net.2.weight"] = ("BF16", f32_to_bf16_u16(rng.standard_normal((d, ff))))
        tensors[f"{sp}.ff.net.2.bias"] = ("BF16", f32_to_bf16_u16(rng.standard_normal(d)))

    src = tmp_path / "lightvae_src.safetensors"
    dst = tmp_path / "lightvae_int8.safetensors"
    _write_safetensors_typed(src, tensors)

    res = convert_lightvae_to_convrot_int8(src, dst)
    assert res["layers"] == 2
    assert dst.is_file()

    hdr, _ = _read_safetensors_raw(dst)
    assert hdr["__metadata__"]["num_layers"] == "2"
    assert hdr["__metadata__"]["format"] == "int8_convrot"
    assert hdr["decoder.transformer_blocks.0.attn.to_qkv.weight"]["dtype"] == "I8"
    assert hdr["decoder.transformer_blocks.0.attn.to_qkv.weight"]["shape"] == [3 * d, d]
    assert hdr["decoder.transformer_blocks.0.attn.to_qkv.bias"]["dtype"] == "BF16"
    assert hdr["decoder.transformer_blocks.0.ff.w1.weight"]["shape"] == [2 * ff, d]
    assert hdr["decoder.proj_out.weight"]["dtype"] == "F16"
