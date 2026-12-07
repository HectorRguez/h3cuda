#pragma once

#include "core/cuda_utils.h"

namespace h3cuda {

// Quantize BF16 tensor [M, K] -> FP8 E4M3 [M, K] with single per-tensor device float scale (amax / 448.0f).
// scratch_amax: 1 device float (will be zeroed internally).
void quantize_bf16_to_fp8_tensor(const __nv_bfloat16* x, __nv_fp8_e4m3* out, float* out_scale, int64_t numel,
                                 cudaStream_t stream);

// 1-pass BF16 -> FP8 E4M3 quantization when device per-tensor scale_ptr is already known
// (e.g. from attention epilogue out_amax / 448.0f).
void quantize_bf16_to_fp8_with_known_scale(const __nv_bfloat16* x, __nv_fp8_e4m3* out, const float* scale_ptr,
                                           int64_t numel, cudaStream_t stream);

// Quantize FP32 tensor [numel] -> FP8 E4M3 with per-tensor scale.
void quantize_f32_to_fp8_tensor(const float* x, __nv_fp8_e4m3* out, float* out_scale, int64_t numel,
                                cudaStream_t stream);

// Fused RMSNorm(x, w, eps) -> BF16 out [M, D] (FP32 variance reduction).
void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out, int M, int D, float eps,
                  cudaStream_t stream);

// Fused RMSNorm(x, w, eps) * (1 + scale[idx]) + shift[idx] -> BF16 out [M, D] AND dynamic FP8 quant + scale!
// adaln_chunks: [num_groups, 6 * D] BF16 (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp).
// chunk_offset: 0 for MSA (shift=0, scale=1), 3 for MLP (shift=3, scale=4).
// combined_indices: [M] int32 indexing into [0 .. num_groups-1].
void rmsnorm_adaln_modulate_fp8(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* adaln_chunks,
                                const int32_t* combined_indices, int chunk_offset, __nv_fp8_e4m3* out_fp8,
                                float* out_scale, int M, int D, float eps, cudaStream_t stream);

// 1-pass delayed-scale RMSNorm + AdaLN modulate -> FP8 E4M3 (graph-safe; reads scale_cur, tracks amax_next).
void rmsnorm_adaln_modulate_fp8_delayed(const __nv_bfloat16* x, const __nv_bfloat16* norm_w,
                                        const __nv_bfloat16* adaln_chunks, const int32_t* combined_indices,
                                        int chunk_offset, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                                        float* amax_next, int M, int D, float eps, cudaStream_t stream);

// Same as above but outputs BF16 (used when BF16 GEMM or final_layer modulation is needed).
void rmsnorm_adaln_modulate_bf16(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* adaln_chunks,
                                 const int32_t* combined_indices, int chunk_offset, int num_chunks_per_group,
                                 __nv_bfloat16* out_bf16, int M, int D, float eps, cudaStream_t stream);

// Fused gated residual add: x[r, d] += gate[idx[r], d] * y[r, d] (FP32 accumulation, BF16 I/O).
void residual_adaln_gate_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* adaln_chunks,
                                  const int32_t* combined_indices, int gate_chunk_offset, int M, int D,
                                  cudaStream_t stream);

// Fused:
//   h[row] += gate_adaln[idx, gate_chunk_offset] * proj[row]
//   out_fp8[row] = fp8_quant(rmsnorm(h[row], next_norm_w, eps) * (1 + next_scale) + next_shift, scale_cur)
// Reads h and proj ONCE, stores updated h in-place, and writes next layer/sub-block FP8 activation directly.
void residual_gate_add_rmsnorm_adaln_fp8_delayed(
    __nv_bfloat16* h, const __nv_bfloat16* proj,
    const __nv_bfloat16* gate_adaln_chunks, int gate_chunk_offset,
    const __nv_bfloat16* next_norm_w,
    const __nv_bfloat16* next_adaln_chunks, int next_chunk_offset,
    const int32_t* combined_indices,
    __nv_fp8_e4m3* out_fp8, const float* scale_cur, float* amax_next,
    int M, int D, float eps, cudaStream_t stream);

// Simple residual add: x[i] += y[i] (BF16).
void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, int64_t numel, cudaStream_t stream);

// Split QKV [M, 3*H*D] -> Q, K, V [M, H, D] + per-head RMSNorm on Q & K + optional 3D GPT-NeoX RoPE.
// rope_table: optional [M, rot_dim] BF16 containing [cos(rot_dim/2), sin(rot_dim/2)] (nullptr = no RoPE).
// q_norm_w / k_norm_w: optional [D] BF16 (nullptr = unit weight affine=False).
void qkv_split_qknorm_rope_bf16(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                const __nv_bfloat16* rope_table, int rot_dim, __nv_bfloat16* q_out,
                                __nv_bfloat16* k_out, __nv_bfloat16* v_out, int M, int H, int D, float eps,
                                bool head_interleaved_qkv, cudaStream_t stream);

// Fused SwiGLU + FP8 quant: in [M, 2*D] ([gate; up]) -> out_fp8 [M, D] + per-tensor out_scale [1].
void swiglu_to_fp8(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, float* out_scale, int M, int D,
                   cudaStream_t stream);

// 1-pass delayed-scale SwiGLU -> FP8 E4M3 (graph-safe; reads scale_cur, tracks amax_next).
void swiglu_to_fp8_delayed(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                           float* amax_next, int M, int D, cudaStream_t stream);

// Seed a single delayed FP8 scale slot monotonically from a 2-pass exact scale with headroom.
void seed_delayed_fp8_scale(const float* exact_scale, float* scale_cur, float headroom, cudaStream_t stream);

// Monotonically initialize or update `count` delayed FP8 scales from tracked `amax_next` and zero `amax_next`.
void init_or_update_delayed_fp8_scales(float* scale_cur, float* amax_next, int count, float headroom,
                                       cudaStream_t stream);

// Fused SwiGLU -> BF16: in [M, 2*D] ([gate; up]) -> out [M, D].
void swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int M, int D, cudaStream_t stream);

// Elementwise SiLU: FP32 -> FP32 and FP32 -> BF16.
void silu_f32(const float* x, float* out, int64_t numel, cudaStream_t stream);
void silu_f32_to_bf16(const float* x, __nv_bfloat16* out, int64_t numel, cudaStream_t stream);

// Cast helpers.
void cast_bf16_to_f32(const __nv_bfloat16* x, float* out, int64_t numel, cudaStream_t stream);
void cast_f32_to_bf16(const float* x, __nv_bfloat16* out, int64_t numel, cudaStream_t stream);

// Scatter rows: dst[pos[i], :] = src[i, :] (BF16).
void scatter_rows_bf16(const __nv_bfloat16* src, const int32_t* pos, __nv_bfloat16* dst, int num_rows, int D,
                       cudaStream_t stream);

// Fused FP32 -> BF16 cast + row scatter: dst[pos[i], :] = bf16(src[i, :]).
void cast_f32_to_bf16_scatter_rows(const float* src, const int32_t* pos, __nv_bfloat16* dst, int num_rows, int D,
                                   cudaStream_t stream);

// Fused final-layer RMSNorm + AdaLN modulate (2 chunks/group, bit-exact BF16 rounding) + gather active rows -> FP32.
// Operates exclusively on rows indexed by pos[0..num_rows-1], eliminating full-sequence intermediate buffers.
void rmsnorm_adaln_gather_f32(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* adaln_chunks,
                              const int32_t* inverse_indices, const int32_t* pos, float* out_f32, int num_rows, int D,
                              float eps, cudaStream_t stream);

// In-place row mask: zeros rows of `buf` [num_rows, D] where mask[row] == 0.
void mask_rows_f32_inplace(float* buf, const uint8_t* mask, int num_rows, int D, cudaStream_t stream);

// Gather rows with optional float/uint8 mask: dst[i, :] = src[pos[i], :] * (mask ? mask[i] : 1.0f) (FP32).
void gather_rows_masked_f32(const float* src, const int32_t* pos, const uint8_t* mask, float* dst, int num_rows, int D,
                            cudaStream_t stream);

// Euler flow step (FP32): x[i] += (sigma_curr - sigma_next) * v[i] (only where update_mask[row] != 0).
void euler_flow_step_f32(float* x, const float* v, const uint8_t* update_mask, float dt_sigma, int num_rows, int D,
                         cudaStream_t stream);

// LayerNorm (FP32 weight + bias, affine=True): [M, D] FP32 -> FP32.
void layernorm_f32(const float* x, const float* weight, const float* bias, float* out, int M, int D, float eps,
                   cudaStream_t stream);

}  // namespace h3cuda
