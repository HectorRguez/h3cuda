#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace h3cuda {

// Clean-room Blackwell sm_120a TMA FP8 fused GEMM kernels (zero external deps, 100% CUDA Graph safe).
// Requirements:
//   - K % 64 == 0, H % 64 == 0 (for DualSwiGLU), N % 128 == 0 (for GemmGate/LayerScale)
//   - All device pointers 16-byte aligned (guaranteed by Arena / DeviceBuffer).

// Fused FP8 DualSwiGLU -> FP8 E4M3 (delayed scale + gated amax tracking):
//   G = (A @ W_gate^T) * (*a_scale * *w_scale) + bias[0..H-1]
//   U = (A @ W_up^T)   * (*a_scale * *w_scale) + bias[H..2H-1]
//   Y = silu(G) * U
//   out_fp8 = quant_e4m3(Y / max(*out_scale_cur, 1e-12))
//   if (|Y| > *out_scale_cur * amax_thresh_factor) atomicMax(out_amax_next, |Y|)
// Layout: A [M, K] FP8, W [2*H, K] FP8 (first H rows = gate, next H rows = up),
//         bias [2*H] BF16 (optional, nullptr ok), out_fp8 [M, H] FP8.
void fp8_dual_swiglu_delayed_sm120(
    int M, int H, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_fp8_e4m3* out_fp8,
    const float* out_scale_cur, float* out_amax_next,
    float amax_thresh_factor,
    cudaStream_t stream);

// Fused FP8 DualSwiGLU -> BF16 (+ optional exact per-tensor FP8 scale = max(|Y|) / 448.0f):
// Used on calibration step (Step 0 / VideoVAE Batch 0) so fc1_out [M, 2*H] is NEVER allocated.
void fp8_dual_swiglu_bf16_sm120(
    int M, int H, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out_bf16,
    float* out_scale,  // Optional [1] FP32 exact scale (caller does not need to zero; kernel zeros if non-null)
    cudaStream_t stream);

// Fused FP8 GEMM + AdaLN-gated residual add in-place:
//   H[r, c] += gate[combined_indices[r], c] * ((A @ W^T)[r, c] * (*a_scale * *w_scale) + bias[c])
// Layout: A [M, K] FP8, W [N, K] FP8, bias [N] BF16 (optional),
//         adaln_chunks [M_t * 3, 6 * N] BF16, combined_indices [M] int32,
//         h_inout [M, N] BF16 (updated in place).
void fp8_gemm_adaln_gate_add_sm120(
    int M, int N, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* adaln_chunks,
    const int32_t* combined_indices,
    int gate_chunk_offset,
    __nv_bfloat16* h_inout,
    cudaStream_t stream);

// Fused FP8 GEMM + per-channel FP32 LayerScale residual add in-place (VideoVAE):
//   X[r, c] += layer_scale[c] * ((A @ W^T)[r, c] * (*a_scale * *w_scale) + bias[c])
void fp8_gemm_layerscale_add_sm120(
    int M, int N, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    const float* layer_scale,
    __nv_bfloat16* x_inout,
    cudaStream_t stream);

// Returns true if shapes & alignment are supported by the sm_120a TMA fused GEMM kernels.
bool supports_fp8_dual_swiglu_sm120(int M, int H, int K, const void* A, const void* W, const void* out) noexcept;
bool supports_fp8_gemm_fused_epilogue_sm120(int M, int N, int K, const void* A, const void* W, const void* h) noexcept;

}  // namespace h3cuda
