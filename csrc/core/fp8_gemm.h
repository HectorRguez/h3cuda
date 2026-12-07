#pragma once

#include "core/cuda_utils.h"

#include <cublasLt.h>

namespace h3cuda {

// Blackwell sm_120a cuBLASLt GEMM engine:
//  - FP8 E4M3 x E4M3 -> BF16 (892 TFLOPS on RTX PRO 6000) with optional bias
//  - BF16 x BF16 -> BF16 / FP32
//  - FP32 x FP32 -> FP32 (for patch_proj, time_embedder, final_layer, Audio VAE)
// All matrices are row-major: A[M, K], B[N, K] (transposed), C[M, N].
class BlasEngine {
 public:
  explicit BlasEngine(std::size_t workspace_bytes = kWorkspaceBytes);
  ~BlasEngine();

  BlasEngine(const BlasEngine&) = delete;
  BlasEngine& operator=(const BlasEngine&) = delete;

  // Row-major C[M, N] = (A_fp8[M, K] * a_scale) @ (B_fp8[N, K]^T * b_scale) + optional bias[N] (BF16).
  // a_scale: device float* [1] (per-tensor), b_scale: device float* [1] (per-tensor).
  void gemm_fp8_tn(int M, int N, int K, const __nv_fp8_e4m3* A, const float* a_scale, const __nv_fp8_e4m3* B,
                   const float* b_scale, __nv_bfloat16* C, const __nv_bfloat16* bias, cudaStream_t stream);

  bool has_cached_fp8_tn(int M, int N, int K, bool want_bias, bool aligned16 = true) const;

  // Row-major C[M, N] = A_bf16[M, K] @ B_bf16[N, K]^T + optional bias[N] (BF16).
  void gemm_bf16_tn(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                    const __nv_bfloat16* bias, cudaStream_t stream, float beta = 0.0f);

  // Row-major C[M, N] = A_fp16[M, K] @ B_fp16[N, K]^T + optional bias[N] (FP16).
  void gemm_fp16_tn(int M, int N, int K, const __half* A, const __half* B, __half* C, const __half* bias,
                    cudaStream_t stream, float beta = 0.0f);

  // Row-major C[M, N] = A_f32[M, K] @ B_f32[N, K]^T + optional bias[N] (FP32).
  void gemm_f32_tn(int M, int N, int K, const float* A, const float* B, float* C, const float* bias,
                   cudaStream_t stream, float beta = 0.0f);

  // Strided batched FP32 TN GEMM (exact FP32, no TF32):
  // For b in [0, batch): C[b, M, N] = alpha * A[b, M, K] @ B[b, N, K]^T.
  void gemm_f32_tn_batched(int batch, int M, int N, int K, const float* A, int64_t strideA, const float* B,
                           int64_t strideB, float* C, int64_t strideC, float alpha, cudaStream_t stream);

  // Strided batched BF16 TN GEMM (FP32 accum -> FP32 output):
  // For b in [0, batch): C[b, M, N] = alpha * A[b, M, K] @ B[b, N, K]^T.
  void gemm_bf16_f32_tn_batched(int batch, int M, int N, int K, const __nv_bfloat16* A, int64_t strideA,
                                const __nv_bfloat16* B, int64_t strideB, float* C, int64_t strideC, float alpha,
                                cudaStream_t stream);

  // Strided batched BF16 TN GEMM (FP32 accum -> BF16 output):
  // For b in [0, batch): C[b, M, N] = alpha * A[b, M, K] @ B[b, N, K]^T.
  void gemm_bf16_tn_batched(int batch, int M, int N, int K, const __nv_bfloat16* A, int64_t strideA,
                            const __nv_bfloat16* B, int64_t strideB, __nv_bfloat16* C, int64_t strideC, float alpha,
                            cudaStream_t stream);

 private:
  cublasLtHandle_t lt_ = nullptr;
  DeviceBuffer workspace_;
  std::size_t workspace_bytes_ = kWorkspaceBytes;
  static constexpr std::size_t kWorkspaceBytes = 128ULL << 20;  // 128 MiB cuBLASLt workspace
};

// Dequantize FP8 E4M3 tensor [numel] * (*scale_ptr) -> BF16 [numel].
void dequant_fp8_to_bf16(const __nv_fp8_e4m3* x, const float* scale_ptr, __nv_bfloat16* out, int64_t numel,
                         cudaStream_t stream);

}  // namespace h3cuda
