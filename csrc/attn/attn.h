#pragma once

#include "core/cuda_utils.h"

namespace h3cuda {

class BlasEngine;

enum class AttnMode : uint8_t {
  Dense = 0,  // 100% Full Dense BF16 attention
  Spark = 1,  // Dense BF16 warmup + Block-Sparse Spark BF16 attention with pinned prefix blocks
};

struct SparkConfig {
  float topk_ratio = 0.25f;
  int block_size = 64;
  int pinned_prefix_blocks = 1;  // mandatory always-attended prefix blocks (text + cond_video + audio)
};

// Full Dense Blackwell sm_120a Attention (used by Qwen3-VL causal GQA and DiT 2-layer token_refiner).
// Layout: Q [B, S_q, H_q, D], K [B, S_k, H_kv, D], V [B, S_k, H_kv, D], O [B, S_q, H_q, D] (BF16).
// If valid_len > 0 (and B == 1), tokens [0..valid_len) attend to [0..valid_len) and [valid_len..S_q) output zeros.
void attend_dense_sm120(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
                        int B, int S_q, int S_k, int H_q, int H_kv, int D, int valid_len, bool causal,
                        Arena& scratch, cudaStream_t stream);

// Returns compact per-row uint16_t stride (1 count + max_k_sel block IDs, 8-byte aligned) and total uint16_t count
// for a single-layer Spark routing mask given sequence length S, H heads, topk_ratio, and pinned prefix blocks.
int spark_mask_row_stride(int S, float topk_ratio, int block_size = 64, int pinned_prefix_blocks = 1) noexcept;
std::size_t spark_mask_u16_count(int S, int H, float topk_ratio, int block_size = 64,
                                 int pinned_prefix_blocks = 1) noexcept;

// Single-pass BF16 -> FP8 E4M3 quantization using a precomputed device scale_ptr (from attention / DualSwiGLU epilogue).
void quantize_bf16_to_fp8_prescaled_sm120(const __nv_bfloat16* x, __nv_fp8_e4m3* out,
                                          const float* scale_ptr, int64_t numel, cudaStream_t stream);

// Zero-quantization BF16 Q/K/V buffers for Blackwell sm_120a Dense & Spark FlashAttention-2 (B=1, D=128).
struct PreppedQkvBf16 {
  __nv_bfloat16* Q_bf16 = nullptr;   // [H, S_pad, 128] BF16 (start of contiguous Q/K/V slab)
  __nv_bfloat16* K_bf16 = nullptr;   // [H, S_pad, 128] BF16
  __nv_bfloat16* V_bf16 = nullptr;   // [H, S_pad, 128] BF16
  float* mean_Q = nullptr;           // Optional [H, S_pad / 64, 128] FP32 (for Spark routing)
  float* mean_K = nullptr;           // Optional [H, S_pad / 64, 128] FP32 (for Spark routing)
  std::size_t qkv_slab_bytes = 0;    // Contiguous byte span [Q_bf16 .. end of V_bf16] reusable post-attention
  int S = 0;
  int H = 0;
  int D = 0;
  int eff_len = 0;
  int S_pad = 0;
};

PreppedQkvBf16 alloc_prepped_qkv_bf16(int S, int H, int D, int valid_len, bool alloc_spark_means, Arena& scratch);

void qkv_split_qknorm_rope_to_bf16_sm120(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                         const __nv_bfloat16* k_norm_w, const __nv_bfloat16* rope_table,
                                         int rot_dim, float eps, bool head_interleaved_qkv,
                                         const PreppedQkvBf16& out, cudaStream_t stream);

void q_qknorm_rope_to_bf16_chunk_d128_sm120(const __nv_bfloat16* q_chunk, const __nv_bfloat16* q_norm_w,
                                            const __nv_bfloat16* rope_table, int rot_dim, float eps,
                                            int m0, int chunk_m, const PreppedQkvBf16& out, cudaStream_t stream);

void k_qknorm_rope_to_bf16_chunk_d128_sm120(const __nv_bfloat16* k_chunk, const __nv_bfloat16* k_norm_w,
                                            const __nv_bfloat16* rope_table, int rot_dim, float eps,
                                            int m0, int chunk_m, const PreppedQkvBf16& out, cudaStream_t stream);

void v_to_bf16_hsd_chunk_d128_sm120(const __nv_bfloat16* v_chunk, int m0, int chunk_m,
                                    const PreppedQkvBf16& out, cudaStream_t stream);

void v_to_bf16_hsd_d128_sm120(const __nv_bfloat16* v_buf, const PreppedQkvBf16& out, cudaStream_t stream);

void attend_dense_bf16_prepped_sm120(const PreppedQkvBf16& qkv_bf16, __nv_bfloat16* O,
                                     float* out_scale, cudaStream_t stream);

void attend_spark_bf16_prepped_sm120(const PreppedQkvBf16& qkv_bf16, __nv_bfloat16* O,
                                     const SparkConfig& cfg, float* out_scale,
                                     Arena& scratch, cudaStream_t stream, BlasEngine* blas = nullptr);

// Zero-quantization BF16 FlashAttention-2 for D=64 (36-layer Video VAE) directly from head-interleaved QKV.
// qkv: [B, N, H, 3*64] BF16, rope_table: [N, rot_dim] BF16, O: [B, N, H, 64] BF16.
void attend_dense_from_qkv_d64_bf16_sm120(
    const __nv_bfloat16* qkv, const __nv_bfloat16* rope_table, int rot_dim,
    __nv_bfloat16* O, int B, int N, int H, float eps,
    Arena& arena, cudaStream_t stream);

}  // namespace h3cuda
