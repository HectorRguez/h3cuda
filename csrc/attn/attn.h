#pragma once

#include "core/cuda_utils.h"

namespace h3cuda {

class BlasEngine;

enum class AttnMode : uint8_t {
  Dense = 0,  // 100% Full Dense FP8 attention (exact vLLM-Omni attention parity)
  Spark = 1,  // 2 dense warmup steps + Block-Sparse Spark attention
};

struct SparkConfig {
  float topk_ratio = 0.20f;
  int block_size = 64;
  bool reuse_mask = true;  // reuse first Spark step routing mask across subsequent denoising steps
};

// Full Dense Blackwell sm_120a Attention (supports D=128 for DiT/Qwen3-VL and D=64 for 36L Video VAE).
// Layout: Q [B, S_q, H_q, D], K [B, S_k, H_kv, D], V [B, S_k, H_kv, D], O [B, S_q, H_q, D] (BF16).
// If valid_len > 0 (and B == 1), tokens [0..valid_len) attend to [0..valid_len) and [valid_len..S_q) output zeros.
// Supports GQA (H_q % H_kv == 0), causal masking (causal = true for Qwen3-VL), and optional online skip-softmax
// (skip_softmax_tau > 0 skips K-tiles whose warp row max is > tau log2-units below the running max).
void attend_dense_sm120(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
                        int B, int S_q, int S_k, int H_q, int H_kv, int D, int valid_len, bool causal,
                        Arena& scratch, cudaStream_t stream, float skip_softmax_tau = 0.0f);

// Block-Sparse Spark Blackwell sm_120a Attention (D=128, B=1, bidirectional over [0..valid_len)).
// Computes pooled 64-token K block summaries, selects top-k blocks per Q-tile/head, and runs sparse TMA FP8 attention.
// Optional cached_mask_buf (if non-null & reuse_mask==true): computes compact uint16_t mask on compute_mask=true and
// reuses on false. Optional blas accelerates coarse mean_Q @ mean_K^T scoring via batched FP32 cuBLASLt GEMM.
void attend_spark_sm120(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
                        int S, int H, int D, int valid_len, const SparkConfig& cfg, uint16_t* cached_mask_buf,
                        bool compute_mask, Arena& scratch, cudaStream_t stream, BlasEngine* blas = nullptr);

// Returns compact per-row uint16_t stride (1 count + max_k_sel block IDs, 8-byte aligned) and total uint16_t count
// for cached_mask_buf given sequence length S, H heads, and topk_ratio.
int spark_mask_row_stride(int S, float topk_ratio, int block_size = 64) noexcept;
std::size_t spark_mask_u16_count(int S, int H, float topk_ratio, int block_size = 64) noexcept;

// Pre-quantized FP8 Q/K/V buffers for zero-round-trip fused DiT attention (B=1).
struct PreppedQkvFp8 {
  uint8_t* Q_fp8 = nullptr;         // [H, S_q_pad, D] FP8 E4M3 (start of contiguous Q/K/V slab)
  float*   q_scale = nullptr;       // [H, S_q_pad] FP32 (per-row)
  uint8_t* K_fp8 = nullptr;         // [H, S_k_pad, D] FP8 E4M3
  float*   k_tile_scale = nullptr;  // [H, S_k_pad / 64] FP32 (per-64-token K-tile)
  uint8_t* V_fp8_T = nullptr;       // [H, S_k_pad / 64, D, 64] FP8 E4M3 (pre-transposed)
  float*   v_scale = nullptr;       // [H, D] FP32 (per-head-per-channel)
  float*   mean_Q = nullptr;        // Optional [H, S_k_pad / 64, D] FP32 (for Spark routing)
  float*   mean_K = nullptr;        // Optional [H, S_k_pad / 64, D] FP32 (for Spark routing)
  std::size_t qkv_slab_bytes = 0;   // Contiguous byte span [Q_fp8 .. end of V_fp8_T] reusable post-attention
  int S = 0;
  int H = 0;
  int D = 0;
  int eff_len = 0;
  int S_q_pad = 0;
  int S_k_pad = 0;
};

// Allocates PreppedQkvFp8 device buffers from `scratch` (call in the outer Arena::Scope before qkv_buf).
PreppedQkvFp8 alloc_prepped_qkv_fp8(int S, int H, int D, int valid_len, int q_pad_align,
                                    bool alloc_spark_means, Arena& scratch);

// Fused QKV split + per-head QK-RMSNorm + 3D GPT-NeoX partial RoPE -> prepped FP8 Q/K/V
// (+ optional 64-token mean_Q/mean_K for Spark routing) with ZERO intermediate BF16 Q/K/V!
// `v_amax_scratch` is temporary scratch (H * D floats) allocated inside `scratch` (can live in qkv_scope).
void qkv_split_qknorm_rope_to_fp8_sm120(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                        const __nv_bfloat16* k_norm_w, const __nv_bfloat16* rope_table,
                                        int rot_dim, float eps, bool head_interleaved_qkv,
                                        const PreppedQkvFp8& out, Arena& scratch, cudaStream_t stream);

// Split L2-hot chunked Q / K / V prep for contiguous [Q; K; V] DiT checkpoints (D=128, B=1):
//   - Q/K chunks stay resident in Blackwell 128 MiB L2; outputs stream with .cs hints.
//   - m0 must be a multiple of 64; chunk_m must be a multiple of 64 (or cover the tail m0 + chunk_m >= out.eff_len).
void q_qknorm_rope_to_fp8_chunk_d128_sm120(const __nv_bfloat16* q_chunk, const __nv_bfloat16* q_norm_w,
                                           const __nv_bfloat16* rope_table, int rot_dim, float eps,
                                           int m0, int chunk_m, const PreppedQkvFp8& out, cudaStream_t stream);

void k_qknorm_rope_to_fp8_chunk_d128_sm120(const __nv_bfloat16* k_chunk, const __nv_bfloat16* k_norm_w,
                                           const __nv_bfloat16* rope_table, int rot_dim, float eps,
                                           int m0, int chunk_m, const PreppedQkvFp8& out, cudaStream_t stream);

void v_to_fp8_transpose_d128_sm120(const __nv_bfloat16* v_buf, const PreppedQkvFp8& out,
                                   Arena& scratch, cudaStream_t stream);

// Full Dense Blackwell sm_120a Attention directly from PreppedQkvFp8 (B=1, D=128, bidirectional).
// Optional out_scale (device float[1]): if non-null, records exact per-tensor FP8 scale (amax / 448.0f)
// of O in the epilogue so out_proj can skip Pass 1 of BF16->FP8 quantization.
// Optional skip_softmax_tau > 0 skips K-tiles whose warp row max is > tau log2-units below the running max.
void attend_dense_fp8_prepped_sm120(const PreppedQkvFp8& qkv_fp8, __nv_bfloat16* O,
                                    float* out_scale, cudaStream_t stream,
                                    float skip_softmax_tau = 0.0f);

// Fused 1-pass QKV-split + unit QK-RMSNorm + 3D GPT-NeoX RoPE + per-tile V-transpose + BM=128 3-stage TMA
// Dense sm_120a Attention for D=64 (Video VAE) with L2 micro-batching (B_micro <= 7).
// qkv: [B, N, H, 3*64] BF16 (head-interleaved [Q_h, K_h, V_h] per head), rope_table: [N, 48] BF16 (cos[0..23], sin[0..23]).
// Optional out_scale (device float[1]): records exact per-tensor FP8 scale (amax / 448.0f) of O.
void attend_dense_from_qkv_d64_sm120(
    const __nv_bfloat16* qkv, const __nv_bfloat16* rope_table, int rot_dim,
    __nv_bfloat16* O, int B, int N, int H, float eps,
    Arena& arena, cudaStream_t stream, float* out_scale = nullptr);

// Same as attend_dense_from_qkv_d64_sm120, but fuses delayed-scale FP8 E4M3 quantization + gated amax tracking
// directly into the attention epilogue, writing O_fp8 [B, N, H, 64] FP8 with ZERO BF16 attention output buffer!
void attend_dense_from_qkv_d64_delayed_fp8_sm120(
    const __nv_bfloat16* qkv, const __nv_bfloat16* rope_table, int rot_dim,
    __nv_fp8_e4m3* O_fp8, const float* out_scale_cur, float* out_amax_next,
    float amax_thresh_factor, int B, int N, int H, float eps,
    Arena& arena, cudaStream_t stream);

// Block-Sparse Spark Blackwell sm_120a Attention directly from PreppedQkvFp8 (B=1, D=128, bidirectional).
// Uses qkv_fp8.mean_Q / mean_K when computing a fresh routing mask (zero extra Q/K global reads).
// Optional out_scale (device float[1]): if non-null, records exact per-tensor FP8 scale of O.
// Optional blas accelerates coarse mean_Q @ mean_K^T scoring via batched FP32 cuBLASLt GEMM.
void attend_spark_fp8_prepped_sm120(const PreppedQkvFp8& qkv_fp8, __nv_bfloat16* O,
                                    const SparkConfig& cfg, uint16_t* cached_mask_buf,
                                    bool compute_mask, float* out_scale,
                                    Arena& scratch, cudaStream_t stream, BlasEngine* blas = nullptr);

// Single-pass BF16 -> FP8 E4M3 quantization using a precomputed device scale_ptr (from attention epilogue).
void quantize_bf16_to_fp8_prescaled_sm120(const __nv_bfloat16* x, __nv_fp8_e4m3* out,
                                          const float* scale_ptr, int64_t numel, cudaStream_t stream);

}  // namespace h3cuda
