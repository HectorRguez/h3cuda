#include "core/cuda_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace h3cuda {
namespace qwen3vl_kernels {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ void atomic_max_float(float* addr, float val) {
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i;
  int assumed;
  do {
    assumed = old;
    float old_f = __int_as_float(assumed);
    if (old_f >= val) break;
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
}

// 1. Token embedding lookup: out[s, d] = table[token_ids[s], d]
__global__ void embed_lookup_bf16_kernel(const __nv_bfloat16* __restrict__ table,
                                         const int32_t* __restrict__ token_ids,
                                         __nv_bfloat16* __restrict__ out, int seq_len, int hidden_size) {
  const int s = blockIdx.x;
  if (s >= seq_len) return;
  const int32_t tid = token_ids[s];
  const __nv_bfloat16* src_row = table + static_cast<int64_t>(tid) * hidden_size;
  __nv_bfloat16* dst_row = out + static_cast<int64_t>(s) * hidden_size;

  const int vec_n = hidden_size / 8;
  const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
  uint4* dst_v = reinterpret_cast<uint4*>(dst_row);
  for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
    dst_v[i] = src_v[i];
  }
  for (int i = vec_n * 8 + threadIdx.x; i < hidden_size; i += blockDim.x) {
    dst_row[i] = src_row[i];
  }
}

// 2. Scatter-add rows for DeepStack visual injection: dst[indices[i], d] += src[i, d]
__global__ void scatter_add_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                             const int32_t* __restrict__ dst_indices,
                                             __nv_bfloat16* __restrict__ dst, int num_rows, int D) {
  const int row = blockIdx.x;
  if (row >= num_rows) return;
  const int32_t dst_row = dst_indices[row];
  const __nv_bfloat16* s_ptr = src + static_cast<int64_t>(row) * D;
  __nv_bfloat16* d_ptr = dst + static_cast<int64_t>(dst_row) * D;

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(d_ptr[d]) + __bfloat162float(s_ptr[d]);
    d_ptr[d] = __float2bfloat16(v);
  }
}

// 3. Fused Qwen3 per-head QK-RMSNorm + Interleaved 3D M-RoPE (head_dim == 128).
// Grid: (seq_len, H_q + H_kv), Block: 64 threads (thread t handles indices t and t+64).
__global__ void qwen3_qk_norm_mrope_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                                const __nv_bfloat16* __restrict__ q_norm_w,
                                                const __nv_bfloat16* __restrict__ k_norm_w,
                                                const float* __restrict__ cos_table,
                                                const float* __restrict__ sin_table, int seq_len, int H_q, int H_kv,
                                                float eps) {
  const int s = blockIdx.x;
  const int h_global = blockIdx.y;
  if (s >= seq_len) return;

  const bool is_q = (h_global < H_q);
  const int h = is_q ? h_global : (h_global - H_q);
  __nv_bfloat16* vec =
      is_q ? (q + (static_cast<int64_t>(s) * H_q + h) * 128) : (k + (static_cast<int64_t>(s) * H_kv + h) * 128);
  const __nv_bfloat16* norm_w = is_q ? q_norm_w : k_norm_w;

  const int t = threadIdx.x;  // 0..63
  float x0 = __bfloat162float(vec[t]);
  float x1 = __bfloat162float(vec[t + 64]);

  float sq = x0 * x0 + x1 * x1;
  sq = warp_sum(sq);
  __shared__ float warp_sums[2];
  const int warp_id = t >> 5;
  const int lane = t & 31;
  if (lane == 0) warp_sums[warp_id] = sq;
  __syncthreads();

  const float total_sq = warp_sums[0] + warp_sums[1];
  const float inv_rms = rsqrtf(total_sq * (1.0f / 128.0f) + eps);

  const float w0 = norm_w ? __bfloat162float(norm_w[t]) : 1.0f;
  const float w1 = norm_w ? __bfloat162float(norm_w[t + 64]) : 1.0f;
  const float n0 = x0 * inv_rms * w0;
  const float n1 = x1 * inv_rms * w1;

  const float c = cos_table[static_cast<int64_t>(s) * 64 + t];
  const float sn = sin_table[static_cast<int64_t>(s) * 64 + t];

  const float r0 = n0 * c - n1 * sn;
  const float r1 = n1 * c + n0 * sn;

  vec[t] = __float2bfloat16(r0);
  vec[t + 64] = __float2bfloat16(r1);
}

// 4. Split SwiGLU (separate gate and up tensors) -> FP8 E4M3 with per-tensor dynamic scale.
__global__ void swiglu_split_amax_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                         float* __restrict__ amax_out, int64_t numel) {
  float local_max = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float y = (g / (1.0f + expf(-g))) * u;
    local_max = fmaxf(local_max, fabsf(y));
  }
  local_max = warp_max(local_max);
  __shared__ float smem[8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) smem[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    v = warp_max(v);
    if (lane == 0) atomic_max_float(amax_out, v);
  }
}

__global__ void finalize_fp8_scale_kernel(float* __restrict__ scale_ptr) {
  float amax = *scale_ptr;
  float scale = amax / 448.0f;
  if (!(scale > 1e-12f)) scale = 1e-12f;
  *scale_ptr = scale;
}

__global__ void swiglu_split_quant_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                          const float* __restrict__ scale_ptr, __nv_fp8_e4m3* __restrict__ out_fp8,
                                          int64_t numel) {
  const float inv_scale = 1.0f / (*scale_ptr);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float y = (g / (1.0f + expf(-g))) * u;
    float q = fminf(fmaxf(y * inv_scale, -448.0f), 448.0f);
    out_fp8[i] = __nv_fp8_e4m3(q);
  }
}

__global__ void swiglu_split_bf16_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                         __nv_bfloat16* __restrict__ out, int64_t numel) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float y = (g / (1.0f + expf(-g))) * u;
    out[i] = __float2bfloat16(y);
  }
}

// 5. BF16 LayerNorm (FP32 stats) for Qwen3-VL Vision blocks & mergers (supports any D, e.g. 1152 and 4608).
__global__ void layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                      const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out, int M,
                                      int D, float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
  __nv_bfloat16* o_row = out + static_cast<int64_t>(row) * D;

  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    sum += __bfloat162float(x_row[d]);
  }
  sum = warp_sum(sum);
  __shared__ float smem[8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int num_warps = blockDim.x >> 5;
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < num_warps) ? smem[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) smem[0] = v / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = smem[0];

  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float diff = __bfloat162float(x_row[d]) - mean;
    var_sum += diff * diff;
  }
  var_sum = warp_sum(var_sum);
  if (lane == 0) smem[wid] = var_sum;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < num_warps) ? smem[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = smem[0];

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float norm_v = (__bfloat162float(x_row[d]) - mean) * inv_std;
    if (weight) norm_v *= __bfloat162float(weight[d]);
    if (bias) norm_v += __bfloat162float(bias[d]);
    o_row[d] = __float2bfloat16(norm_v);
  }
}

// 6. Vision QKV split + 2D half-split RoPE (Q, K, V layout in qkv: [S, 3, H, D]).
__global__ void vision_qkv_split_rope_bf16_kernel(const __nv_bfloat16* __restrict__ qkv,
                                                  const float* __restrict__ cos_table,
                                                  const float* __restrict__ sin_table,
                                                  __nv_bfloat16* __restrict__ q_out,
                                                  __nv_bfloat16* __restrict__ k_out,
                                                  __nv_bfloat16* __restrict__ v_out, int S, int H, int D) {
  const int s = blockIdx.x;
  const int h = blockIdx.y;
  if (s >= S || h >= H) return;

  const int half_d = D / 2;
  const int HD = H * D;
  const __nv_bfloat16* q_in = qkv + static_cast<int64_t>(s) * (3 * HD) + h * D;
  const __nv_bfloat16* k_in = qkv + static_cast<int64_t>(s) * (3 * HD) + HD + h * D;
  const __nv_bfloat16* v_in = qkv + static_cast<int64_t>(s) * (3 * HD) + 2 * HD + h * D;

  __nv_bfloat16* q_dst = q_out + (static_cast<int64_t>(s) * H + h) * D;
  __nv_bfloat16* k_dst = k_out + (static_cast<int64_t>(s) * H + h) * D;
  __nv_bfloat16* v_dst = v_out + (static_cast<int64_t>(s) * H + h) * D;

  for (int t = threadIdx.x; t < half_d; t += blockDim.x) {
    float c = cos_table[static_cast<int64_t>(s) * half_d + t];
    float sn = sin_table[static_cast<int64_t>(s) * half_d + t];

    float q0 = __bfloat162float(q_in[t]);
    float q1 = __bfloat162float(q_in[t + half_d]);
    q_dst[t] = __float2bfloat16(q0 * c - q1 * sn);
    q_dst[t + half_d] = __float2bfloat16(q1 * c + q0 * sn);

    float k0 = __bfloat162float(k_in[t]);
    float k1 = __bfloat162float(k_in[t + half_d]);
    k_dst[t] = __float2bfloat16(k0 * c - k1 * sn);
    k_dst[t + half_d] = __float2bfloat16(k1 * c + k0 * sn);

    v_dst[t] = v_in[t];
    v_dst[t + half_d] = v_in[t + half_d];
  }
}

// 7. Bidirectional FlashAttention-style kernel for Qwen3-VL Vision (D == 72, H == 16).
// 4 warps (128 threads) per block, each warp computes 1 query token for 1 head.
// Shared memory caches Bc = 32 keys & values ([32, 72] BF16 each = 9 KB).
template <int kHeadDim, int kBc>
__global__ void vision_attn_bf16_kernel(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
                                        const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, int S,
                                        int H, float scale) {
  constexpr int kWarpsPerBlock = 4;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.y;
  const int q_idx = blockIdx.x * kWarpsPerBlock + wid;

  __shared__ __nv_bfloat16 sK[kBc][kHeadDim];
  __shared__ __nv_bfloat16 sV[kBc][kHeadDim];

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (q_idx < S) {
    const __nv_bfloat16* q_ptr = Q + (static_cast<int64_t>(q_idx) * H + h) * kHeadDim;
    q0 = __bfloat162float(q_ptr[lane]);
    q1 = __bfloat162float(q_ptr[lane + 32]);
    if (lane + 64 < kHeadDim) q2 = __bfloat162float(q_ptr[lane + 64]);
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

  for (int kv_start = 0; kv_start < S; kv_start += kBc) {
    const int tile_len = min(kBc, S - kv_start);
    // Cooperative load of sK and sV
    for (int idx = threadIdx.x; idx < tile_len * kHeadDim; idx += blockDim.x) {
      const int j = idx / kHeadDim;
      const int d = idx % kHeadDim;
      const int64_t off = (static_cast<int64_t>(kv_start + j) * H + h) * kHeadDim + d;
      sK[j][d] = K[off];
      sV[j][d] = V[off];
    }
    __syncthreads();

    if (q_idx < S) {
      for (int j = 0; j < tile_len; ++j) {
        float k0 = __bfloat162float(sK[j][lane]);
        float k1 = __bfloat162float(sK[j][lane + 32]);
        float k2 = (lane + 64 < kHeadDim) ? __bfloat162float(sK[j][lane + 64]) : 0.0f;

        float dot = q0 * k0 + q1 * k1 + q2 * k2;
        dot = warp_sum(dot);
        float score = dot * scale;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);

        l_i = l_i * alpha + p;
        m_i = m_new;

        float v0 = __bfloat162float(sV[j][lane]);
        float v1 = __bfloat162float(sV[j][lane + 32]);
        float v2 = (lane + 64 < kHeadDim) ? __bfloat162float(sV[j][lane + 64]) : 0.0f;

        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
      }
    }
    __syncthreads();
  }

  if (q_idx < S) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16* o_ptr = O + (static_cast<int64_t>(q_idx) * H + h) * kHeadDim;
    o_ptr[lane] = __float2bfloat16(o0 * inv_l);
    o_ptr[lane + 32] = __float2bfloat16(o1 * inv_l);
    if (lane + 64 < kHeadDim) o_ptr[lane + 64] = __float2bfloat16(o2 * inv_l);
  }
}

// 8. GELU activations (tanh approximation for ViT MLP; exact erf for ViT mergers).
__global__ void gelu_tanh_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float v = __bfloat162float(x[i]);
    float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
    float y = 0.5f * v * (1.0f + tanhf(inner));
    x[i] = __float2bfloat16(y);
  }
}

__global__ void gelu_exact_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float v = __bfloat162float(x[i]);
    float y = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    x[i] = __float2bfloat16(y);
  }
}

// 9. Vision QKV split + 2D half-split RoPE directly into Tensor-Core-ready BHSD/BHDS layouts:
//    q_bhsd: [H, S, D], k_bhsd: [H, S, D], v_t_bhds: [H, D, S_pad] (zero-padded for s in [S, S_pad)).
__global__ void vision_qkv_split_rope_bhsd_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ q_bhsd, __nv_bfloat16* __restrict__ k_bhsd, __nv_bfloat16* __restrict__ v_t_bhds,
    int S, int S_pad, int H, int D) {
  const int s = blockIdx.x;
  const int h = blockIdx.y;
  if (s >= S || h >= H) return;

  const int half_d = D / 2;
  const int HD = H * D;
  const __nv_bfloat16* q_in = qkv + static_cast<int64_t>(s) * (3 * HD) + h * D;
  const __nv_bfloat16* k_in = qkv + static_cast<int64_t>(s) * (3 * HD) + HD + h * D;
  const __nv_bfloat16* v_in = qkv + static_cast<int64_t>(s) * (3 * HD) + 2 * HD + h * D;

  __nv_bfloat16* q_dst = q_bhsd + (static_cast<int64_t>(h) * S + s) * D;
  __nv_bfloat16* k_dst = k_bhsd + (static_cast<int64_t>(h) * S + s) * D;
  __nv_bfloat16* vt_head = v_t_bhds + static_cast<int64_t>(h) * D * S_pad;

  for (int t = threadIdx.x; t < half_d; t += blockDim.x) {
    const float c = cos_table[static_cast<int64_t>(s) * half_d + t];
    const float sn = sin_table[static_cast<int64_t>(s) * half_d + t];

    const float q0 = __bfloat162float(q_in[t]);
    const float q1 = __bfloat162float(q_in[t + half_d]);
    q_dst[t] = __float2bfloat16(q0 * c - q1 * sn);
    q_dst[t + half_d] = __float2bfloat16(q1 * c + q0 * sn);

    const float k0 = __bfloat162float(k_in[t]);
    const float k1 = __bfloat162float(k_in[t + half_d]);
    k_dst[t] = __float2bfloat16(k0 * c - k1 * sn);
    k_dst[t + half_d] = __float2bfloat16(k1 * c + k0 * sn);

    vt_head[static_cast<int64_t>(t) * S_pad + s] = v_in[t];
    vt_head[static_cast<int64_t>(t + half_d) * S_pad + s] = v_in[t + half_d];

    if (s == 0 && S_pad > S) {
      const __nv_bfloat16 zero = __float2bfloat16(0.0f);
      for (int sp = S; sp < S_pad; ++sp) {
        vt_head[static_cast<int64_t>(t) * S_pad + sp] = zero;
        vt_head[static_cast<int64_t>(t + half_d) * S_pad + sp] = zero;
      }
    }
  }
}

// 10. Exact FP32 row-wise softmax -> BF16 with zero padding to S_pad (for Tensor Core P @ V).
__global__ void softmax_f32_to_bf16_pad_kernel(const float* __restrict__ scores, __nv_bfloat16* __restrict__ probs,
                                               int rows, int S, int S_pad) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float* s_row = scores + static_cast<int64_t>(row) * S;
  __nv_bfloat16* p_row = probs + static_cast<int64_t>(row) * S_pad;

  float local_max = -1e30f;
  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    local_max = fmaxf(local_max, s_row[j]);
  }
  local_max = warp_max(local_max);

  __shared__ float smem[8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int num_warps = blockDim.x >> 5;
  if (lane == 0) smem[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < num_warps) ? smem[lane] : -1e30f;
    v = warp_max(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float row_max = smem[0];

  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    local_sum += expf(s_row[j] - row_max);
  }
  local_sum = warp_sum(local_sum);
  if (lane == 0) smem[wid] = local_sum;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < num_warps) ? smem[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) smem[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
  }
  __syncthreads();
  const float inv_sum = smem[0];

  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    p_row[j] = __float2bfloat16(expf(s_row[j] - row_max) * inv_sum);
  }
  for (int j = S + threadIdx.x; j < S_pad; j += blockDim.x) {
    p_row[j] = __float2bfloat16(0.0f);
  }
}

// 11. Transpose [H, S, D] -> [S, H, D] BF16.
__global__ void transpose_bhsd_to_shd_bf16_kernel(const __nv_bfloat16* __restrict__ in_bhsd,
                                                  __nv_bfloat16* __restrict__ out_shd, int S, int H, int D) {
  const int s = blockIdx.x;
  const int h = blockIdx.y;
  if (s >= S || h >= H) return;
  const __nv_bfloat16* src = in_bhsd + (static_cast<int64_t>(h) * S + s) * D;
  __nv_bfloat16* dst = out_shd + (static_cast<int64_t>(s) * H + h) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    dst[d] = src[d];
  }
}

// 12. Exact FP32-accum causal GQA suffix attention over split [prefix KV | suffix KV] (D == 128).
//     Grid: (S_suf, H_kv), Block: G * 32 threads (8 warps for Qwen3-VL 64Q/8KV = 8x shared KV reuse!).
template <int kBc>
__global__ void causal_gqa_suffix_attn_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q_suf, const __nv_bfloat16* __restrict__ K_pre,
    const __nv_bfloat16* __restrict__ V_pre, const __nv_bfloat16* __restrict__ K_suf,
    const __nv_bfloat16* __restrict__ V_suf, __nv_bfloat16* __restrict__ O_suf, int P, int S_suf, int H_q, int H_kv,
    int G, float scale) {
  const int q_i = blockIdx.x;
  const int h_kv = blockIdx.y;
  if (q_i >= S_suf || h_kv >= H_kv) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h_q = h_kv * G + wid;

  __shared__ __align__(16) __nv_bfloat16 sK[kBc][128];
  __shared__ __align__(16) __nv_bfloat16 sV[kBc][128];

  const __nv_bfloat16* q_ptr = Q_suf + (static_cast<int64_t>(q_i) * H_q + h_q) * 128;
  const float q0 = __bfloat162float(q_ptr[lane]);
  const float q1 = __bfloat162float(q_ptr[lane + 32]);
  const float q2 = __bfloat162float(q_ptr[lane + 64]);
  const float q3 = __bfloat162float(q_ptr[lane + 96]);

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const int kv_total = P + q_i + 1;
  for (int kv_base = 0; kv_base < kv_total; kv_base += kBc) {
    const int tile_len = min(kBc, kv_total - kv_base);
    // Cooperative uint4 (16 B = 8 BF16) load of tile_len * 128 elements (16 vecs per row).
    const int total_vecs = tile_len * 16;
    for (int idx = threadIdx.x; idx < total_vecs; idx += blockDim.x) {
      const int j = idx >> 4;
      const int vcol = idx & 15;
      const int kv_idx = kv_base + j;
      const __nv_bfloat16* k_src =
          (kv_idx < P) ? (K_pre + (static_cast<int64_t>(kv_idx) * H_kv + h_kv) * 128)
                       : (K_suf + (static_cast<int64_t>(kv_idx - P) * H_kv + h_kv) * 128);
      const __nv_bfloat16* v_src =
          (kv_idx < P) ? (V_pre + (static_cast<int64_t>(kv_idx) * H_kv + h_kv) * 128)
                       : (V_suf + (static_cast<int64_t>(kv_idx - P) * H_kv + h_kv) * 128);
      reinterpret_cast<uint4*>(sK[j])[vcol] = reinterpret_cast<const uint4*>(k_src)[vcol];
      reinterpret_cast<uint4*>(sV[j])[vcol] = reinterpret_cast<const uint4*>(v_src)[vcol];
    }
    __syncthreads();

    for (int j = 0; j < tile_len; ++j) {
      const float k0 = __bfloat162float(sK[j][lane]);
      const float k1 = __bfloat162float(sK[j][lane + 32]);
      const float k2 = __bfloat162float(sK[j][lane + 64]);
      const float k3 = __bfloat162float(sK[j][lane + 96]);

      float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
      dot = warp_sum(dot);
      const float score = dot * scale;

      const float m_new = fmaxf(m_i, score);
      const float alpha = expf(m_i - m_new);
      const float p = expf(score - m_new);

      l_i = l_i * alpha + p;
      m_i = m_new;

      const float v0 = __bfloat162float(sV[j][lane]);
      const float v1 = __bfloat162float(sV[j][lane + 32]);
      const float v2 = __bfloat162float(sV[j][lane + 64]);
      const float v3 = __bfloat162float(sV[j][lane + 96]);

      o0 = o0 * alpha + p * v0;
      o1 = o1 * alpha + p * v1;
      o2 = o2 * alpha + p * v2;
      o3 = o3 * alpha + p * v3;
    }
    __syncthreads();
  }

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  __nv_bfloat16* o_ptr = O_suf + (static_cast<int64_t>(q_i) * H_q + h_q) * 128;
  o_ptr[lane] = __float2bfloat16(o0 * inv_l);
  o_ptr[lane + 32] = __float2bfloat16(o1 * inv_l);
  o_ptr[lane + 64] = __float2bfloat16(o2 * inv_l);
  o_ptr[lane + 96] = __float2bfloat16(o3 * inv_l);
}

}  // namespace

void embed_lookup_bf16(const __nv_bfloat16* table, const int32_t* token_ids, __nv_bfloat16* out, int seq_len,
                       int hidden_size, cudaStream_t stream) {
  if (seq_len <= 0) return;
  embed_lookup_bf16_kernel<<<seq_len, 256, 0, stream>>>(table, token_ids, out, seq_len, hidden_size);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void scatter_add_rows_bf16(const __nv_bfloat16* src, const int32_t* dst_indices, __nv_bfloat16* dst, int num_rows,
                           int D, cudaStream_t stream) {
  if (num_rows <= 0) return;
  scatter_add_rows_bf16_kernel<<<num_rows, 256, 0, stream>>>(src, dst_indices, dst, num_rows, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void qwen3_qk_norm_mrope_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* q_norm_w,
                              const __nv_bfloat16* k_norm_w, const float* cos_table, const float* sin_table,
                              int seq_len, int H_q, int H_kv, float eps, cudaStream_t stream) {
  if (seq_len <= 0) return;
  dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(H_q + H_kv));
  qwen3_qk_norm_mrope_bf16_kernel<<<grid, 64, 0, stream>>>(q, k, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, H_q,
                                                           H_kv, eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void swiglu_split_to_fp8(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_fp8_e4m3* out_fp8, float* out_scale,
                         int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 1024));
  swiglu_split_amax_kernel<<<blocks, 256, 0, stream>>>(gate, up, out_scale, numel);
  finalize_fp8_scale_kernel<<<1, 1, 0, stream>>>(out_scale);
  swiglu_split_quant_kernel<<<blocks, 256, 0, stream>>>(gate, up, out_scale, out_fp8, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out_bf16, int64_t numel,
                       cudaStream_t stream) {
  if (numel <= 0) return;
  int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 1024));
  swiglu_split_bf16_kernel<<<blocks, 256, 0, stream>>>(gate, up, out_bf16, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, __nv_bfloat16* out,
                    int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  layernorm_bf16_kernel<<<M, 256, 0, stream>>>(x, weight, bias, out, M, D, eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_split_rope_bf16(const __nv_bfloat16* qkv, const float* cos_table, const float* sin_table,
                                __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, int S, int H, int D,
                                cudaStream_t stream) {
  if (S <= 0) return;
  dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(H));
  vision_qkv_split_rope_bf16_kernel<<<grid, 64, 0, stream>>>(qkv, cos_table, sin_table, q_out, k_out, v_out, S, H, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void vision_attn_bf16(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O, int S,
                      int H, int D, cudaStream_t stream) {
  if (S <= 0) return;
  const float scale = 1.0f / sqrtf(static_cast<float>(D));
  constexpr int kWarpsPerBlock = 4;
  dim3 grid(static_cast<unsigned int>((S + kWarpsPerBlock - 1) / kWarpsPerBlock), static_cast<unsigned int>(H));
  if (D == 72) {
    vision_attn_bf16_kernel<72, 32><<<grid, 128, 0, stream>>>(Q, K, V, O, S, H, scale);
  } else if (D == 64) {
    vision_attn_bf16_kernel<64, 32><<<grid, 128, 0, stream>>>(Q, K, V, O, S, H, scale);
  } else {
    throw std::runtime_error("vision_attn_bf16: unsupported head_dim=" + std::to_string(D));
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 1024));
  gelu_tanh_bf16_kernel<<<blocks, 256, 0, stream>>>(x, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void gelu_exact_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 1024));
  gelu_exact_bf16_kernel<<<blocks, 256, 0, stream>>>(x, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_split_rope_bhsd_bf16(const __nv_bfloat16* qkv, const float* cos_table, const float* sin_table,
                                     __nv_bfloat16* q_bhsd, __nv_bfloat16* k_bhsd, __nv_bfloat16* v_t_bhds, int S,
                                     int S_pad, int H, int D, cudaStream_t stream) {
  if (S <= 0) return;
  dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(H));
  vision_qkv_split_rope_bhsd_bf16_kernel<<<grid, 64, 0, stream>>>(qkv, cos_table, sin_table, q_bhsd, k_bhsd, v_t_bhds,
                                                                  S, S_pad, H, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void softmax_f32_to_bf16_pad(const float* scores, __nv_bfloat16* probs, int rows, int S, int S_pad,
                             cudaStream_t stream) {
  if (rows <= 0 || S <= 0) return;
  softmax_f32_to_bf16_pad_kernel<<<rows, 256, 0, stream>>>(scores, probs, rows, S, S_pad);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void transpose_bhsd_to_shd_bf16(const __nv_bfloat16* in_bhsd, __nv_bfloat16* out_shd, int S, int H, int D,
                                cudaStream_t stream) {
  if (S <= 0) return;
  dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(H));
  transpose_bhsd_to_shd_bf16_kernel<<<grid, 128, 0, stream>>>(in_bhsd, out_shd, S, H, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void causal_gqa_suffix_attn_bf16(const __nv_bfloat16* Q_suf, const __nv_bfloat16* K_pre, const __nv_bfloat16* V_pre,
                                 const __nv_bfloat16* K_suf, const __nv_bfloat16* V_suf, __nv_bfloat16* O_suf, int P,
                                 int S_suf, int H_q, int H_kv, int D, cudaStream_t stream) {
  if (S_suf <= 0) return;
  if (D != 128 || H_kv <= 0 || (H_q % H_kv) != 0) {
    throw std::runtime_error("causal_gqa_suffix_attn_bf16: requires D=128 and H_q % H_kv == 0");
  }
  const int G = H_q / H_kv;
  if (G <= 0 || G > 16) {
    throw std::runtime_error("causal_gqa_suffix_attn_bf16: unsupported GQA group size " + std::to_string(G));
  }
  const float scale = 1.0f / sqrtf(static_cast<float>(D));
  dim3 grid(static_cast<unsigned int>(S_suf), static_cast<unsigned int>(H_kv));
  causal_gqa_suffix_attn_d128_bf16_kernel<32><<<grid, G * 32, 0, stream>>>(Q_suf, K_pre, V_pre, K_suf, V_suf, O_suf, P,
                                                                           S_suf, H_q, H_kv, G, scale);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwen3vl_kernels
}  // namespace h3cuda
