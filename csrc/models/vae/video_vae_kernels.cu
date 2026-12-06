#include "core/cuda_utils.h"
#include "core/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace h3bw {
namespace vae_kernels {

namespace {

__device__ __forceinline__ float imagenet_mean(int c) {
  return (c == 0) ? 0.485f : ((c == 1) ? 0.456f : 0.406f);
}

__device__ __forceinline__ float imagenet_std(int c) {
  return (c == 0) ? 0.229f : ((c == 1) ? 0.224f : 0.225f);
}

__device__ __forceinline__ int reflect_index(int i, int len) {
  if (len <= 1) return 0;
  while (i < 0 || i >= len) {
    if (i < 0) i = -i;
    if (i >= len) i = 2 * len - 2 - i;
  }
  return i;
}

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8InvMax = 1.0f / 448.0f;
constexpr float kFp8MinScale = 1e-12f;

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float block_reduce_sum_f32(float val) {
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  val = warp_reduce_sum_f32(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float total = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) total = warp_reduce_sum_f32(total);
  if (threadIdx.x == 0) smem[0] = total;
  __syncthreads();
  float out = smem[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ float block_reduce_max_f32(float val) {
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  val = warp_reduce_max_f32(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float best = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) best = warp_reduce_max_f32(best);
  if (threadIdx.x == 0) smem[0] = best;
  __syncthreads();
  float out = smem[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
  if (!(val >= 0.0f)) val = 0.0f;
  atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
}

__device__ __forceinline__ __nv_fp8_e4m3 float_to_fp8_sat(float v) {
  v = fminf(fmaxf(v, -kFp8E4M3Max), kFp8E4M3Max);
  return __nv_fp8_e4m3(v);
}

__device__ __forceinline__ float silu_f32_scalar(float v) { return v / (1.0f + __expf(-v)); }

__global__ void scatter_patches_and_suffix_f32_vec4_kernel(const float* __restrict__ embedded,
                                                           const float* __restrict__ reg_tokens,
                                                           float* __restrict__ x_out, int num_patches, int num_reg,
                                                           int N, int D) {
  const int64_t row_global = blockIdx.x;
  const int b = static_cast<int>(row_global / N);
  const int r = static_cast<int>(row_global - static_cast<int64_t>(b) * N);
  const int D4 = D >> 2;
  float4* dst = reinterpret_cast<float4*>(x_out + row_global * D);

  if (r < num_patches) {
    const float4* src =
        reinterpret_cast<const float4*>(embedded + (static_cast<int64_t>(b) * num_patches + r) * D);
    for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
      dst[d4] = src[d4];
    }
  } else if (r < num_patches + num_reg) {
    const float4* src = reinterpret_cast<const float4*>(reg_tokens + static_cast<int64_t>(r - num_patches) * D);
    for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
      dst[d4] = src[d4];
    }
  } else {
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
      dst[d4] = z;
    }
  }
}

__global__ void scatter_patches_and_suffix_f32_scalar_kernel(const float* __restrict__ embedded,
                                                             const float* __restrict__ reg_tokens,
                                                             float* __restrict__ x_out, int num_patches, int num_reg,
                                                             int N, int D) {
  const int64_t row_global = blockIdx.x;
  const int b = static_cast<int>(row_global / N);
  const int r = static_cast<int>(row_global - static_cast<int64_t>(b) * N);
  float* dst = x_out + row_global * D;

  if (r < num_patches) {
    const float* src = embedded + (static_cast<int64_t>(b) * num_patches + r) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
  } else if (r < num_patches + num_reg) {
    const float* src = reg_tokens + static_cast<int64_t>(r - num_patches) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
  } else {
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = 0.0f;
  }
}

// Fast register-resident RMSNorm + per-tensor amax for D == 2048 (256 threads x 2 float4 = 2048 floats/row).
__global__ void rmsnorm_amax_f32_2048_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                             float* __restrict__ inv_rms_buf, float* __restrict__ out_scale,
                                             float eps) {
  const int64_t row = blockIdx.x;
  const float4* x4 = reinterpret_cast<const float4*>(x + row * 2048);
  const float4* w4 = reinterpret_cast<const float4*>(weight);

  const int i0 = threadIdx.x;
  const int i1 = threadIdx.x + 256;
  const float4 a = x4[i0];
  const float4 b = x4[i1];

  float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
  const float inv_rms = rsqrtf(block_reduce_sum_f32(sq) * (1.0f / 2048.0f) + eps);
  if (threadIdx.x == 0) inv_rms_buf[row] = inv_rms;

  const float4 wa = w4[i0];
  const float4 wb = w4[i1];
  float local_max = 0.0f;
  local_max = fmaxf(local_max, fabsf(a.x * inv_rms * wa.x));
  local_max = fmaxf(local_max, fabsf(a.y * inv_rms * wa.y));
  local_max = fmaxf(local_max, fabsf(a.z * inv_rms * wa.z));
  local_max = fmaxf(local_max, fabsf(a.w * inv_rms * wa.w));
  local_max = fmaxf(local_max, fabsf(b.x * inv_rms * wb.x));
  local_max = fmaxf(local_max, fabsf(b.y * inv_rms * wb.y));
  local_max = fmaxf(local_max, fabsf(b.z * inv_rms * wb.z));
  local_max = fmaxf(local_max, fabsf(b.w * inv_rms * wb.w));

  const float bmax = block_reduce_max_f32(local_max);
  if (threadIdx.x == 0) {
    const float scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    if (scale > __ldcg(out_scale)) {
      atomic_max_pos_float(out_scale, scale);
    }
  }
}

__global__ void rmsnorm_quant_fp8_2048_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                              const float* __restrict__ inv_rms_buf,
                                              const float* __restrict__ scale_ptr,
                                              __nv_fp8_e4m3* __restrict__ out_fp8) {
  const int64_t row = blockIdx.x;
  const float4* x4 = reinterpret_cast<const float4*>(x + row * 2048);
  const float4* w4 = reinterpret_cast<const float4*>(weight);
  __nv_fp8x4_e4m3* o4 = reinterpret_cast<__nv_fp8x4_e4m3*>(out_fp8 + row * 2048);

  const float inv_rms = inv_rms_buf[row];
  const float inv_scale = 1.0f / (*scale_ptr);

  const int i0 = threadIdx.x;
  const int i1 = threadIdx.x + 256;

  const float4 a = x4[i0];
  const float4 wa = w4[i0];
  float4 qa;
  qa.x = fminf(fmaxf((a.x * inv_rms * wa.x) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  qa.y = fminf(fmaxf((a.y * inv_rms * wa.y) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  qa.z = fminf(fmaxf((a.z * inv_rms * wa.z) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  qa.w = fminf(fmaxf((a.w * inv_rms * wa.w) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  o4[i0] = __nv_fp8x4_e4m3(qa);

  const float4 b = x4[i1];
  const float4 wb = w4[i1];
  float4 qb;
  qb.x = fminf(fmaxf((b.x * inv_rms * wb.x) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  qb.y = fminf(fmaxf((b.y * inv_rms * wb.y) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  qb.z = fminf(fmaxf((b.z * inv_rms * wb.z) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  qb.w = fminf(fmaxf((b.w * inv_rms * wb.w) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
  o4[i1] = __nv_fp8x4_e4m3(qb);
}

__global__ void rmsnorm_amax_f32_generic_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                                float* __restrict__ inv_rms_buf, float* __restrict__ out_scale, int D,
                                                float eps) {
  const int64_t row = blockIdx.x;
  const float* x_row = x + row * D;
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = x_row[d];
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum_f32(sq) / static_cast<float>(D) + eps);
  if (threadIdx.x == 0) inv_rms_buf[row] = inv_rms;

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(x_row[d] * inv_rms * weight[d]));
  }
  const float bmax = block_reduce_max_f32(local_max);
  if (threadIdx.x == 0) {
    const float scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    if (scale > __ldcg(out_scale)) {
      atomic_max_pos_float(out_scale, scale);
    }
  }
}

__global__ void rmsnorm_quant_fp8_generic_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                                 const float* __restrict__ inv_rms_buf,
                                                 const float* __restrict__ scale_ptr,
                                                 __nv_fp8_e4m3* __restrict__ out_fp8, int D) {
  const int64_t row = blockIdx.x;
  const float* x_row = x + row * D;
  __nv_fp8_e4m3* o_row = out_fp8 + row * D;
  const float inv_rms = inv_rms_buf[row];
  const float inv_scale = 1.0f / (*scale_ptr);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    o_row[d] = float_to_fp8_sat((x_row[d] * inv_rms * weight[d]) * inv_scale);
  }
}

// Fast zero-shared-memory 128-bit uint4 QKV split + per-head unit-weight QK-RMSNorm + 3D GPT-NeoX RoPE
// specialized for D == 64, rot_dim == 48 (half == 24).
// 8 threads per head (each thread owns 8 contiguous BF16 = 1 uint4 = 16 bytes), 4 heads per warp, 32 heads per block.
__global__ __launch_bounds__(256) void qkv_split_qknorm_rope_d64_r48_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ rope_table,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    int total_tokens, int N, int H, float eps) {
  constexpr int kHeadsPerBlock = 32;  // 256 threads / 8 threads per head
  const int head_in_block = threadIdx.x >> 3;
  const int sublane = threadIdx.x & 7;
  const int lane = threadIdx.x & 31;
  const int base_lane = lane & ~7;

  const int64_t total_pairs = static_cast<int64_t>(total_tokens) * H;
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * kHeadsPerBlock + head_in_block;
  const bool valid = (pair_idx < total_pairs);
  const int64_t safe_pair = valid ? pair_idx : (total_pairs - 1);

  const int m = static_cast<int>((H == 32) ? (safe_pair >> 5) : (safe_pair / H));
  const int rope_idx = m % N;

  const uint4* q_in = reinterpret_cast<const uint4*>(qkv + (safe_pair * 3LL + 0LL) * 64LL);
  const uint4* k_in = reinterpret_cast<const uint4*>(qkv + (safe_pair * 3LL + 1LL) * 64LL);
  const uint4* v_in = reinterpret_cast<const uint4*>(qkv + (safe_pair * 3LL + 2LL) * 64LL);

  uint4* q_dst = reinterpret_cast<uint4*>(q_out + safe_pair * 64LL);
  uint4* k_dst = reinterpret_cast<uint4*>(k_out + safe_pair * 64LL);
  uint4* v_dst = reinterpret_cast<uint4*>(v_out + safe_pair * 64LL);

  // Issue all 3 128-bit loads up front to overlap HBM latency.
  const uint4 v_vec = __ldg(v_in + sublane);
  const uint4 q_vec = __ldg(q_in + sublane);
  const uint4 k_vec = __ldg(k_in + sublane);

  if (valid) {
    v_dst[sublane] = v_vec;
  }

  // RoPE row has 48 BF16 = 6 uint4: [0..2]=cos[0..23], [3..5]=sin[0..23].
  uint4 c_vec = make_uint4(0u, 0u, 0u, 0u);
  uint4 s_vec = make_uint4(0u, 0u, 0u, 0u);
  const bool do_rot = (sublane < 6);
  if (do_rot) {
    const uint4* rope_u4 = reinterpret_cast<const uint4*>(rope_table + static_cast<int64_t>(rope_idx) * 48LL);
    const int r_chunk = (sublane < 3) ? sublane : (sublane - 3);
    c_vec = __ldg(rope_u4 + r_chunk);
    s_vec = __ldg(rope_u4 + 3 + r_chunk);
  }
  const int partner_sublane = (sublane < 3) ? (sublane + 3) : ((sublane < 6) ? (sublane - 3) : sublane);
  const int partner_lane = base_lane + partner_sublane;
  const float sign_s = (sublane < 3) ? -1.0f : 1.0f;

  auto process_qk = [&](const uint4& vec, uint4* dst) {
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vec);
    float f[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 p = __bfloat1622float2(vb[j]);
      f[2 * j + 0] = p.x;
      f[2 * j + 1] = p.y;
      sq = fmaf(p.x, p.x, sq);
      sq = fmaf(p.y, p.y, sq);
    }
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + eps);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      f[j] *= inv_rms;
    }

    const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&c_vec);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&s_vec);
    uint4 out_vec;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_vec);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p0 = __shfl_sync(0xffffffffu, f[2 * j + 0], partner_lane);
      const float p1 = __shfl_sync(0xffffffffu, f[2 * j + 1], partner_lane);
      float r0 = f[2 * j + 0];
      float r1 = f[2 * j + 1];
      if (do_rot) {
        const float2 cf = __bfloat1622float2(cb[j]);
        const float2 sf = __bfloat1622float2(sb[j]);
        r0 = fmaf(p0, sign_s * sf.x, r0 * cf.x);
        r1 = fmaf(p1, sign_s * sf.y, r1 * cf.y);
      }
      ob[j] = __float22bfloat162_rn(make_float2(r0, r1));
    }
    if (valid) {
      dst[sublane] = out_vec;
    }
  };

  process_qk(q_vec, q_dst);
  process_qk(k_vec, k_dst);
}

// Batched QKV split + per-head unit-weight QK-RMSNorm + repeated 3D GPT-NeoX RoPE (rope_idx = m % N).
// Head-interleaved QKV layout: [B_batch * N, H, 3, D] -> Q, K, V [B_batch, N, H, D].
// 1 warp per (m, h) head; dynamic shared memory = warps_per_block * 2 * D floats.
__global__ void qkv_split_qknorm_rope_batched_warp_kernel(const __nv_bfloat16* __restrict__ qkv,
                                                          const __nv_bfloat16* __restrict__ rope_table, int rot_dim,
                                                          __nv_bfloat16* __restrict__ q_out,
                                                          __nv_bfloat16* __restrict__ k_out,
                                                          __nv_bfloat16* __restrict__ v_out, int total_tokens, int N,
                                                          int H, int D, float eps) {
  extern __shared__ float smem[];
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
  const int64_t total_pairs = static_cast<int64_t>(total_tokens) * H;
  if (pair_idx >= total_pairs) return;

  const int64_t m = pair_idx / H;
  const int rope_idx = static_cast<int>(m % N);

  const __nv_bfloat16* q_in = qkv + (pair_idx * 3LL + 0LL) * D;
  const __nv_bfloat16* k_in = qkv + (pair_idx * 3LL + 1LL) * D;
  const __nv_bfloat16* v_in = qkv + (pair_idx * 3LL + 2LL) * D;

  __nv_bfloat16* q_dst = q_out + pair_idx * D;
  __nv_bfloat16* k_dst = k_out + pair_idx * D;
  __nv_bfloat16* v_dst = v_out + pair_idx * D;

  float* q_sm = smem + static_cast<std::size_t>(warp_in_block) * (2 * D);
  float* k_sm = q_sm + D;

  float sq_q = 0.0f;
  float sq_k = 0.0f;
  if (D == 64) {
    reinterpret_cast<__nv_bfloat162*>(v_dst)[lane] = reinterpret_cast<const __nv_bfloat162*>(v_in)[lane];
    const float2 qf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_in)[lane]);
    const float2 kf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(k_in)[lane]);
    q_sm[lane * 2 + 0] = qf.x;
    q_sm[lane * 2 + 1] = qf.y;
    k_sm[lane * 2 + 0] = kf.x;
    k_sm[lane * 2 + 1] = kf.y;
    sq_q = qf.x * qf.x + qf.y * qf.y;
    sq_k = kf.x * kf.x + kf.y * kf.y;
  } else {
    for (int d = lane; d < D; d += 32) {
      const float qv = __bfloat162float(q_in[d]);
      const float kv = __bfloat162float(k_in[d]);
      v_dst[d] = v_in[d];
      q_sm[d] = qv;
      k_sm[d] = kv;
      sq_q += qv * qv;
      sq_k += kv * kv;
    }
  }

  sq_q = warp_reduce_sum_f32(sq_q);
  sq_k = warp_reduce_sum_f32(sq_k);
  const float inv_rms_q = rsqrtf(sq_q / static_cast<float>(D) + eps);
  const float inv_rms_k = rsqrtf(sq_k / static_cast<float>(D) + eps);

  if (D == 64) {
    q_sm[lane * 2 + 0] *= inv_rms_q;
    q_sm[lane * 2 + 1] *= inv_rms_q;
    k_sm[lane * 2 + 0] *= inv_rms_k;
    k_sm[lane * 2 + 1] *= inv_rms_k;
  } else {
    for (int d = lane; d < D; d += 32) {
      q_sm[d] *= inv_rms_q;
      k_sm[d] *= inv_rms_k;
    }
  }
  __syncwarp();

  if (rope_table != nullptr && rot_dim > 0) {
    const int half = rot_dim >> 1;
    const __nv_bfloat16* rope_row = rope_table + static_cast<int64_t>(rope_idx) * rot_dim;
    for (int d = lane; d < half; d += 32) {
      const float c = __bfloat162float(rope_row[d]);
      const float s = __bfloat162float(rope_row[half + d]);
      const float q0 = q_sm[d];
      const float q1 = q_sm[d + half];
      q_dst[d] = __float2bfloat16(q0 * c - q1 * s);
      q_dst[d + half] = __float2bfloat16(q1 * c + q0 * s);

      const float k0 = k_sm[d];
      const float k1 = k_sm[d + half];
      k_dst[d] = __float2bfloat16(k0 * c - k1 * s);
      k_dst[d + half] = __float2bfloat16(k1 * c + k0 * s);
    }
    for (int d = rot_dim + lane; d < D; d += 32) {
      q_dst[d] = __float2bfloat16(q_sm[d]);
      k_dst[d] = __float2bfloat16(k_sm[d]);
    }
  } else {
    for (int d = lane; d < D; d += 32) {
      q_dst[d] = __float2bfloat16(q_sm[d]);
      k_dst[d] = __float2bfloat16(k_sm[d]);
    }
  }
}

// Persistent grid-stride vectorized residual + LayerScale add for D == 2048:
// Loads scale[0..2047] ONCE into registers per block and streams 128-bit float4 (x) + 64-bit uint2 (y).
__global__ __launch_bounds__(256) void residual_layerscale_add_f32_bf16_2048_kernel(
    float* __restrict__ x, const __nv_bfloat16* __restrict__ y, const float* __restrict__ scale, int M) {
  const int i0 = threadIdx.x;
  const int i1 = threadIdx.x + 256;

  const float4* s4 = reinterpret_cast<const float4*>(scale);
  const float4 sv0 = __ldg(s4 + i0);
  const float4 sv1 = __ldg(s4 + i1);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    float4* x4 = reinterpret_cast<float4*>(x + row * 2048LL);
    const uint2* y4 = reinterpret_cast<const uint2*>(y + row * 2048LL);

    float4 xv0 = x4[i0];
    const uint2 yp0 = __ldg(y4 + i0);
    float4 xv1 = x4[i1];
    const uint2 yp1 = __ldg(y4 + i1);

    const __nv_bfloat162* yb0 = reinterpret_cast<const __nv_bfloat162*>(&yp0);
    const float2 yf00 = __bfloat1622float2(yb0[0]);
    const float2 yf01 = __bfloat1622float2(yb0[1]);
    xv0.x = fmaf(yf00.x, sv0.x, xv0.x);
    xv0.y = fmaf(yf00.y, sv0.y, xv0.y);
    xv0.z = fmaf(yf01.x, sv0.z, xv0.z);
    xv0.w = fmaf(yf01.y, sv0.w, xv0.w);
    x4[i0] = xv0;

    const __nv_bfloat162* yb1 = reinterpret_cast<const __nv_bfloat162*>(&yp1);
    const float2 yf10 = __bfloat1622float2(yb1[0]);
    const float2 yf11 = __bfloat1622float2(yb1[1]);
    xv1.x = fmaf(yf10.x, sv1.x, xv1.x);
    xv1.y = fmaf(yf10.y, sv1.y, xv1.y);
    xv1.z = fmaf(yf11.x, sv1.z, xv1.z);
    xv1.w = fmaf(yf11.y, sv1.w, xv1.w);
    x4[i1] = xv1;
  }
}

__global__ __launch_bounds__(256) void residual_layerscale_add_f32_bf16_vec4_kernel(
    float* __restrict__ x, const __nv_bfloat16* __restrict__ y, const float* __restrict__ scale, int D) {
  const int64_t row = blockIdx.x;
  const int D4 = D >> 2;
  float4* x4 = reinterpret_cast<float4*>(x + row * D);
  const uint2* y4 = reinterpret_cast<const uint2*>(y + row * D);
  const float4* s4 = reinterpret_cast<const float4*>(scale);

  for (int d4 = threadIdx.x; d4 < D4; d4 += blockDim.x) {
    float4 xv = x4[d4];
    const uint2 yp = __ldg(y4 + d4);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yp);
    const float2 yf0 = __bfloat1622float2(yb[0]);
    const float2 yf1 = __bfloat1622float2(yb[1]);
    const float4 sv = __ldg(s4 + d4);
    xv.x = fmaf(yf0.x, sv.x, xv.x);
    xv.y = fmaf(yf0.y, sv.y, xv.y);
    xv.z = fmaf(yf1.x, sv.z, xv.z);
    xv.w = fmaf(yf1.y, sv.w, xv.w);
    x4[d4] = xv;
  }
}

__global__ void residual_layerscale_add_f32_bf16_kernel(float* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                                        const float* __restrict__ scale, int64_t numel, int D) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  int d = static_cast<int>(idx % D);
  x[idx] += __bfloat162float(y[idx]) * scale[d];
}

// Vectorized SwiGLU + FP8 E4M3 quantization for row-aligned D % 8 == 0 (zero 64-bit integer division).
__global__ void swiglu_amax_vec8_kernel(const __nv_bfloat16* __restrict__ gate_up, float* __restrict__ out_scale,
                                        int D) {
  const int64_t row = blockIdx.x;
  const int D8 = D >> 3;
  const uint4* g8 = reinterpret_cast<const uint4*>(gate_up + row * (2LL * D));
  const uint4* u8 = reinterpret_cast<const uint4*>(gate_up + row * (2LL * D) + D);

  float local_max = 0.0f;
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    const uint4 gp = g8[i];
    const uint4 up = u8[i];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gp);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&up);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 gf = __bfloat1622float2(gb[k]);
      const float2 uf = __bfloat1622float2(ub[k]);
      local_max = fmaxf(local_max, fabsf(silu_f32_scalar(gf.x) * uf.x));
      local_max = fmaxf(local_max, fabsf(silu_f32_scalar(gf.y) * uf.y));
    }
  }

  const float bmax = block_reduce_max_f32(local_max);
  if (threadIdx.x == 0) {
    const float scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    if (scale > __ldcg(out_scale)) {
      atomic_max_pos_float(out_scale, scale);
    }
  }
}

constexpr float kDelayedScaleHeadroom = 1.20f;

__global__ void record_delayed_scale_kernel(const float* __restrict__ exact_scale,
                                            float* __restrict__ delayed_scale_out) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const float s = fmaxf((*exact_scale) * kDelayedScaleHeadroom, kFp8MinScale);
    atomic_max_pos_float(delayed_scale_out, s);
  }
}

__global__ void swiglu_quant_vec8_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                         __nv_fp8_e4m3* __restrict__ out_fp8, const float* __restrict__ scale_ptr,
                                         float* __restrict__ delayed_scale_out, int D) {
  const int64_t row = blockIdx.x;
  const int D8 = D >> 3;
  const float scale = fmaxf(__ldg(scale_ptr), kFp8MinScale);
  if (delayed_scale_out != nullptr && row == 0 && threadIdx.x == 0) {
    const float s = fmaxf(scale * kDelayedScaleHeadroom, kFp8MinScale);
    atomic_max_pos_float(delayed_scale_out, s);
  }
  const float inv_scale = 1.0f / scale;
  const uint4* g8 = reinterpret_cast<const uint4*>(gate_up + row * (2LL * D));
  const uint4* u8 = reinterpret_cast<const uint4*>(gate_up + row * (2LL * D) + D);
  uint2* o8 = reinterpret_cast<uint2*>(out_fp8 + row * D);

  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    const uint4 gp = g8[i];
    const uint4 up = u8[i];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gp);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&up);

    const float2 gf0 = __bfloat1622float2(gb[0]);
    const float2 uf0 = __bfloat1622float2(ub[0]);
    const float2 gf1 = __bfloat1622float2(gb[1]);
    const float2 uf1 = __bfloat1622float2(ub[1]);
    float4 q0;
    q0.x = fminf(fmaxf(silu_f32_scalar(gf0.x) * uf0.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.y = fminf(fmaxf(silu_f32_scalar(gf0.y) * uf0.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.z = fminf(fmaxf(silu_f32_scalar(gf1.x) * uf1.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.w = fminf(fmaxf(silu_f32_scalar(gf1.y) * uf1.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    const float2 gf2 = __bfloat1622float2(gb[2]);
    const float2 uf2 = __bfloat1622float2(ub[2]);
    const float2 gf3 = __bfloat1622float2(gb[3]);
    const float2 uf3 = __bfloat1622float2(ub[3]);
    float4 q1;
    q1.x = fminf(fmaxf(silu_f32_scalar(gf2.x) * uf2.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.y = fminf(fmaxf(silu_f32_scalar(gf2.y) * uf2.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.z = fminf(fmaxf(silu_f32_scalar(gf3.x) * uf3.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.w = fminf(fmaxf(silu_f32_scalar(gf3.y) * uf3.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    __nv_fp8x4_e4m3 p0(q0);
    __nv_fp8x4_e4m3 p1(q1);
    uint2 packed;
    packed.x = p0.__x;
    packed.y = p1.__x;
    o8[i] = packed;
  }
}

// Single-pass delayed-scale SwiGLU + FP8 E4M3 quantization (reads gate_up ONCE via 128-bit uint4).
// Tracks amax_next only when any value exceeds the current scale headroom threshold, eliminating L2 atomic traffic.
__global__ __launch_bounds__(256) void swiglu_to_fp8_onepass_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up, __nv_fp8_e4m3* __restrict__ out_fp8,
    const float* __restrict__ scale_cur_ptr, float* __restrict__ amax_next_ptr, int D) {
  const int64_t row = blockIdx.x;
  const int D8 = D >> 3;
  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);

  const uint4* g8 = reinterpret_cast<const uint4*>(gate_up + row * (2LL * D));
  const uint4* u8 = reinterpret_cast<const uint4*>(gate_up + row * (2LL * D) + D);
  uint2* o8 = reinterpret_cast<uint2*>(out_fp8 + row * D);

  float local_max = 0.0f;
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    const uint4 gp = g8[i];
    const uint4 up = u8[i];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gp);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&up);

    const float2 gf0 = __bfloat1622float2(gb[0]);
    const float2 uf0 = __bfloat1622float2(ub[0]);
    const float2 gf1 = __bfloat1622float2(gb[1]);
    const float2 uf1 = __bfloat1622float2(ub[1]);
    const float v0 = silu_f32_scalar(gf0.x) * uf0.x;
    const float v1 = silu_f32_scalar(gf0.y) * uf0.y;
    const float v2 = silu_f32_scalar(gf1.x) * uf1.x;
    const float v3 = silu_f32_scalar(gf1.y) * uf1.y;
    local_max = fmaxf(local_max, fabsf(v0));
    local_max = fmaxf(local_max, fabsf(v1));
    local_max = fmaxf(local_max, fabsf(v2));
    local_max = fmaxf(local_max, fabsf(v3));
    float4 q0;
    q0.x = fminf(fmaxf(v0 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.y = fminf(fmaxf(v1 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.z = fminf(fmaxf(v2 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.w = fminf(fmaxf(v3 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    const float2 gf2 = __bfloat1622float2(gb[2]);
    const float2 uf2 = __bfloat1622float2(ub[2]);
    const float2 gf3 = __bfloat1622float2(gb[3]);
    const float2 uf3 = __bfloat1622float2(ub[3]);
    const float v4 = silu_f32_scalar(gf2.x) * uf2.x;
    const float v5 = silu_f32_scalar(gf2.y) * uf2.y;
    const float v6 = silu_f32_scalar(gf3.x) * uf3.x;
    const float v7 = silu_f32_scalar(gf3.y) * uf3.y;
    local_max = fmaxf(local_max, fabsf(v4));
    local_max = fmaxf(local_max, fabsf(v5));
    local_max = fmaxf(local_max, fabsf(v6));
    local_max = fmaxf(local_max, fabsf(v7));
    float4 q1;
    q1.x = fminf(fmaxf(v4 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.y = fminf(fmaxf(v5 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.z = fminf(fmaxf(v6 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.w = fminf(fmaxf(v7 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    __nv_fp8x4_e4m3 p0(q0);
    __nv_fp8x4_e4m3 p1(q1);
    uint2 packed;
    packed.x = p0.__x;
    packed.y = p1.__x;
    o8[i] = packed;
  }

  if (__syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max_f32(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next_ptr)) {
      atomic_max_pos_float(amax_next_ptr, bmax);
    }
  }
}

__global__ void swiglu_to_fp8_onepass_scalar_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                                    __nv_fp8_e4m3* __restrict__ out_fp8,
                                                    const float* __restrict__ scale_cur_ptr,
                                                    float* __restrict__ amax_next_ptr, int D) {
  const int64_t row = blockIdx.x;
  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);
  const __nv_bfloat16* g = gate_up + row * (2LL * D);
  const __nv_bfloat16* u = g + D;
  __nv_fp8_e4m3* o = out_fp8 + row * D;

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = silu_f32_scalar(__bfloat162float(g[d])) * __bfloat162float(u[d]);
    local_max = fmaxf(local_max, fabsf(v));
    o[d] = float_to_fp8_sat(v * inv_scale);
  }
  if (__syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max_f32(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next_ptr)) {
      atomic_max_pos_float(amax_next_ptr, bmax);
    }
  }
}

__global__ void update_delayed_scales_kernel(float* __restrict__ scale_cur, float* __restrict__ amax_next,
                                             int num_layers) {
  for (int l = threadIdx.x; l < num_layers; l += blockDim.x) {
    const float amax = amax_next[l];
    if (amax > 0.0f) {
      const float candidate = fmaxf(amax * (kDelayedScaleHeadroom * kFp8InvMax), kFp8MinScale);
      scale_cur[l] = fmaxf(scale_cur[l], candidate);
      amax_next[l] = 0.0f;
    }
  }
}

__global__ void layernorm_strip_suffix_f32_2048_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                                       const float* __restrict__ bias, float* __restrict__ out,
                                                       int num_patches, int N, float eps) {
  const int64_t out_row = blockIdx.x;
  const int b = static_cast<int>(out_row / num_patches);
  const int p = static_cast<int>(out_row - static_cast<int64_t>(b) * num_patches);
  const int64_t in_row = static_cast<int64_t>(b) * N + p;

  const float4* x4 = reinterpret_cast<const float4*>(x + in_row * 2048);
  const float4* w4 = reinterpret_cast<const float4*>(weight);
  const float4* b4 = reinterpret_cast<const float4*>(bias);
  float4* o4 = reinterpret_cast<float4*>(out + out_row * 2048);

  const int i0 = threadIdx.x;
  const int i1 = threadIdx.x + 256;
  const float4 a = x4[i0];
  const float4 c = x4[i1];

  const float sum = a.x + a.y + a.z + a.w + c.x + c.y + c.z + c.w;
  const float mean = block_reduce_sum_f32(sum) * (1.0f / 2048.0f);

  const float ax = a.x - mean, ay = a.y - mean, az = a.z - mean, aw = a.w - mean;
  const float cx = c.x - mean, cy = c.y - mean, cz = c.z - mean, cw = c.w - mean;
  const float var_sum = ax * ax + ay * ay + az * az + aw * aw + cx * cx + cy * cy + cz * cz + cw * cw;
  const float inv_std = rsqrtf(block_reduce_sum_f32(var_sum) * (1.0f / 2048.0f) + eps);

  const float4 wa = w4[i0], ba = b4[i0];
  o4[i0] = make_float4(ax * inv_std * wa.x + ba.x, ay * inv_std * wa.y + ba.y, az * inv_std * wa.z + ba.z,
                       aw * inv_std * wa.w + ba.w);

  const float4 wc = w4[i1], bc = b4[i1];
  o4[i1] = make_float4(cx * inv_std * wc.x + bc.x, cy * inv_std * wc.y + bc.y, cz * inv_std * wc.z + bc.z,
                       cw * inv_std * wc.w + bc.w);
}

__global__ void layernorm_strip_suffix_f32_generic_kernel(const float* __restrict__ x,
                                                          const float* __restrict__ weight,
                                                          const float* __restrict__ bias, float* __restrict__ out,
                                                          int num_patches, int N, int D, float eps) {
  const int64_t out_row = blockIdx.x;
  const int b = static_cast<int>(out_row / num_patches);
  const int p = static_cast<int>(out_row - static_cast<int64_t>(b) * num_patches);
  const float* xr = x + (static_cast<int64_t>(b) * N + p) * D;
  float* orow = out + out_row * D;

  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) sum += xr[d];
  const float mean = block_reduce_sum_f32(sum) / static_cast<float>(D);

  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float diff = xr[d] - mean;
    var_sum += diff * diff;
  }
  const float inv_std = rsqrtf(block_reduce_sum_f32(var_sum) / static_cast<float>(D) + eps);

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    orow[d] = (xr[d] - mean) * inv_std * weight[d] + bias[d];
  }
}

__global__ __launch_bounds__(256) void unpack_vit3d_patches_batched_f32_kernel(const float* __restrict__ proj_out,
                                                                               float* __restrict__ tile_f32,
                                                                               int B_batch, int T_t, int H_t, int W_t) {
  const int64_t num_patches = static_cast<int64_t>(T_t) * H_t * W_t;
  const int64_t total_patches = static_cast<int64_t>(B_batch) * num_patches;
  const int64_t patch_global = blockIdx.x;
  if (patch_global >= total_patches) return;

  const int b = static_cast<int>(patch_global / num_patches);
  const int p = static_cast<int>(patch_global - static_cast<int64_t>(b) * num_patches);
  const int w = p % W_t;
  const int th = p / W_t;
  const int h = th % H_t;
  const int t = th / H_t;

  const int tid = threadIdx.x;  // 0..255 = ph * 16 + pw
  const int ph = tid >> 4;
  const int pw = tid & 15;
  const int py = h * 16 + ph;
  const int px = w * 16 + pw;
  const int tile_h = H_t * 16;
  const int tile_w = W_t * 16;
  const int64_t tile_elems = num_patches * 3072LL;

  const float* src_patch = proj_out + patch_global * 3072LL;
  float* dst_tile = tile_f32 + static_cast<int64_t>(b) * tile_elems;

  #pragma unroll
  for (int pt = 0; pt < 4; ++pt) {
    const float r = src_patch[((0 * 4 + pt) * 256) + tid];
    const float g = src_patch[((1 * 4 + pt) * 256) + tid];
    const float bv = src_patch[((2 * 4 + pt) * 256) + tid];
    const int F = t * 4 + pt;
    float* dst_px = dst_tile + ((static_cast<int64_t>(F) * tile_h + py) * tile_w + px) * 3LL;
    dst_px[0] = r;
    dst_px[1] = g;
    dst_px[2] = bv;
  }
}

__global__ __launch_bounds__(256) void blend_and_place_tile_f32_kernel(
    const float* __restrict__ curr_tile, const float* __restrict__ prev_row_bottom,
    const float* __restrict__ left_tile_right, float* __restrict__ canvas, int F, int tile_h, int tile_w, int keep_h,
    int keep_w, int y_ov_prev, int x_ov_prev, int y_start, int x_start, int full_h, int full_w) {
  const int f = blockIdx.y;
  const int pix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int keep_hw = keep_h * keep_w;
  if (f >= F || pix >= keep_hw) return;

  const int ly = pix / keep_w;
  const int lx = pix - ly * keep_w;

  const float* src = curr_tile + ((static_cast<int64_t>(f) * tile_h + ly) * tile_w + lx) * 3LL;
  float v0 = src[0];
  float v1 = src[1];
  float v2 = src[2];

  // Official AutoencoderKL.tiled_decode blends vertically FIRST (with unblended tile above),
  // then horizontally SECOND (with unblended tile to the left).
  if (prev_row_bottom != nullptr && ly < y_ov_prev) {
    const float wb = static_cast<float>(ly) / static_cast<float>(y_ov_prev);
    const float wa = 1.0f - wb;
    const float* a = prev_row_bottom + ((static_cast<int64_t>(f) * y_ov_prev + ly) * tile_w + lx) * 3LL;
    v0 = fmaf(a[0], wa, v0 * wb);
    v1 = fmaf(a[1], wa, v1 * wb);
    v2 = fmaf(a[2], wa, v2 * wb);
  }

  if (left_tile_right != nullptr && lx < x_ov_prev) {
    const float wb = static_cast<float>(lx) / static_cast<float>(x_ov_prev);
    const float wa = 1.0f - wb;
    const float* a = left_tile_right + ((static_cast<int64_t>(f) * tile_h + ly) * x_ov_prev + lx) * 3LL;
    v0 = fmaf(a[0], wa, v0 * wb);
    v1 = fmaf(a[1], wa, v1 * wb);
    v2 = fmaf(a[2], wa, v2 * wb);
  }

  const int gy = y_start + ly;
  const int gx = x_start + lx;
  float* dst = canvas + ((static_cast<int64_t>(f) * full_h + gy) * full_w + gx) * 3LL;
  dst[0] = v0;
  dst[1] = v1;
  dst[2] = v2;
}

__global__ void extract_tile_bottom_f32_kernel(const float* __restrict__ curr_tile, float* __restrict__ dst_bottom,
                                               int F, int tile_h, int tile_w, int y_ov) {
  int64_t total = static_cast<int64_t>(F) * y_ov * tile_w * 3;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int c = static_cast<int>(idx % 3);
  int64_t pix = idx / 3;
  int lx = static_cast<int>(pix % tile_w);
  pix /= tile_w;
  int ly = static_cast<int>(pix % y_ov);
  int f = static_cast<int>(pix / y_ov);

  int src_y = (tile_h - y_ov) + ly;
  dst_bottom[idx] = curr_tile[((static_cast<int64_t>(f) * tile_h + src_y) * tile_w + lx) * 3 + c];
}

__global__ void extract_tile_right_f32_kernel(const float* __restrict__ curr_tile, float* __restrict__ dst_right,
                                              int F, int tile_h, int tile_w, int x_ov) {
  int64_t total = static_cast<int64_t>(F) * tile_h * x_ov * 3;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int c = static_cast<int>(idx % 3);
  int64_t pix = idx / 3;
  int lx = static_cast<int>(pix % x_ov);
  pix /= x_ov;
  int ly = static_cast<int>(pix % tile_h);
  int f = static_cast<int>(pix / tile_h);

  int src_x = (tile_w - x_ov) + lx;
  dst_right[idx] = curr_tile[((static_cast<int64_t>(f) * tile_h + ly) * tile_w + src_x) * 3 + c];
}

__global__ void temporal_blend_f32_vec4_kernel(float* __restrict__ chunk_frames,
                                               const float* __restrict__ prev_overlap, int overlap_frames,
                                               int64_t frame_elems4) {
  const int f = blockIdx.y;
  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (f >= overlap_frames || idx4 >= frame_elems4) return;

  const float wb = static_cast<float>(f) / static_cast<float>(overlap_frames);
  const float wa = 1.0f - wb;
  const int64_t off4 = static_cast<int64_t>(f) * frame_elems4 + idx4;
  float4* dst4 = reinterpret_cast<float4*>(chunk_frames);
  const float4* src4 = reinterpret_cast<const float4*>(prev_overlap);
  const float4 a = src4[off4];
  const float4 b = dst4[off4];
  dst4[off4] = make_float4(fmaf(a.x, wa, b.x * wb), fmaf(a.y, wa, b.y * wb), fmaf(a.z, wa, b.z * wb),
                           fmaf(a.w, wa, b.w * wb));
}

__global__ void temporal_blend_f32_kernel(float* __restrict__ chunk_frames, const float* __restrict__ prev_overlap,
                                          int overlap_frames, int64_t frame_elems) {
  int64_t total = static_cast<int64_t>(overlap_frames) * frame_elems;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int f = static_cast<int>(idx / frame_elems);
  float wb = static_cast<float>(f) / static_cast<float>(overlap_frames);
  float wa = 1.0f - wb;
  chunk_frames[idx] = prev_overlap[idx] * wa + chunk_frames[idx] * wb;
}

__device__ __forceinline__ uint8_t denorm_ch_to_u8(float x, float std_v, float mean_v) {
  float v = fmaf(x, std_v, mean_v);
  v = fminf(fmaxf(v, 0.0f), 1.0f);
  int q = __float2int_rn(v * 255.0f);
  q = max(0, min(255, q));
  return static_cast<uint8_t>(q);
}

__global__ __launch_bounds__(256) void imagenet_denorm_to_u8_vec12_kernel(const float* __restrict__ frames_f32,
                                                                          uint8_t* __restrict__ out_u8,
                                                                          int64_t num_vec4_pixels) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_vec4_pixels) return;

  const float4* src4 = reinterpret_cast<const float4*>(frames_f32) + idx * 3LL;
  uchar4* dst4 = reinterpret_cast<uchar4*>(out_u8) + idx * 3LL;

  const float4 a0 = __ldg(src4 + 0);  // R0, G0, B0, R1
  const float4 a1 = __ldg(src4 + 1);  // G1, B1, R2, G2
  const float4 a2 = __ldg(src4 + 2);  // B2, R3, G3, B3

  dst4[0] = make_uchar4(denorm_ch_to_u8(a0.x, 0.229f, 0.485f), denorm_ch_to_u8(a0.y, 0.224f, 0.456f),
                        denorm_ch_to_u8(a0.z, 0.225f, 0.406f), denorm_ch_to_u8(a0.w, 0.229f, 0.485f));
  dst4[1] = make_uchar4(denorm_ch_to_u8(a1.x, 0.224f, 0.456f), denorm_ch_to_u8(a1.y, 0.225f, 0.406f),
                        denorm_ch_to_u8(a1.z, 0.229f, 0.485f), denorm_ch_to_u8(a1.w, 0.224f, 0.456f));
  dst4[2] = make_uchar4(denorm_ch_to_u8(a2.x, 0.225f, 0.406f), denorm_ch_to_u8(a2.y, 0.229f, 0.485f),
                        denorm_ch_to_u8(a2.z, 0.224f, 0.456f), denorm_ch_to_u8(a2.w, 0.225f, 0.406f));
}

__global__ void imagenet_denorm_to_u8_kernel(const float* __restrict__ frames_f32, uint8_t* __restrict__ out_u8,
                                             int64_t total_elems) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  int c = static_cast<int>(idx % 3);
  float v = frames_f32[idx] * imagenet_std(c) + imagenet_mean(c);
  v = fminf(fmaxf(v, 0.0f), 1.0f);
  int q = static_cast<int>(rintf(v * 255.0f));
  if (q < 0) q = 0;
  if (q > 255) q = 255;
  out_u8[idx] = static_cast<uint8_t>(q);
}

__global__ void imagenet_norm_u8_to_hwc_f32_kernel(const uint8_t* __restrict__ rgb_u8, float* __restrict__ out_hwc,
                                                   int64_t total_elems) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  int c = static_cast<int>(idx % 3);
  float v = static_cast<float>(rgb_u8[idx]) * (1.0f / 255.0f);
  out_hwc[idx] = (v - imagenet_mean(c)) / imagenet_std(c);
}

__global__ void extract_hwc_tile_f32_kernel(const float* __restrict__ full_hwc, float* __restrict__ tile_hwc,
                                            int full_w, int y0, int x0, int tile_h, int tile_w, int C) {
  int64_t total = static_cast<int64_t>(tile_h) * tile_w * C;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int c = static_cast<int>(idx % C);
  int64_t pix = idx / C;
  int lx = static_cast<int>(pix % tile_w);
  int ly = static_cast<int>(pix / tile_w);

  int gy = y0 + ly;
  int gx = x0 + lx;
  tile_hwc[idx] = full_hwc[(static_cast<int64_t>(gy) * full_w + gx) * C + c];
}

// GroupNorm(num_groups, C, eps) + SiLU on HWC tensor [HW, C].
// Uses double accumulation over each group for exact variance stability.
__global__ void groupnorm_silu_hwc_f32_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                              const float* __restrict__ bias, float* __restrict__ out, int HW, int C,
                                              int num_groups, float eps) {
  int g = blockIdx.x;
  if (g >= num_groups) return;
  int group_c = C / num_groups;
  int c_start = g * group_c;
  int64_t group_elems = static_cast<int64_t>(HW) * group_c;

  double sum = 0.0;
  double sum_sq = 0.0;
  for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
    int p = static_cast<int>(i / group_c);
    int lc = static_cast<int>(i % group_c);
    double v = static_cast<double>(x[static_cast<int64_t>(p) * C + (c_start + lc)]);
    sum += v;
    sum_sq += v * v;
  }

  __shared__ double s_sum[32];
  __shared__ double s_sq[32];

  unsigned mask = 0xffffffffu;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(mask, sum, offset);
    sum_sq += __shfl_down_sync(mask, sum_sq, offset);
  }
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sum_sq;
  }
  __syncthreads();

  if (warp == 0) {
    int num_warps = (blockDim.x + 31) >> 5;
    double a = (lane < num_warps) ? s_sum[lane] : 0.0;
    double b = (lane < num_warps) ? s_sq[lane] : 0.0;
    for (int offset = 16; offset > 0; offset >>= 1) {
      a += __shfl_down_sync(mask, a, offset);
      b += __shfl_down_sync(mask, b, offset);
    }
    if (lane == 0) {
      double mean = a / static_cast<double>(group_elems);
      double var = b / static_cast<double>(group_elems) - mean * mean;
      if (var < 0.0) var = 0.0;
      s_sum[0] = mean;
      s_sq[0] = rsqrt(var + static_cast<double>(eps));
    }
  }
  __syncthreads();

  float mean = static_cast<float>(s_sum[0]);
  float inv_std = static_cast<float>(s_sq[0]);

  for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
    int p = static_cast<int>(i / group_c);
    int lc = static_cast<int>(i % group_c);
    int c = c_start + lc;
    int64_t off = static_cast<int64_t>(p) * C + c;
    float y = (x[off] - mean) * inv_std * weight[c] + bias[c];
    // SiLU
    y = y / (1.0f + expf(-y));
    out[off] = y;
  }
}

// Builds col [row_count * W_out, 9 * C_in] from x_hwc [H_in, W_in, C_in] with reflect padding.
// Matches weight reordered as [C_out, 9, C_in] (kh*3 + kw outer, ic inner).
__global__ void im2col_hwc_3x3_reflect_f32_kernel(const float* __restrict__ x_hwc, float* __restrict__ col, int H_in,
                                                  int W_in, int C_in, int W_out, int row_start, int row_count,
                                                  int stride, int pad_top, int pad_left) {
  int K = 9 * C_in;
  int64_t total = static_cast<int64_t>(row_count) * W_out * K;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int k = static_cast<int>(idx % K);
  int64_t pos = idx / K;
  int ox = static_cast<int>(pos % W_out);
  int lr = static_cast<int>(pos / W_out);
  int oy = row_start + lr;

  int ic = k % C_in;
  int tap = k / C_in;
  int kh = tap / 3;
  int kw = tap % 3;

  int iy = reflect_index(oy * stride + kh - pad_top, H_in);
  int ix = reflect_index(ox * stride + kw - pad_left, W_in);

  col[idx] = x_hwc[(static_cast<int64_t>(iy) * W_in + ix) * C_in + ic];
}

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b,
                               int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  dst[idx] = a[idx] + b[idx];
}

}  // namespace

void scatter_patches_and_suffix_f32(const float* embedded, const float* reg_tokens_f32, float* x_out, int B_batch,
                                    int num_patches, int num_reg, int D, cudaStream_t stream) {
  const int N = num_patches + num_reg + 1;
  const int total_rows = B_batch * N;
  if (total_rows <= 0 || D <= 0) return;
  const bool vec4 = ((D & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(embedded) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(reg_tokens_f32) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(x_out) & 15u) == 0);
  if (vec4) {
    scatter_patches_and_suffix_f32_vec4_kernel<<<total_rows, 256, 0, stream>>>(embedded, reg_tokens_f32, x_out,
                                                                               num_patches, num_reg, N, D);
  } else {
    scatter_patches_and_suffix_f32_scalar_kernel<<<total_rows, 256, 0, stream>>>(embedded, reg_tokens_f32, x_out,
                                                                                 num_patches, num_reg, N, D);
  }
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_f32_to_fp8(const float* x, const float* weight, __nv_fp8_e4m3* out_fp8, float* out_scale,
                        float* inv_rms_buf, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  H3BW_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  const bool fast2048 = (D == 2048) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out_fp8) & 3u) == 0);
  if (fast2048) {
    rmsnorm_amax_f32_2048_kernel<<<M, 256, 0, stream>>>(x, weight, inv_rms_buf, out_scale, eps);
    H3BW_CUDA_CHECK(cudaGetLastError());
    rmsnorm_quant_fp8_2048_kernel<<<M, 256, 0, stream>>>(x, weight, inv_rms_buf, out_scale, out_fp8);
    H3BW_CUDA_CHECK(cudaGetLastError());
  } else {
    const int threads = (D >= 1024) ? 256 : 128;
    rmsnorm_amax_f32_generic_kernel<<<M, threads, 0, stream>>>(x, weight, inv_rms_buf, out_scale, D, eps);
    H3BW_CUDA_CHECK(cudaGetLastError());
    rmsnorm_quant_fp8_generic_kernel<<<M, threads, 0, stream>>>(x, weight, inv_rms_buf, out_scale, out_fp8, D);
    H3BW_CUDA_CHECK(cudaGetLastError());
  }
}

void qkv_split_qknorm_rope_batched_bf16(const __nv_bfloat16* qkv, const __nv_bfloat16* rope_table, int rot_dim,
                                        __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, int B_batch,
                                        int N, int H, int D, float eps, cudaStream_t stream) {
  const int total_tokens = B_batch * N;
  if (total_tokens <= 0 || H <= 0 || D <= 0) return;
  const int64_t total_pairs = static_cast<int64_t>(total_tokens) * H;
  const bool fast_d64_r48 = (D == 64) && (rot_dim == 48) && (rope_table != nullptr) &&
                            ((reinterpret_cast<std::uintptr_t>(qkv) & 15u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(rope_table) & 15u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(q_out) & 15u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(k_out) & 15u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(v_out) & 15u) == 0);
  if (fast_d64_r48) {
    constexpr int kHeadsPerBlock = 32;
    constexpr int kThreads = kHeadsPerBlock * 8;
    const int blocks = static_cast<int>((total_pairs + kHeadsPerBlock - 1) / kHeadsPerBlock);
    qkv_split_qknorm_rope_d64_r48_kernel<<<blocks, kThreads, 0, stream>>>(qkv, rope_table, q_out, k_out, v_out,
                                                                          total_tokens, N, H, eps);
    H3BW_CUDA_CHECK(cudaGetLastError());
    return;
  }
  constexpr int kWarpsPerBlock = 4;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int blocks = static_cast<int>((total_pairs + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const std::size_t smem_bytes = static_cast<std::size_t>(kWarpsPerBlock) * 2 * D * sizeof(float);
  qkv_split_qknorm_rope_batched_warp_kernel<<<blocks, kThreads, smem_bytes, stream>>>(
      qkv, rope_table, rot_dim, q_out, k_out, v_out, total_tokens, N, H, D, eps);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void residual_layerscale_add_f32_bf16(float* x, const __nv_bfloat16* y, const float* scale, int M, int D,
                                      cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool vec4 = ((D & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(y) & 7u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(scale) & 15u) == 0);
  if (vec4 && D == 2048) {
    // 2256 blocks = 12 blocks/SM on 188-SM Blackwell (exact 2-wave saturation), scale loaded once per block.
    const int blocks = (M < 2256) ? M : 2256;
    residual_layerscale_add_f32_bf16_2048_kernel<<<blocks, 256, 0, stream>>>(x, y, scale, M);
  } else if (vec4) {
    residual_layerscale_add_f32_bf16_vec4_kernel<<<M, 256, 0, stream>>>(x, y, scale, D);
  } else {
    int64_t numel = static_cast<int64_t>(M) * D;
    int threads = 256;
    int blocks = static_cast<int>((numel + threads - 1) / threads);
    residual_layerscale_add_f32_bf16_kernel<<<blocks, threads, 0, stream>>>(x, y, scale, numel, D);
  }
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void swiglu_to_fp8_fast(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, float* out_scale, int M, int D,
                        cudaStream_t stream, float* delayed_scale_out) {
  if (M <= 0 || D <= 0) return;
  const bool vec8 = ((D & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(gate_up) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (vec8) {
    H3BW_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
    swiglu_amax_vec8_kernel<<<M, 256, 0, stream>>>(gate_up, out_scale, D);
    H3BW_CUDA_CHECK(cudaGetLastError());
    swiglu_quant_vec8_kernel<<<M, 256, 0, stream>>>(gate_up, out_fp8, out_scale, delayed_scale_out, D);
    H3BW_CUDA_CHECK(cudaGetLastError());
  } else {
    ::h3bw::swiglu_to_fp8(gate_up, out_fp8, out_scale, M, D, stream);
    if (delayed_scale_out != nullptr) {
      record_delayed_scale_kernel<<<1, 1, 0, stream>>>(out_scale, delayed_scale_out);
      H3BW_CUDA_CHECK(cudaGetLastError());
    }
  }
}

void swiglu_to_fp8_delayed(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                           float* amax_next, int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool vec8 = ((D & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(gate_up) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (vec8) {
    swiglu_to_fp8_onepass_vec8_kernel<<<M, 256, 0, stream>>>(gate_up, out_fp8, scale_cur, amax_next, D);
  } else {
    swiglu_to_fp8_onepass_scalar_kernel<<<M, 256, 0, stream>>>(gate_up, out_fp8, scale_cur, amax_next, D);
  }
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void update_delayed_scales(float* scale_cur, float* amax_next, int num_layers, cudaStream_t stream) {
  if (num_layers <= 0) return;
  const int threads = (num_layers <= 64) ? 64 : 128;
  update_delayed_scales_kernel<<<1, threads, 0, stream>>>(scale_cur, amax_next, num_layers);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void layernorm_strip_suffix_f32(const float* x, const float* weight, const float* bias, float* out, int B_batch,
                                int num_patches, int num_suffix, int D, float eps, cudaStream_t stream) {
  const int total_patches = B_batch * num_patches;
  if (total_patches <= 0 || D <= 0) return;
  const int N = num_patches + num_suffix;
  const bool fast2048 = (D == 2048) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(bias) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0);
  if (fast2048) {
    layernorm_strip_suffix_f32_2048_kernel<<<total_patches, 256, 0, stream>>>(x, weight, bias, out, num_patches, N,
                                                                              eps);
  } else {
    const int threads = (D >= 1024) ? 256 : 128;
    layernorm_strip_suffix_f32_generic_kernel<<<total_patches, threads, 0, stream>>>(x, weight, bias, out, num_patches,
                                                                                     N, D, eps);
  }
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void unpack_vit3d_patches_batched_f32(const float* proj_out, float* tile_f32, int B_batch, int T_t, int H_t, int W_t,
                                      cudaStream_t stream) {
  const int64_t total_patches = static_cast<int64_t>(B_batch) * T_t * H_t * W_t;
  if (total_patches <= 0) return;
  unpack_vit3d_patches_batched_f32_kernel<<<static_cast<int>(total_patches), 256, 0, stream>>>(proj_out, tile_f32,
                                                                                               B_batch, T_t, H_t, W_t);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void blend_and_place_tile_f32(const float* curr_tile, const float* prev_row_bottom, const float* left_tile_right,
                              float* canvas, int F, int tile_h, int tile_w, int keep_h, int keep_w, int y_ov_prev,
                              int x_ov_prev, int y_start, int x_start, int full_h, int full_w, cudaStream_t stream) {
  const int keep_hw = keep_h * keep_w;
  if (F <= 0 || keep_hw <= 0) return;
  const int threads = 256;
  const dim3 grid(static_cast<unsigned int>((keep_hw + threads - 1) / threads), static_cast<unsigned int>(F));
  blend_and_place_tile_f32_kernel<<<grid, threads, 0, stream>>>(curr_tile, prev_row_bottom, left_tile_right, canvas, F,
                                                                tile_h, tile_w, keep_h, keep_w, y_ov_prev, x_ov_prev,
                                                                y_start, x_start, full_h, full_w);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void extract_tile_bottom_f32(const float* curr_tile, float* dst_bottom, int F, int tile_h, int tile_w, int y_ov,
                             cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(F) * y_ov * tile_w * 3;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  extract_tile_bottom_f32_kernel<<<blocks, threads, 0, stream>>>(curr_tile, dst_bottom, F, tile_h, tile_w, y_ov);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void extract_tile_right_f32(const float* curr_tile, float* dst_right, int F, int tile_h, int tile_w, int x_ov,
                            cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(F) * tile_h * x_ov * 3;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  extract_tile_right_f32_kernel<<<blocks, threads, 0, stream>>>(curr_tile, dst_right, F, tile_h, tile_w, x_ov);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void temporal_blend_f32(float* chunk_frames, const float* prev_overlap, int overlap_frames, int H, int W,
                        cudaStream_t stream) {
  if (overlap_frames <= 0 || H <= 0 || W <= 0) return;
  int64_t frame_elems = static_cast<int64_t>(H) * W * 3;
  const bool vec4 = ((frame_elems & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(chunk_frames) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(prev_overlap) & 15u) == 0);
  if (vec4) {
    const int64_t frame_elems4 = frame_elems >> 2;
    const int threads = 256;
    const dim3 grid(static_cast<unsigned int>((frame_elems4 + threads - 1) / threads),
                    static_cast<unsigned int>(overlap_frames));
    temporal_blend_f32_vec4_kernel<<<grid, threads, 0, stream>>>(chunk_frames, prev_overlap, overlap_frames,
                                                                 frame_elems4);
  } else {
    int64_t total = static_cast<int64_t>(overlap_frames) * frame_elems;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    temporal_blend_f32_kernel<<<blocks, threads, 0, stream>>>(chunk_frames, prev_overlap, overlap_frames, frame_elems);
  }
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void imagenet_denorm_to_u8(const float* frames_f32, uint8_t* out_u8, int num_frames, int H, int W,
                           cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(num_frames) * H * W * 3;
  if (total <= 0) return;
  const bool vec12 = ((total % 12) == 0) && ((reinterpret_cast<std::uintptr_t>(frames_f32) & 15u) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(out_u8) & 3u) == 0);
  if (vec12) {
    const int64_t num_vec4_pixels = total / 12;
    const int threads = 256;
    const int blocks = static_cast<int>((num_vec4_pixels + threads - 1) / threads);
    imagenet_denorm_to_u8_vec12_kernel<<<blocks, threads, 0, stream>>>(frames_f32, out_u8, num_vec4_pixels);
  } else {
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    imagenet_denorm_to_u8_kernel<<<blocks, threads, 0, stream>>>(frames_f32, out_u8, total);
  }
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void imagenet_norm_u8_to_hwc_f32(const uint8_t* rgb_u8, float* out_hwc, int H, int W, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(H) * W * 3;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  imagenet_norm_u8_to_hwc_f32_kernel<<<blocks, threads, 0, stream>>>(rgb_u8, out_hwc, total);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void extract_hwc_tile_f32(const float* full_hwc, float* tile_hwc, int full_w, int y0, int x0, int tile_h, int tile_w,
                          int C, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(tile_h) * tile_w * C;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  extract_hwc_tile_f32_kernel<<<blocks, threads, 0, stream>>>(full_hwc, tile_hwc, full_w, y0, x0, tile_h, tile_w, C);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void groupnorm_silu_hwc_f32(const float* x, const float* weight, const float* bias, float* out, int HW, int C,
                            int num_groups, float eps, cudaStream_t stream) {
  groupnorm_silu_hwc_f32_kernel<<<num_groups, 512, 0, stream>>>(x, weight, bias, out, HW, C, num_groups, eps);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void im2col_hwc_3x3_reflect_f32(const float* x_hwc, float* col, int H_in, int W_in, int C_in, int W_out, int row_start,
                                int row_count, int stride, int pad_top, int pad_left, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(row_count) * W_out * 9 * C_in;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  im2col_hwc_3x3_reflect_f32_kernel<<<blocks, threads, 0, stream>>>(x_hwc, col, H_in, W_in, C_in, W_out, row_start,
                                                                    row_count, stride, pad_top, pad_left);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

void add_f32(float* dst, const float* a, const float* b, int64_t numel, cudaStream_t stream) {
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  add_f32_kernel<<<blocks, threads, 0, stream>>>(dst, a, b, numel);
  H3BW_CUDA_CHECK(cudaGetLastError());
}

}  // namespace vae_kernels
}  // namespace h3bw
