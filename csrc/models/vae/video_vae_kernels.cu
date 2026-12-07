#include "core/cuda_utils.h"
#include "core/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace h3cuda {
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
constexpr float kDelayedScaleHeadroom = 1.20f;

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

__device__ __forceinline__ float block_reduce_sum_256_f32(float val) {
  __shared__ float smem[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  val = warp_reduce_sum_f32(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float total = smem[lane & 7];
  __syncthreads();
  total += __shfl_xor_sync(0xffffffffu, total, 4);
  total += __shfl_xor_sync(0xffffffffu, total, 2);
  total += __shfl_xor_sync(0xffffffffu, total, 1);
  return total;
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

__global__ __launch_bounds__(256) void scatter_patches_and_suffix_bf16_vec8_kernel(
    const float* __restrict__ embedded, const float* __restrict__ reg_tokens, __nv_bfloat16* __restrict__ x_out,
    int num_patches, int num_reg, int N, int D) {
  const int64_t row_global = blockIdx.x;
  const int b = static_cast<int>(row_global / N);
  const int r = static_cast<int>(row_global - static_cast<int64_t>(b) * N);
  const int D8 = D >> 3;
  uint4* dst8 = reinterpret_cast<uint4*>(x_out + row_global * D);

  if (r < num_patches + num_reg) {
    const float4* src4 =
        (r < num_patches)
            ? reinterpret_cast<const float4*>(embedded + (static_cast<int64_t>(b) * num_patches + r) * D)
            : reinterpret_cast<const float4*>(reg_tokens + static_cast<int64_t>(r - num_patches) * D);
    for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
      const float4 a = src4[2 * d8];
      const float4 c = src4[2 * d8 + 1];
      uint4 out_vec;
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_vec);
      ob[0] = __float22bfloat162_rn(make_float2(a.x, a.y));
      ob[1] = __float22bfloat162_rn(make_float2(a.z, a.w));
      ob[2] = __float22bfloat162_rn(make_float2(c.x, c.y));
      ob[3] = __float22bfloat162_rn(make_float2(c.z, c.w));
      dst8[d8] = out_vec;
    }
  } else {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
      dst8[d8] = z;
    }
  }
}

__global__ void scatter_patches_and_suffix_bf16_scalar_kernel(const float* __restrict__ embedded,
                                                              const float* __restrict__ reg_tokens,
                                                              __nv_bfloat16* __restrict__ x_out, int num_patches,
                                                              int num_reg, int N, int D) {
  const int64_t row_global = blockIdx.x;
  const int b = static_cast<int>(row_global / N);
  const int r = static_cast<int>(row_global - static_cast<int64_t>(b) * N);
  __nv_bfloat16* dst = x_out + row_global * D;

  if (r < num_patches) {
    const float* src = embedded + (static_cast<int64_t>(b) * num_patches + r) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(src[d]);
  } else if (r < num_patches + num_reg) {
    const float* src = reg_tokens + static_cast<int64_t>(r - num_patches) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(src[d]);
  } else {
    const __nv_bfloat16 z = __float2bfloat16(0.0f);
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = z;
  }
}

// Exact 2-pass register-resident RMSNorm(BF16 -> FP8) for D == 2048 (used on Batch 0 warmup to calibrate delayed scales).
__global__ __launch_bounds__(256) void rmsnorm_amax_bf16_2048_kernel(const __nv_bfloat16* __restrict__ x,
                                                                     const float* __restrict__ weight,
                                                                     float* __restrict__ inv_rms_buf,
                                                                     float* __restrict__ out_scale, float eps) {
  const int64_t row = blockIdx.x;
  const int t = threadIdx.x;
  const uint4 xv = reinterpret_cast<const uint4*>(x + row * 2048LL)[t];
  const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float2 f0 = __bfloat1622float2(xb[0]);
  const float2 f1 = __bfloat1622float2(xb[1]);
  const float2 f2 = __bfloat1622float2(xb[2]);
  const float2 f3 = __bfloat1622float2(xb[3]);

  const float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x +
                   f3.y * f3.y;
  const float inv_rms = rsqrtf(block_reduce_sum_256_f32(sq) * (1.0f / 2048.0f) + eps);
  if (t == 0) inv_rms_buf[row] = inv_rms;

  const float4* w4 = reinterpret_cast<const float4*>(weight);
  const float4 w0 = __ldg(w4 + 2 * t);
  const float4 w1 = __ldg(w4 + 2 * t + 1);
  float local_max = 0.0f;
  local_max = fmaxf(local_max, fabsf(f0.x * inv_rms * w0.x));
  local_max = fmaxf(local_max, fabsf(f0.y * inv_rms * w0.y));
  local_max = fmaxf(local_max, fabsf(f1.x * inv_rms * w0.z));
  local_max = fmaxf(local_max, fabsf(f1.y * inv_rms * w0.w));
  local_max = fmaxf(local_max, fabsf(f2.x * inv_rms * w1.x));
  local_max = fmaxf(local_max, fabsf(f2.y * inv_rms * w1.y));
  local_max = fmaxf(local_max, fabsf(f3.x * inv_rms * w1.z));
  local_max = fmaxf(local_max, fabsf(f3.y * inv_rms * w1.w));

  const float bmax = block_reduce_max_f32(local_max);
  if (t == 0) {
    const float scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    if (scale > __ldcg(out_scale)) {
      atomic_max_pos_float(out_scale, scale);
    }
  }
}

__global__ __launch_bounds__(256) void rmsnorm_quant_bf16_fp8_2048_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ inv_rms_buf,
    const float* __restrict__ scale_ptr, __nv_fp8_e4m3* __restrict__ out_fp8, float* __restrict__ delayed_scale_out) {
  const int64_t row = blockIdx.x;
  const int t = threadIdx.x;
  const float scale = fmaxf(__ldg(scale_ptr), kFp8MinScale);
  if (delayed_scale_out != nullptr && row == 0 && t == 0) {
    atomic_max_pos_float(delayed_scale_out, fmaxf(scale * kDelayedScaleHeadroom, kFp8MinScale));
  }

  const float factor = inv_rms_buf[row] / scale;
  const uint4 xv = reinterpret_cast<const uint4*>(x + row * 2048LL)[t];
  const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float4* w4 = reinterpret_cast<const float4*>(weight);
  const float4 w0 = __ldg(w4 + 2 * t);
  const float4 w1 = __ldg(w4 + 2 * t + 1);

  const float2 f0 = __bfloat1622float2(xb[0]);
  const float2 f1 = __bfloat1622float2(xb[1]);
  float4 q0;
  q0.x = fminf(fmaxf(f0.x * factor * w0.x, -kFp8E4M3Max), kFp8E4M3Max);
  q0.y = fminf(fmaxf(f0.y * factor * w0.y, -kFp8E4M3Max), kFp8E4M3Max);
  q0.z = fminf(fmaxf(f1.x * factor * w0.z, -kFp8E4M3Max), kFp8E4M3Max);
  q0.w = fminf(fmaxf(f1.y * factor * w0.w, -kFp8E4M3Max), kFp8E4M3Max);

  const float2 f2 = __bfloat1622float2(xb[2]);
  const float2 f3 = __bfloat1622float2(xb[3]);
  float4 q1;
  q1.x = fminf(fmaxf(f2.x * factor * w1.x, -kFp8E4M3Max), kFp8E4M3Max);
  q1.y = fminf(fmaxf(f2.y * factor * w1.y, -kFp8E4M3Max), kFp8E4M3Max);
  q1.z = fminf(fmaxf(f3.x * factor * w1.z, -kFp8E4M3Max), kFp8E4M3Max);
  q1.w = fminf(fmaxf(f3.y * factor * w1.w, -kFp8E4M3Max), kFp8E4M3Max);

  __nv_fp8x4_e4m3 p0(q0);
  __nv_fp8x4_e4m3 p1(q1);
  uint2 packed;
  packed.x = p0.__x;
  packed.y = p1.__x;
  reinterpret_cast<uint2*>(out_fp8 + row * 2048LL)[t] = packed;
}

__global__ void rmsnorm_amax_bf16_generic_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
                                                 float* __restrict__ inv_rms_buf, float* __restrict__ out_scale, int D,
                                                 float eps) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16* x_row = x + row * D;
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = __bfloat162float(x_row[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum_f32(sq) / static_cast<float>(D) + eps);
  if (threadIdx.x == 0) inv_rms_buf[row] = inv_rms;

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(x_row[d]) * inv_rms * weight[d]));
  }
  const float bmax = block_reduce_max_f32(local_max);
  if (threadIdx.x == 0) {
    const float scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    if (scale > __ldcg(out_scale)) {
      atomic_max_pos_float(out_scale, scale);
    }
  }
}

__global__ void rmsnorm_quant_bf16_fp8_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                                      const float* __restrict__ weight,
                                                      const float* __restrict__ inv_rms_buf,
                                                      const float* __restrict__ scale_ptr,
                                                      __nv_fp8_e4m3* __restrict__ out_fp8,
                                                      float* __restrict__ delayed_scale_out, int D) {
  const int64_t row = blockIdx.x;
  const float scale = fmaxf(__ldg(scale_ptr), kFp8MinScale);
  if (delayed_scale_out != nullptr && row == 0 && threadIdx.x == 0) {
    atomic_max_pos_float(delayed_scale_out, fmaxf(scale * kDelayedScaleHeadroom, kFp8MinScale));
  }
  const __nv_bfloat16* x_row = x + row * D;
  __nv_fp8_e4m3* o_row = out_fp8 + row * D;
  const float factor = inv_rms_buf[row] / scale;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    o_row[d] = float_to_fp8_sat(__bfloat162float(x_row[d]) * factor * weight[d]);
  }
}

// 1-pass persistent delayed-scale RMSNorm(BF16 -> FP8) for D == 2048 (Layer 0 norm1 inside captured CUDA Graph).
__global__ __launch_bounds__(256) void rmsnorm_bf16_to_fp8_delayed_2048_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight, __nv_fp8_e4m3* __restrict__ out_fp8,
    const float* __restrict__ scale_cur_ptr, float* __restrict__ amax_next_ptr, int M, float eps) {
  const int t = threadIdx.x;
  const float4* w4 = reinterpret_cast<const float4*>(weight);
  const float4 w0 = __ldg(w4 + 2 * t);
  const float4 w1 = __ldg(w4 + 2 * t + 1);

  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);

  float local_max = 0.0f;
  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const uint4 xv = reinterpret_cast<const uint4*>(x + row * 2048LL)[t];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const float2 f0 = __bfloat1622float2(xb[0]);
    const float2 f1 = __bfloat1622float2(xb[1]);
    const float2 f2 = __bfloat1622float2(xb[2]);
    const float2 f3 = __bfloat1622float2(xb[3]);

    const float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x +
                     f3.y * f3.y;
    const float inv_rms = rsqrtf(block_reduce_sum_256_f32(sq) * (1.0f / 2048.0f) + eps);

    const float n0 = f0.x * inv_rms * w0.x;
    const float n1 = f0.y * inv_rms * w0.y;
    const float n2 = f1.x * inv_rms * w0.z;
    const float n3 = f1.y * inv_rms * w0.w;
    const float n4 = f2.x * inv_rms * w1.x;
    const float n5 = f2.y * inv_rms * w1.y;
    const float n6 = f3.x * inv_rms * w1.z;
    const float n7 = f3.y * inv_rms * w1.w;

    local_max = fmaxf(local_max, fabsf(n0));
    local_max = fmaxf(local_max, fabsf(n1));
    local_max = fmaxf(local_max, fabsf(n2));
    local_max = fmaxf(local_max, fabsf(n3));
    local_max = fmaxf(local_max, fabsf(n4));
    local_max = fmaxf(local_max, fabsf(n5));
    local_max = fmaxf(local_max, fabsf(n6));
    local_max = fmaxf(local_max, fabsf(n7));

    float4 q0;
    q0.x = fminf(fmaxf(n0 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.y = fminf(fmaxf(n1 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.z = fminf(fmaxf(n2 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.w = fminf(fmaxf(n3 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    float4 q1;
    q1.x = fminf(fmaxf(n4 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.y = fminf(fmaxf(n5 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.z = fminf(fmaxf(n6 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.w = fminf(fmaxf(n7 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    __nv_fp8x4_e4m3 p0(q0);
    __nv_fp8x4_e4m3 p1(q1);
    uint2 packed;
    packed.x = p0.__x;
    packed.y = p1.__x;
    reinterpret_cast<uint2*>(out_fp8 + row * 2048LL)[t] = packed;
  }

  if (__syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max_f32(local_max);
    if (t == 0 && bmax > __ldcg(amax_next_ptr)) {
      atomic_max_pos_float(amax_next_ptr, bmax);
    }
  }
}

__global__ void rmsnorm_bf16_to_fp8_delayed_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                                           const float* __restrict__ weight,
                                                           __nv_fp8_e4m3* __restrict__ out_fp8,
                                                           const float* __restrict__ scale_cur_ptr,
                                                           float* __restrict__ amax_next_ptr, int D, float eps) {
  const int64_t row = blockIdx.x;
  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);
  const __nv_bfloat16* x_row = x + row * D;
  __nv_fp8_e4m3* o_row = out_fp8 + row * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = __bfloat162float(x_row[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum_f32(sq) / static_cast<float>(D) + eps);

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float n = __bfloat162float(x_row[d]) * inv_rms * weight[d];
    local_max = fmaxf(local_max, fabsf(n));
    o_row[d] = float_to_fp8_sat(n * inv_scale);
  }
  if (__syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max_f32(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next_ptr)) {
      atomic_max_pos_float(amax_next_ptr, bmax);
    }
  }
}

// Persistent grid-stride vectorized BF16 residual + LayerScale add for D == 2048:
// Loads scale[0..2047] ONCE into registers per block and streams 128-bit uint4 (x) + 128-bit uint4 (y).
__global__ __launch_bounds__(256) void residual_layerscale_add_bf16_2048_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y, const float* __restrict__ scale, int M) {
  const int t = threadIdx.x;
  const float4* s4 = reinterpret_cast<const float4*>(scale);
  const float4 sv0 = __ldg(s4 + 2 * t);
  const float4 sv1 = __ldg(s4 + 2 * t + 1);

  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    uint4* x8 = reinterpret_cast<uint4*>(x + row * 2048LL);
    const uint4* y8 = reinterpret_cast<const uint4*>(y + row * 2048LL);

    const uint4 xv = x8[t];
    const uint4 yv = __ldg(y8 + t);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);

    const float2 xf0 = __bfloat1622float2(xb[0]);
    const float2 yf0 = __bfloat1622float2(yb[0]);
    const float2 xf1 = __bfloat1622float2(xb[1]);
    const float2 yf1 = __bfloat1622float2(yb[1]);
    const float2 xf2 = __bfloat1622float2(xb[2]);
    const float2 yf2 = __bfloat1622float2(yb[2]);
    const float2 xf3 = __bfloat1622float2(xb[3]);
    const float2 yf3 = __bfloat1622float2(yb[3]);

    uint4 out_vec;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_vec);
    ob[0] = __float22bfloat162_rn(make_float2(fmaf(yf0.x, sv0.x, xf0.x), fmaf(yf0.y, sv0.y, xf0.y)));
    ob[1] = __float22bfloat162_rn(make_float2(fmaf(yf1.x, sv0.z, xf1.x), fmaf(yf1.y, sv0.w, xf1.y)));
    ob[2] = __float22bfloat162_rn(make_float2(fmaf(yf2.x, sv1.x, xf2.x), fmaf(yf2.y, sv1.y, xf2.y)));
    ob[3] = __float22bfloat162_rn(make_float2(fmaf(yf3.x, sv1.z, xf3.x), fmaf(yf3.y, sv1.w, xf3.y)));
    x8[t] = out_vec;
  }
}

__global__ __launch_bounds__(256) void residual_layerscale_add_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y, const float* __restrict__ scale, int D) {
  const int64_t row = blockIdx.x;
  const int D8 = D >> 3;
  uint4* x8 = reinterpret_cast<uint4*>(x + row * D);
  const uint4* y8 = reinterpret_cast<const uint4*>(y + row * D);
  const float4* s4 = reinterpret_cast<const float4*>(scale);

  for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
    const uint4 xv = x8[d8];
    const uint4 yv = __ldg(y8 + d8);
    const float4 sv0 = __ldg(s4 + 2 * d8);
    const float4 sv1 = __ldg(s4 + 2 * d8 + 1);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);

    const float2 xf0 = __bfloat1622float2(xb[0]);
    const float2 yf0 = __bfloat1622float2(yb[0]);
    const float2 xf1 = __bfloat1622float2(xb[1]);
    const float2 yf1 = __bfloat1622float2(yb[1]);
    const float2 xf2 = __bfloat1622float2(xb[2]);
    const float2 yf2 = __bfloat1622float2(yb[2]);
    const float2 xf3 = __bfloat1622float2(xb[3]);
    const float2 yf3 = __bfloat1622float2(yb[3]);

    uint4 out_vec;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_vec);
    ob[0] = __float22bfloat162_rn(make_float2(fmaf(yf0.x, sv0.x, xf0.x), fmaf(yf0.y, sv0.y, xf0.y)));
    ob[1] = __float22bfloat162_rn(make_float2(fmaf(yf1.x, sv0.z, xf1.x), fmaf(yf1.y, sv0.w, xf1.y)));
    ob[2] = __float22bfloat162_rn(make_float2(fmaf(yf2.x, sv1.x, xf2.x), fmaf(yf2.y, sv1.y, xf2.y)));
    ob[3] = __float22bfloat162_rn(make_float2(fmaf(yf3.x, sv1.z, xf3.x), fmaf(yf3.y, sv1.w, xf3.y)));
    x8[d8] = out_vec;
  }
}

__global__ void residual_layerscale_add_bf16_scalar_kernel(__nv_bfloat16* __restrict__ x,
                                                           const __nv_bfloat16* __restrict__ y,
                                                           const float* __restrict__ scale, int64_t numel, int D) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int d = static_cast<int>(idx % D);
  x[idx] = __float2bfloat16(fmaf(__bfloat162float(y[idx]), scale[d], __bfloat162float(x[idx])));
}

// Fused 1-pass persistent BF16 residual + LayerScale add + next RMSNorm -> FP8 (delayed scale) for D == 2048.
// Reads x (uint4) and y (uint4) ONCE, writes updated x (uint4) in-place AND quantized out_fp8 (uint2) in one kernel!
__global__ __launch_bounds__(256) void residual_layerscale_rmsnorm_bf16_to_fp8_delayed_2048_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y, const float* __restrict__ layer_scale,
    const float* __restrict__ norm_weight, __nv_fp8_e4m3* __restrict__ out_fp8,
    const float* __restrict__ scale_cur_ptr, float* __restrict__ amax_next_ptr, int M, float eps) {
  const int t = threadIdx.x;
  const float4* ls4 = reinterpret_cast<const float4*>(layer_scale);
  const float4* nw4 = reinterpret_cast<const float4*>(norm_weight);
  const float4 ls0 = __ldg(ls4 + 2 * t);
  const float4 ls1 = __ldg(ls4 + 2 * t + 1);
  const float4 nw0 = __ldg(nw4 + 2 * t);
  const float4 nw1 = __ldg(nw4 + 2 * t + 1);

  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);

  float local_max = 0.0f;
  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    uint4* x8 = reinterpret_cast<uint4*>(x + row * 2048LL);
    const uint4* y8 = reinterpret_cast<const uint4*>(y + row * 2048LL);
    uint2* o8 = reinterpret_cast<uint2*>(out_fp8 + row * 2048LL);

    const uint4 xv = x8[t];
    const uint4 yv = __ldg(y8 + t);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yv);

    const float2 xf0 = __bfloat1622float2(xb[0]);
    const float2 yf0 = __bfloat1622float2(yb[0]);
    const float2 xf1 = __bfloat1622float2(xb[1]);
    const float2 yf1 = __bfloat1622float2(yb[1]);
    const float2 xf2 = __bfloat1622float2(xb[2]);
    const float2 yf2 = __bfloat1622float2(yb[2]);
    const float2 xf3 = __bfloat1622float2(xb[3]);
    const float2 yf3 = __bfloat1622float2(yb[3]);

    const float v0 = fmaf(yf0.x, ls0.x, xf0.x);
    const float v1 = fmaf(yf0.y, ls0.y, xf0.y);
    const float v2 = fmaf(yf1.x, ls0.z, xf1.x);
    const float v3 = fmaf(yf1.y, ls0.w, xf1.y);
    const float v4 = fmaf(yf2.x, ls1.x, xf2.x);
    const float v5 = fmaf(yf2.y, ls1.y, xf2.y);
    const float v6 = fmaf(yf3.x, ls1.z, xf3.x);
    const float v7 = fmaf(yf3.y, ls1.w, xf3.y);

    uint4 x_out_vec;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&x_out_vec);
    ob[0] = __float22bfloat162_rn(make_float2(v0, v1));
    ob[1] = __float22bfloat162_rn(make_float2(v2, v3));
    ob[2] = __float22bfloat162_rn(make_float2(v4, v5));
    ob[3] = __float22bfloat162_rn(make_float2(v6, v7));
    x8[t] = x_out_vec;

    const float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
    const float inv_rms = rsqrtf(block_reduce_sum_256_f32(sq) * (1.0f / 2048.0f) + eps);

    const float n0 = v0 * inv_rms * nw0.x;
    const float n1 = v1 * inv_rms * nw0.y;
    const float n2 = v2 * inv_rms * nw0.z;
    const float n3 = v3 * inv_rms * nw0.w;
    const float n4 = v4 * inv_rms * nw1.x;
    const float n5 = v5 * inv_rms * nw1.y;
    const float n6 = v6 * inv_rms * nw1.z;
    const float n7 = v7 * inv_rms * nw1.w;

    local_max = fmaxf(local_max, fabsf(n0));
    local_max = fmaxf(local_max, fabsf(n1));
    local_max = fmaxf(local_max, fabsf(n2));
    local_max = fmaxf(local_max, fabsf(n3));
    local_max = fmaxf(local_max, fabsf(n4));
    local_max = fmaxf(local_max, fabsf(n5));
    local_max = fmaxf(local_max, fabsf(n6));
    local_max = fmaxf(local_max, fabsf(n7));

    float4 q0;
    q0.x = fminf(fmaxf(n0 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.y = fminf(fmaxf(n1 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.z = fminf(fmaxf(n2 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.w = fminf(fmaxf(n3 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    float4 q1;
    q1.x = fminf(fmaxf(n4 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.y = fminf(fmaxf(n5 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.z = fminf(fmaxf(n6 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.w = fminf(fmaxf(n7 * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    __nv_fp8x4_e4m3 p0(q0);
    __nv_fp8x4_e4m3 p1(q1);
    uint2 packed;
    packed.x = p0.__x;
    packed.y = p1.__x;
    o8[t] = packed;
  }

  if (__syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max_f32(local_max);
    if (t == 0 && bmax > __ldcg(amax_next_ptr)) {
      atomic_max_pos_float(amax_next_ptr, bmax);
    }
  }
}

__global__ void residual_layerscale_rmsnorm_bf16_to_fp8_delayed_generic_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y, const float* __restrict__ layer_scale,
    const float* __restrict__ norm_weight, __nv_fp8_e4m3* __restrict__ out_fp8,
    const float* __restrict__ scale_cur_ptr, float* __restrict__ amax_next_ptr, int D, float eps) {
  const int64_t row = blockIdx.x;
  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);

  __nv_bfloat16* x_row = x + row * D;
  const __nv_bfloat16* y_row = y + row * D;
  __nv_fp8_e4m3* o_row = out_fp8 + row * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float xn = fmaf(__bfloat162float(y_row[d]), layer_scale[d], __bfloat162float(x_row[d]));
    x_row[d] = __float2bfloat16(xn);
    sq += xn * xn;
  }
  const float inv_rms = rsqrtf(block_reduce_sum_f32(sq) / static_cast<float>(D) + eps);

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float n = __bfloat162float(x_row[d]) * inv_rms * norm_weight[d];
    local_max = fmaxf(local_max, fabsf(n));
    o_row[d] = float_to_fp8_sat(n * inv_scale);
  }
  if (__syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max_f32(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next_ptr)) {
      atomic_max_pos_float(amax_next_ptr, bmax);
    }
  }
}

// 1-pass persistent delayed-scale BF16 -> FP8 quantization (for attn_out before to_out inside captured CUDA Graph).
__global__ __launch_bounds__(256) void quantize_bf16_to_fp8_delayed_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, __nv_fp8_e4m3* __restrict__ out_fp8,
    const float* __restrict__ scale_cur_ptr, float* __restrict__ amax_next_ptr, int64_t numel8) {
  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);

  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  uint2* o8 = reinterpret_cast<uint2*>(out_fp8);

  float local_max = 0.0f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel8; i += stride) {
    const uint4 xv = __ldg(x8 + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);

    const float2 f0 = __bfloat1622float2(xb[0]);
    const float2 f1 = __bfloat1622float2(xb[1]);
    local_max = fmaxf(local_max, fabsf(f0.x));
    local_max = fmaxf(local_max, fabsf(f0.y));
    local_max = fmaxf(local_max, fabsf(f1.x));
    local_max = fmaxf(local_max, fabsf(f1.y));
    float4 q0;
    q0.x = fminf(fmaxf(f0.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.y = fminf(fmaxf(f0.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.z = fminf(fmaxf(f1.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q0.w = fminf(fmaxf(f1.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

    const float2 f2 = __bfloat1622float2(xb[2]);
    const float2 f3 = __bfloat1622float2(xb[3]);
    local_max = fmaxf(local_max, fabsf(f2.x));
    local_max = fmaxf(local_max, fabsf(f2.y));
    local_max = fmaxf(local_max, fabsf(f3.x));
    local_max = fmaxf(local_max, fabsf(f3.y));
    float4 q1;
    q1.x = fminf(fmaxf(f2.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.y = fminf(fmaxf(f2.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.z = fminf(fmaxf(f3.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
    q1.w = fminf(fmaxf(f3.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);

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

__global__ void quantize_bf16_to_fp8_delayed_scalar_kernel(const __nv_bfloat16* __restrict__ x,
                                                           __nv_fp8_e4m3* __restrict__ out_fp8,
                                                           const float* __restrict__ scale_cur_ptr,
                                                           float* __restrict__ amax_next_ptr, int64_t numel) {
  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);

  float local_max = 0.0f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
    const float v = __bfloat162float(x[i]);
    local_max = fmaxf(local_max, fabsf(v));
    out_fp8[i] = float_to_fp8_sat(v * inv_scale);
  }
  if (__syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max_f32(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next_ptr)) {
      atomic_max_pos_float(amax_next_ptr, bmax);
    }
  }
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

// Single-pass persistent grid-stride delayed-scale SwiGLU + FP8 E4M3 quantization (reads gate_up ONCE via 128-bit uint4).
// Tracks amax_next only when any value exceeds the current scale headroom threshold, eliminating L2 atomic traffic.
__global__ __launch_bounds__(256) void swiglu_to_fp8_onepass_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up, __nv_fp8_e4m3* __restrict__ out_fp8,
    const float* __restrict__ scale_cur_ptr, float* __restrict__ amax_next_ptr, int M, int D) {
  const int D8 = D >> 3;
  const float cur_scale = fmaxf(__ldg(scale_cur_ptr), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max / kDelayedScaleHeadroom);

  float local_max = 0.0f;
  for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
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

__global__ __launch_bounds__(256) void layernorm_strip_suffix_bf16_2048_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, int num_patches, int N, float eps) {
  const int64_t out_row = blockIdx.x;
  const int b = static_cast<int>(out_row / num_patches);
  const int p = static_cast<int>(out_row - static_cast<int64_t>(b) * num_patches);
  const int64_t in_row = static_cast<int64_t>(b) * N + p;
  const int t = threadIdx.x;

  const uint4 xv = reinterpret_cast<const uint4*>(x + in_row * 2048LL)[t];
  const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float2 f0 = __bfloat1622float2(xb[0]);
  const float2 f1 = __bfloat1622float2(xb[1]);
  const float2 f2 = __bfloat1622float2(xb[2]);
  const float2 f3 = __bfloat1622float2(xb[3]);

  const float sum = f0.x + f0.y + f1.x + f1.y + f2.x + f2.y + f3.x + f3.y;
  const float mean = block_reduce_sum_256_f32(sum) * (1.0f / 2048.0f);

  const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
  const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
  const float var_sum = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
  const float inv_std = rsqrtf(block_reduce_sum_256_f32(var_sum) * (1.0f / 2048.0f) + eps);

  const float4* w4 = reinterpret_cast<const float4*>(weight);
  const float4* b4 = reinterpret_cast<const float4*>(bias);
  const float4 w0 = __ldg(w4 + 2 * t), b0 = __ldg(b4 + 2 * t);
  const float4 w1 = __ldg(w4 + 2 * t + 1), b1 = __ldg(b4 + 2 * t + 1);

  uint4 out_vec;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_vec);
  ob[0] = __float22bfloat162_rn(make_float2(fmaf(d0 * inv_std, w0.x, b0.x), fmaf(d1 * inv_std, w0.y, b0.y)));
  ob[1] = __float22bfloat162_rn(make_float2(fmaf(d2 * inv_std, w0.z, b0.z), fmaf(d3 * inv_std, w0.w, b0.w)));
  ob[2] = __float22bfloat162_rn(make_float2(fmaf(d4 * inv_std, w1.x, b1.x), fmaf(d5 * inv_std, w1.y, b1.y)));
  ob[3] = __float22bfloat162_rn(make_float2(fmaf(d6 * inv_std, w1.z, b1.z), fmaf(d7 * inv_std, w1.w, b1.w)));
  reinterpret_cast<uint4*>(out + out_row * 2048LL)[t] = out_vec;
}

__global__ void layernorm_strip_suffix_bf16_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                                           const float* __restrict__ weight,
                                                           const float* __restrict__ bias,
                                                           __nv_bfloat16* __restrict__ out, int num_patches, int N,
                                                           int D, float eps) {
  const int64_t out_row = blockIdx.x;
  const int b = static_cast<int>(out_row / num_patches);
  const int p = static_cast<int>(out_row - static_cast<int64_t>(b) * num_patches);
  const __nv_bfloat16* xr = x + (static_cast<int64_t>(b) * N + p) * D;
  __nv_bfloat16* orow = out + out_row * D;

  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(xr[d]);
  const float mean = block_reduce_sum_f32(sum) / static_cast<float>(D);

  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float diff = __bfloat162float(xr[d]) - mean;
    var_sum += diff * diff;
  }
  const float inv_std = rsqrtf(block_reduce_sum_f32(var_sum) / static_cast<float>(D) + eps);

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    orow[d] = __float2bfloat16(fmaf((__bfloat162float(xr[d]) - mean) * inv_std, weight[d], bias[d]));
  }
}

__global__ __launch_bounds__(256) void unpack_vit3d_patches_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ proj_out, __nv_bfloat16* __restrict__ tile_bf16, int B_batch, int T_t, int H_t,
    int W_t) {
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

  const __nv_bfloat16* src_patch = proj_out + patch_global * 3072LL;
  __nv_bfloat16* dst_tile = tile_bf16 + static_cast<int64_t>(b) * tile_elems;

  #pragma unroll
  for (int pt = 0; pt < 4; ++pt) {
    const __nv_bfloat16 r = src_patch[((0 * 4 + pt) * 256) + tid];
    const __nv_bfloat16 g = src_patch[((1 * 4 + pt) * 256) + tid];
    const __nv_bfloat16 bv = src_patch[((2 * 4 + pt) * 256) + tid];
    const int F = t * 4 + pt;
    __nv_bfloat16* dst_px = dst_tile + ((static_cast<int64_t>(F) * tile_h + py) * tile_w + px) * 3LL;
    dst_px[0] = r;
    dst_px[1] = g;
    dst_px[2] = bv;
  }
}

__global__ __launch_bounds__(256) void blend_and_place_tile_bf16_kernel(
    const __nv_bfloat16* __restrict__ curr_tile, const __nv_bfloat16* __restrict__ prev_row_bottom,
    const __nv_bfloat16* __restrict__ left_tile_right, __nv_bfloat16* __restrict__ canvas, int F, int tile_h,
    int tile_w, int keep_h, int keep_w, int y_ov_prev, int x_ov_prev, int y_start, int x_start, int full_h,
    int full_w) {
  const int f = blockIdx.y;
  const int pix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int keep_hw = keep_h * keep_w;
  if (f >= F || pix >= keep_hw) return;

  const int ly = pix / keep_w;
  const int lx = pix - ly * keep_w;

  const __nv_bfloat16* src = curr_tile + ((static_cast<int64_t>(f) * tile_h + ly) * tile_w + lx) * 3LL;
  float v0 = __bfloat162float(src[0]);
  float v1 = __bfloat162float(src[1]);
  float v2 = __bfloat162float(src[2]);

  // Official AutoencoderKL.tiled_decode blends vertically FIRST (with unblended tile above),
  // then horizontally SECOND (with unblended tile to the left), in FP32 registers.
  if (prev_row_bottom != nullptr && ly < y_ov_prev) {
    const float wb = static_cast<float>(ly) / static_cast<float>(y_ov_prev);
    const float wa = 1.0f - wb;
    const __nv_bfloat16* a = prev_row_bottom + ((static_cast<int64_t>(f) * y_ov_prev + ly) * tile_w + lx) * 3LL;
    v0 = fmaf(__bfloat162float(a[0]), wa, v0 * wb);
    v1 = fmaf(__bfloat162float(a[1]), wa, v1 * wb);
    v2 = fmaf(__bfloat162float(a[2]), wa, v2 * wb);
  }

  if (left_tile_right != nullptr && lx < x_ov_prev) {
    const float wb = static_cast<float>(lx) / static_cast<float>(x_ov_prev);
    const float wa = 1.0f - wb;
    const __nv_bfloat16* a = left_tile_right + ((static_cast<int64_t>(f) * tile_h + ly) * x_ov_prev + lx) * 3LL;
    v0 = fmaf(__bfloat162float(a[0]), wa, v0 * wb);
    v1 = fmaf(__bfloat162float(a[1]), wa, v1 * wb);
    v2 = fmaf(__bfloat162float(a[2]), wa, v2 * wb);
  }

  const int gy = y_start + ly;
  const int gx = x_start + lx;
  __nv_bfloat16* dst = canvas + ((static_cast<int64_t>(f) * full_h + gy) * full_w + gx) * 3LL;
  dst[0] = __float2bfloat16(v0);
  dst[1] = __float2bfloat16(v1);
  dst[2] = __float2bfloat16(v2);
}

__global__ __launch_bounds__(256) void extract_tile_bottom_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ curr_tile, __nv_bfloat16* __restrict__ dst_bottom, int F, int tile_h,
    int row_elems8, int y_ov) {
  const int f = blockIdx.y;
  const int64_t frame_dst8 = static_cast<int64_t>(y_ov) * row_elems8;
  const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (f >= F || idx8 >= frame_dst8) return;

  const int64_t src_off8 = (static_cast<int64_t>(f) * tile_h + (tile_h - y_ov)) * row_elems8 + idx8;
  const int64_t dst_off8 = static_cast<int64_t>(f) * frame_dst8 + idx8;
  reinterpret_cast<uint4*>(dst_bottom)[dst_off8] = reinterpret_cast<const uint4*>(curr_tile)[src_off8];
}

__global__ void extract_tile_bottom_bf16_scalar_kernel(const __nv_bfloat16* __restrict__ curr_tile,
                                                       __nv_bfloat16* __restrict__ dst_bottom, int F, int tile_h,
                                                       int tile_w, int y_ov) {
  const int f = blockIdx.y;
  const int64_t frame_elems = static_cast<int64_t>(y_ov) * tile_w * 3;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (f >= F || idx >= frame_elems) return;

  const int64_t src_off = (static_cast<int64_t>(f) * tile_h + (tile_h - y_ov)) * tile_w * 3 + idx;
  dst_bottom[static_cast<int64_t>(f) * frame_elems + idx] = curr_tile[src_off];
}

__global__ __launch_bounds__(256) void extract_tile_right_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ curr_tile, __nv_bfloat16* __restrict__ dst_right, int F, int tile_h,
    int tile_row8, int ov_row8) {
  const int f = blockIdx.y;
  const int64_t frame_dst8 = static_cast<int64_t>(tile_h) * ov_row8;
  const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (f >= F || idx8 >= frame_dst8) return;

  const int ly = static_cast<int>(idx8 / ov_row8);
  const int c8 = static_cast<int>(idx8 - static_cast<int64_t>(ly) * ov_row8);
  const int64_t src_off8 = (static_cast<int64_t>(f) * tile_h + ly) * tile_row8 + (tile_row8 - ov_row8) + c8;
  reinterpret_cast<uint4*>(dst_right)[static_cast<int64_t>(f) * frame_dst8 + idx8] =
      reinterpret_cast<const uint4*>(curr_tile)[src_off8];
}

__global__ void extract_tile_right_bf16_scalar_kernel(const __nv_bfloat16* __restrict__ curr_tile,
                                                      __nv_bfloat16* __restrict__ dst_right, int F, int tile_h,
                                                      int tile_w, int x_ov) {
  const int f = blockIdx.y;
  const int row_elems = x_ov * 3;
  const int64_t frame_elems = static_cast<int64_t>(tile_h) * row_elems;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (f >= F || idx >= frame_elems) return;

  const int ly = static_cast<int>(idx / row_elems);
  const int c_off = static_cast<int>(idx - static_cast<int64_t>(ly) * row_elems);
  const int64_t src_off = (static_cast<int64_t>(f) * tile_h + ly) * (tile_w * 3) + (tile_w - x_ov) * 3 + c_off;
  dst_right[static_cast<int64_t>(f) * frame_elems + idx] = curr_tile[src_off];
}

__global__ __launch_bounds__(256) void temporal_blend_bf16_vec8_kernel(__nv_bfloat16* __restrict__ chunk_frames,
                                                                       const __nv_bfloat16* __restrict__ prev_overlap,
                                                                       int overlap_frames, int64_t frame_elems8) {
  const int f = blockIdx.y;
  const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (f >= overlap_frames || idx8 >= frame_elems8) return;

  const float wb = static_cast<float>(f) / static_cast<float>(overlap_frames);
  const float wa = 1.0f - wb;
  const int64_t off8 = static_cast<int64_t>(f) * frame_elems8 + idx8;
  uint4* dst8 = reinterpret_cast<uint4*>(chunk_frames);
  const uint4* src8 = reinterpret_cast<const uint4*>(prev_overlap);

  const uint4 av = src8[off8];
  const uint4 bv = dst8[off8];
  const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
  const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);

  uint4 out_vec;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_vec);
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 af = __bfloat1622float2(ab[k]);
    const float2 bf = __bfloat1622float2(bb[k]);
    ob[k] = __float22bfloat162_rn(make_float2(fmaf(af.x, wa, bf.x * wb), fmaf(af.y, wa, bf.y * wb)));
  }
  dst8[off8] = out_vec;
}

__global__ void temporal_blend_bf16_scalar_kernel(__nv_bfloat16* __restrict__ chunk_frames,
                                                  const __nv_bfloat16* __restrict__ prev_overlap, int overlap_frames,
                                                  int64_t frame_elems) {
  const int64_t total = static_cast<int64_t>(overlap_frames) * frame_elems;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int f = static_cast<int>(idx / frame_elems);
  const float wb = static_cast<float>(f) / static_cast<float>(overlap_frames);
  const float wa = 1.0f - wb;
  chunk_frames[idx] = __float2bfloat16(fmaf(__bfloat162float(prev_overlap[idx]), wa, __bfloat162float(chunk_frames[idx]) * wb));
}

__device__ __forceinline__ uint8_t denorm_ch_to_u8(float x, float std_v, float mean_v) {
  float v = fmaf(x, std_v, mean_v);
  v = fminf(fmaxf(v, 0.0f), 1.0f);
  int q = __float2int_rn(v * 255.0f);
  q = max(0, min(255, q));
  return static_cast<uint8_t>(q);
}

// 24 BF16 values (8 RGB pixels) = 3 x uint4 loads -> 6 x uchar4 stores (FP32 denorm).
__global__ __launch_bounds__(256) void imagenet_denorm_bf16_to_u8_vec24_kernel(
    const __nv_bfloat16* __restrict__ frames_bf16, uint8_t* __restrict__ out_u8, int64_t num_vec8_pixels) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_vec8_pixels) return;

  const uint4* src8 = reinterpret_cast<const uint4*>(frames_bf16) + idx * 3LL;
  uchar4* dst4 = reinterpret_cast<uchar4*>(out_u8) + idx * 6LL;

  const uint4 a0 = __ldg(src8 + 0);  // R0, G0, B0, R1, G1, B1, R2, G2
  const uint4 a1 = __ldg(src8 + 1);  // B2, R3, G3, B3, R4, G4, B4, R5
  const uint4 a2 = __ldg(src8 + 2);  // G5, B5, R6, G6, B6, R7, G7, B7

  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&a2);

  const float2 f00 = __bfloat1622float2(b0[0]);
  const float2 f01 = __bfloat1622float2(b0[1]);
  const float2 f02 = __bfloat1622float2(b0[2]);
  const float2 f03 = __bfloat1622float2(b0[3]);
  dst4[0] = make_uchar4(denorm_ch_to_u8(f00.x, 0.229f, 0.485f), denorm_ch_to_u8(f00.y, 0.224f, 0.456f),
                        denorm_ch_to_u8(f01.x, 0.225f, 0.406f), denorm_ch_to_u8(f01.y, 0.229f, 0.485f));
  dst4[1] = make_uchar4(denorm_ch_to_u8(f02.x, 0.224f, 0.456f), denorm_ch_to_u8(f02.y, 0.225f, 0.406f),
                        denorm_ch_to_u8(f03.x, 0.229f, 0.485f), denorm_ch_to_u8(f03.y, 0.224f, 0.456f));

  const float2 f10 = __bfloat1622float2(b1[0]);
  const float2 f11 = __bfloat1622float2(b1[1]);
  const float2 f12 = __bfloat1622float2(b1[2]);
  const float2 f13 = __bfloat1622float2(b1[3]);
  dst4[2] = make_uchar4(denorm_ch_to_u8(f10.x, 0.225f, 0.406f), denorm_ch_to_u8(f10.y, 0.229f, 0.485f),
                        denorm_ch_to_u8(f11.x, 0.224f, 0.456f), denorm_ch_to_u8(f11.y, 0.225f, 0.406f));
  dst4[3] = make_uchar4(denorm_ch_to_u8(f12.x, 0.229f, 0.485f), denorm_ch_to_u8(f12.y, 0.224f, 0.456f),
                        denorm_ch_to_u8(f13.x, 0.225f, 0.406f), denorm_ch_to_u8(f13.y, 0.229f, 0.485f));

  const float2 f20 = __bfloat1622float2(b2[0]);
  const float2 f21 = __bfloat1622float2(b2[1]);
  const float2 f22 = __bfloat1622float2(b2[2]);
  const float2 f23 = __bfloat1622float2(b2[3]);
  dst4[4] = make_uchar4(denorm_ch_to_u8(f20.x, 0.224f, 0.456f), denorm_ch_to_u8(f20.y, 0.225f, 0.406f),
                        denorm_ch_to_u8(f21.x, 0.229f, 0.485f), denorm_ch_to_u8(f21.y, 0.224f, 0.456f));
  dst4[5] = make_uchar4(denorm_ch_to_u8(f22.x, 0.225f, 0.406f), denorm_ch_to_u8(f22.y, 0.229f, 0.485f),
                        denorm_ch_to_u8(f23.x, 0.224f, 0.456f), denorm_ch_to_u8(f23.y, 0.225f, 0.406f));
}

__global__ void imagenet_denorm_bf16_to_u8_kernel(const __nv_bfloat16* __restrict__ frames_bf16,
                                                  uint8_t* __restrict__ out_u8, int64_t total_elems) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  const int c = static_cast<int>(idx % 3);
  out_u8[idx] = denorm_ch_to_u8(__bfloat162float(frames_bf16[idx]), imagenet_std(c), imagenet_mean(c));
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

void scatter_patches_and_suffix_bf16(const float* embedded, const float* reg_tokens_f32, __nv_bfloat16* x_out,
                                     int B_batch, int num_patches, int num_reg, int D, cudaStream_t stream) {
  const int N = num_patches + num_reg + 1;
  const int total_rows = B_batch * N;
  if (total_rows <= 0 || D <= 0) return;
  const bool vec8 = ((D & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(embedded) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(reg_tokens_f32) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(x_out) & 15u) == 0);
  if (vec8) {
    scatter_patches_and_suffix_bf16_vec8_kernel<<<total_rows, 256, 0, stream>>>(embedded, reg_tokens_f32, x_out,
                                                                                num_patches, num_reg, N, D);
  } else {
    scatter_patches_and_suffix_bf16_scalar_kernel<<<total_rows, 256, 0, stream>>>(embedded, reg_tokens_f32, x_out,
                                                                                  num_patches, num_reg, N, D);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_bf16_to_fp8(const __nv_bfloat16* x, const float* weight, __nv_fp8_e4m3* out_fp8, float* out_scale,
                         float* inv_rms_buf, int M, int D, float eps, cudaStream_t stream, float* delayed_scale_out) {
  if (M <= 0 || D <= 0) return;
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  const bool fast2048 = (D == 2048) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (fast2048) {
    rmsnorm_amax_bf16_2048_kernel<<<M, 256, 0, stream>>>(x, weight, inv_rms_buf, out_scale, eps);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    rmsnorm_quant_bf16_fp8_2048_kernel<<<M, 256, 0, stream>>>(x, weight, inv_rms_buf, out_scale, out_fp8,
                                                              delayed_scale_out);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
  } else {
    const int threads = (D >= 1024) ? 256 : 128;
    rmsnorm_amax_bf16_generic_kernel<<<M, threads, 0, stream>>>(x, weight, inv_rms_buf, out_scale, D, eps);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    rmsnorm_quant_bf16_fp8_generic_kernel<<<M, threads, 0, stream>>>(x, weight, inv_rms_buf, out_scale, out_fp8,
                                                                     delayed_scale_out, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
  }
}

void rmsnorm_bf16_to_fp8_delayed(const __nv_bfloat16* x, const float* weight, __nv_fp8_e4m3* out_fp8,
                                 const float* scale_cur, float* amax_next, int M, int D, float eps,
                                 cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool fast2048 = (D == 2048) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (fast2048) {
    const int blocks = (M < 2256) ? M : 2256;
    rmsnorm_bf16_to_fp8_delayed_2048_kernel<<<blocks, 256, 0, stream>>>(x, weight, out_fp8, scale_cur, amax_next, M,
                                                                        eps);
  } else {
    const int threads = (D >= 1024) ? 256 : 128;
    rmsnorm_bf16_to_fp8_delayed_generic_kernel<<<M, threads, 0, stream>>>(x, weight, out_fp8, scale_cur, amax_next, D,
                                                                          eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void residual_layerscale_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const float* scale, int M, int D,
                                  cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool vec8 = ((D & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(scale) & 15u) == 0);
  if (vec8 && D == 2048) {
    // 2256 blocks = 12 blocks/SM on 188-SM Blackwell, scale loaded once per block.
    const int blocks = (M < 2256) ? M : 2256;
    residual_layerscale_add_bf16_2048_kernel<<<blocks, 256, 0, stream>>>(x, y, scale, M);
  } else if (vec8) {
    residual_layerscale_add_bf16_vec8_kernel<<<M, 256, 0, stream>>>(x, y, scale, D);
  } else {
    const int64_t numel = static_cast<int64_t>(M) * D;
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    residual_layerscale_add_bf16_scalar_kernel<<<blocks, threads, 0, stream>>>(x, y, scale, numel, D);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void residual_layerscale_rmsnorm_bf16_to_fp8_delayed(__nv_bfloat16* x, const __nv_bfloat16* y, const float* layer_scale,
                                                     const float* norm_weight, __nv_fp8_e4m3* out_fp8,
                                                     const float* scale_cur, float* amax_next, int M, int D, float eps,
                                                     cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool fast2048 = (D == 2048) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(layer_scale) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(norm_weight) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (fast2048) {
    const int blocks = (M < 2256) ? M : 2256;
    residual_layerscale_rmsnorm_bf16_to_fp8_delayed_2048_kernel<<<blocks, 256, 0, stream>>>(
        x, y, layer_scale, norm_weight, out_fp8, scale_cur, amax_next, M, eps);
  } else {
    const int threads = (D >= 1024) ? 256 : 128;
    residual_layerscale_rmsnorm_bf16_to_fp8_delayed_generic_kernel<<<M, threads, 0, stream>>>(
        x, y, layer_scale, norm_weight, out_fp8, scale_cur, amax_next, D, eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_fp8_delayed(const __nv_bfloat16* x, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                                  float* amax_next, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  const bool vec8 = ((numel & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (vec8) {
    const int64_t numel8 = numel >> 3;
    const int64_t raw_blocks = (numel8 + 255) / 256;
    const int blocks = static_cast<int>((raw_blocks < 2256) ? raw_blocks : 2256);
    quantize_bf16_to_fp8_delayed_vec8_kernel<<<blocks, 256, 0, stream>>>(x, out_fp8, scale_cur, amax_next, numel8);
  } else {
    const int64_t raw_blocks = (numel + 255) / 256;
    const int blocks = static_cast<int>((raw_blocks < 2256) ? raw_blocks : 2256);
    quantize_bf16_to_fp8_delayed_scalar_kernel<<<blocks, 256, 0, stream>>>(x, out_fp8, scale_cur, amax_next, numel);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void record_delayed_scale(const float* exact_scale, float* delayed_scale_out, cudaStream_t stream) {
  if (exact_scale == nullptr || delayed_scale_out == nullptr) return;
  record_delayed_scale_kernel<<<1, 1, 0, stream>>>(exact_scale, delayed_scale_out);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void swiglu_to_fp8_fast(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, float* out_scale, int M, int D,
                        cudaStream_t stream, float* delayed_scale_out) {
  if (M <= 0 || D <= 0) return;
  const bool vec8 = ((D & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(gate_up) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (vec8) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
    swiglu_amax_vec8_kernel<<<M, 256, 0, stream>>>(gate_up, out_scale, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    swiglu_quant_vec8_kernel<<<M, 256, 0, stream>>>(gate_up, out_fp8, out_scale, delayed_scale_out, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
  } else {
    ::h3cuda::swiglu_to_fp8(gate_up, out_fp8, out_scale, M, D, stream);
    if (delayed_scale_out != nullptr) {
      record_delayed_scale_kernel<<<1, 1, 0, stream>>>(out_scale, delayed_scale_out);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
  }
}

void swiglu_to_fp8_delayed(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                           float* amax_next, int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool vec8 = ((D & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(gate_up) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out_fp8) & 7u) == 0);
  if (vec8) {
    const int blocks = (M < 2256) ? M : 2256;
    swiglu_to_fp8_onepass_vec8_kernel<<<blocks, 256, 0, stream>>>(gate_up, out_fp8, scale_cur, amax_next, M, D);
  } else {
    swiglu_to_fp8_onepass_scalar_kernel<<<M, 256, 0, stream>>>(gate_up, out_fp8, scale_cur, amax_next, D);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void update_delayed_scales(float* scale_cur, float* amax_next, int num_slots, cudaStream_t stream) {
  if (num_slots <= 0) return;
  const int threads = (num_slots <= 64) ? 64 : ((num_slots <= 128) ? 128 : 256);
  update_delayed_scales_kernel<<<1, threads, 0, stream>>>(scale_cur, amax_next, num_slots);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void layernorm_strip_suffix_bf16(const __nv_bfloat16* x, const float* weight, const float* bias, __nv_bfloat16* out,
                                 int B_batch, int num_patches, int num_suffix, int D, float eps, cudaStream_t stream) {
  const int total_patches = B_batch * num_patches;
  if (total_patches <= 0 || D <= 0) return;
  const int N = num_patches + num_suffix;
  const bool fast2048 = (D == 2048) && ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(bias) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0);
  if (fast2048) {
    layernorm_strip_suffix_bf16_2048_kernel<<<total_patches, 256, 0, stream>>>(x, weight, bias, out, num_patches, N,
                                                                               eps);
  } else {
    const int threads = (D >= 1024) ? 256 : 128;
    layernorm_strip_suffix_bf16_generic_kernel<<<total_patches, threads, 0, stream>>>(x, weight, bias, out, num_patches,
                                                                                      N, D, eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void unpack_vit3d_patches_batched_bf16(const __nv_bfloat16* proj_out, __nv_bfloat16* tile_bf16, int B_batch, int T_t,
                                       int H_t, int W_t, cudaStream_t stream) {
  const int64_t total_patches = static_cast<int64_t>(B_batch) * T_t * H_t * W_t;
  if (total_patches <= 0) return;
  unpack_vit3d_patches_batched_bf16_kernel<<<static_cast<int>(total_patches), 256, 0, stream>>>(
      proj_out, tile_bf16, B_batch, T_t, H_t, W_t);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void blend_and_place_tile_bf16(const __nv_bfloat16* curr_tile, const __nv_bfloat16* prev_row_bottom,
                               const __nv_bfloat16* left_tile_right, __nv_bfloat16* canvas, int F, int tile_h,
                               int tile_w, int keep_h, int keep_w, int y_ov_prev, int x_ov_prev, int y_start,
                               int x_start, int full_h, int full_w, cudaStream_t stream) {
  const int keep_hw = keep_h * keep_w;
  if (F <= 0 || keep_hw <= 0) return;
  const int threads = 256;
  const dim3 grid(static_cast<unsigned int>((keep_hw + threads - 1) / threads), static_cast<unsigned int>(F));
  blend_and_place_tile_bf16_kernel<<<grid, threads, 0, stream>>>(curr_tile, prev_row_bottom, left_tile_right, canvas, F,
                                                                 tile_h, tile_w, keep_h, keep_w, y_ov_prev, x_ov_prev,
                                                                 y_start, x_start, full_h, full_w);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void extract_tile_bottom_bf16(const __nv_bfloat16* curr_tile, __nv_bfloat16* dst_bottom, int F, int tile_h, int tile_w,
                              int y_ov, cudaStream_t stream) {
  if (F <= 0 || y_ov <= 0 || tile_w <= 0) return;
  const int row_elems = tile_w * 3;
  const bool vec8 = ((row_elems & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(curr_tile) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(dst_bottom) & 15u) == 0);
  const int threads = 256;
  if (vec8) {
    const int row_elems8 = row_elems >> 3;
    const int64_t frame_dst8 = static_cast<int64_t>(y_ov) * row_elems8;
    const dim3 grid(static_cast<unsigned int>((frame_dst8 + threads - 1) / threads), static_cast<unsigned int>(F));
    extract_tile_bottom_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(curr_tile, dst_bottom, F, tile_h, row_elems8,
                                                                       y_ov);
  } else {
    const int64_t frame_elems = static_cast<int64_t>(y_ov) * row_elems;
    const dim3 grid(static_cast<unsigned int>((frame_elems + threads - 1) / threads), static_cast<unsigned int>(F));
    extract_tile_bottom_bf16_scalar_kernel<<<grid, threads, 0, stream>>>(curr_tile, dst_bottom, F, tile_h, tile_w,
                                                                         y_ov);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void extract_tile_right_bf16(const __nv_bfloat16* curr_tile, __nv_bfloat16* dst_right, int F, int tile_h, int tile_w,
                             int x_ov, cudaStream_t stream) {
  if (F <= 0 || tile_h <= 0 || x_ov <= 0) return;
  const int tile_row = tile_w * 3;
  const int ov_row = x_ov * 3;
  const bool vec8 = ((tile_row & 7) == 0) && ((ov_row & 7) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(curr_tile) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(dst_right) & 15u) == 0);
  const int threads = 256;
  if (vec8) {
    const int tile_row8 = tile_row >> 3;
    const int ov_row8 = ov_row >> 3;
    const int64_t frame_dst8 = static_cast<int64_t>(tile_h) * ov_row8;
    const dim3 grid(static_cast<unsigned int>((frame_dst8 + threads - 1) / threads), static_cast<unsigned int>(F));
    extract_tile_right_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(curr_tile, dst_right, F, tile_h, tile_row8,
                                                                      ov_row8);
  } else {
    const int64_t frame_elems = static_cast<int64_t>(tile_h) * ov_row;
    const dim3 grid(static_cast<unsigned int>((frame_elems + threads - 1) / threads), static_cast<unsigned int>(F));
    extract_tile_right_bf16_scalar_kernel<<<grid, threads, 0, stream>>>(curr_tile, dst_right, F, tile_h, tile_w, x_ov);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void temporal_blend_bf16(__nv_bfloat16* chunk_frames, const __nv_bfloat16* prev_overlap, int overlap_frames, int H,
                         int W, cudaStream_t stream) {
  if (overlap_frames <= 0 || H <= 0 || W <= 0) return;
  const int64_t frame_elems = static_cast<int64_t>(H) * W * 3;
  const bool vec8 = ((frame_elems & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(chunk_frames) & 15u) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(prev_overlap) & 15u) == 0);
  if (vec8) {
    const int64_t frame_elems8 = frame_elems >> 3;
    const int threads = 256;
    const dim3 grid(static_cast<unsigned int>((frame_elems8 + threads - 1) / threads),
                    static_cast<unsigned int>(overlap_frames));
    temporal_blend_bf16_vec8_kernel<<<grid, threads, 0, stream>>>(chunk_frames, prev_overlap, overlap_frames,
                                                                  frame_elems8);
  } else {
    const int64_t total = static_cast<int64_t>(overlap_frames) * frame_elems;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    temporal_blend_bf16_scalar_kernel<<<blocks, threads, 0, stream>>>(chunk_frames, prev_overlap, overlap_frames,
                                                                      frame_elems);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void imagenet_denorm_bf16_to_u8(const __nv_bfloat16* frames_bf16, uint8_t* out_u8, int num_frames, int H, int W,
                                cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(num_frames) * H * W * 3;
  if (total <= 0) return;
  const bool vec24 = ((total % 24) == 0) && ((reinterpret_cast<std::uintptr_t>(frames_bf16) & 15u) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(out_u8) & 3u) == 0);
  if (vec24) {
    const int64_t num_vec8_pixels = total / 24;
    const int threads = 256;
    const int blocks = static_cast<int>((num_vec8_pixels + threads - 1) / threads);
    imagenet_denorm_bf16_to_u8_vec24_kernel<<<blocks, threads, 0, stream>>>(frames_bf16, out_u8, num_vec8_pixels);
  } else {
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    imagenet_denorm_bf16_to_u8_kernel<<<blocks, threads, 0, stream>>>(frames_bf16, out_u8, total);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void imagenet_norm_u8_to_hwc_f32(const uint8_t* rgb_u8, float* out_hwc, int H, int W, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(H) * W * 3;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  imagenet_norm_u8_to_hwc_f32_kernel<<<blocks, threads, 0, stream>>>(rgb_u8, out_hwc, total);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void extract_hwc_tile_f32(const float* full_hwc, float* tile_hwc, int full_w, int y0, int x0, int tile_h, int tile_w,
                          int C, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(tile_h) * tile_w * C;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  extract_hwc_tile_f32_kernel<<<blocks, threads, 0, stream>>>(full_hwc, tile_hwc, full_w, y0, x0, tile_h, tile_w, C);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void groupnorm_silu_hwc_f32(const float* x, const float* weight, const float* bias, float* out, int HW, int C,
                            int num_groups, float eps, cudaStream_t stream) {
  groupnorm_silu_hwc_f32_kernel<<<num_groups, 512, 0, stream>>>(x, weight, bias, out, HW, C, num_groups, eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void im2col_hwc_3x3_reflect_f32(const float* x_hwc, float* col, int H_in, int W_in, int C_in, int W_out, int row_start,
                                int row_count, int stride, int pad_top, int pad_left, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(row_count) * W_out * 9 * C_in;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  im2col_hwc_3x3_reflect_f32_kernel<<<blocks, threads, 0, stream>>>(x_hwc, col, H_in, W_in, C_in, W_out, row_start,
                                                                    row_count, stride, pad_top, pad_left);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

__constant__ float c_video_latents_mean[24] = {
    0.858090341091156f,   -0.9606591463088989f,  1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f,  0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f,  0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f, 0.7056031823158264f};

__constant__ float c_video_latents_std[24] = {
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f,  0.9653137922286987f, 1.0569885969161987f,
    0.841948926448822f,  0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
    2.961095094680786f,  2.7694199085235596f, 3.0496184825897217f, 2.1088054180145264f,
    3.276226282119751f,  3.1627357006073f,    2.2816812992095947f, 2.6127843856811523f};

struct TileOrigins16 {
  int32_t y0[16];
  int32_t x0[16];
};

__global__ void unpatchify_denorm_latents_f32_kernel(
    const float* __restrict__ patch_latents, float* __restrict__ z_thwc,
    int latent_t, int T_padded, int H_lat, int W_lat) {
  const int64_t total = static_cast<int64_t>(T_padded) * H_lat * W_lat * 24;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int hp = H_lat >> 1;
  const int wp = W_lat >> 1;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int c = static_cast<int>(idx % 24);
    int64_t rem = idx / 24;
    const int x = static_cast<int>(rem % W_lat);
    rem /= W_lat;
    const int y = static_cast<int>(rem % H_lat);
    const int t = static_cast<int>(rem / H_lat);

    const int t_src = (t < latent_t) ? t : (latent_t - 1);
    const int hy = y >> 1;
    const int ph = y & 1;
    const int wx = x >> 1;
    const int pw = x & 1;
    const int64_t src_idx =
        ((static_cast<int64_t>(t_src) * hp + hy) * wp + wx) * 96LL + (c * 4 + ph * 2 + pw);
    const float val = __ldg(patch_latents + src_idx);
    z_thwc[idx] = __fadd_rn(__fmul_rn(val, c_video_latents_std[c]), c_video_latents_mean[c]);
  }
}

__global__ void pack_tile_batch_latents_f32_vec4_kernel(
    const float* __restrict__ z_thwc, float* __restrict__ tile_in, TileOrigins16 origins,
    int B_batch, int t0, int T_t, int H_t, int W_t, int H_lat, int W_lat) {
  // 24 floats per latent pixel == 6 float4s.
  constexpr int kVecPerPix = 6;
  const int64_t total_v4 = static_cast<int64_t>(B_batch) * T_t * H_t * W_t * kVecPerPix;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const float4* z4 = reinterpret_cast<const float4*>(z_thwc);
  float4* dst4 = reinterpret_cast<float4*>(tile_in);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_v4; idx += stride) {
    const int v = static_cast<int>(idx % kVecPerPix);
    int64_t rem = idx / kVecPerPix;
    const int lw = static_cast<int>(rem % W_t);
    rem /= W_t;
    const int lh = static_cast<int>(rem % H_t);
    rem /= H_t;
    const int lt = static_cast<int>(rem % T_t);
    const int b = static_cast<int>(rem / T_t);

    const int y = origins.y0[b] + lh;
    const int x = origins.x0[b] + lw;
    const int64_t src_pix = (static_cast<int64_t>(t0 + lt) * H_lat + y) * W_lat + x;
    dst4[idx] = __ldg(z4 + src_pix * kVecPerPix + v);
  }
}

void add_f32(float* dst, const float* a, const float* b, int64_t numel, cudaStream_t stream) {
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  add_f32_kernel<<<blocks, threads, 0, stream>>>(dst, a, b, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ uint8_t clamp_u8_range(int v, int lo, int hi) {
  return static_cast<uint8_t>(max(lo, min(hi, v)));
}

__device__ __forceinline__ void load_denorm_rgb_px(const __nv_bfloat16* px, float& r, float& g, float& b) {
  r = static_cast<float>(denorm_ch_to_u8(__bfloat162float(px[0]), 0.229f, 0.485f));
  g = static_cast<float>(denorm_ch_to_u8(__bfloat162float(px[1]), 0.224f, 0.456f));
  b = static_cast<float>(denorm_ch_to_u8(__bfloat162float(px[2]), 0.225f, 0.406f));
}

__device__ __forceinline__ uint8_t rgb_to_y_bt601(float r, float g, float b) {
  const float y = 16.0f + (65.738f * r + 129.057f * g + 25.064f * b) * (1.0f / 256.0f);
  return clamp_u8_range(__float2int_rn(y), 16, 235);
}

// Direct GPU ImageNet denorm + BT.601 limited-range RGB -> planar YUV420p (matches ffmpeg swscale default).
// Grid: ((W/2 + 15)/16, (H/2 + 15)/16, num_frames), Block: (16, 16). Requires even H and W.
__global__ __launch_bounds__(256) void imagenet_denorm_bf16_to_yuv420p_kernel(
    const __nv_bfloat16* __restrict__ frames_bf16, uint8_t* __restrict__ out_yuv420p,
    int num_frames, int H, int W) {
  const int cx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int cy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int f = static_cast<int>(blockIdx.z);
  const int cw = W >> 1;
  const int ch = H >> 1;
  if (f >= num_frames || cx >= cw || cy >= ch) return;

  const int y0 = cy << 1;
  const int x0 = cx << 1;
  const int64_t frame_rgb_stride = static_cast<int64_t>(H) * W * 3;
  const __nv_bfloat16* row0 = frames_bf16 + static_cast<int64_t>(f) * frame_rgb_stride +
                              (static_cast<int64_t>(y0) * W + x0) * 3;
  const __nv_bfloat16* row1 = row0 + static_cast<int64_t>(W) * 3;

  float r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
  load_denorm_rgb_px(row0 + 0, r00, g00, b00);
  load_denorm_rgb_px(row0 + 3, r01, g01, b01);
  load_denorm_rgb_px(row1 + 0, r10, g10, b10);
  load_denorm_rgb_px(row1 + 3, r11, g11, b11);

  constexpr float kInv256 = 1.0f / 256.0f;
  const int64_t y_plane_bytes = static_cast<int64_t>(H) * W;
  const int64_t uv_plane_bytes = static_cast<int64_t>(ch) * cw;
  const int64_t frame_yuv_bytes = y_plane_bytes + 2 * uv_plane_bytes;
  uint8_t* frame_dst = out_yuv420p + static_cast<int64_t>(f) * frame_yuv_bytes;

  *reinterpret_cast<uchar2*>(frame_dst + static_cast<int64_t>(y0) * W + x0) =
      make_uchar2(rgb_to_y_bt601(r00, g00, b00), rgb_to_y_bt601(r01, g01, b01));
  *reinterpret_cast<uchar2*>(frame_dst + static_cast<int64_t>(y0 + 1) * W + x0) =
      make_uchar2(rgb_to_y_bt601(r10, g10, b10), rgb_to_y_bt601(r11, g11, b11));

  const float r_avg = 0.25f * (r00 + r01 + r10 + r11);
  const float g_avg = 0.25f * (g00 + g01 + g10 + g11);
  const float b_avg = 0.25f * (b00 + b01 + b10 + b11);
  const float u_f = 128.0f + (-37.945f * r_avg - 74.494f * g_avg + 112.439f * b_avg) * kInv256;
  const float v_f = 128.0f + (112.439f * r_avg - 94.154f * g_avg - 18.285f * b_avg) * kInv256;

  const int64_t uv_idx = static_cast<int64_t>(cy) * cw + cx;
  frame_dst[y_plane_bytes + uv_idx] = clamp_u8_range(__float2int_rn(u_f), 16, 240);
  frame_dst[y_plane_bytes + uv_plane_bytes + uv_idx] = clamp_u8_range(__float2int_rn(v_f), 16, 240);
}

void imagenet_denorm_bf16_to_yuv420p(const __nv_bfloat16* frames_bf16, uint8_t* out_yuv420p,
                                     int num_frames, int H, int W, cudaStream_t stream) {
  if (num_frames <= 0 || H <= 0 || W <= 0) return;
  const dim3 block(16, 16);
  const dim3 grid(((W >> 1) + 15) / 16, ((H >> 1) + 15) / 16, num_frames);
  imagenet_denorm_bf16_to_yuv420p_kernel<<<grid, block, 0, stream>>>(frames_bf16, out_yuv420p, num_frames, H, W);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void unpatchify_denorm_latents_f32(const float* patch_latents, float* z_thwc, int latent_t, int T_padded,
                                   int H_lat, int W_lat, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(T_padded) * H_lat * W_lat * 24;
  if (total <= 0) return;
  constexpr int kThreads = 256;
  int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  if (blocks > 4096) blocks = 4096;
  unpatchify_denorm_latents_f32_kernel<<<blocks, kThreads, 0, stream>>>(
      patch_latents, z_thwc, latent_t, T_padded, H_lat, W_lat);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void pack_tile_batch_latents_f32(const float* z_thwc, float* tile_in, const int* tile_y0, const int* tile_x0,
                                 int B_batch, int t0, int T_t, int H_t, int W_t, int H_lat, int W_lat,
                                 cudaStream_t stream) {
  if (B_batch <= 0 || T_t <= 0 || H_t <= 0 || W_t <= 0) return;
  if (B_batch > 16) {
    throw std::runtime_error("pack_tile_batch_latents_f32: B_batch > 16 unsupported");
  }
  TileOrigins16 origins{};
  for (int b = 0; b < B_batch; ++b) {
    origins.y0[b] = tile_y0[b];
    origins.x0[b] = tile_x0[b];
  }
  const int64_t total_v4 = static_cast<int64_t>(B_batch) * T_t * H_t * W_t * 6;
  constexpr int kThreads = 256;
  int blocks = static_cast<int>((total_v4 + kThreads - 1) / kThreads);
  if (blocks > 4096) blocks = 4096;
  pack_tile_batch_latents_f32_vec4_kernel<<<blocks, kThreads, 0, stream>>>(
      z_thwc, tile_in, origins, B_batch, t0, T_t, H_t, W_t, H_lat, W_lat);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace vae_kernels
}  // namespace h3cuda
