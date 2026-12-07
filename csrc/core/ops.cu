#include "core/ops.h"

#include <cmath>
#include <cstdint>

namespace h3cuda {
namespace {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8InvMax = 1.0f / 448.0f;
constexpr float kFp8MinScale = 1e-12f;

__device__ __forceinline__ float warp_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

// Double-buffered 1-barrier block sum reduction (race-free across consecutive calls with alternating buf = 0, 1).
__device__ __forceinline__ float block_reduce_sum_db(float val, float (&smem)[2][32], int buf) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) smem[buf][warp] = val;
  __syncthreads();
  float total = (lane < num_warps) ? smem[buf][lane] : 0.0f;
  return warp_reduce_sum(total);
}

// 1-barrier block sum reduction (returns total to all threads; for single call per kernel).
__device__ __forceinline__ float block_reduce_sum(float val) {
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float total = (lane < num_warps) ? smem[lane] : 0.0f;
  return warp_reduce_sum(total);
}

// 1-barrier block max reduction (valid on threadIdx.x == 0; for single call at kernel end).
__device__ __forceinline__ float block_reduce_max(float val) {
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) >> 5;
  val = warp_reduce_max(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float best = 0.0f;
  if (warp == 0) {
    best = (lane < num_warps) ? smem[lane] : 0.0f;
    best = warp_reduce_max(best);
  }
  return best;
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
  if (!(val >= 0.0f)) val = 0.0f;
  atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
}

__device__ __forceinline__ __nv_fp8_e4m3 float_to_fp8_sat(float v) {
  v = fminf(fmaxf(v, -kFp8E4M3Max), kFp8E4M3Max);
  return __nv_fp8_e4m3(v);
}

__device__ __forceinline__ float silu_scalar(float v) { return v / (1.0f + expf(-v)); }

// Fast SFU SiLU for BF16/FP8 SwiGLU (~2 ULP vs 1e-2 BF16 / 6e-2 FP8 precision).
__device__ __forceinline__ float silu_fast(float v) { return __fdividef(v, 1.0f + __expf(-v)); }

__device__ __forceinline__ void unpack_uint4_bf16(uint4 v, float2& f0, float2& f1, float2& f2, float2& f3) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
  f0 = __bfloat1622float2(b2[0]);
  f1 = __bfloat1622float2(b2[1]);
  f2 = __bfloat1622float2(b2[2]);
  f3 = __bfloat1622float2(b2[3]);
}

__device__ __forceinline__ uint4 pack_uint4_bf16(float v0, float v1, float v2, float v3,
                                                 float v4, float v5, float v6, float v7) {
  uint4 out;
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
  b2[0] = __floats2bfloat162_rn(v0, v1);
  b2[1] = __floats2bfloat162_rn(v2, v3);
  b2[2] = __floats2bfloat162_rn(v4, v5);
  b2[3] = __floats2bfloat162_rn(v6, v7);
  return out;
}

__device__ __forceinline__ void unpack_uint2_bf16(uint2 v, float2& f0, float2& f1) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
  f0 = __bfloat1622float2(b2[0]);
  f1 = __bfloat1622float2(b2[1]);
}

__device__ __forceinline__ uint2 pack_uint2_bf16(float v0, float v1, float v2, float v3) {
  uint2 out;
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
  b2[0] = __floats2bfloat162_rn(v0, v1);
  b2[1] = __floats2bfloat162_rn(v2, v3);
  return out;
}

__device__ __forceinline__ uint2 pack_uint2_fp8_sat(float v0, float v1, float v2, float v3,
                                                    float v4, float v5, float v6, float v7,
                                                    float inv_scale) {
  // __nv_fp8x4_e4m3(float4) uses hardware cvt.rn.satfinite.e4m3x2.f32 (__NV_SATFINITE).
  const float4 q0 = make_float4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
  const float4 q1 = make_float4(v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale);
  __nv_fp8x4_e4m3 p0(q0);
  __nv_fp8x4_e4m3 p1(q1);
  uint2 out;
  out.x = static_cast<uint32_t>(p0.__x);
  out.y = static_cast<uint32_t>(p1.__x);
  return out;
}

inline bool is_ptr_aligned(const void* p, std::size_t align) noexcept {
  return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & (align - 1)) == 0);
}

inline int choose_row_threads(int D) noexcept {
  if (D <= 128) return 128;
  if (D <= 512) return 256;
  return 512;
}

inline int choose_vec8_row_threads(int vec_D) noexcept {
  if (vec_D <= 128) return 128;
  if (vec_D <= 1024) return 256;
  return 512;
}

inline int choose_grid_1d(int64_t n, int threads, int max_blocks = 2048) noexcept {
  int64_t blocks = (n + threads - 1) / threads;
  if (blocks < 1) blocks = 1;
  if (blocks > max_blocks) blocks = max_blocks;
  return static_cast<int>(blocks);
}

// ---------------------------------------------------------------------------
// Quantization: BF16 / FP32 -> FP8 E4M3 per-tensor (zero host sync, graph-safe)
// ---------------------------------------------------------------------------
__global__ void bf16_amax_to_scale_kernel(const __nv_bfloat16* __restrict__ x, float* __restrict__ out_scale,
                                          int64_t numel) {
  float local_max = 0.0f;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  const bool aligned8 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0);
  if (aligned8) {
    const int64_t vec_n = numel >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    __nv_bfloat162 vmax0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 vmax1 = __float2bfloat162_rn(0.0f);
    const int64_t stride2 = stride << 1;
    int64_t i = tid;
    for (; i + stride < vec_n; i += stride2) {
      const uint4 p0 = __ldg(xv + i);
      const uint4 p1 = __ldg(xv + i + stride);
      const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&p0);
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&p1);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        vmax0 = __hmax2(vmax0, __habs2(a[k]));
        vmax1 = __hmax2(vmax1, __habs2(b[k]));
      }
    }
    if (i < vec_n) {
      const uint4 p0 = __ldg(xv + i);
      const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&p0);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        vmax0 = __hmax2(vmax0, __habs2(a[k]));
      }
    }
    vmax0 = __hmax2(vmax0, vmax1);
    const float2 fm = __bfloat1622float2(vmax0);
    local_max = fmaxf(fm.x, fm.y);

    const int64_t tail_start = vec_n << 3;
    for (int64_t j = tail_start + tid; j < numel; j += stride) {
      local_max = fmaxf(local_max, fabsf(__bfloat162float(__ldg(x + j))));
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      local_max = fmaxf(local_max, fabsf(__bfloat162float(__ldg(x + i))));
    }
  }

  float bmax = block_reduce_max(local_max);
  if (threadIdx.x == 0) {
    float scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    atomic_max_pos_float(out_scale, scale);
  }
}

__global__ void bf16_quant_fp8_kernel(const __nv_bfloat16* __restrict__ x, __nv_fp8_e4m3* __restrict__ out,
                                      const float* __restrict__ scale_ptr, int64_t numel) {
  const float inv_scale = 1.0f / fmaxf(__ldg(scale_ptr), kFp8MinScale);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  const bool aligned8 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0);
  if (aligned8) {
    const int64_t vec_n = numel >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint2* ov = reinterpret_cast<uint2*>(out);
    const int64_t stride2 = stride << 1;
    int64_t i = tid;
    for (; i + stride < vec_n; i += stride2) {
      const uint4 p0 = __ldg(xv + i);
      const uint4 p1 = __ldg(xv + i + stride);
      float2 a0, a1, a2, a3;
      float2 b0, b1, b2, b3;
      unpack_uint4_bf16(p0, a0, a1, a2, a3);
      unpack_uint4_bf16(p1, b0, b1, b2, b3);
      ov[i] = pack_uint2_fp8_sat(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y, inv_scale);
      ov[i + stride] = pack_uint2_fp8_sat(b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y, inv_scale);
    }
    if (i < vec_n) {
      float2 a0, a1, a2, a3;
      unpack_uint4_bf16(__ldg(xv + i), a0, a1, a2, a3);
      ov[i] = pack_uint2_fp8_sat(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y, inv_scale);
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t j = tail_start + tid; j < numel; j += stride) {
      out[j] = float_to_fp8_sat(__bfloat162float(__ldg(x + j)) * inv_scale);
    }
    return;
  }

  const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0);
  if (aligned4) {
    const int64_t vec_n = numel >> 2;
    const uint2* xv = reinterpret_cast<const uint2*>(x);
    __nv_fp8x4_e4m3* ov = reinterpret_cast<__nv_fp8x4_e4m3*>(out);
    for (int64_t i = tid; i < vec_n; i += stride) {
      float2 f0, f1;
      unpack_uint2_bf16(__ldg(xv + i), f0, f1);
      const float4 q = make_float4(f0.x * inv_scale, f0.y * inv_scale, f1.x * inv_scale, f1.y * inv_scale);
      ov[i] = __nv_fp8x4_e4m3(q);
    }
    const int64_t tail_start = vec_n << 2;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      out[i] = float_to_fp8_sat(__bfloat162float(__ldg(x + i)) * inv_scale);
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      out[i] = float_to_fp8_sat(__bfloat162float(__ldg(x + i)) * inv_scale);
    }
  }
}

__global__ void f32_amax_to_scale_kernel(const float* __restrict__ x, float* __restrict__ out_scale, int64_t numel) {
  float local_max = 0.0f;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0);
  if (aligned4) {
    const int64_t vec_n = numel >> 2;
    const float4* xv = reinterpret_cast<const float4*>(x);
    for (int64_t i = tid; i < vec_n; i += stride) {
      float4 v = xv[i];
      local_max = fmaxf(local_max, fabsf(v.x));
      local_max = fmaxf(local_max, fabsf(v.y));
      local_max = fmaxf(local_max, fabsf(v.z));
      local_max = fmaxf(local_max, fabsf(v.w));
    }
    const int64_t tail_start = vec_n << 2;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      local_max = fmaxf(local_max, fabsf(x[i]));
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      local_max = fmaxf(local_max, fabsf(x[i]));
    }
  }

  float bmax = block_reduce_max(local_max);
  if (threadIdx.x == 0) {
    float scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    atomic_max_pos_float(out_scale, scale);
  }
}

__global__ void f32_quant_fp8_kernel(const float* __restrict__ x, __nv_fp8_e4m3* __restrict__ out,
                                     const float* __restrict__ scale_ptr, int64_t numel) {
  const float inv_scale = 1.0f / (*scale_ptr);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  const bool aligned = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0);
  if (aligned) {
    const int64_t vec_n = numel >> 2;
    const float4* xv = reinterpret_cast<const float4*>(x);
    __nv_fp8x4_e4m3* ov = reinterpret_cast<__nv_fp8x4_e4m3*>(out);
    for (int64_t i = tid; i < vec_n; i += stride) {
      float4 v = xv[i];
      float4 q;
      q.x = fminf(fmaxf(v.x * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
      q.y = fminf(fmaxf(v.y * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
      q.z = fminf(fmaxf(v.z * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
      q.w = fminf(fmaxf(v.w * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
      ov[i] = __nv_fp8x4_e4m3(q);
    }
    const int64_t tail_start = vec_n << 2;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      out[i] = float_to_fp8_sat(x[i] * inv_scale);
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      out[i] = float_to_fp8_sat(x[i] * inv_scale);
    }
  }
}

__global__ void set_min_scale_kernel(float* out_scale) { *out_scale = kFp8MinScale; }

// ---------------------------------------------------------------------------
// RMSNorm & Fused AdaLN Modulation (128-bit uint4 vectorized + scalar fallback)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                         __nv_bfloat16* __restrict__ out, int D, float eps) {
  const int64_t row = blockIdx.x;
  const int vec_D = D >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x) + row * vec_D;
  const uint4* wv = (weight != nullptr) ? reinterpret_cast<const uint4*>(weight) : nullptr;
  uint4* ov = reinterpret_cast<uint4*>(out) + row * vec_D;

  constexpr int kMaxReg = 4;
  uint4 x_reg[kMaxReg];
  const bool use_reg = (vec_D <= kMaxReg * static_cast<int>(blockDim.x));

  float sq = 0.0f;
  if (use_reg) {
    #pragma unroll
    for (int k = 0; k < kMaxReg; ++k) {
      const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
      if (i < vec_D) {
        uint4 pack = xv[i];
        x_reg[k] = pack;
        float2 f0, f1, f2, f3;
        unpack_uint4_bf16(pack, f0, f1, f2, f3);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
  } else {
    for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
      float2 f0, f1, f2, f3;
      unpack_uint4_bf16(xv[i], f0, f1, f2, f3);
      sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
            f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);

  auto store_vec = [&](int i, uint4 pack) {
    float2 f0, f1, f2, f3;
    unpack_uint4_bf16(pack, f0, f1, f2, f3);
    if (wv != nullptr) {
      float2 w0, w1, w2, w3;
      unpack_uint4_bf16(wv[i], w0, w1, w2, w3);
      ov[i] = pack_uint4_bf16(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y,
                              f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y,
                              f2.x * inv_rms * w2.x, f2.y * inv_rms * w2.y,
                              f3.x * inv_rms * w3.x, f3.y * inv_rms * w3.y);
    } else {
      ov[i] = pack_uint4_bf16(f0.x * inv_rms, f0.y * inv_rms,
                              f1.x * inv_rms, f1.y * inv_rms,
                              f2.x * inv_rms, f2.y * inv_rms,
                              f3.x * inv_rms, f3.y * inv_rms);
    }
  };

  if (use_reg) {
    #pragma unroll
    for (int k = 0; k < kMaxReg; ++k) {
      const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
      if (i < vec_D) store_vec(i, x_reg[k]);
    }
  } else {
    for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
      store_vec(i, xv[i]);
    }
  }
}

__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                    __nv_bfloat16* __restrict__ out, int D, float eps) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + row * D;
  __nv_bfloat16* orow = out + row * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]) * inv_rms;
    if (weight != nullptr) {
      v *= __bfloat162float(weight[d]);
    }
    orow[d] = __float2bfloat16(v);
  }
}

template <int kMaxReg>
__global__ void rmsnorm_adaln_amax_vec8_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ norm_w,
                                               const __nv_bfloat16* __restrict__ adaln_chunks,
                                               const int32_t* __restrict__ combined_indices, int chunk_offset,
                                               float* __restrict__ out_scale, int M, int D, float eps) {
  __shared__ float smem_sum[2][32];
  const int vec_D = D >> 3;
  const uint4* x_base = reinterpret_cast<const uint4*>(x);
  const uint4* adaln_base = reinterpret_cast<const uint4*>(adaln_chunks);
  const uint4* nw_v = (norm_w != nullptr) ? reinterpret_cast<const uint4*>(norm_w) : nullptr;

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;
  const bool use_reg = (vec_D <= kMaxReg * static_cast<int>(blockDim.x));
  const float inv_D = 1.0f / static_cast<float>(D);

  uint4 x_reg[kMaxReg];
  float local_max = 0.0f;
  int iter = 0;

  for (int64_t row = row_begin; row < row_end; ++row, ++iter) {
    const uint4* xv = x_base + row * vec_D;
    float sq = 0.0f;
    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) {
          const uint4 pack = __ldg(xv + i);
          x_reg[k] = pack;
          float2 f0, f1, f2, f3;
          unpack_uint4_bf16(pack, f0, f1, f2, f3);
          sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        }
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        float2 f0, f1, f2, f3;
        unpack_uint4_bf16(__ldg(xv + i), f0, f1, f2, f3);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const float inv_rms = rsqrtf(block_reduce_sum_db(sq, smem_sum, iter & 1) * inv_D + eps);

    const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(__ldg(combined_indices + row)) : 0;
    const uint4* shift_v = adaln_base + (idx * 6LL + static_cast<int64_t>(chunk_offset)) * vec_D;
    const uint4* scale_v = shift_v + vec_D;

    auto accum_max = [&](int i, uint4 pack) {
      float2 f0, f1, f2, f3;
      float2 sh0, sh1, sh2, sh3;
      float2 sc0, sc1, sc2, sc3;
      unpack_uint4_bf16(pack, f0, f1, f2, f3);
      unpack_uint4_bf16(__ldg(shift_v + i), sh0, sh1, sh2, sh3);
      unpack_uint4_bf16(__ldg(scale_v + i), sc0, sc1, sc2, sc3);
      f0.x *= inv_rms; f0.y *= inv_rms;
      f1.x *= inv_rms; f1.y *= inv_rms;
      f2.x *= inv_rms; f2.y *= inv_rms;
      f3.x *= inv_rms; f3.y *= inv_rms;
      if (nw_v != nullptr) {
        float2 w0, w1, w2, w3;
        unpack_uint4_bf16(__ldg(nw_v + i), w0, w1, w2, w3);
        f0.x *= w0.x; f0.y *= w0.y;
        f1.x *= w1.x; f1.y *= w1.y;
        f2.x *= w2.x; f2.y *= w2.y;
        f3.x *= w3.x; f3.y *= w3.y;
      }
      local_max = fmaxf(local_max, fabsf(fmaf(f0.x, 1.0f + sc0.x, sh0.x)));
      local_max = fmaxf(local_max, fabsf(fmaf(f0.y, 1.0f + sc0.y, sh0.y)));
      local_max = fmaxf(local_max, fabsf(fmaf(f1.x, 1.0f + sc1.x, sh1.x)));
      local_max = fmaxf(local_max, fabsf(fmaf(f1.y, 1.0f + sc1.y, sh1.y)));
      local_max = fmaxf(local_max, fabsf(fmaf(f2.x, 1.0f + sc2.x, sh2.x)));
      local_max = fmaxf(local_max, fabsf(fmaf(f2.y, 1.0f + sc2.y, sh2.y)));
      local_max = fmaxf(local_max, fabsf(fmaf(f3.x, 1.0f + sc3.x, sh3.x)));
      local_max = fmaxf(local_max, fabsf(fmaf(f3.y, 1.0f + sc3.y, sh3.y)));
    };

    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) accum_max(i, x_reg[k]);
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        accum_max(i, __ldg(xv + i));
      }
    }
  }

  float bmax = block_reduce_max(local_max);
  if (threadIdx.x == 0) {
    float fp8_scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    atomic_max_pos_float(out_scale, fp8_scale);
  }
}

__global__ void rmsnorm_adaln_amax_kernel(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ norm_w,
                                          const __nv_bfloat16* __restrict__ adaln_chunks,
                                          const int32_t* __restrict__ combined_indices, int chunk_offset,
                                          float* __restrict__ out_scale, int D, float eps) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + row * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);

  const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(combined_indices[row]) : 0;
  const __nv_bfloat16* shift = adaln_chunks + idx * (6LL * D) + static_cast<int64_t>(chunk_offset) * D;
  const __nv_bfloat16* scale = shift + D;

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]) * inv_rms;
    if (norm_w != nullptr) v *= __bfloat162float(norm_w[d]);
    float mod = v * (1.0f + __bfloat162float(scale[d])) + __bfloat162float(shift[d]);
    local_max = fmaxf(local_max, fabsf(mod));
  }

  float bmax = block_reduce_max(local_max);
  if (threadIdx.x == 0) {
    float fp8_scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    atomic_max_pos_float(out_scale, fp8_scale);
  }
}

template <int kMaxReg>
__global__ void rmsnorm_adaln_quant_fp8_vec8_kernel(const __nv_bfloat16* __restrict__ x,
                                                    const __nv_bfloat16* __restrict__ norm_w,
                                                    const __nv_bfloat16* __restrict__ adaln_chunks,
                                                    const int32_t* __restrict__ combined_indices, int chunk_offset,
                                                    __nv_fp8_e4m3* __restrict__ out_fp8,
                                                    const float* __restrict__ scale_ptr, int M, int D, float eps) {
  __shared__ float smem_sum[2][32];
  const int vec_D = D >> 3;
  const uint4* x_base = reinterpret_cast<const uint4*>(x);
  uint2* o_base = reinterpret_cast<uint2*>(out_fp8);
  const uint4* adaln_base = reinterpret_cast<const uint4*>(adaln_chunks);
  const uint4* nw_v = (norm_w != nullptr) ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
  const float inv_fp8_scale = 1.0f / fmaxf(__ldg(scale_ptr), kFp8MinScale);

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;
  const bool use_reg = (vec_D <= kMaxReg * static_cast<int>(blockDim.x));
  const float inv_D = 1.0f / static_cast<float>(D);

  uint4 x_reg[kMaxReg];
  int iter = 0;

  for (int64_t row = row_begin; row < row_end; ++row, ++iter) {
    const uint4* xv = x_base + row * vec_D;
    uint2* ov = o_base + row * vec_D;

    float sq = 0.0f;
    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) {
          const uint4 pack = __ldg(xv + i);
          x_reg[k] = pack;
          float2 f0, f1, f2, f3;
          unpack_uint4_bf16(pack, f0, f1, f2, f3);
          sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        }
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        float2 f0, f1, f2, f3;
        unpack_uint4_bf16(__ldg(xv + i), f0, f1, f2, f3);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const float inv_rms = rsqrtf(block_reduce_sum_db(sq, smem_sum, iter & 1) * inv_D + eps);

    const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(__ldg(combined_indices + row)) : 0;
    const uint4* shift_v = adaln_base + (idx * 6LL + static_cast<int64_t>(chunk_offset)) * vec_D;
    const uint4* scale_v = shift_v + vec_D;

    auto quant_vec = [&](int i, uint4 pack) {
      float2 f0, f1, f2, f3;
      float2 sh0, sh1, sh2, sh3;
      float2 sc0, sc1, sc2, sc3;
      unpack_uint4_bf16(pack, f0, f1, f2, f3);
      unpack_uint4_bf16(__ldg(shift_v + i), sh0, sh1, sh2, sh3);
      unpack_uint4_bf16(__ldg(scale_v + i), sc0, sc1, sc2, sc3);
      f0.x *= inv_rms; f0.y *= inv_rms;
      f1.x *= inv_rms; f1.y *= inv_rms;
      f2.x *= inv_rms; f2.y *= inv_rms;
      f3.x *= inv_rms; f3.y *= inv_rms;
      if (nw_v != nullptr) {
        float2 w0, w1, w2, w3;
        unpack_uint4_bf16(__ldg(nw_v + i), w0, w1, w2, w3);
        f0.x *= w0.x; f0.y *= w0.y;
        f1.x *= w1.x; f1.y *= w1.y;
        f2.x *= w2.x; f2.y *= w2.y;
        f3.x *= w3.x; f3.y *= w3.y;
      }
      ov[i] = pack_uint2_fp8_sat(
          fmaf(f0.x, 1.0f + sc0.x, sh0.x), fmaf(f0.y, 1.0f + sc0.y, sh0.y),
          fmaf(f1.x, 1.0f + sc1.x, sh1.x), fmaf(f1.y, 1.0f + sc1.y, sh1.y),
          fmaf(f2.x, 1.0f + sc2.x, sh2.x), fmaf(f2.y, 1.0f + sc2.y, sh2.y),
          fmaf(f3.x, 1.0f + sc3.x, sh3.x), fmaf(f3.y, 1.0f + sc3.y, sh3.y),
          inv_fp8_scale);
    };

    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) quant_vec(i, x_reg[k]);
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        quant_vec(i, __ldg(xv + i));
      }
    }
  }
}

__global__ void rmsnorm_adaln_quant_fp8_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ norm_w,
                                               const __nv_bfloat16* __restrict__ adaln_chunks,
                                               const int32_t* __restrict__ combined_indices, int chunk_offset,
                                               __nv_fp8_e4m3* __restrict__ out_fp8,
                                               const float* __restrict__ scale_ptr, int D, float eps) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + row * D;
  __nv_fp8_e4m3* orow = out_fp8 + row * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
  const float inv_fp8_scale = 1.0f / (*scale_ptr);

  const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(combined_indices[row]) : 0;
  const __nv_bfloat16* shift = adaln_chunks + idx * (6LL * D) + static_cast<int64_t>(chunk_offset) * D;
  const __nv_bfloat16* scale = shift + D;

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]) * inv_rms;
    if (norm_w != nullptr) v *= __bfloat162float(norm_w[d]);
    float mod = v * (1.0f + __bfloat162float(scale[d])) + __bfloat162float(shift[d]);
    orow[d] = float_to_fp8_sat(mod * inv_fp8_scale);
  }
}

template <int kMaxReg>
__global__ void rmsnorm_adaln_quant_fp8_delayed_vec8_kernel(const __nv_bfloat16* __restrict__ x,
                                                            const __nv_bfloat16* __restrict__ norm_w,
                                                            const __nv_bfloat16* __restrict__ adaln_chunks,
                                                            const int32_t* __restrict__ combined_indices,
                                                            int chunk_offset, __nv_fp8_e4m3* __restrict__ out_fp8,
                                                            const float* __restrict__ scale_cur,
                                                            float* __restrict__ amax_next, int M, int D, float eps) {
  __shared__ float smem_sum[2][32];
  const int vec_D = D >> 3;
  const uint4* x_base = reinterpret_cast<const uint4*>(x);
  uint2* o_base = reinterpret_cast<uint2*>(out_fp8);
  const uint4* adaln_base = reinterpret_cast<const uint4*>(adaln_chunks);
  const uint4* nw_v = (norm_w != nullptr) ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
  const float cur_scale = fmaxf(__ldg(scale_cur), kFp8MinScale);
  const float inv_fp8_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max * 0.80f);

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;
  const bool use_reg = (vec_D <= kMaxReg * static_cast<int>(blockDim.x));
  const float inv_D = 1.0f / static_cast<float>(D);

  uint4 x_reg[kMaxReg];
  float local_max = 0.0f;
  int iter = 0;

  for (int64_t row = row_begin; row < row_end; ++row, ++iter) {
    const uint4* xv = x_base + row * vec_D;
    uint2* ov = o_base + row * vec_D;

    float sq = 0.0f;
    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) {
          const uint4 pack = __ldg(xv + i);
          x_reg[k] = pack;
          float2 f0, f1, f2, f3;
          unpack_uint4_bf16(pack, f0, f1, f2, f3);
          sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        }
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        float2 f0, f1, f2, f3;
        unpack_uint4_bf16(__ldg(xv + i), f0, f1, f2, f3);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const float inv_rms = rsqrtf(block_reduce_sum_db(sq, smem_sum, iter & 1) * inv_D + eps);

    const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(__ldg(combined_indices + row)) : 0;
    const uint4* shift_v = adaln_base + (idx * 6LL + static_cast<int64_t>(chunk_offset)) * vec_D;
    const uint4* scale_v = shift_v + vec_D;

    auto quant_vec = [&](int i, uint4 pack) {
      float2 f0, f1, f2, f3;
      float2 sh0, sh1, sh2, sh3;
      float2 sc0, sc1, sc2, sc3;
      unpack_uint4_bf16(pack, f0, f1, f2, f3);
      unpack_uint4_bf16(__ldg(shift_v + i), sh0, sh1, sh2, sh3);
      unpack_uint4_bf16(__ldg(scale_v + i), sc0, sc1, sc2, sc3);
      f0.x *= inv_rms; f0.y *= inv_rms;
      f1.x *= inv_rms; f1.y *= inv_rms;
      f2.x *= inv_rms; f2.y *= inv_rms;
      f3.x *= inv_rms; f3.y *= inv_rms;
      if (nw_v != nullptr) {
        float2 w0, w1, w2, w3;
        unpack_uint4_bf16(__ldg(nw_v + i), w0, w1, w2, w3);
        f0.x *= w0.x; f0.y *= w0.y;
        f1.x *= w1.x; f1.y *= w1.y;
        f2.x *= w2.x; f2.y *= w2.y;
        f3.x *= w3.x; f3.y *= w3.y;
      }
      const float m0 = fmaf(f0.x, 1.0f + sc0.x, sh0.x);
      const float m1 = fmaf(f0.y, 1.0f + sc0.y, sh0.y);
      const float m2 = fmaf(f1.x, 1.0f + sc1.x, sh1.x);
      const float m3 = fmaf(f1.y, 1.0f + sc1.y, sh1.y);
      const float m4 = fmaf(f2.x, 1.0f + sc2.x, sh2.x);
      const float m5 = fmaf(f2.y, 1.0f + sc2.y, sh2.y);
      const float m6 = fmaf(f3.x, 1.0f + sc3.x, sh3.x);
      const float m7 = fmaf(f3.y, 1.0f + sc3.y, sh3.y);
      local_max = fmaxf(local_max, fabsf(m0));
      local_max = fmaxf(local_max, fabsf(m1));
      local_max = fmaxf(local_max, fabsf(m2));
      local_max = fmaxf(local_max, fabsf(m3));
      local_max = fmaxf(local_max, fabsf(m4));
      local_max = fmaxf(local_max, fabsf(m5));
      local_max = fmaxf(local_max, fabsf(m6));
      local_max = fmaxf(local_max, fabsf(m7));
      ov[i] = pack_uint2_fp8_sat(m0, m1, m2, m3, m4, m5, m6, m7, inv_fp8_scale);
    };

    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) quant_vec(i, x_reg[k]);
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        quant_vec(i, __ldg(xv + i));
      }
    }
  }

  if (amax_next != nullptr && __syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next)) {
      atomic_max_pos_float(amax_next, bmax);
    }
  }
}

__global__ void rmsnorm_adaln_quant_fp8_delayed_kernel(const __nv_bfloat16* __restrict__ x,
                                                       const __nv_bfloat16* __restrict__ norm_w,
                                                       const __nv_bfloat16* __restrict__ adaln_chunks,
                                                       const int32_t* __restrict__ combined_indices, int chunk_offset,
                                                       __nv_fp8_e4m3* __restrict__ out_fp8,
                                                       const float* __restrict__ scale_cur,
                                                       float* __restrict__ amax_next, int D, float eps) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + row * D;
  __nv_fp8_e4m3* orow = out_fp8 + row * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
  const float cur_scale = fmaxf(__ldg(scale_cur), kFp8MinScale);
  const float inv_fp8_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max * 0.80f);

  const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(combined_indices[row]) : 0;
  const __nv_bfloat16* shift = adaln_chunks + idx * (6LL * D) + static_cast<int64_t>(chunk_offset) * D;
  const __nv_bfloat16* scale = shift + D;

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]) * inv_rms;
    if (norm_w != nullptr) v *= __bfloat162float(norm_w[d]);
    float mod = v * (1.0f + __bfloat162float(scale[d])) + __bfloat162float(shift[d]);
    local_max = fmaxf(local_max, fabsf(mod));
    orow[d] = float_to_fp8_sat(mod * inv_fp8_scale);
  }

  if (amax_next != nullptr && __syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next)) {
      atomic_max_pos_float(amax_next, bmax);
    }
  }
}

template <int kMaxReg>
__global__ void residual_gate_add_rmsnorm_adaln_fp8_delayed_vec8_kernel(
    __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ gate_adaln_chunks, int gate_chunk_offset,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_adaln_chunks, int next_chunk_offset,
    const int32_t* __restrict__ combined_indices,
    __nv_fp8_e4m3* __restrict__ out_fp8, const float* __restrict__ scale_cur,
    float* __restrict__ amax_next, int M, int D, float eps) {
  __shared__ float smem_sum[2][32];
  const int vec_D = D >> 3;
  uint4* h_base = reinterpret_cast<uint4*>(h);
  const uint4* proj_base = reinterpret_cast<const uint4*>(proj);
  const uint4* gate_adaln_base = reinterpret_cast<const uint4*>(gate_adaln_chunks);
  const uint4* next_adaln_base = reinterpret_cast<const uint4*>(next_adaln_chunks);
  const uint4* nw_v = (next_norm_w != nullptr) ? reinterpret_cast<const uint4*>(next_norm_w) : nullptr;
  uint2* o_base = reinterpret_cast<uint2*>(out_fp8);

  const float cur_scale = fmaxf(__ldg(scale_cur), kFp8MinScale);
  const float inv_fp8_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max * 0.80f);

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;
  const bool use_reg = (vec_D <= kMaxReg * static_cast<int>(blockDim.x));
  const float inv_D = 1.0f / static_cast<float>(D);

  uint4 h_reg[kMaxReg];
  float local_max = 0.0f;
  int iter = 0;

  for (int64_t row = row_begin; row < row_end; ++row, ++iter) {
    uint4* hv = h_base + row * vec_D;
    const uint4* pv = proj_base + row * vec_D;
    uint2* ov = o_base + row * vec_D;

    const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(__ldg(combined_indices + row)) : 0;
    const uint4* gate_v = gate_adaln_base + (idx * 6LL + static_cast<int64_t>(gate_chunk_offset)) * vec_D;
    const uint4* shift_v = next_adaln_base + (idx * 6LL + static_cast<int64_t>(next_chunk_offset)) * vec_D;
    const uint4* scale_v = shift_v + vec_D;

    float sq = 0.0f;
    auto add_update = [&](int i) -> uint4 {
      float2 fh0, fh1, fh2, fh3;
      float2 fp0, fp1, fp2, fp3;
      float2 fg0, fg1, fg2, fg3;
      unpack_uint4_bf16(hv[i], fh0, fh1, fh2, fh3);
      unpack_uint4_bf16(__ldg(pv + i), fp0, fp1, fp2, fp3);
      unpack_uint4_bf16(__ldg(gate_v + i), fg0, fg1, fg2, fg3);
      const float v0 = fmaf(fg0.x, fp0.x, fh0.x);
      const float v1 = fmaf(fg0.y, fp0.y, fh0.y);
      const float v2 = fmaf(fg1.x, fp1.x, fh1.x);
      const float v3 = fmaf(fg1.y, fp1.y, fh1.y);
      const float v4 = fmaf(fg2.x, fp2.x, fh2.x);
      const float v5 = fmaf(fg2.y, fp2.y, fh2.y);
      const float v6 = fmaf(fg3.x, fp3.x, fh3.x);
      const float v7 = fmaf(fg3.y, fp3.y, fh3.y);
      sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 +
            v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
      const uint4 h_new = pack_uint4_bf16(v0, v1, v2, v3, v4, v5, v6, v7);
      hv[i] = h_new;
      return h_new;
    };

    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) h_reg[k] = add_update(i);
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        (void)add_update(i);
      }
    }

    const float inv_rms = rsqrtf(block_reduce_sum_db(sq, smem_sum, iter & 1) * inv_D + eps);

    auto quant_vec = [&](int i, uint4 pack) {
      float2 f0, f1, f2, f3;
      float2 sh0, sh1, sh2, sh3;
      float2 sc0, sc1, sc2, sc3;
      unpack_uint4_bf16(pack, f0, f1, f2, f3);
      unpack_uint4_bf16(__ldg(shift_v + i), sh0, sh1, sh2, sh3);
      unpack_uint4_bf16(__ldg(scale_v + i), sc0, sc1, sc2, sc3);
      f0.x *= inv_rms; f0.y *= inv_rms;
      f1.x *= inv_rms; f1.y *= inv_rms;
      f2.x *= inv_rms; f2.y *= inv_rms;
      f3.x *= inv_rms; f3.y *= inv_rms;
      if (nw_v != nullptr) {
        float2 w0, w1, w2, w3;
        unpack_uint4_bf16(__ldg(nw_v + i), w0, w1, w2, w3);
        f0.x *= w0.x; f0.y *= w0.y;
        f1.x *= w1.x; f1.y *= w1.y;
        f2.x *= w2.x; f2.y *= w2.y;
        f3.x *= w3.x; f3.y *= w3.y;
      }
      const float m0 = fmaf(f0.x, 1.0f + sc0.x, sh0.x);
      const float m1 = fmaf(f0.y, 1.0f + sc0.y, sh0.y);
      const float m2 = fmaf(f1.x, 1.0f + sc1.x, sh1.x);
      const float m3 = fmaf(f1.y, 1.0f + sc1.y, sh1.y);
      const float m4 = fmaf(f2.x, 1.0f + sc2.x, sh2.x);
      const float m5 = fmaf(f2.y, 1.0f + sc2.y, sh2.y);
      const float m6 = fmaf(f3.x, 1.0f + sc3.x, sh3.x);
      const float m7 = fmaf(f3.y, 1.0f + sc3.y, sh3.y);
      local_max = fmaxf(local_max, fabsf(m0));
      local_max = fmaxf(local_max, fabsf(m1));
      local_max = fmaxf(local_max, fabsf(m2));
      local_max = fmaxf(local_max, fabsf(m3));
      local_max = fmaxf(local_max, fabsf(m4));
      local_max = fmaxf(local_max, fabsf(m5));
      local_max = fmaxf(local_max, fabsf(m6));
      local_max = fmaxf(local_max, fabsf(m7));
      ov[i] = pack_uint2_fp8_sat(m0, m1, m2, m3, m4, m5, m6, m7, inv_fp8_scale);
    };

    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (i < vec_D) quant_vec(i, h_reg[k]);
      }
    } else {
      for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
        quant_vec(i, hv[i]);
      }
    }
  }

  if (amax_next != nullptr && __syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next)) {
      atomic_max_pos_float(amax_next, bmax);
    }
  }
}

__global__ void residual_gate_add_rmsnorm_adaln_fp8_delayed_kernel(
    __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ gate_adaln_chunks, int gate_chunk_offset,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_adaln_chunks, int next_chunk_offset,
    const int32_t* __restrict__ combined_indices,
    __nv_fp8_e4m3* __restrict__ out_fp8, const float* __restrict__ scale_cur,
    float* __restrict__ amax_next, int D, float eps) {
  const int64_t row = blockIdx.x;
  __nv_bfloat16* hr = h + row * D;
  const __nv_bfloat16* pr = proj + row * D;
  __nv_fp8_e4m3* orow = out_fp8 + row * D;

  const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(combined_indices[row]) : 0;
  const __nv_bfloat16* gate = gate_adaln_chunks + idx * (6LL * D) + static_cast<int64_t>(gate_chunk_offset) * D;
  const __nv_bfloat16* shift = next_adaln_chunks + idx * (6LL * D) + static_cast<int64_t>(next_chunk_offset) * D;
  const __nv_bfloat16* scale = shift + D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = fmaf(__bfloat162float(gate[d]), __bfloat162float(pr[d]), __bfloat162float(hr[d]));
    hr[d] = __float2bfloat16(v);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
  const float cur_scale = fmaxf(__ldg(scale_cur), kFp8MinScale);
  const float inv_fp8_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max * 0.80f);

  float local_max = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(hr[d]) * inv_rms;
    if (next_norm_w != nullptr) v *= __bfloat162float(next_norm_w[d]);
    const float mod = fmaf(v, 1.0f + __bfloat162float(scale[d]), __bfloat162float(shift[d]));
    local_max = fmaxf(local_max, fabsf(mod));
    orow[d] = float_to_fp8_sat(mod * inv_fp8_scale);
  }

  if (amax_next != nullptr && __syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next)) {
      atomic_max_pos_float(amax_next, bmax);
    }
  }
}

__global__ void rmsnorm_adaln_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ norm_w,
                                               const __nv_bfloat16* __restrict__ adaln_chunks,
                                               const int32_t* __restrict__ combined_indices, int chunk_offset,
                                               int num_chunks_per_group, __nv_bfloat16* __restrict__ out_bf16, int D,
                                               float eps) {
  const int64_t row = blockIdx.x;
  const int vec_D = D >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(x) + row * vec_D;
  uint4* ov = reinterpret_cast<uint4*>(out_bf16) + row * vec_D;

  constexpr int kMaxReg = 4;
  uint4 x_reg[kMaxReg];
  const bool use_reg = (vec_D <= kMaxReg * static_cast<int>(blockDim.x));

  float sq = 0.0f;
  if (use_reg) {
    #pragma unroll
    for (int k = 0; k < kMaxReg; ++k) {
      const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
      if (i < vec_D) {
        uint4 pack = xv[i];
        x_reg[k] = pack;
        float2 f0, f1, f2, f3;
        unpack_uint4_bf16(pack, f0, f1, f2, f3);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
  } else {
    for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
      float2 f0, f1, f2, f3;
      unpack_uint4_bf16(xv[i], f0, f1, f2, f3);
      sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
            f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);

  const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(combined_indices[row]) : 0;
  const uint4* shift_v = reinterpret_cast<const uint4*>(adaln_chunks) +
                         (idx * static_cast<int64_t>(num_chunks_per_group) + static_cast<int64_t>(chunk_offset)) * vec_D;
  const uint4* scale_v = shift_v + vec_D;
  const uint4* nw_v = (norm_w != nullptr) ? reinterpret_cast<const uint4*>(norm_w) : nullptr;

  auto store_mod = [&](int i, uint4 pack) {
    float2 f0, f1, f2, f3;
    float2 sh0, sh1, sh2, sh3;
    float2 sc0, sc1, sc2, sc3;
    unpack_uint4_bf16(pack, f0, f1, f2, f3);
    unpack_uint4_bf16(shift_v[i], sh0, sh1, sh2, sh3);
    unpack_uint4_bf16(scale_v[i], sc0, sc1, sc2, sc3);
    f0.x *= inv_rms; f0.y *= inv_rms;
    f1.x *= inv_rms; f1.y *= inv_rms;
    f2.x *= inv_rms; f2.y *= inv_rms;
    f3.x *= inv_rms; f3.y *= inv_rms;
    if (nw_v != nullptr) {
      float2 w0, w1, w2, w3;
      unpack_uint4_bf16(nw_v[i], w0, w1, w2, w3);
      f0.x *= w0.x; f0.y *= w0.y;
      f1.x *= w1.x; f1.y *= w1.y;
      f2.x *= w2.x; f2.y *= w2.y;
      f3.x *= w3.x; f3.y *= w3.y;
    }
    ov[i] = pack_uint4_bf16(
        fmaf(f0.x, 1.0f + sc0.x, sh0.x), fmaf(f0.y, 1.0f + sc0.y, sh0.y),
        fmaf(f1.x, 1.0f + sc1.x, sh1.x), fmaf(f1.y, 1.0f + sc1.y, sh1.y),
        fmaf(f2.x, 1.0f + sc2.x, sh2.x), fmaf(f2.y, 1.0f + sc2.y, sh2.y),
        fmaf(f3.x, 1.0f + sc3.x, sh3.x), fmaf(f3.y, 1.0f + sc3.y, sh3.y));
  };

  if (use_reg) {
    #pragma unroll
    for (int k = 0; k < kMaxReg; ++k) {
      const int i = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
      if (i < vec_D) store_mod(i, x_reg[k]);
    }
  } else {
    for (int i = threadIdx.x; i < vec_D; i += blockDim.x) {
      store_mod(i, xv[i]);
    }
  }
}

__global__ void rmsnorm_adaln_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ norm_w,
                                          const __nv_bfloat16* __restrict__ adaln_chunks,
                                          const int32_t* __restrict__ combined_indices, int chunk_offset,
                                          int num_chunks_per_group, __nv_bfloat16* __restrict__ out_bf16, int D,
                                          float eps) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16* xr = x + row * D;
  __nv_bfloat16* orow = out_bf16 + row * D;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);

  const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(combined_indices[row]) : 0;
  const __nv_bfloat16* shift = adaln_chunks + idx * (static_cast<int64_t>(num_chunks_per_group) * D) +
                               static_cast<int64_t>(chunk_offset) * D;
  const __nv_bfloat16* scale = shift + D;

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]) * inv_rms;
    if (norm_w != nullptr) v *= __bfloat162float(norm_w[d]);
    float mod = v * (1.0f + __bfloat162float(scale[d])) + __bfloat162float(shift[d]);
    orow[d] = __float2bfloat16(mod);
  }
}

// ---------------------------------------------------------------------------
// Residual Adds (128-bit uint4 vectorized + fallback)
// ---------------------------------------------------------------------------
// Contiguous row-chunked gated residual add that caches gate vector in registers across
// consecutive rows sharing the same AdaLN group index (e.g. D=5376 -> vec_D=672 <= 3*256).
template <int kMaxReg>
__global__ void residual_adaln_gate_add_bf16_vec8_reg_kernel(__nv_bfloat16* __restrict__ x,
                                                             const __nv_bfloat16* __restrict__ y,
                                                             const __nv_bfloat16* __restrict__ adaln_chunks,
                                                             const int32_t* __restrict__ combined_indices,
                                                             int gate_chunk_offset, int M, int D) {
  const int vec_D = D >> 3;
  uint4* x_base = reinterpret_cast<uint4*>(x);
  const uint4* y_base = reinterpret_cast<const uint4*>(y);
  const uint4* adaln_base = reinterpret_cast<const uint4*>(adaln_chunks);

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;

  uint4 g_reg[kMaxReg];
  int64_t cached_idx = -1;

  for (int64_t row = row_begin; row < row_end; ++row) {
    const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(__ldg(combined_indices + row)) : 0;
    if (idx != cached_idx) {
      cached_idx = idx;
      const uint4* gv = adaln_base + (idx * 6LL + static_cast<int64_t>(gate_chunk_offset)) * vec_D;
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int v = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (v < vec_D) g_reg[k] = __ldg(gv + v);
      }
    }

    uint4* xv = x_base + row * vec_D;
    const uint4* yv = y_base + row * vec_D;
    #pragma unroll
    for (int k = 0; k < kMaxReg; ++k) {
      const int v = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
      if (v < vec_D) {
        float2 fx0, fx1, fx2, fx3;
        float2 fy0, fy1, fy2, fy3;
        float2 fg0, fg1, fg2, fg3;
        unpack_uint4_bf16(xv[v], fx0, fx1, fx2, fx3);
        unpack_uint4_bf16(__ldg(yv + v), fy0, fy1, fy2, fy3);
        unpack_uint4_bf16(g_reg[k], fg0, fg1, fg2, fg3);
        xv[v] = pack_uint4_bf16(
            fmaf(fg0.x, fy0.x, fx0.x), fmaf(fg0.y, fy0.y, fx0.y),
            fmaf(fg1.x, fy1.x, fx1.x), fmaf(fg1.y, fy1.y, fx1.y),
            fmaf(fg2.x, fy2.x, fx2.x), fmaf(fg2.y, fy2.y, fx2.y),
            fmaf(fg3.x, fy3.x, fx3.x), fmaf(fg3.y, fy3.y, fx3.y));
      }
    }
  }
}

__global__ void residual_adaln_gate_add_bf16_vec8_kernel(__nv_bfloat16* __restrict__ x,
                                                         const __nv_bfloat16* __restrict__ y,
                                                         const __nv_bfloat16* __restrict__ adaln_chunks,
                                                         const int32_t* __restrict__ combined_indices,
                                                         int gate_chunk_offset, int D) {
  const int64_t row = blockIdx.x;
  const int vec_D = D >> 3;
  const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(__ldg(combined_indices + row)) : 0;
  uint4* xv = reinterpret_cast<uint4*>(x) + row * vec_D;
  const uint4* yv = reinterpret_cast<const uint4*>(y) + row * vec_D;
  const uint4* gv =
      reinterpret_cast<const uint4*>(adaln_chunks) + (idx * 6LL + static_cast<int64_t>(gate_chunk_offset)) * vec_D;

  const int start_v = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int step_v = static_cast<int>(gridDim.y) * blockDim.x;
  const int step_v2 = step_v << 1;
  int v = start_v;
  for (; v + step_v < vec_D; v += step_v2) {
    const uint4 px0 = xv[v];
    const uint4 py0 = __ldg(yv + v);
    const uint4 pg0 = __ldg(gv + v);
    const uint4 px1 = xv[v + step_v];
    const uint4 py1 = __ldg(yv + v + step_v);
    const uint4 pg1 = __ldg(gv + v + step_v);

    float2 fx0, fx1, fx2, fx3;
    float2 fy0, fy1, fy2, fy3;
    float2 fg0, fg1, fg2, fg3;
    unpack_uint4_bf16(px0, fx0, fx1, fx2, fx3);
    unpack_uint4_bf16(py0, fy0, fy1, fy2, fy3);
    unpack_uint4_bf16(pg0, fg0, fg1, fg2, fg3);
    xv[v] = pack_uint4_bf16(
        fmaf(fg0.x, fy0.x, fx0.x), fmaf(fg0.y, fy0.y, fx0.y),
        fmaf(fg1.x, fy1.x, fx1.x), fmaf(fg1.y, fy1.y, fx1.y),
        fmaf(fg2.x, fy2.x, fx2.x), fmaf(fg2.y, fy2.y, fx2.y),
        fmaf(fg3.x, fy3.x, fx3.x), fmaf(fg3.y, fy3.y, fx3.y));

    unpack_uint4_bf16(px1, fx0, fx1, fx2, fx3);
    unpack_uint4_bf16(py1, fy0, fy1, fy2, fy3);
    unpack_uint4_bf16(pg1, fg0, fg1, fg2, fg3);
    xv[v + step_v] = pack_uint4_bf16(
        fmaf(fg0.x, fy0.x, fx0.x), fmaf(fg0.y, fy0.y, fx0.y),
        fmaf(fg1.x, fy1.x, fx1.x), fmaf(fg1.y, fy1.y, fx1.y),
        fmaf(fg2.x, fy2.x, fx2.x), fmaf(fg2.y, fy2.y, fx2.y),
        fmaf(fg3.x, fy3.x, fx3.x), fmaf(fg3.y, fy3.y, fx3.y));
  }
  if (v < vec_D) {
    float2 fx0, fx1, fx2, fx3;
    float2 fy0, fy1, fy2, fy3;
    float2 fg0, fg1, fg2, fg3;
    unpack_uint4_bf16(xv[v], fx0, fx1, fx2, fx3);
    unpack_uint4_bf16(__ldg(yv + v), fy0, fy1, fy2, fy3);
    unpack_uint4_bf16(__ldg(gv + v), fg0, fg1, fg2, fg3);
    xv[v] = pack_uint4_bf16(
        fmaf(fg0.x, fy0.x, fx0.x), fmaf(fg0.y, fy0.y, fx0.y),
        fmaf(fg1.x, fy1.x, fx1.x), fmaf(fg1.y, fy1.y, fx1.y),
        fmaf(fg2.x, fy2.x, fx2.x), fmaf(fg2.y, fy2.y, fx2.y),
        fmaf(fg3.x, fy3.x, fx3.x), fmaf(fg3.y, fy3.y, fx3.y));
  }
}

__global__ void residual_adaln_gate_add_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                                    const __nv_bfloat16* __restrict__ y,
                                                    const __nv_bfloat16* __restrict__ adaln_chunks,
                                                    const int32_t* __restrict__ combined_indices,
                                                    int gate_chunk_offset, int M, int D) {
  const int64_t total = static_cast<int64_t>(M) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / D;
    const int d = static_cast<int>(i - row * D);
    const int64_t idx = (combined_indices != nullptr) ? static_cast<int64_t>(combined_indices[row]) : 0;
    const __nv_bfloat16* gate = adaln_chunks + idx * (6LL * D) + static_cast<int64_t>(gate_chunk_offset) * D;
    const float res = __bfloat162float(x[i]) + __bfloat162float(gate[d]) * __bfloat162float(y[i]);
    x[i] = __float2bfloat16(res);
  }
}

__global__ void residual_add_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                         int64_t numel) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  const bool aligned8 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0);
  if (aligned8) {
    const int64_t vec_n = numel >> 3;
    uint4* xv = reinterpret_cast<uint4*>(x);
    const uint4* yv = reinterpret_cast<const uint4*>(y);
    for (int64_t i = tid; i < vec_n; i += stride) {
      float2 fx0, fx1, fx2, fx3;
      float2 fy0, fy1, fy2, fy3;
      unpack_uint4_bf16(xv[i], fx0, fx1, fx2, fx3);
      unpack_uint4_bf16(yv[i], fy0, fy1, fy2, fy3);
      xv[i] = pack_uint4_bf16(
          fx0.x + fy0.x, fx0.y + fy0.y,
          fx1.x + fy1.x, fx1.y + fy1.y,
          fx2.x + fy2.x, fx2.y + fy2.y,
          fx3.x + fy3.x, fx3.y + fy3.y);
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(y[i]));
    }
    return;
  }

  const bool aligned2 = ((reinterpret_cast<std::uintptr_t>(x) & 3u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(y) & 3u) == 0);
  if (aligned2) {
    const int64_t vec_n = numel >> 1;
    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(x);
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(y);
    for (int64_t i = tid; i < vec_n; i += stride) {
      float2 fx = __bfloat1622float2(x2[i]);
      float2 fy = __bfloat1622float2(y2[i]);
      x2[i] = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
    }
    if ((numel & 1LL) && tid == 0) {
      x[numel - 1] = __float2bfloat16(__bfloat162float(x[numel - 1]) + __bfloat162float(y[numel - 1]));
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(y[i]));
    }
  }
}

// ---------------------------------------------------------------------------
// QKV Split + Per-Head QK-RMSNorm + GPT-NeoX Partial RoPE
// ---------------------------------------------------------------------------
// Vectorized warp kernel (4 BF16/lane = 64-bit uint2 coalesced I/O, zero shared memory via warp shuffle)
// for D <= 128, D % 4 == 0, rot_dim % 8 == 0.
__global__ void qkv_split_qknorm_rope_vec4_kernel(const __nv_bfloat16* __restrict__ qkv,
                                                  const __nv_bfloat16* __restrict__ q_norm_w,
                                                  const __nv_bfloat16* __restrict__ k_norm_w,
                                                  const __nv_bfloat16* __restrict__ rope_table, int rot_dim,
                                                  __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
                                                  __nv_bfloat16* __restrict__ v_out, int M, int H, int D, float eps,
                                                  bool head_interleaved_qkv) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
  const int64_t total_pairs = static_cast<int64_t>(M) * H;
  if (pair_idx >= total_pairs) return;

  const int64_t m = pair_idx / H;
  const int64_t h = pair_idx - m * H;
  const int64_t HD = static_cast<int64_t>(H) * D;
  const __nv_bfloat16* qkv_m = qkv + m * (3LL * HD);

  const __nv_bfloat16* q_in = head_interleaved_qkv ? (qkv_m + (h * 3LL + 0LL) * D) : (qkv_m + h * D);
  const __nv_bfloat16* k_in = head_interleaved_qkv ? (qkv_m + (h * 3LL + 1LL) * D) : (qkv_m + HD + h * D);
  const __nv_bfloat16* v_in = head_interleaved_qkv ? (qkv_m + (h * 3LL + 2LL) * D) : (qkv_m + 2LL * HD + h * D);

  const uint2* q_in_v = reinterpret_cast<const uint2*>(q_in);
  const uint2* k_in_v = reinterpret_cast<const uint2*>(k_in);
  const uint2* v_in_v = reinterpret_cast<const uint2*>(v_in);
  uint2* q_dst_v = reinterpret_cast<uint2*>(q_out + pair_idx * D);
  uint2* k_dst_v = reinterpret_cast<uint2*>(k_out + pair_idx * D);
  uint2* v_dst_v = reinterpret_cast<uint2*>(v_out + pair_idx * D);

  const int vec4_D = D >> 2;
  const bool active = (lane < vec4_D);

  float2 qf0 = make_float2(0.0f, 0.0f), qf1 = make_float2(0.0f, 0.0f);
  float2 kf0 = make_float2(0.0f, 0.0f), kf1 = make_float2(0.0f, 0.0f);
  float sq_q = 0.0f;
  float sq_k = 0.0f;
  if (active) {
    unpack_uint2_bf16(__ldg(q_in_v + lane), qf0, qf1);
    unpack_uint2_bf16(__ldg(k_in_v + lane), kf0, kf1);
    v_dst_v[lane] = __ldg(v_in_v + lane);
    sq_q = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
    sq_k = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
  }

  sq_q = warp_reduce_sum(sq_q);
  sq_k = warp_reduce_sum(sq_k);
  const float inv_rms_q = (eps >= 0.0f) ? rsqrtf(sq_q / static_cast<float>(D) + eps) : 1.0f;
  const float inv_rms_k = (eps >= 0.0f) ? rsqrtf(sq_k / static_cast<float>(D) + eps) : 1.0f;

  if (active) {
    if (q_norm_w != nullptr) {
      float2 qw0, qw1;
      unpack_uint2_bf16(__ldg(reinterpret_cast<const uint2*>(q_norm_w) + lane), qw0, qw1);
      qf0.x *= inv_rms_q * qw0.x;
      qf0.y *= inv_rms_q * qw0.y;
      qf1.x *= inv_rms_q * qw1.x;
      qf1.y *= inv_rms_q * qw1.y;
    } else {
      qf0.x *= inv_rms_q;
      qf0.y *= inv_rms_q;
      qf1.x *= inv_rms_q;
      qf1.y *= inv_rms_q;
    }
    if (k_norm_w != nullptr) {
      float2 kw0, kw1;
      unpack_uint2_bf16(__ldg(reinterpret_cast<const uint2*>(k_norm_w) + lane), kw0, kw1);
      kf0.x *= inv_rms_k * kw0.x;
      kf0.y *= inv_rms_k * kw0.y;
      kf1.x *= inv_rms_k * kw1.x;
      kf1.y *= inv_rms_k * kw1.y;
    } else {
      kf0.x *= inv_rms_k;
      kf0.y *= inv_rms_k;
      kf1.x *= inv_rms_k;
      kf1.y *= inv_rms_k;
    }
  }

  if (rope_table == nullptr || rot_dim <= 0) {
    if (active) {
      q_dst_v[lane] = pack_uint2_bf16(qf0.x, qf0.y, qf1.x, qf1.y);
      k_dst_v[lane] = pack_uint2_bf16(kf0.x, kf0.y, kf1.x, kf1.y);
    }
    return;
  }

  const int half_v = rot_dim >> 3;
  const int rot_v = rot_dim >> 2;
  const int partner = (lane < half_v) ? (lane + half_v) : ((lane < rot_v) ? (lane - half_v) : lane);

  const float qp0 = __shfl_sync(0xffffffffu, qf0.x, partner);
  const float qp1 = __shfl_sync(0xffffffffu, qf0.y, partner);
  const float qp2 = __shfl_sync(0xffffffffu, qf1.x, partner);
  const float qp3 = __shfl_sync(0xffffffffu, qf1.y, partner);
  const float kp0 = __shfl_sync(0xffffffffu, kf0.x, partner);
  const float kp1 = __shfl_sync(0xffffffffu, kf0.y, partner);
  const float kp2 = __shfl_sync(0xffffffffu, kf1.x, partner);
  const float kp3 = __shfl_sync(0xffffffffu, kf1.y, partner);

  if (!active) return;

  const uint2* rope_v = reinterpret_cast<const uint2*>(rope_table + m * rot_dim);

  if (lane < half_v) {
    float2 c0, c1, s0, s1;
    unpack_uint2_bf16(__ldg(rope_v + lane), c0, c1);
    unpack_uint2_bf16(__ldg(rope_v + lane + half_v), s0, s1);
    q_dst_v[lane] = pack_uint2_bf16(
        qf0.x * c0.x - qp0 * s0.x, qf0.y * c0.y - qp1 * s0.y,
        qf1.x * c1.x - qp2 * s1.x, qf1.y * c1.y - qp3 * s1.y);
    k_dst_v[lane] = pack_uint2_bf16(
        kf0.x * c0.x - kp0 * s0.x, kf0.y * c0.y - kp1 * s0.y,
        kf1.x * c1.x - kp2 * s1.x, kf1.y * c1.y - kp3 * s1.y);
  } else if (lane < rot_v) {
    const int p = lane - half_v;
    float2 c0, c1, s0, s1;
    unpack_uint2_bf16(__ldg(rope_v + p), c0, c1);
    unpack_uint2_bf16(__ldg(rope_v + lane), s0, s1);
    q_dst_v[lane] = pack_uint2_bf16(
        qf0.x * c0.x + qp0 * s0.x, qf0.y * c0.y + qp1 * s0.y,
        qf1.x * c1.x + qp2 * s1.x, qf1.y * c1.y + qp3 * s1.y);
    k_dst_v[lane] = pack_uint2_bf16(
        kf0.x * c0.x + kp0 * s0.x, kf0.y * c0.y + kp1 * s0.y,
        kf1.x * c1.x + kp2 * s1.x, kf1.y * c1.y + kp3 * s1.y);
  } else {
    q_dst_v[lane] = pack_uint2_bf16(qf0.x, qf0.y, qf1.x, qf1.y);
    k_dst_v[lane] = pack_uint2_bf16(kf0.x, kf0.y, kf1.x, kf1.y);
  }
}

// 1 warp per (m, h) head; dynamic shared memory = warps_per_block * 2 * D floats.
__global__ void qkv_split_qknorm_rope_warp_kernel(const __nv_bfloat16* __restrict__ qkv,
                                                  const __nv_bfloat16* __restrict__ q_norm_w,
                                                  const __nv_bfloat16* __restrict__ k_norm_w,
                                                  const __nv_bfloat16* __restrict__ rope_table, int rot_dim,
                                                  __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
                                                  __nv_bfloat16* __restrict__ v_out, int M, int H, int D, float eps,
                                                  bool head_interleaved_qkv) {
  extern __shared__ float smem[];
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
  const int64_t total_pairs = static_cast<int64_t>(M) * H;
  if (pair_idx >= total_pairs) return;

  const int64_t m = pair_idx / H;
  const int64_t h = pair_idx - m * H;
  const int64_t HD = static_cast<int64_t>(H) * D;
  const __nv_bfloat16* qkv_m = qkv + m * (3LL * HD);

  const __nv_bfloat16* q_in = head_interleaved_qkv ? (qkv_m + (h * 3LL + 0LL) * D) : (qkv_m + h * D);
  const __nv_bfloat16* k_in = head_interleaved_qkv ? (qkv_m + (h * 3LL + 1LL) * D) : (qkv_m + HD + h * D);
  const __nv_bfloat16* v_in = head_interleaved_qkv ? (qkv_m + (h * 3LL + 2LL) * D) : (qkv_m + 2LL * HD + h * D);

  __nv_bfloat16* q_dst = q_out + pair_idx * D;
  __nv_bfloat16* k_dst = k_out + pair_idx * D;
  __nv_bfloat16* v_dst = v_out + pair_idx * D;

  float* q_sm = smem + static_cast<std::size_t>(warp_in_block) * (2 * D);
  float* k_sm = q_sm + D;

  float sq_q = 0.0f;
  float sq_k = 0.0f;
  for (int d = lane; d < D; d += 32) {
    float qv = __bfloat162float(q_in[d]);
    float kv = __bfloat162float(k_in[d]);
    v_dst[d] = v_in[d];
    q_sm[d] = qv;
    k_sm[d] = kv;
    sq_q += qv * qv;
    sq_k += kv * kv;
  }

  sq_q = warp_reduce_sum(sq_q);
  sq_k = warp_reduce_sum(sq_k);
  const float inv_rms_q = (eps >= 0.0f) ? rsqrtf(sq_q / static_cast<float>(D) + eps) : 1.0f;
  const float inv_rms_k = (eps >= 0.0f) ? rsqrtf(sq_k / static_cast<float>(D) + eps) : 1.0f;

  for (int d = lane; d < D; d += 32) {
    float qw = (q_norm_w != nullptr) ? __bfloat162float(q_norm_w[d]) : 1.0f;
    float kw = (k_norm_w != nullptr) ? __bfloat162float(k_norm_w[d]) : 1.0f;
    q_sm[d] *= inv_rms_q * qw;
    k_sm[d] *= inv_rms_k * kw;
  }
  __syncwarp();

  if (rope_table != nullptr && rot_dim > 0) {
    const int half = rot_dim >> 1;
    const __nv_bfloat16* rope_row = rope_table + m * rot_dim;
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

// ---------------------------------------------------------------------------
// SwiGLU (FP8 & BF16, 128-bit uint4 loads + 64-bit uint2 FP8 / 128-bit uint4 BF16 stores)
// ---------------------------------------------------------------------------
__global__ void swiglu_amax_vec8_kernel(const __nv_bfloat16* __restrict__ gate_up, float* __restrict__ out_scale,
                                        int M, int D) {
  const int vec_D = D >> 3;
  const uint4* base_v = reinterpret_cast<const uint4*>(gate_up);
  const int start_v = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int step_v = static_cast<int>(gridDim.y) * blockDim.x;
  const int step_v2 = step_v << 1;

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;

  float local_max0 = 0.0f;
  float local_max1 = 0.0f;
  for (int64_t row = row_begin; row < row_end; ++row) {
    const uint4* gate_v = base_v + row * (2LL * vec_D);
    const uint4* up_v = gate_v + vec_D;
    int v = start_v;
    for (; v + step_v < vec_D; v += step_v2) {
      const uint4 gp0 = __ldg(gate_v + v);
      const uint4 up0 = __ldg(up_v + v);
      const uint4 gp1 = __ldg(gate_v + v + step_v);
      const uint4 up1 = __ldg(up_v + v + step_v);

      float2 g0, g1, g2, g3;
      float2 u0, u1, u2, u3;
      unpack_uint4_bf16(gp0, g0, g1, g2, g3);
      unpack_uint4_bf16(up0, u0, u1, u2, u3);
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g0.x) * u0.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g0.y) * u0.y));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g1.x) * u1.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g1.y) * u1.y));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g2.x) * u2.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g2.y) * u2.y));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g3.x) * u3.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g3.y) * u3.y));

      unpack_uint4_bf16(gp1, g0, g1, g2, g3);
      unpack_uint4_bf16(up1, u0, u1, u2, u3);
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g0.x) * u0.x));
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g0.y) * u0.y));
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g1.x) * u1.x));
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g1.y) * u1.y));
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g2.x) * u2.x));
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g2.y) * u2.y));
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g3.x) * u3.x));
      local_max1 = fmaxf(local_max1, fabsf(silu_fast(g3.y) * u3.y));
    }
    if (v < vec_D) {
      float2 g0, g1, g2, g3;
      float2 u0, u1, u2, u3;
      unpack_uint4_bf16(__ldg(gate_v + v), g0, g1, g2, g3);
      unpack_uint4_bf16(__ldg(up_v + v), u0, u1, u2, u3);
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g0.x) * u0.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g0.y) * u0.y));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g1.x) * u1.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g1.y) * u1.y));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g2.x) * u2.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g2.y) * u2.y));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g3.x) * u3.x));
      local_max0 = fmaxf(local_max0, fabsf(silu_fast(g3.y) * u3.y));
    }
  }
  float bmax = block_reduce_max(fmaxf(local_max0, local_max1));
  if (threadIdx.x == 0) {
    float fp8_scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    atomic_max_pos_float(out_scale, fp8_scale);
  }
}

__global__ void swiglu_amax_kernel(const __nv_bfloat16* __restrict__ gate_up, float* __restrict__ out_scale, int M,
                                   int D) {
  const int64_t total = static_cast<int64_t>(M) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  float local_max = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / D;
    const int d = static_cast<int>(i - row * D);
    const int64_t base = row * (2LL * D);
    const float g = __bfloat162float(__ldg(gate_up + base + d));
    const float u = __bfloat162float(__ldg(gate_up + base + D + d));
    const float y = silu_fast(g) * u;
    local_max = fmaxf(local_max, fabsf(y));
  }
  float bmax = block_reduce_max(local_max);
  if (threadIdx.x == 0) {
    float fp8_scale = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
    atomic_max_pos_float(out_scale, fp8_scale);
  }
}

__global__ void swiglu_quant_fp8_vec8_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                             __nv_fp8_e4m3* __restrict__ out_fp8,
                                             const float* __restrict__ scale_ptr, int M, int D) {
  const float inv_scale = 1.0f / fmaxf(__ldg(scale_ptr), kFp8MinScale);
  const int vec_D = D >> 3;
  const uint4* base_v = reinterpret_cast<const uint4*>(gate_up);
  uint2* out_base_v = reinterpret_cast<uint2*>(out_fp8);

  const int start_v = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int step_v = static_cast<int>(gridDim.y) * blockDim.x;
  const int step_v2 = step_v << 1;

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;

  for (int64_t row = row_begin; row < row_end; ++row) {
    const uint4* gate_v = base_v + row * (2LL * vec_D);
    const uint4* up_v = gate_v + vec_D;
    uint2* out_v = out_base_v + row * vec_D;
    int v = start_v;
    for (; v + step_v < vec_D; v += step_v2) {
      const uint4 gp0 = __ldg(gate_v + v);
      const uint4 up0 = __ldg(up_v + v);
      const uint4 gp1 = __ldg(gate_v + v + step_v);
      const uint4 up1 = __ldg(up_v + v + step_v);

      float2 g0, g1, g2, g3;
      float2 u0, u1, u2, u3;
      unpack_uint4_bf16(gp0, g0, g1, g2, g3);
      unpack_uint4_bf16(up0, u0, u1, u2, u3);
      out_v[v] = pack_uint2_fp8_sat(
          silu_fast(g0.x) * u0.x, silu_fast(g0.y) * u0.y,
          silu_fast(g1.x) * u1.x, silu_fast(g1.y) * u1.y,
          silu_fast(g2.x) * u2.x, silu_fast(g2.y) * u2.y,
          silu_fast(g3.x) * u3.x, silu_fast(g3.y) * u3.y,
          inv_scale);

      unpack_uint4_bf16(gp1, g0, g1, g2, g3);
      unpack_uint4_bf16(up1, u0, u1, u2, u3);
      out_v[v + step_v] = pack_uint2_fp8_sat(
          silu_fast(g0.x) * u0.x, silu_fast(g0.y) * u0.y,
          silu_fast(g1.x) * u1.x, silu_fast(g1.y) * u1.y,
          silu_fast(g2.x) * u2.x, silu_fast(g2.y) * u2.y,
          silu_fast(g3.x) * u3.x, silu_fast(g3.y) * u3.y,
          inv_scale);
    }
    if (v < vec_D) {
      float2 g0, g1, g2, g3;
      float2 u0, u1, u2, u3;
      unpack_uint4_bf16(__ldg(gate_v + v), g0, g1, g2, g3);
      unpack_uint4_bf16(__ldg(up_v + v), u0, u1, u2, u3);
      out_v[v] = pack_uint2_fp8_sat(
          silu_fast(g0.x) * u0.x, silu_fast(g0.y) * u0.y,
          silu_fast(g1.x) * u1.x, silu_fast(g1.y) * u1.y,
          silu_fast(g2.x) * u2.x, silu_fast(g2.y) * u2.y,
          silu_fast(g3.x) * u3.x, silu_fast(g3.y) * u3.y,
          inv_scale);
    }
  }
}

__global__ void swiglu_quant_fp8_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_fp8_e4m3* __restrict__ out_fp8,
                                        const float* __restrict__ scale_ptr, int M, int D) {
  const float inv_scale = 1.0f / fmaxf(__ldg(scale_ptr), kFp8MinScale);
  const int64_t total = static_cast<int64_t>(M) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / D;
    const int d = static_cast<int>(i - row * D);
    const int64_t base = row * (2LL * D);
    const float g = __bfloat162float(__ldg(gate_up + base + d));
    const float u = __bfloat162float(__ldg(gate_up + base + D + d));
    const float y = silu_fast(g) * u;
    out_fp8[i] = float_to_fp8_sat(y * inv_scale);
  }
}

__global__ __launch_bounds__(256) void swiglu_to_fp8_delayed_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up, __nv_fp8_e4m3* __restrict__ out_fp8,
    const float* __restrict__ scale_cur, float* __restrict__ amax_next, int M, int D) {
  const float cur_scale = fmaxf(__ldg(scale_cur), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max * 0.80f);
  const int vec_D = D >> 3;
  const uint4* base_v = reinterpret_cast<const uint4*>(gate_up);
  uint2* out_base_v = reinterpret_cast<uint2*>(out_fp8);

  const int start_v = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int step_v = static_cast<int>(gridDim.y) * blockDim.x;
  const int step_v2 = step_v << 1;

  const int64_t row_begin = (static_cast<int64_t>(M) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(M) * (blockIdx.x + 1)) / gridDim.x;

  float local_max = 0.0f;
  for (int64_t row = row_begin; row < row_end; ++row) {
    const uint4* gate_v = base_v + row * (2LL * vec_D);
    const uint4* up_v = gate_v + vec_D;
    uint2* out_v = out_base_v + row * vec_D;
    int v = start_v;
    for (; v + step_v < vec_D; v += step_v2) {
      const uint4 gp0 = __ldg(gate_v + v);
      const uint4 up0 = __ldg(up_v + v);
      const uint4 gp1 = __ldg(gate_v + v + step_v);
      const uint4 up1 = __ldg(up_v + v + step_v);

      float2 g0, g1, g2, g3;
      float2 u0, u1, u2, u3;
      unpack_uint4_bf16(gp0, g0, g1, g2, g3);
      unpack_uint4_bf16(up0, u0, u1, u2, u3);
      const float a0 = silu_fast(g0.x) * u0.x;
      const float a1 = silu_fast(g0.y) * u0.y;
      const float a2 = silu_fast(g1.x) * u1.x;
      const float a3 = silu_fast(g1.y) * u1.y;
      const float a4 = silu_fast(g2.x) * u2.x;
      const float a5 = silu_fast(g2.y) * u2.y;
      const float a6 = silu_fast(g3.x) * u3.x;
      const float a7 = silu_fast(g3.y) * u3.y;
      local_max = fmaxf(local_max, fabsf(a0));
      local_max = fmaxf(local_max, fabsf(a1));
      local_max = fmaxf(local_max, fabsf(a2));
      local_max = fmaxf(local_max, fabsf(a3));
      local_max = fmaxf(local_max, fabsf(a4));
      local_max = fmaxf(local_max, fabsf(a5));
      local_max = fmaxf(local_max, fabsf(a6));
      local_max = fmaxf(local_max, fabsf(a7));
      out_v[v] = pack_uint2_fp8_sat(a0, a1, a2, a3, a4, a5, a6, a7, inv_scale);

      unpack_uint4_bf16(gp1, g0, g1, g2, g3);
      unpack_uint4_bf16(up1, u0, u1, u2, u3);
      const float b0 = silu_fast(g0.x) * u0.x;
      const float b1 = silu_fast(g0.y) * u0.y;
      const float b2 = silu_fast(g1.x) * u1.x;
      const float b3 = silu_fast(g1.y) * u1.y;
      const float b4 = silu_fast(g2.x) * u2.x;
      const float b5 = silu_fast(g2.y) * u2.y;
      const float b6 = silu_fast(g3.x) * u3.x;
      const float b7 = silu_fast(g3.y) * u3.y;
      local_max = fmaxf(local_max, fabsf(b0));
      local_max = fmaxf(local_max, fabsf(b1));
      local_max = fmaxf(local_max, fabsf(b2));
      local_max = fmaxf(local_max, fabsf(b3));
      local_max = fmaxf(local_max, fabsf(b4));
      local_max = fmaxf(local_max, fabsf(b5));
      local_max = fmaxf(local_max, fabsf(b6));
      local_max = fmaxf(local_max, fabsf(b7));
      out_v[v + step_v] = pack_uint2_fp8_sat(b0, b1, b2, b3, b4, b5, b6, b7, inv_scale);
    }
    if (v < vec_D) {
      float2 g0, g1, g2, g3;
      float2 u0, u1, u2, u3;
      unpack_uint4_bf16(__ldg(gate_v + v), g0, g1, g2, g3);
      unpack_uint4_bf16(__ldg(up_v + v), u0, u1, u2, u3);
      const float a0 = silu_fast(g0.x) * u0.x;
      const float a1 = silu_fast(g0.y) * u0.y;
      const float a2 = silu_fast(g1.x) * u1.x;
      const float a3 = silu_fast(g1.y) * u1.y;
      const float a4 = silu_fast(g2.x) * u2.x;
      const float a5 = silu_fast(g2.y) * u2.y;
      const float a6 = silu_fast(g3.x) * u3.x;
      const float a7 = silu_fast(g3.y) * u3.y;
      local_max = fmaxf(local_max, fabsf(a0));
      local_max = fmaxf(local_max, fabsf(a1));
      local_max = fmaxf(local_max, fabsf(a2));
      local_max = fmaxf(local_max, fabsf(a3));
      local_max = fmaxf(local_max, fabsf(a4));
      local_max = fmaxf(local_max, fabsf(a5));
      local_max = fmaxf(local_max, fabsf(a6));
      local_max = fmaxf(local_max, fabsf(a7));
      out_v[v] = pack_uint2_fp8_sat(a0, a1, a2, a3, a4, a5, a6, a7, inv_scale);
    }
  }

  if (amax_next != nullptr && __syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next)) {
      atomic_max_pos_float(amax_next, bmax);
    }
  }
}

__global__ void swiglu_to_fp8_delayed_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                             __nv_fp8_e4m3* __restrict__ out_fp8, const float* __restrict__ scale_cur,
                                             float* __restrict__ amax_next, int M, int D) {
  const float cur_scale = fmaxf(__ldg(scale_cur), kFp8MinScale);
  const float inv_scale = 1.0f / cur_scale;
  const float amax_thresh = cur_scale * (kFp8E4M3Max * 0.80f);
  const int64_t total = static_cast<int64_t>(M) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  float local_max = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / D;
    const int d = static_cast<int>(i - row * D);
    const int64_t base = row * (2LL * D);
    const float g = __bfloat162float(__ldg(gate_up + base + d));
    const float u = __bfloat162float(__ldg(gate_up + base + D + d));
    const float y = silu_fast(g) * u;
    local_max = fmaxf(local_max, fabsf(y));
    out_fp8[i] = float_to_fp8_sat(y * inv_scale);
  }
  if (amax_next != nullptr && __syncthreads_or(local_max > amax_thresh)) {
    const float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && bmax > __ldcg(amax_next)) {
      atomic_max_pos_float(amax_next, bmax);
    }
  }
}

__global__ void seed_delayed_fp8_scale_kernel(const float* __restrict__ exact_scale, float* __restrict__ scale_cur,
                                              float headroom) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const float s = fmaxf((*exact_scale) * headroom, kFp8MinScale);
    const float prev = *scale_cur;
    *scale_cur = (prev > s) ? prev : s;
  }
}

__global__ void init_or_update_delayed_fp8_scales_kernel(float* __restrict__ scale_cur, float* __restrict__ amax_next,
                                                         int count, float headroom) {
  const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  const float scale_factor = headroom * kFp8InvMax;
  for (int i = tid; i < count; i += stride) {
    const float cur = scale_cur[i];
    const float amax = amax_next[i];
    if (amax > 0.0f || cur <= 0.0f) {
      const float candidate = fmaxf(amax * scale_factor, kFp8MinScale);
      scale_cur[i] = (cur > 0.0f) ? fmaxf(cur, candidate) : candidate;
    }
    if (amax != 0.0f) {
      amax_next[i] = 0.0f;
    }
  }
}

__global__ void swiglu_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out,
                                        int D) {
  const int64_t row = blockIdx.x;
  const int vec_D = D >> 3;
  const uint4* gate_v = reinterpret_cast<const uint4*>(gate_up) + row * (2LL * vec_D);
  const uint4* up_v = gate_v + vec_D;
  uint4* out_v = reinterpret_cast<uint4*>(out) + row * vec_D;

  const int start_v = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int step_v = static_cast<int>(gridDim.y) * blockDim.x;
  for (int v = start_v; v < vec_D; v += step_v) {
    float2 g0, g1, g2, g3;
    float2 u0, u1, u2, u3;
    unpack_uint4_bf16(__ldg(gate_v + v), g0, g1, g2, g3);
    unpack_uint4_bf16(__ldg(up_v + v), u0, u1, u2, u3);
    out_v[v] = pack_uint4_bf16(
        silu_fast(g0.x) * u0.x, silu_fast(g0.y) * u0.y,
        silu_fast(g1.x) * u1.x, silu_fast(g1.y) * u1.y,
        silu_fast(g2.x) * u2.x, silu_fast(g2.y) * u2.y,
        silu_fast(g3.x) * u3.x, silu_fast(g3.y) * u3.y);
  }
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out, int M,
                                   int D) {
  const int64_t total = static_cast<int64_t>(M) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / D;
    const int d = static_cast<int>(i - row * D);
    const int64_t base = row * (2LL * D);
    const float g = __bfloat162float(__ldg(gate_up + base + d));
    const float u = __bfloat162float(__ldg(gate_up + base + D + d));
    out[i] = __float2bfloat16(silu_fast(g) * u);
  }
}

// ---------------------------------------------------------------------------
// Elementwise SiLU, Cast, Scatter, Gather, Euler Flow Step, LayerNorm
// ---------------------------------------------------------------------------
__global__ void silu_f32_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
    out[i] = silu_scalar(x[i]);
  }
}

__global__ void silu_f32_to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ out, int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
    out[i] = __float2bfloat16(silu_scalar(x[i]));
  }
}

__global__ void cast_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
    out[i] = __bfloat162float(x[i]);
  }
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ out, int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
    out[i] = __float2bfloat16(x[i]);
  }
}

__global__ void scatter_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ pos,
                                         __nv_bfloat16* __restrict__ dst, int D) {
  const int64_t i = blockIdx.x;
  const int32_t p = pos[i];
  if (p < 0) return;
  const __nv_bfloat16* srow = src + i * D;
  __nv_bfloat16* drow = dst + static_cast<int64_t>(p) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    drow[d] = srow[d];
  }
}

__global__ void cast_f32_to_bf16_scatter_rows_vec8_kernel(const float* __restrict__ src, const int32_t* __restrict__ pos,
                                                          __nv_bfloat16* __restrict__ dst, int num_rows, int D) {
  const int vec_D = D >> 3;
  const float4* src4 = reinterpret_cast<const float4*>(src);
  uint4* dst8 = reinterpret_cast<uint4*>(dst);
  for (int64_t i = blockIdx.x; i < num_rows; i += gridDim.x) {
    const int32_t p = __ldg(pos + i);
    if (p < 0) continue;
    const float4* srow = src4 + i * (2LL * vec_D);
    uint4* drow = dst8 + static_cast<int64_t>(p) * vec_D;
    for (int v = threadIdx.x; v < vec_D; v += blockDim.x) {
      const float4 a = __ldg(srow + 2 * v);
      const float4 b = __ldg(srow + 2 * v + 1);
      drow[v] = pack_uint4_bf16(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    }
  }
}

__global__ void cast_f32_to_bf16_scatter_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ pos,
                                                     __nv_bfloat16* __restrict__ dst, int D) {
  const int64_t i = blockIdx.x;
  const int32_t p = pos[i];
  if (p < 0) return;
  const float* srow = src + i * D;
  __nv_bfloat16* drow = dst + static_cast<int64_t>(p) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    drow[d] = __float2bfloat16(srow[d]);
  }
}

template <int kMaxReg>
__global__ void rmsnorm_adaln_gather_f32_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ adaln_chunks, const int32_t* __restrict__ inverse_indices,
    const int32_t* __restrict__ pos, float* __restrict__ out_f32, int num_rows, int D, float eps) {
  __shared__ float smem_sum[2][32];
  const int vec_D = D >> 3;
  const uint4* x_base = reinterpret_cast<const uint4*>(x);
  const uint4* adaln_base = reinterpret_cast<const uint4*>(adaln_chunks);
  const uint4* nw_v = (norm_w != nullptr) ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
  float4* o_base = reinterpret_cast<float4*>(out_f32);

  const int64_t row_begin = (static_cast<int64_t>(num_rows) * blockIdx.x) / gridDim.x;
  const int64_t row_end = (static_cast<int64_t>(num_rows) * (blockIdx.x + 1)) / gridDim.x;
  const bool use_reg = (vec_D <= kMaxReg * static_cast<int>(blockDim.x));
  const float inv_D = 1.0f / static_cast<float>(D);

  uint4 x_reg[kMaxReg];
  int iter = 0;

  for (int64_t i = row_begin; i < row_end; ++i, ++iter) {
    const int32_t src_row = __ldg(pos + i);
    float4* ov = o_base + i * (2LL * vec_D);
    if (src_row < 0) {
      for (int v = threadIdx.x; v < 2 * vec_D; v += blockDim.x) {
        ov[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      continue;
    }
    const uint4* xv = x_base + static_cast<int64_t>(src_row) * vec_D;

    float sq = 0.0f;
    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int v = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (v < vec_D) {
          const uint4 pack = __ldg(xv + v);
          x_reg[k] = pack;
          float2 f0, f1, f2, f3;
          unpack_uint4_bf16(pack, f0, f1, f2, f3);
          sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        }
      }
    } else {
      for (int v = threadIdx.x; v < vec_D; v += blockDim.x) {
        float2 f0, f1, f2, f3;
        unpack_uint4_bf16(__ldg(xv + v), f0, f1, f2, f3);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const float inv_rms = rsqrtf(block_reduce_sum_db(sq, smem_sum, iter & 1) * inv_D + eps);

    const int64_t idx = (inverse_indices != nullptr) ? static_cast<int64_t>(__ldg(inverse_indices + src_row)) : 0;
    const uint4* shift_v = adaln_base + (idx * 2LL) * vec_D;
    const uint4* scale_v = shift_v + vec_D;

    auto emit_vec = [&](int v, uint4 pack) {
      float2 f0, f1, f2, f3;
      float2 sh0, sh1, sh2, sh3;
      float2 sc0, sc1, sc2, sc3;
      unpack_uint4_bf16(pack, f0, f1, f2, f3);
      unpack_uint4_bf16(__ldg(shift_v + v), sh0, sh1, sh2, sh3);
      unpack_uint4_bf16(__ldg(scale_v + v), sc0, sc1, sc2, sc3);
      f0.x *= inv_rms; f0.y *= inv_rms;
      f1.x *= inv_rms; f1.y *= inv_rms;
      f2.x *= inv_rms; f2.y *= inv_rms;
      f3.x *= inv_rms; f3.y *= inv_rms;
      if (nw_v != nullptr) {
        float2 w0, w1, w2, w3;
        unpack_uint4_bf16(__ldg(nw_v + v), w0, w1, w2, w3);
        f0.x *= w0.x; f0.y *= w0.y;
        f1.x *= w1.x; f1.y *= w1.y;
        f2.x *= w2.x; f2.y *= w2.y;
        f3.x *= w3.x; f3.y *= w3.y;
      }
      // Bit-exact BF16 rounding match with PyTorch / baseline rmsnorm_adaln_modulate_bf16 + cast_bf16_to_f32.
      const uint4 mod_bf16 = pack_uint4_bf16(
          fmaf(f0.x, 1.0f + sc0.x, sh0.x), fmaf(f0.y, 1.0f + sc0.y, sh0.y),
          fmaf(f1.x, 1.0f + sc1.x, sh1.x), fmaf(f1.y, 1.0f + sc1.y, sh1.y),
          fmaf(f2.x, 1.0f + sc2.x, sh2.x), fmaf(f2.y, 1.0f + sc2.y, sh2.y),
          fmaf(f3.x, 1.0f + sc3.x, sh3.x), fmaf(f3.y, 1.0f + sc3.y, sh3.y));
      float2 o0, o1, o2, o3;
      unpack_uint4_bf16(mod_bf16, o0, o1, o2, o3);
      ov[2 * v] = make_float4(o0.x, o0.y, o1.x, o1.y);
      ov[2 * v + 1] = make_float4(o2.x, o2.y, o3.x, o3.y);
    };

    if (use_reg) {
      #pragma unroll
      for (int k = 0; k < kMaxReg; ++k) {
        const int v = static_cast<int>(threadIdx.x) + k * static_cast<int>(blockDim.x);
        if (v < vec_D) emit_vec(v, x_reg[k]);
      }
    } else {
      for (int v = threadIdx.x; v < vec_D; v += blockDim.x) {
        emit_vec(v, __ldg(xv + v));
      }
    }
  }
}

__global__ void rmsnorm_adaln_gather_f32_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ adaln_chunks, const int32_t* __restrict__ inverse_indices,
    const int32_t* __restrict__ pos, float* __restrict__ out_f32, int D, float eps) {
  const int64_t i = blockIdx.x;
  const int32_t src_row = pos[i];
  float* orow = out_f32 + i * D;
  if (src_row < 0) {
    for (int d = threadIdx.x; d < D; d += blockDim.x) orow[d] = 0.0f;
    return;
  }
  const __nv_bfloat16* xr = x + static_cast<int64_t>(src_row) * D;
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sq) / static_cast<float>(D) + eps);
  const int64_t idx = (inverse_indices != nullptr) ? static_cast<int64_t>(inverse_indices[src_row]) : 0;
  const __nv_bfloat16* shift = adaln_chunks + (idx * 2LL) * D;
  const __nv_bfloat16* scale = shift + D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __bfloat162float(xr[d]) * inv_rms;
    if (norm_w != nullptr) v *= __bfloat162float(norm_w[d]);
    float mod = v * (1.0f + __bfloat162float(scale[d])) + __bfloat162float(shift[d]);
    orow[d] = __bfloat162float(__float2bfloat16(mod));
  }
}

__global__ void mask_rows_f32_inplace_kernel(float* __restrict__ buf, const uint8_t* __restrict__ mask,
                                             int num_rows, int D) {
  const int64_t total = static_cast<int64_t>(num_rows) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int64_t row = idx / D;
    if (__ldg(mask + row) == 0) {
      buf[idx] = 0.0f;
    }
  }
}

__global__ void gather_rows_masked_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ pos,
                                              const uint8_t* __restrict__ mask, float* __restrict__ dst, int D) {
  const int64_t i = blockIdx.x;
  const bool keep = (mask == nullptr) || (mask[i] != 0);
  const int32_t p = pos[i];
  float* drow = dst + i * D;
  if (!keep || p < 0) {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      drow[d] = 0.0f;
    }
    return;
  }
  const float* srow = src + static_cast<int64_t>(p) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    drow[d] = srow[d];
  }
}

__global__ void euler_flow_step_f32_kernel(float* __restrict__ x, const float* __restrict__ v,
                                           const uint8_t* __restrict__ update_mask, float dt_sigma, int num_rows,
                                           int D) {
  const int64_t total = static_cast<int64_t>(num_rows) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / D;
    if (update_mask == nullptr || update_mask[row] != 0) {
      x[i] += dt_sigma * v[i];
    }
  }
}

__global__ void layernorm_f32_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                     const float* __restrict__ bias, float* __restrict__ out, int D, float eps) {
  __shared__ float smem_sum[2][32];
  const int64_t row = blockIdx.x;
  const float* xr = x + row * D;
  float* orow = out + row * D;

  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    sum += xr[d];
  }
  const float mean = block_reduce_sum_db(sum, smem_sum, 0) / static_cast<float>(D);

  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float diff = xr[d] - mean;
    var_sum += diff * diff;
  }
  const float inv_std = rsqrtf(block_reduce_sum_db(var_sum, smem_sum, 1) / static_cast<float>(D) + eps);

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = (xr[d] - mean) * inv_std;
    if (weight != nullptr) v *= weight[d];
    if (bias != nullptr) v += bias[d];
    orow[d] = v;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API Implementations
// ---------------------------------------------------------------------------
void quantize_bf16_to_fp8_tensor(const __nv_bfloat16* x, __nv_fp8_e4m3* out, float* out_scale, int64_t numel,
                                 cudaStream_t stream) {
  if (numel <= 0) {
    if (out_scale) {
      set_min_scale_kernel<<<1, 1, 0, stream>>>(out_scale);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  constexpr int kThreads = 256;
  const int amax_blocks = choose_grid_1d((numel + 7) >> 3, kThreads, 2048);
  bf16_amax_to_scale_kernel<<<amax_blocks, kThreads, 0, stream>>>(x, out_scale, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());

  const bool aligned8 = is_ptr_aligned(x, 16) && is_ptr_aligned(out, 8);
  const int quant_blocks = choose_grid_1d(aligned8 ? ((numel + 7) >> 3) : ((numel + 3) >> 2), kThreads, 2048);
  bf16_quant_fp8_kernel<<<quant_blocks, kThreads, 0, stream>>>(x, out, out_scale, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_fp8_with_known_scale(const __nv_bfloat16* x, __nv_fp8_e4m3* out, const float* scale_ptr,
                                           int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const bool aligned8 = is_ptr_aligned(x, 16) && is_ptr_aligned(out, 8);
  const int quant_blocks = choose_grid_1d(aligned8 ? ((numel + 7) >> 3) : ((numel + 3) >> 2), kThreads, 2048);
  bf16_quant_fp8_kernel<<<quant_blocks, kThreads, 0, stream>>>(x, out, scale_ptr, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void quantize_f32_to_fp8_tensor(const float* x, __nv_fp8_e4m3* out, float* out_scale, int64_t numel,
                                cudaStream_t stream) {
  if (numel <= 0) {
    if (out_scale) {
      set_min_scale_kernel<<<1, 1, 0, stream>>>(out_scale);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  constexpr int kThreads = 256;
  const int amax_blocks = choose_grid_1d((numel + 3) >> 2, kThreads, 2048);
  f32_amax_to_scale_kernel<<<amax_blocks, kThreads, 0, stream>>>(x, out_scale, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());

  const int quant_blocks = choose_grid_1d((numel + 3) >> 2, kThreads, 2048);
  f32_quant_fp8_kernel<<<quant_blocks, kThreads, 0, stream>>>(x, out, out_scale, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out, int M, int D, float eps,
                  cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(x, 16) && is_ptr_aligned(weight, 16) && is_ptr_aligned(out, 16);
  if (can_vec8) {
    const int threads = choose_vec8_row_threads(D >> 3);
    rmsnorm_bf16_vec8_kernel<<<M, threads, 0, stream>>>(x, weight, out, D, eps);
  } else {
    const int threads = choose_row_threads(D);
    rmsnorm_bf16_kernel<<<M, threads, 0, stream>>>(x, weight, out, D, eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_adaln_modulate_fp8(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* adaln_chunks,
                                const int32_t* combined_indices, int chunk_offset, __nv_fp8_e4m3* out_fp8,
                                float* out_scale, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) {
    if (out_scale) {
      set_min_scale_kernel<<<1, 1, 0, stream>>>(out_scale);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(x, 16) && is_ptr_aligned(norm_w, 16) &&
                        is_ptr_aligned(adaln_chunks, 16) && is_ptr_aligned(out_fp8, 8);
  if (can_vec8) {
    const int vec_D = D >> 3;
    const int threads = choose_vec8_row_threads(vec_D);
    const int blocks = (M < 2048) ? M : 2048;
    if (vec_D <= 3 * threads) {
      rmsnorm_adaln_amax_vec8_kernel<3><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, combined_indices, chunk_offset, out_scale, M, D, eps);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
      rmsnorm_adaln_quant_fp8_vec8_kernel<3><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, combined_indices, chunk_offset, out_fp8, out_scale, M, D, eps);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    } else {
      rmsnorm_adaln_amax_vec8_kernel<4><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, combined_indices, chunk_offset, out_scale, M, D, eps);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
      rmsnorm_adaln_quant_fp8_vec8_kernel<4><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, combined_indices, chunk_offset, out_fp8, out_scale, M, D, eps);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }

  const int threads = choose_row_threads(D);
  rmsnorm_adaln_amax_kernel<<<M, threads, 0, stream>>>(x, norm_w, adaln_chunks, combined_indices, chunk_offset,
                                                       out_scale, D, eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());

  rmsnorm_adaln_quant_fp8_kernel<<<M, threads, 0, stream>>>(x, norm_w, adaln_chunks, combined_indices, chunk_offset,
                                                            out_fp8, out_scale, D, eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_adaln_modulate_fp8_delayed(const __nv_bfloat16* x, const __nv_bfloat16* norm_w,
                                        const __nv_bfloat16* adaln_chunks, const int32_t* combined_indices,
                                        int chunk_offset, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                                        float* amax_next, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(x, 16) && is_ptr_aligned(norm_w, 16) &&
                        is_ptr_aligned(adaln_chunks, 16) && is_ptr_aligned(out_fp8, 8);
  if (can_vec8) {
    const int vec_D = D >> 3;
    const int threads = choose_vec8_row_threads(vec_D);
    const int blocks = (M < 2048) ? M : 2048;
    if (vec_D <= 3 * threads) {
      rmsnorm_adaln_quant_fp8_delayed_vec8_kernel<3><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, combined_indices, chunk_offset, out_fp8, scale_cur, amax_next, M, D, eps);
    } else {
      rmsnorm_adaln_quant_fp8_delayed_vec8_kernel<4><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, combined_indices, chunk_offset, out_fp8, scale_cur, amax_next, M, D, eps);
    }
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int threads = choose_row_threads(D);
  rmsnorm_adaln_quant_fp8_delayed_kernel<<<M, threads, 0, stream>>>(x, norm_w, adaln_chunks, combined_indices,
                                                                    chunk_offset, out_fp8, scale_cur, amax_next, D,
                                                                    eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_adaln_modulate_bf16(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* adaln_chunks,
                                 const int32_t* combined_indices, int chunk_offset, int num_chunks_per_group,
                                 __nv_bfloat16* out_bf16, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(x, 16) && is_ptr_aligned(norm_w, 16) &&
                        is_ptr_aligned(adaln_chunks, 16) && is_ptr_aligned(out_bf16, 16);
  if (can_vec8) {
    const int threads = choose_vec8_row_threads(D >> 3);
    rmsnorm_adaln_bf16_vec8_kernel<<<M, threads, 0, stream>>>(x, norm_w, adaln_chunks, combined_indices, chunk_offset,
                                                              num_chunks_per_group, out_bf16, D, eps);
  } else {
    const int threads = choose_row_threads(D);
    rmsnorm_adaln_bf16_kernel<<<M, threads, 0, stream>>>(x, norm_w, adaln_chunks, combined_indices, chunk_offset,
                                                         num_chunks_per_group, out_bf16, D, eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void residual_adaln_gate_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* adaln_chunks,
                                  const int32_t* combined_indices, int gate_chunk_offset, int M, int D,
                                  cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  constexpr int kThreads = 256;
  const bool can_vec8 =
      ((D & 7) == 0) && is_ptr_aligned(x, 16) && is_ptr_aligned(y, 16) && is_ptr_aligned(adaln_chunks, 16);
  if (can_vec8) {
    const int vec_D = D >> 3;
    if (M >= 512 && vec_D <= 3 * kThreads) {
      const int blocks = (M < 2048) ? M : 2048;
      residual_adaln_gate_add_bf16_vec8_reg_kernel<3><<<blocks, kThreads, 0, stream>>>(
          x, y, adaln_chunks, combined_indices, gate_chunk_offset, M, D);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
      return;
    }
    int tiles_x = 1;
    if (M < 512) {
      tiles_x = (vec_D + kThreads - 1) / kThreads;
      if (tiles_x < 1) tiles_x = 1;
      if (tiles_x > 16) tiles_x = 16;
    }
    dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(tiles_x));
    residual_adaln_gate_add_bf16_vec8_kernel<<<grid, kThreads, 0, stream>>>(x, y, adaln_chunks, combined_indices,
                                                                            gate_chunk_offset, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int blocks = choose_grid_1d(static_cast<int64_t>(M) * D, kThreads, 4096);
  residual_adaln_gate_add_bf16_kernel<<<blocks, kThreads, 0, stream>>>(x, y, adaln_chunks, combined_indices,
                                                                       gate_chunk_offset, M, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void residual_gate_add_rmsnorm_adaln_fp8_delayed(
    __nv_bfloat16* h, const __nv_bfloat16* proj,
    const __nv_bfloat16* gate_adaln_chunks, int gate_chunk_offset,
    const __nv_bfloat16* next_norm_w,
    const __nv_bfloat16* next_adaln_chunks, int next_chunk_offset,
    const int32_t* combined_indices,
    __nv_fp8_e4m3* out_fp8, const float* scale_cur, float* amax_next,
    int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(h, 16) && is_ptr_aligned(proj, 16) &&
                        is_ptr_aligned(gate_adaln_chunks, 16) && is_ptr_aligned(next_norm_w, 16) &&
                        is_ptr_aligned(next_adaln_chunks, 16) && is_ptr_aligned(out_fp8, 8);
  if (can_vec8) {
    const int vec_D = D >> 3;
    const int threads = choose_vec8_row_threads(vec_D);
    const int blocks = (M < 2048) ? M : 2048;
    if (vec_D <= 3 * threads) {
      residual_gate_add_rmsnorm_adaln_fp8_delayed_vec8_kernel<3><<<blocks, threads, 0, stream>>>(
          h, proj, gate_adaln_chunks, gate_chunk_offset, next_norm_w, next_adaln_chunks, next_chunk_offset,
          combined_indices, out_fp8, scale_cur, amax_next, M, D, eps);
    } else {
      residual_gate_add_rmsnorm_adaln_fp8_delayed_vec8_kernel<4><<<blocks, threads, 0, stream>>>(
          h, proj, gate_adaln_chunks, gate_chunk_offset, next_norm_w, next_adaln_chunks, next_chunk_offset,
          combined_indices, out_fp8, scale_cur, amax_next, M, D, eps);
    }
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int threads = choose_row_threads(D);
  residual_gate_add_rmsnorm_adaln_fp8_delayed_kernel<<<M, threads, 0, stream>>>(
      h, proj, gate_adaln_chunks, gate_chunk_offset, next_norm_w, next_adaln_chunks, next_chunk_offset,
      combined_indices, out_fp8, scale_cur, amax_next, D, eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const bool aligned8 = is_ptr_aligned(x, 16) && is_ptr_aligned(y, 16);
  const int blocks = choose_grid_1d(aligned8 ? ((numel + 7) >> 3) : ((numel + 1) >> 1), kThreads, 4096);
  residual_add_bf16_kernel<<<blocks, kThreads, 0, stream>>>(x, y, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void qkv_split_qknorm_rope_bf16(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                const __nv_bfloat16* rope_table, int rot_dim, __nv_bfloat16* q_out,
                                __nv_bfloat16* k_out, __nv_bfloat16* v_out, int M, int H, int D, float eps,
                                bool head_interleaved_qkv, cudaStream_t stream) {
  if (M <= 0 || H <= 0 || D <= 0) return;
  const int64_t total_pairs = static_cast<int64_t>(M) * H;
  constexpr int kWarpsPerBlock = 4;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int blocks = static_cast<int>((total_pairs + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const bool has_rope = (rope_table != nullptr && rot_dim > 0);
  const bool can_vec4 = ((D & 3) == 0) && (D <= 128) && is_ptr_aligned(qkv, 8) && is_ptr_aligned(q_norm_w, 8) &&
                        is_ptr_aligned(k_norm_w, 8) && is_ptr_aligned(q_out, 8) && is_ptr_aligned(k_out, 8) &&
                        is_ptr_aligned(v_out, 8) &&
                        (!has_rope || ((rot_dim <= D) && ((rot_dim & 7) == 0) && is_ptr_aligned(rope_table, 8)));

  if (can_vec4) {
    // Zero shared memory: RoPE half-exchange uses warp __shfl_sync.
    qkv_split_qknorm_rope_vec4_kernel<<<blocks, kThreads, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, rope_table, rot_dim, q_out, k_out, v_out, M, H, D, eps, head_interleaved_qkv);
  } else {
    const std::size_t smem_bytes =
        static_cast<std::size_t>(kWarpsPerBlock) * 2 * static_cast<std::size_t>(D) * sizeof(float);
    qkv_split_qknorm_rope_warp_kernel<<<blocks, kThreads, smem_bytes, stream>>>(
        qkv, q_norm_w, k_norm_w, rope_table, rot_dim, q_out, k_out, v_out, M, H, D, eps, head_interleaved_qkv);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void swiglu_to_fp8(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, float* out_scale, int M, int D,
                   cudaStream_t stream) {
  if (M <= 0 || D <= 0) {
    if (out_scale) {
      set_min_scale_kernel<<<1, 1, 0, stream>>>(out_scale);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  constexpr int kThreads = 256;
  constexpr int kMaxBlocks = 2048;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(gate_up, 16) && is_ptr_aligned(out_fp8, 8);
  if (can_vec8) {
    const int vec_D = D >> 3;
    const int amax_gx = (M < kMaxBlocks) ? M : kMaxBlocks;
    int amax_gy = 1;
    if (M < kMaxBlocks) {
      int max_tiles = (vec_D + kThreads - 1) / kThreads;
      int budget = kMaxBlocks / amax_gx;
      amax_gy = (max_tiles < budget) ? max_tiles : budget;
      if (amax_gy < 1) amax_gy = 1;
    }
    dim3 amax_grid(static_cast<unsigned int>(amax_gx), static_cast<unsigned int>(amax_gy));
    swiglu_amax_vec8_kernel<<<amax_grid, kThreads, 0, stream>>>(gate_up, out_scale, M, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());

    const int quant_gx = (M < kMaxBlocks) ? M : kMaxBlocks;
    int quant_gy = 1;
    if (M < kMaxBlocks) {
      int max_tiles = (vec_D + kThreads - 1) / kThreads;
      int budget = kMaxBlocks / quant_gx;
      quant_gy = (max_tiles < budget) ? max_tiles : budget;
      if (quant_gy < 1) quant_gy = 1;
    }
    dim3 quant_grid(static_cast<unsigned int>(quant_gx), static_cast<unsigned int>(quant_gy));
    swiglu_quant_fp8_vec8_kernel<<<quant_grid, kThreads, 0, stream>>>(gate_up, out_fp8, out_scale, M, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int64_t total = static_cast<int64_t>(M) * D;
  const int amax_blocks = choose_grid_1d(total, kThreads, kMaxBlocks);
  swiglu_amax_kernel<<<amax_blocks, kThreads, 0, stream>>>(gate_up, out_scale, M, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());

  const int quant_blocks = choose_grid_1d(total, kThreads, kMaxBlocks);
  swiglu_quant_fp8_kernel<<<quant_blocks, kThreads, 0, stream>>>(gate_up, out_fp8, out_scale, M, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void swiglu_to_fp8_delayed(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                           float* amax_next, int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  constexpr int kThreads = 256;
  constexpr int kMaxBlocks = 2048;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(gate_up, 16) && is_ptr_aligned(out_fp8, 8);
  if (can_vec8) {
    const int vec_D = D >> 3;
    const int gx = (M < kMaxBlocks) ? M : kMaxBlocks;
    int gy = 1;
    if (M < kMaxBlocks) {
      int max_tiles = (vec_D + kThreads - 1) / kThreads;
      int budget = kMaxBlocks / gx;
      gy = (max_tiles < budget) ? max_tiles : budget;
      if (gy < 1) gy = 1;
    }
    dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
    swiglu_to_fp8_delayed_vec8_kernel<<<grid, kThreads, 0, stream>>>(gate_up, out_fp8, scale_cur, amax_next, M, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int64_t total = static_cast<int64_t>(M) * D;
  const int blocks = choose_grid_1d(total, kThreads, kMaxBlocks);
  swiglu_to_fp8_delayed_kernel<<<blocks, kThreads, 0, stream>>>(gate_up, out_fp8, scale_cur, amax_next, M, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void seed_delayed_fp8_scale(const float* exact_scale, float* scale_cur, float headroom, cudaStream_t stream) {
  if (!exact_scale || !scale_cur) return;
  seed_delayed_fp8_scale_kernel<<<1, 1, 0, stream>>>(exact_scale, scale_cur, headroom);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void init_or_update_delayed_fp8_scales(float* scale_cur, float* amax_next, int count, float headroom,
                                       cudaStream_t stream) {
  if (count <= 0 || !scale_cur || !amax_next) return;
  constexpr int kThreads = 256;
  const int blocks = choose_grid_1d(count, kThreads, 256);
  init_or_update_delayed_fp8_scales_kernel<<<blocks, kThreads, 0, stream>>>(scale_cur, amax_next, count, headroom);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  constexpr int kThreads = 256;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(gate_up, 16) && is_ptr_aligned(out, 16);
  if (can_vec8) {
    const int vec_D = D >> 3;
    int tiles_x = 1;
    if (M < 512) {
      tiles_x = (vec_D + kThreads - 1) / kThreads;
      if (tiles_x < 1) tiles_x = 1;
      if (tiles_x > 16) tiles_x = 16;
    }
    dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(tiles_x));
    swiglu_bf16_vec8_kernel<<<grid, kThreads, 0, stream>>>(gate_up, out, D);
    H3CUDA_CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int blocks = choose_grid_1d(static_cast<int64_t>(M) * D, kThreads, 4096);
  swiglu_bf16_kernel<<<blocks, kThreads, 0, stream>>>(gate_up, out, M, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void silu_f32(const float* x, float* out, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = choose_grid_1d(numel, kThreads, 4096);
  silu_f32_kernel<<<blocks, kThreads, 0, stream>>>(x, out, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void silu_f32_to_bf16(const float* x, __nv_bfloat16* out, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = choose_grid_1d(numel, kThreads, 4096);
  silu_f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(x, out, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void cast_bf16_to_f32(const __nv_bfloat16* x, float* out, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = choose_grid_1d(numel, kThreads, 4096);
  cast_bf16_to_f32_kernel<<<blocks, kThreads, 0, stream>>>(x, out, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void cast_f32_to_bf16(const float* x, __nv_bfloat16* out, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = choose_grid_1d(numel, kThreads, 4096);
  cast_f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(x, out, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void scatter_rows_bf16(const __nv_bfloat16* src, const int32_t* pos, __nv_bfloat16* dst, int num_rows, int D,
                       cudaStream_t stream) {
  if (num_rows <= 0 || D <= 0) return;
  const int threads = choose_row_threads(D);
  scatter_rows_bf16_kernel<<<num_rows, threads, 0, stream>>>(src, pos, dst, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void cast_f32_to_bf16_scatter_rows(const float* src, const int32_t* pos, __nv_bfloat16* dst, int num_rows, int D,
                                   cudaStream_t stream) {
  if (num_rows <= 0 || D <= 0) return;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(src, 16) && is_ptr_aligned(dst, 16);
  if (can_vec8) {
    const int threads = choose_vec8_row_threads(D >> 3);
    const int blocks = (num_rows < 2048) ? num_rows : 2048;
    cast_f32_to_bf16_scatter_rows_vec8_kernel<<<blocks, threads, 0, stream>>>(src, pos, dst, num_rows, D);
  } else {
    const int threads = choose_row_threads(D);
    cast_f32_to_bf16_scatter_rows_kernel<<<num_rows, threads, 0, stream>>>(src, pos, dst, D);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_adaln_gather_f32(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* adaln_chunks,
                              const int32_t* inverse_indices, const int32_t* pos, float* out_f32, int num_rows, int D,
                              float eps, cudaStream_t stream) {
  if (num_rows <= 0 || D <= 0) return;
  const bool can_vec8 = ((D & 7) == 0) && is_ptr_aligned(x, 16) && is_ptr_aligned(norm_w, 16) &&
                        is_ptr_aligned(adaln_chunks, 16) && is_ptr_aligned(out_f32, 16);
  if (can_vec8) {
    const int vec_D = D >> 3;
    const int threads = choose_vec8_row_threads(vec_D);
    const int blocks = (num_rows < 2048) ? num_rows : 2048;
    if (vec_D <= 3 * threads) {
      rmsnorm_adaln_gather_f32_vec8_kernel<3><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, inverse_indices, pos, out_f32, num_rows, D, eps);
    } else {
      rmsnorm_adaln_gather_f32_vec8_kernel<4><<<blocks, threads, 0, stream>>>(
          x, norm_w, adaln_chunks, inverse_indices, pos, out_f32, num_rows, D, eps);
    }
  } else {
    const int threads = choose_row_threads(D);
    rmsnorm_adaln_gather_f32_kernel<<<num_rows, threads, 0, stream>>>(
        x, norm_w, adaln_chunks, inverse_indices, pos, out_f32, D, eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void mask_rows_f32_inplace(float* buf, const uint8_t* mask, int num_rows, int D, cudaStream_t stream) {
  if (num_rows <= 0 || D <= 0 || mask == nullptr) return;
  constexpr int kThreads = 256;
  const int blocks = choose_grid_1d(static_cast<int64_t>(num_rows) * D, kThreads, 4096);
  mask_rows_f32_inplace_kernel<<<blocks, kThreads, 0, stream>>>(buf, mask, num_rows, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void gather_rows_masked_f32(const float* src, const int32_t* pos, const uint8_t* mask, float* dst, int num_rows, int D,
                            cudaStream_t stream) {
  if (num_rows <= 0 || D <= 0) return;
  const int threads = choose_row_threads(D);
  gather_rows_masked_f32_kernel<<<num_rows, threads, 0, stream>>>(src, pos, mask, dst, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void euler_flow_step_f32(float* x, const float* v, const uint8_t* update_mask, float dt_sigma, int num_rows, int D,
                         cudaStream_t stream) {
  if (num_rows <= 0 || D <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = choose_grid_1d(static_cast<int64_t>(num_rows) * D, kThreads, 4096);
  euler_flow_step_f32_kernel<<<blocks, kThreads, 0, stream>>>(x, v, update_mask, dt_sigma, num_rows, D);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void layernorm_f32(const float* x, const float* weight, const float* bias, float* out, int M, int D, float eps,
                   cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const int threads = choose_row_threads(D);
  layernorm_f32_kernel<<<M, threads, 0, stream>>>(x, weight, bias, out, D, eps);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3cuda
