#include "attn/attn.h"
#include "attn/tma_utils.cuh"
#include "core/fp8_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3cuda {
namespace {

using namespace attn_detail;

constexpr int BM = 64;
constexpr int TOPK_THREADS = 256;
constexpr int SMEM_MAX_BLOCKS = 4096;
constexpr float LOG2E = 1.4426950408889634074f;
constexpr float MASK_VAL = -1e38f;
constexpr float MASK_HALF = -5e37f;

// Order-preserving IEEE-754 float -> uint32 mapping, strictly < 0xFFFFFFFFu so
// 0xFFFFFFFFu can serve as an unbeatable sentinel for mandatory blocks (kb==0, kb==qb).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  if (isnan(f)) return 0u;
  const uint32_t u = __float_as_uint(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  const uint32_t ord = u ^ mask;
  return (ord == 0xFFFFFFFFu) ? 0xFFFFFFFEu : ord;
}

// Helper: 256-thread (8-warp) inclusive block scan in SMEM.
__device__ __forceinline__ uint32_t block_scan_256(
    uint32_t val, int wid, int lane, uint32_t warp_sums[8]) {
  uint32_t x = val;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += n;
  }
  if (lane == 31) warp_sums[wid] = x;
  __syncthreads();

  if (wid == 0) {
    uint32_t ws = (lane < 8) ? warp_sums[lane] : 0u;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xffffffffu, ws, off);
      if (lane >= off) ws += n;
    }
    if (lane < 8) warp_sums[lane] = ws;
  }
  __syncthreads();

  const uint32_t warp_offset = (wid > 0) ? warp_sums[wid - 1] : 0u;
  return warp_offset + x;
}

// Step 1b: Exact top-K_sel block selection via zero-atomic warp-private 4-pass 8-bit radix select.
// If precomputed `scores_f32` ([H, num_blocks, num_blocks] from batched FP32 cuBLASLt GEMM) is provided,
// reads coalesced scores directly; otherwise falls back to inline mean_Q @ mean_K^T dot products.
// Always forces kb == 0 (anchor/text stability) and kb == qb (diagonal) into the active set,
// and emits compact uint16_t active K-block indices in strictly ascending order into mask_buf.
// Launch: block = 256, grid = (num_blocks, H).
template <int D>
__global__ void spark_score_and_topk_u16_kernel(
    const float* __restrict__ scores_f32,   // Optional precomputed [H, num_blocks, num_blocks]
    const float* __restrict__ mean_Q,       // Optional [H, num_blocks, D] (used if scores_f32 == nullptr)
    const float* __restrict__ mean_K,       // Optional [H, num_blocks, D] (used if scores_f32 == nullptr)
    uint16_t* __restrict__ mask_buf,        // [H, mask_blocks, mask_row_stride]
    uint32_t* __restrict__ keys_fallback,   // optional global buffer if num_blocks > SMEM_MAX_BLOCKS
    int num_blocks, int mask_blocks, int mask_row_stride, int K_sel, int pinned_prefix) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  const int qb = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  uint16_t* mask_row =
      mask_buf + (static_cast<size_t>(h) * mask_blocks + qb) * static_cast<size_t>(mask_row_stride);

  // Trivial dense case: select all blocks.
  if (K_sel >= num_blocks) {
    if (tid == 0) {
      mask_row[0] = static_cast<uint16_t>(num_blocks);
    }
    for (int kb = tid; kb < num_blocks; kb += TOPK_THREADS) {
      mask_row[1 + kb] = static_cast<uint16_t>(kb);
    }
    return;
  }

  __shared__ float    smem_mq[D];
  __shared__ uint32_t smem_keys[SMEM_MAX_BLOCKS];
  __shared__ uint16_t warp_hist[8][256];
  __shared__ uint32_t warp_sums[8];
  __shared__ uint32_t chosen_bucket;
  __shared__ uint32_t chosen_above;

  uint32_t* keys = (num_blocks <= SMEM_MAX_BLOCKS)
                       ? smem_keys
                       : (keys_fallback + (static_cast<size_t>(h) * num_blocks + qb) * num_blocks);

  // 1 & 2. Populate ordered uint32 keys either from precomputed GEMM scores or inline dot products.
  if (scores_f32 != nullptr) {
    const float* score_row = scores_f32 + (static_cast<size_t>(h) * num_blocks + qb) * num_blocks;
    for (int kb = tid; kb < num_blocks; kb += TOPK_THREADS) {
      keys[kb] = (kb < pinned_prefix || kb == qb) ? 0xFFFFFFFFu : float_to_ordered_u32(score_row[kb]);
    }
  } else {
    const float* mq_ptr = mean_Q + (static_cast<size_t>(h) * num_blocks + qb) * D;
    if (tid < D) {
      smem_mq[tid] = mq_ptr[tid];
    }
    __syncthreads();

    const float* mk_head = mean_K + static_cast<size_t>(h) * num_blocks * D;
    for (int kb = wid; kb < num_blocks; kb += 8) {
      const float* mk = mk_head + static_cast<size_t>(kb) * D;
      float dot = 0.0f;
      if constexpr (D == 128) {
        const float4 qv = reinterpret_cast<const float4*>(smem_mq)[lane];
        const float4 kv = reinterpret_cast<const float4*>(mk)[lane];
        dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
      } else {
        const float2 qv = reinterpret_cast<const float2*>(smem_mq)[lane];
        const float2 kv = reinterpret_cast<const float2*>(mk)[lane];
        dot = qv.x * kv.x + qv.y * kv.y;
      }
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
      }
      if (lane == 0) {
        keys[kb] = (kb < pinned_prefix || kb == qb) ? 0xFFFFFFFFu : float_to_ordered_u32(dot);
      }
    }
  }
  __syncthreads();

  // 3. Exact 4-pass 8-bit radix select with zero-atomic warp-private histograms (__match_any_sync).
  //    Invariant: after all 4 passes, `rem` equals (K_sel - #{keys > threshold}) == ties_needed.
  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t rem = static_cast<uint32_t>(K_sel);

  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      warp_hist[w][tid] = 0;
    }
    __syncthreads();

    for (int base = 0; base < num_blocks; base += TOPK_THREADS) {
      const int kb = base + tid;
      uint32_t bucket = 0u;
      bool active = false;
      if (kb < num_blocks) {
        const uint32_t k = keys[kb];
        if (pass == 0 || ((k & prefix_mask) == prefix)) {
          bucket = (k >> shift) & 0xFFu;
          active = true;
        }
      }
      const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
      if (active) {
        const uint32_t peers = __match_any_sync(active_mask, bucket);
        if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
          warp_hist[wid][bucket] += static_cast<uint16_t>(__popc(peers));
        }
      }
    }
    __syncthreads();

    // Sum 8 warp histograms in reverse bucket order (255 down to 0, zero bank conflicts) and scan.
    const uint32_t rev_idx = 255u - static_cast<uint32_t>(tid);
    uint32_t val = 0u;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      val += static_cast<uint32_t>(warp_hist[w][rev_idx]);
    }
    const uint32_t incl = block_scan_256(val, wid, lane, warp_sums);
    const uint32_t excl = incl - val;
    if (excl < rem && incl >= rem) {
      chosen_bucket = rev_idx;
      chosen_above = excl;
    }
    __syncthreads();

    prefix |= (chosen_bucket << shift);
    prefix_mask |= (0xFFu << shift);
    rem -= chosen_above;
  }

  const uint32_t threshold = prefix;
  const uint32_t ties_needed = rem;

  // 4. Compact selected K-block indices in strictly ascending order (deterministic tie-break, zero atomics).
  uint32_t emitted = 0u;
  uint32_t ties_taken = 0u;

  for (int base = 0; base < num_blocks; base += TOPK_THREADS) {
    const int kb = base + tid;
    uint32_t gt = 0u;
    uint32_t eq = 0u;
    if (kb < num_blocks) {
      const uint32_t k = keys[kb];
      if (k > threshold) {
        gt = 1u;
      } else if (k == threshold) {
        eq = 1u;
      }
    }
    uint32_t sel = gt;
    if (ties_taken < ties_needed) {
      const uint32_t eq_incl = block_scan_256(eq, wid, lane, warp_sums);
      const uint32_t eq_excl = eq_incl - eq;
      if (eq && (ties_taken + eq_excl < ties_needed)) {
        sel = 1u;
      }
      ties_taken += warp_sums[7];
      __syncthreads();
    }
    const uint32_t incl = block_scan_256(sel, wid, lane, warp_sums);
    const uint32_t excl = incl - sel;
    if (sel) {
      mask_row[1 + emitted + excl] = static_cast<uint16_t>(kb);
    }
    emitted += warp_sums[7];
    __syncthreads();
  }

  if (tid == 0) {
    mask_row[0] = static_cast<uint16_t>(emitted);
  }
}

inline int compute_spark_k_sel(int num_blocks, float topk_ratio, int pinned_prefix_blocks) noexcept {
  if (num_blocks <= 0) return 0;
  const int pin = std::clamp(pinned_prefix_blocks, 1, num_blocks);
  const float ratio = std::clamp(topk_ratio, 0.0f, 1.0f);
  const int video_blocks = std::max(0, num_blocks - pin);
  const int k_video = static_cast<int>(std::ceil(ratio * static_cast<float>(video_blocks)));
  return std::min(num_blocks, std::max(4, std::max(pin + 1, pin + k_video)));
}

template <int D>
void launch_spark_topk_u16(const float* mean_Q, const float* mean_K, uint16_t* mask_buf,
                           int H, int num_blocks, int mask_blocks, int mask_row_stride, int k_sel,
                           int pinned_prefix, BlasEngine* blas, Arena& scratch, cudaStream_t stream) {
  const int pin = std::clamp(pinned_prefix, 1, std::max(1, num_blocks));
  const dim3 topk_grid(num_blocks, H);
  if (k_sel >= num_blocks) {
    spark_score_and_topk_u16_kernel<D><<<topk_grid, TOPK_THREADS, 0, stream>>>(
        nullptr, nullptr, nullptr, mask_buf, nullptr, num_blocks, mask_blocks, mask_row_stride, k_sel, pin);
    return;
  }

  Arena::Scope mask_scope(scratch);
  const float* scores_f32 = nullptr;
  if (blas != nullptr) {
    const size_t scores_elems = static_cast<size_t>(H) * num_blocks * num_blocks;
    const size_t scores_bytes = scores_elems * sizeof(float);
    // Use batched FP32 cuBLASLt GEMM when scratch arena has headroom (12x faster than scalar scoring, IEEE FP32).
    if (scratch.used() + scores_bytes + (1ULL << 20) <= scratch.capacity()) {
      float* scores_buf = scratch.alloc<float>(scores_elems);
      const int64_t qk_stride = static_cast<int64_t>(num_blocks) * D;
      const int64_t sc_stride = static_cast<int64_t>(num_blocks) * num_blocks;
      blas->gemm_f32_tn_batched(H, num_blocks, num_blocks, D, mean_Q, qk_stride, mean_K, qk_stride,
                                scores_buf, sc_stride, 1.0f, stream);
      scores_f32 = scores_buf;
    }
  }

  uint32_t* keys_fallback =
      (num_blocks > SMEM_MAX_BLOCKS)
          ? scratch.alloc<uint32_t>(static_cast<size_t>(H) * num_blocks * num_blocks)
          : nullptr;

  spark_score_and_topk_u16_kernel<D><<<topk_grid, TOPK_THREADS, 0, stream>>>(
      scores_f32, mean_Q, mean_K, mask_buf, keys_fallback, num_blocks, mask_blocks, mask_row_stride, k_sel, pin);
}

}  // namespace

int spark_mask_row_stride(int S, float topk_ratio, int block_size, int pinned_prefix_blocks) noexcept {
  if (S <= 0) return 0;
  const int bs = (block_size > 0) ? block_size : BM;
  const int max_blocks = (S + bs - 1) / bs;
  const int max_k_sel = compute_spark_k_sel(max_blocks, topk_ratio, pinned_prefix_blocks);
  return (1 + max_k_sel + 3) & ~3;
}

std::size_t spark_mask_u16_count(int S, int H, float topk_ratio, int block_size, int pinned_prefix_blocks) noexcept {
  if (S <= 0 || H <= 0) return 0;
  const int bs = (block_size > 0) ? block_size : BM;
  const std::size_t num_blocks = static_cast<std::size_t>((S + bs - 1) / bs);
  const std::size_t row_stride =
      static_cast<std::size_t>(spark_mask_row_stride(S, topk_ratio, bs, pinned_prefix_blocks));
  return static_cast<std::size_t>(H) * num_blocks * row_stride;
}

// =============================================================================
// Zero-Quantization Blackwell sm_120a BF16 Dense & Spark FlashAttention-2 (D=128)
// =============================================================================
namespace {

__device__ __forceinline__ void st_global_cs_u2(uint2* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_global_cs_u4(uint4* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// L2-hot chunked Q or K -> QK-RMSNorm + 3D GPT-NeoX partial RoPE -> [H, S_pad, 128] BF16 (+ optional 64-tok mean).
// Grid: (chunk_blocks, H), Block: 256 (8 warps, 1 block of 64 tokens per CTA).
template <bool COMPUTE_MEAN>
__global__ void __launch_bounds__(256)
qk_chunk_qknorm_rope_to_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ qk_chunk,    // [chunk_m, H * 128] BF16
    const __nv_bfloat16* __restrict__ norm_w,      // optional [128] BF16
    const __nv_bfloat16* __restrict__ rope_table,  // optional [S, rot_dim] BF16
    int rot_dim,
    __nv_bfloat16* __restrict__ dst_hsd,           // [H, S_pad, 128] BF16
    float* __restrict__ mean_out,                  // optional [H, num_blocks, 128] FP32
    int H, int eff_len, int S_pad, int m0, int chunk_m, float eps) {
  const int blk = (m0 >> 6) + static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  float nw0 = 1.0f, nw1 = 1.0f, nw2 = 1.0f, nw3 = 1.0f;
  if (norm_w != nullptr) {
    const uint2 raw_nw = reinterpret_cast<const uint2*>(norm_w)[lane];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_nw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_nw.y));
    nw0 = a.x; nw1 = a.y; nw2 = b.x; nw3 = b.y;
  }

  const bool has_rope = (rope_table != nullptr && rot_dim > 0);
  const int half_v = rot_dim >> 3;  // 12 for rot_dim=96
  const int rot_v  = rot_dim >> 2;  // 24 for rot_dim=96
  const int partner = (lane < half_v) ? (lane + half_v) : ((lane < rot_v) ? (lane - half_v) : lane);
  const int cos_idx = (lane < half_v) ? lane : (lane - half_v);
  const int sin_idx = (lane < half_v) ? (lane + half_v) : lane;

  const size_t HD = static_cast<size_t>(H) * 128;
  const size_t head_off = static_cast<size_t>(h) * 128;

  float m_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unroll_for<8>([&](auto t_c) {
    constexpr int t_iter = t_c.value;
    const int m = blk * 64 + t_iter * 8 + wid;
    const int m_local = m - m0;
    uint2* dst_v = reinterpret_cast<uint2*>(dst_hsd + (static_cast<size_t>(h) * S_pad + m) * 128);
    if (m < eff_len && m_local < chunk_m) {
      const uint2 raw = reinterpret_cast<const uint2*>(qk_chunk + static_cast<size_t>(m_local) * HD + head_off)[lane];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
      const float inv_rms = (eps >= 0.0f) ? rsqrtf(sq * (1.0f / 128.0f) + eps) : 1.0f;
      float v0 = f0.x * (inv_rms * nw0);
      float v1 = f0.y * (inv_rms * nw1);
      float v2 = f1.x * (inv_rms * nw2);
      float v3 = f1.y * (inv_rms * nw3);
      if (has_rope) {
        const float p0 = __shfl_sync(0xffffffffu, v0, partner);
        const float p1 = __shfl_sync(0xffffffffu, v1, partner);
        const float p2 = __shfl_sync(0xffffffffu, v2, partner);
        const float p3 = __shfl_sync(0xffffffffu, v3, partner);
        if (lane < rot_v) {
          const uint2* rope_v = reinterpret_cast<const uint2*>(rope_table + static_cast<size_t>(m) * rot_dim);
          const uint2 rc = __ldg(rope_v + cos_idx);
          const uint2 rs = __ldg(rope_v + sin_idx);
          const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rc.x));
          const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rc.y));
          const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rs.x));
          const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rs.y));
          const float sgn = (lane < half_v) ? -1.0f : 1.0f;
          v0 = fmaf(sgn * p0, s0.x, v0 * c0.x);
          v1 = fmaf(sgn * p1, s0.y, v1 * c0.y);
          v2 = fmaf(sgn * p2, s1.x, v2 * c1.x);
          v3 = fmaf(sgn * p3, s1.y, v3 * c1.y);
        }
      }
      st_global_cs_u2(dst_v + lane, make_uint2(pack_bf16x2_u32(v0, v1), pack_bf16x2_u32(v2, v3)));
      if constexpr (COMPUTE_MEAN) {
        m_acc[0] += v0; m_acc[1] += v1; m_acc[2] += v2; m_acc[3] += v3;
      }
    } else if (m < S_pad) {
      st_global_cs_u2(dst_v + lane, make_uint2(0u, 0u));
    }
  });

  if constexpr (COMPUTE_MEAN) {
    __shared__ float smem_m[8][128];
    const int d0 = lane * 4;
    smem_m[wid][d0 + 0] = m_acc[0];
    smem_m[wid][d0 + 1] = m_acc[1];
    smem_m[wid][d0 + 2] = m_acc[2];
    smem_m[wid][d0 + 3] = m_acc[3];
    __syncthreads();
    if (tid < 128) {
      float sum = smem_m[0][tid];
      #pragma unroll
      for (int w = 1; w < 8; ++w) sum += smem_m[w][tid];
      const int cnt = max(0, min(64, eff_len - blk * 64));
      const float inv_cnt = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
      const int num_blocks = S_pad >> 6;
      mean_out[(static_cast<size_t>(h) * num_blocks + blk) * 128 + tid] = sum * inv_cnt;
    }
  }
}

// L2-hot chunked V transpose [chunk_m, H, 128] -> [H, S_pad, 128] BF16 with streaming 128-bit stores.
__global__ void __launch_bounds__(256)
v_chunk_to_bf16_hsd_d128_kernel(const __nv_bfloat16* __restrict__ v_chunk, __nv_bfloat16* __restrict__ v_hsd,
                                int H, int eff_len, int S_pad, int m0, int chunk_m) {
  const int blk = (m0 >> 6) + static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int row_in_blk = tid >> 4;  // 0..15
  const int d_chunk = tid & 15;     // 0..15 (8 BF16 = 16 B per chunk)

  const size_t src_row_stride = static_cast<size_t>(H) * 16;  // in uint4 (8 BF16) units
  const uint4* src_u4 = reinterpret_cast<const uint4*>(v_chunk);
  uint4* dst_u4 = reinterpret_cast<uint4*>(v_hsd + static_cast<size_t>(h) * S_pad * 128);

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m = blk * 64 + i * 16 + row_in_blk;
    const int m_local = m - m0;
    uint4* dst_ptr = dst_u4 + static_cast<size_t>(m) * 16 + d_chunk;
    if (m < eff_len && m_local < chunk_m) {
      st_global_cs_u4(dst_ptr,
                      __ldg(src_u4 + static_cast<size_t>(m_local) * src_row_stride + static_cast<size_t>(h) * 16 + d_chunk));
    } else if (m < S_pad) {
      st_global_cs_u4(dst_ptr, make_uint4(0u, 0u, 0u, 0u));
    }
  }
}

// Fast V transpose [S, H, 128] -> [H, S_pad, 128] BF16 with coalesced 128-bit loads/stores.
__global__ void __launch_bounds__(256)
v_shd_to_hsd_bf16_d128_kernel(const __nv_bfloat16* __restrict__ v_shd, __nv_bfloat16* __restrict__ v_hsd,
                              int H, int eff_len, int S_pad) {
  const int blk = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int row_in_blk = tid >> 4;  // 0..15
  const int d_chunk = tid & 15;     // 0..15 (8 BF16 = 16 B per chunk)

  const size_t src_row_stride = static_cast<size_t>(H) * 16;  // in uint4 (8 BF16) units
  const uint4* src_u4 = reinterpret_cast<const uint4*>(v_shd);
  uint4* dst_u4 = reinterpret_cast<uint4*>(v_hsd + static_cast<size_t>(h) * S_pad * 128);

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m = blk * 64 + i * 16 + row_in_blk;
    if (m < eff_len) {
      dst_u4[static_cast<size_t>(m) * 16 + d_chunk] =
          __ldg(src_u4 + static_cast<size_t>(m) * src_row_stride + static_cast<size_t>(h) * 16 + d_chunk);
    } else if (m < S_pad) {
      dst_u4[static_cast<size_t>(m) * 16 + d_chunk] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// Fused QKV split + QK-RMSNorm + RoPE -> PreppedQkvBf16 (+ optional 64-tok mean_Q/mean_K) for non-chunked/BF16 DiT.
template <bool HEAD_INTERLEAVED, bool COMPUTE_MEAN>
__global__ void __launch_bounds__(256)
qkv_split_qknorm_rope_to_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ rope_table, int rot_dim,
    __nv_bfloat16* __restrict__ Q_hsd,
    __nv_bfloat16* __restrict__ K_hsd,
    __nv_bfloat16* __restrict__ V_hsd,
    float* __restrict__ mean_Q,
    float* __restrict__ mean_K,
    int H, int eff_len, int S_pad, float eps) {
  const int blk = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  float qw0 = 1.0f, qw1 = 1.0f, qw2 = 1.0f, qw3 = 1.0f;
  float kw0 = 1.0f, kw1 = 1.0f, kw2 = 1.0f, kw3 = 1.0f;
  if (q_norm_w != nullptr) {
    const uint2 r = reinterpret_cast<const uint2*>(q_norm_w)[lane];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
    qw0 = a.x; qw1 = a.y; qw2 = b.x; qw3 = b.y;
  }
  if (k_norm_w != nullptr) {
    const uint2 r = reinterpret_cast<const uint2*>(k_norm_w)[lane];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
    kw0 = a.x; kw1 = a.y; kw2 = b.x; kw3 = b.y;
  }

  const bool has_rope = (rope_table != nullptr && rot_dim > 0);
  const int half_v = rot_dim >> 3;
  const int rot_v = rot_dim >> 2;
  const int partner = (lane < half_v) ? (lane + half_v) : ((lane < rot_v) ? (lane - half_v) : lane);
  const int cos_idx = (lane < half_v) ? lane : (lane - half_v);
  const int sin_idx = (lane < half_v) ? (lane + half_v) : lane;

  const size_t HD = static_cast<size_t>(H) * 128;
  const size_t row_stride = 3 * HD;
  const size_t q_off = HEAD_INTERLEAVED ? (static_cast<size_t>(h) * 3 * 128) : (static_cast<size_t>(h) * 128);
  const size_t k_off = HEAD_INTERLEAVED ? ((static_cast<size_t>(h) * 3 + 1) * 128) : (HD + static_cast<size_t>(h) * 128);
  const size_t v_off = HEAD_INTERLEAVED ? ((static_cast<size_t>(h) * 3 + 2) * 128) : (2 * HD + static_cast<size_t>(h) * 128);

  float mq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float mk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unroll_for<8>([&](auto t_c) {
    constexpr int t_iter = t_c.value;
    const int m = blk * 64 + t_iter * 8 + wid;
    const size_t out_row = static_cast<size_t>(h) * S_pad + m;
    uint2* q_dst = reinterpret_cast<uint2*>(Q_hsd + out_row * 128);
    uint2* k_dst = reinterpret_cast<uint2*>(K_hsd + out_row * 128);
    uint2* v_dst = reinterpret_cast<uint2*>(V_hsd + out_row * 128);
    if (m < eff_len) {
      const __nv_bfloat16* qkv_m = qkv + static_cast<size_t>(m) * row_stride;
      const uint2 q_raw = reinterpret_cast<const uint2*>(qkv_m + q_off)[lane];
      const uint2 k_raw = reinterpret_cast<const uint2*>(qkv_m + k_off)[lane];
      v_dst[lane] = reinterpret_cast<const uint2*>(qkv_m + v_off)[lane];
      const float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.x));
      const float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.y));
      const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.x));
      const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.y));
      float sq_q = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
      float sq_k = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        sq_q += __shfl_xor_sync(0xffffffffu, sq_q, off);
        sq_k += __shfl_xor_sync(0xffffffffu, sq_k, off);
      }
      const float inv_q = (eps >= 0.0f) ? rsqrtf(sq_q * (1.0f / 128.0f) + eps) : 1.0f;
      const float inv_k = (eps >= 0.0f) ? rsqrtf(sq_k * (1.0f / 128.0f) + eps) : 1.0f;
      float q0 = qf0.x * (inv_q * qw0), q1 = qf0.y * (inv_q * qw1), q2 = qf1.x * (inv_q * qw2), q3 = qf1.y * (inv_q * qw3);
      float k0 = kf0.x * (inv_k * kw0), k1 = kf0.y * (inv_k * kw1), k2 = kf1.x * (inv_k * kw2), k3 = kf1.y * (inv_k * kw3);
      if (has_rope) {
        const float pq0 = __shfl_sync(0xffffffffu, q0, partner), pq1 = __shfl_sync(0xffffffffu, q1, partner);
        const float pq2 = __shfl_sync(0xffffffffu, q2, partner), pq3 = __shfl_sync(0xffffffffu, q3, partner);
        const float pk0 = __shfl_sync(0xffffffffu, k0, partner), pk1 = __shfl_sync(0xffffffffu, k1, partner);
        const float pk2 = __shfl_sync(0xffffffffu, k2, partner), pk3 = __shfl_sync(0xffffffffu, k3, partner);
        if (lane < rot_v) {
          const uint2* rope_v = reinterpret_cast<const uint2*>(rope_table + static_cast<size_t>(m) * rot_dim);
          const uint2 rc = __ldg(rope_v + cos_idx);
          const uint2 rs = __ldg(rope_v + sin_idx);
          const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rc.x));
          const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rc.y));
          const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rs.x));
          const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rs.y));
          const float sgn = (lane < half_v) ? -1.0f : 1.0f;
          q0 = fmaf(sgn * pq0, s0.x, q0 * c0.x); q1 = fmaf(sgn * pq1, s0.y, q1 * c0.y);
          q2 = fmaf(sgn * pq2, s1.x, q2 * c1.x); q3 = fmaf(sgn * pq3, s1.y, q3 * c1.y);
          k0 = fmaf(sgn * pk0, s0.x, k0 * c0.x); k1 = fmaf(sgn * pk1, s0.y, k1 * c0.y);
          k2 = fmaf(sgn * pk2, s1.x, k2 * c1.x); k3 = fmaf(sgn * pk3, s1.y, k3 * c1.y);
        }
      }
      q_dst[lane] = make_uint2(pack_bf16x2_u32(q0, q1), pack_bf16x2_u32(q2, q3));
      k_dst[lane] = make_uint2(pack_bf16x2_u32(k0, k1), pack_bf16x2_u32(k2, k3));
      if constexpr (COMPUTE_MEAN) {
        mq[0] += q0; mq[1] += q1; mq[2] += q2; mq[3] += q3;
        mk[0] += k0; mk[1] += k1; mk[2] += k2; mk[3] += k3;
      }
    } else if (m < S_pad) {
      q_dst[lane] = make_uint2(0u, 0u);
      k_dst[lane] = make_uint2(0u, 0u);
      v_dst[lane] = make_uint2(0u, 0u);
    }
  });

  if constexpr (COMPUTE_MEAN) {
    __shared__ float smem_q[8][128];
    __shared__ float smem_k[8][128];
    const int d0 = lane * 4;
    smem_q[wid][d0 + 0] = mq[0]; smem_q[wid][d0 + 1] = mq[1]; smem_q[wid][d0 + 2] = mq[2]; smem_q[wid][d0 + 3] = mq[3];
    smem_k[wid][d0 + 0] = mk[0]; smem_k[wid][d0 + 1] = mk[1]; smem_k[wid][d0 + 2] = mk[2]; smem_k[wid][d0 + 3] = mk[3];
    __syncthreads();
    if (tid < 128) {
      float sq = smem_q[0][tid], sk = smem_k[0][tid];
      #pragma unroll
      for (int w = 1; w < 8; ++w) { sq += smem_q[w][tid]; sk += smem_k[w][tid]; }
      const int cnt = max(0, min(64, eff_len - blk * 64));
      const float inv_cnt = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
      const int num_blocks = S_pad >> 6;
      const size_t idx = (static_cast<size_t>(h) * num_blocks + blk) * 128 + tid;
      mean_Q[idx] = sq * inv_cnt;
      mean_K[idx] = sk * inv_cnt;
    }
  }
}

// High-throughput Blackwell sm_120a BF16 FlashAttention-2 (BM=64, BN=64, D=128, 4 warps/CTA, 32 KiB SMEM):
//   - Hardware 2D TMA (2 x 128B-swizzled 64x64 boxes + mbarrier) for Q, K, and V:
//     * V[kt] TMA overlaps 100% with Q@K^T + unscaled max + conditional o_acc rescale
//     * K[kt+1] TMA overlaps 100% with Softmax + P@V
//   - Zero register spills (__launch_bounds__(128, 2)); ping-pong p_buf[2][4] cuts 8 live regs
//   - Unscaled raw tile max + conditional skip-rescale + FMA ex2.approx.ftz.f32 interleaved with P@V QMMAs
//   - Single-XOR + compile-time immediate ldmatrix_x4_u32 / ldmatrix_x4_trans_u32 + fused epilogue out_scale
template <bool IS_SPARK, bool HAS_TAIL>
__global__ void __launch_bounds__(128, 2)
flash_attn_bf16_d128_sm120_kernel(
    const __nv_bfloat16* __restrict__ Q_hsd,   // [H, S_pad, 128] (< sm_90 fallback)
    const __nv_bfloat16* __restrict__ K_hsd,   // [H, S_pad, 128] (< sm_90 fallback)
    const __nv_bfloat16* __restrict__ V_hsd,   // [H, S_pad, 128] (< sm_90 fallback)
    __grid_constant__ const CUtensorMap tma_Q,
    __grid_constant__ const CUtensorMap tma_K,
    __grid_constant__ const CUtensorMap tma_V,
    const uint16_t* __restrict__ mask_buf,     // Spark only: [H, mask_blocks, mask_row_stride]
    __nv_bfloat16* __restrict__ O_shd,         // [S, H, 128]
    float* __restrict__ out_scale,             // Optional [1] per-tensor FP8 scale (amax / 448.0f)
    int H, int eff_len, int S_pad, int mask_blocks, int mask_row_stride, float sm_scale_log2e) {
  constexpr int BF_BM = 64;
  constexpr int BF_BN = 64;
  constexpr int D = 128;
  constexpr int HALF_BYTES = 128;

  const int qb = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;

  const int q_tile_start = qb * BF_BM;
  const int q_row0 = q_tile_start + wid * 16 + groupID;
  const int q_row1 = q_row0 + 8;

  // 2 side-by-side 128B-swizzled 64x64 halves (alignas(1024) matches hardware 128B TMA swizzle atoms).
  __shared__ alignas(1024) uint8_t smem_K[2][BF_BN * HALF_BYTES];  // 16 KiB (also stages 64x128 Q)
  __shared__ alignas(1024) uint8_t smem_V[2][BF_BN * HALF_BYTES];  // 16 KiB
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ alignas(8) uint64_t mbar_K;
  __shared__ alignas(8) uint64_t mbar_V;

  (void)Q_hsd;
  (void)K_hsd;
  (void)V_hsd;
  const int32_t head_row = static_cast<int32_t>(static_cast<size_t>(h) * S_pad);

  if (tid == 0) {
    mbarrier_init(&mbar_K, 1);
    mbarrier_init(&mbar_V, 1);
    fence_proxy_async_shared_cta();
  }
  __syncthreads();

  auto load_K_tma = [&](int tile_idx) __attribute__((always_inline)) {
    mbarrier_arrive_expect_tx(&mbar_K, 16384u);
    const int32_t row = head_row + tile_idx * BF_BN;
    tma_load_2d(&smem_K[0][0], &tma_K, &mbar_K, 0, row);
    tma_load_2d(&smem_K[1][0], &tma_K, &mbar_K, 128, row);
  };
  auto load_V_tma = [&](int tile_idx) __attribute__((always_inline)) {
    mbarrier_arrive_expect_tx(&mbar_V, 16384u);
    const int32_t row = head_row + tile_idx * BF_BN;
    tma_load_2d(&smem_V[0][0], &tma_V, &mbar_V, 0, row);
    tma_load_2d(&smem_V[1][0], &tma_V, &mbar_V, 128, row);
  };

  int num_tiles = 0;
  const uint16_t* active_blocks = nullptr;
  if constexpr (IS_SPARK) {
    const uint16_t* mask_row =
        mask_buf + (static_cast<size_t>(h) * mask_blocks + qb) * static_cast<size_t>(mask_row_stride);
    num_tiles = static_cast<int>(mask_row[0]);
    active_blocks = mask_row + 1;
  } else {
    num_tiles = (eff_len + BF_BN - 1) / BF_BN;
  }

  auto get_kt = [&](int idx) __attribute__((always_inline)) -> int {
    if constexpr (IS_SPARK) {
      return static_cast<int>(active_blocks[idx]);
    } else {
      return idx;
    }
  };
  int kt = (num_tiles > 0) ? get_kt(0) : 0;

  // 1. Stage Q [64, 128] BF16 via 2D TMA into smem_K[0..1] while overlapping V[kt0] into smem_V[0..1]!
  if (tid == 0) {
    mbarrier_arrive_expect_tx(&mbar_K, 16384u);
    tma_load_2d(&smem_K[0][0], &tma_Q, &mbar_K, 0, head_row + q_tile_start);
    tma_load_2d(&smem_K[1][0], &tma_Q, &mbar_K, 128, head_row + q_tile_start);
    if (num_tiles > 0) {
      load_V_tma(kt);
    }
  }
  mbarrier_wait_parity(&mbar_K, 0u);
#else
  (void)tma_Q;
  (void)tma_K;
  (void)tma_V;
  constexpr int ROW_BYTES = D * 2;
  const int base_row = tid >> 4;          // 0..7
  const int col_in_row = (tid & 15) << 4; // 0..240
  const int cp_hf = col_in_row >> 7;      // 0 or 1
  const int base_swiz = swizzle_128B(base_row, col_in_row & 127);

  const uint8_t* Q_head = reinterpret_cast<const uint8_t*>(Q_hsd + static_cast<size_t>(h) * S_pad * D);
  const uint8_t* K_head = reinterpret_cast<const uint8_t*>(K_hsd + static_cast<size_t>(h) * S_pad * D);
  const uint8_t* V_head = reinterpret_cast<const uint8_t*>(V_hsd + static_cast<size_t>(h) * S_pad * D);

  auto issue_tile_cp = [&](uint8_t dst_smem[2][BF_BN * HALF_BYTES], const uint8_t* src_head, int tile_idx)
      __attribute__((always_inline)) {
    const uint8_t* src_tile = src_head + static_cast<size_t>(tile_idx * BF_BN) * ROW_BYTES;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      cp_async_16B(&dst_smem[cp_hf][base_swiz + i * (8 * HALF_BYTES)],
                   src_tile + static_cast<size_t>(base_row + i * 8) * ROW_BYTES + col_in_row);
    }
    cp_async_commit();
  };

  int num_tiles = 0;
  const uint16_t* active_blocks = nullptr;
  if constexpr (IS_SPARK) {
    const uint16_t* mask_row =
        mask_buf + (static_cast<size_t>(h) * mask_blocks + qb) * static_cast<size_t>(mask_row_stride);
    num_tiles = static_cast<int>(mask_row[0]);
    active_blocks = mask_row + 1;
  } else {
    num_tiles = (eff_len + BF_BN - 1) / BF_BN;
  }
  auto get_kt = [&](int idx) __attribute__((always_inline)) -> int {
    if constexpr (IS_SPARK) {
      return static_cast<int>(active_blocks[idx]);
    } else {
      return idx;
    }
  };
  int kt = (num_tiles > 0) ? get_kt(0) : 0;

  issue_tile_cp(smem_K, Q_head, qb);
  cp_async_wait_all();
  __syncthreads();
#endif

  uint32_t q_frag[8][4];
  {
    const int m_row = wid * 16 + (lane & 15);
    const int m_sub = (lane >> 4) << 4;
    const uint32_t q_addr_h0 = smem_u32(&smem_K[0][0]) + static_cast<uint32_t>(swizzle_128B(m_row, m_sub));
    unroll_for<8>([&](auto kd_c) {
      constexpr int kd = kd_c.value;
      constexpr int hf = kd >> 2;
      constexpr int kd_h = kd & 3;
      ldmatrix_x4_u32<hf * 8192>(q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                                 q_addr_h0 ^ (static_cast<uint32_t>(kd_h) << 5));
    });
  }
  __syncthreads();

  float o_acc[16][4];
  #pragma unroll
  for (int di = 0; di < 16; ++di) {
    o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
  }
  float m0 = MASK_VAL, m1 = MASK_VAL;
  float l0 = 0.0f, l1 = 0.0f;

  if (num_tiles > 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (tid == 0) load_K_tma(kt);
#else
    issue_tile_cp(smem_K, K_head, kt);
#endif
  }

  const int k_lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int k_lane_sub = ((lane >> 3) & 1) << 4;
  const uint32_t k_addr_h0 = smem_u32(&smem_K[0][0]) + static_cast<uint32_t>(swizzle_128B(k_lane_row, k_lane_sub));

  const int v_lane_row = lane & 15;
  const int v_lane_sub = (lane >> 4) << 4;
  const uint32_t v_addr_h0 = smem_u32(&smem_V[0][0]) + static_cast<uint32_t>(swizzle_128B(v_lane_row, v_lane_sub));

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t k_phase = 1u;  // Q load consumed phase 0 of mbar_K
  uint32_t v_phase = 0u;
#endif

  for (int idx = 0; idx < num_tiles; ++idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    // Hoist V[kt] TMA BEFORE mbar_K wait (smem_V was released by previous tile's __syncthreads)!
    if (idx > 0 && tid == 0) load_V_tma(kt);
    mbarrier_wait_parity(&mbar_K, k_phase);
    k_phase ^= 1u;
#else
    cp_async_wait<0>();
    __syncthreads();
    issue_tile_cp(smem_V, V_head, kt);
#endif

    // 2a. S = Q @ K^T [16, 64] with double-buffered ldmatrix_x4_u32 (32 steps: kd=0..7 x qtr=0..3)
    float s[8][4] = {};
    {
      uint32_t kb[2][4];
      ldmatrix_x4_u32<0>(kb[0][0], kb[0][1], kb[0][2], kb[0][3], k_addr_h0);
      unroll_for<32>([&](auto step_c) {
        constexpr int step = step_c.value;
        constexpr int kd = step >> 2;
        constexpr int qtr = step & 3;
        constexpr int b = step & 1;
        if constexpr (step + 1 < 32) {
          constexpr int nkd = (step + 1) >> 2;
          constexpr int nqtr = (step + 1) & 3;
          constexpr int nhf = nkd >> 2;
          constexpr int nkd_h = nkd & 3;
          ldmatrix_x4_u32<nhf * 8192 + nqtr * 2048>(
              kb[b ^ 1][0], kb[b ^ 1][1], kb[b ^ 1][2], kb[b ^ 1][3],
              k_addr_h0 ^ (static_cast<uint32_t>(nkd_h) << 5));
        }
        mma_bf16_m16n8k16_f32(s[2 * qtr + 0][0], s[2 * qtr + 0][1], s[2 * qtr + 0][2], s[2 * qtr + 0][3],
                              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                              kb[b][0], kb[b][1],
                              s[2 * qtr + 0][0], s[2 * qtr + 0][1], s[2 * qtr + 0][2], s[2 * qtr + 0][3]);
        mma_bf16_m16n8k16_f32(s[2 * qtr + 1][0], s[2 * qtr + 1][1], s[2 * qtr + 1][2], s[2 * qtr + 1][3],
                              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                              kb[b][2], kb[b][3],
                              s[2 * qtr + 1][0], s[2 * qtr + 1][1], s[2 * qtr + 1][2], s[2 * qtr + 1][3]);
      });
    }

    // Release smem_K and launch K[next_kt] TMA to overlap with Softmax + P@V!
    __syncthreads();
    int next_kt = 0;
    if (idx + 1 < num_tiles) {
      next_kt = get_kt(idx + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
      if (tid == 0) load_K_tma(next_kt);
#else
      // Wait for V[kt] before issuing K[next_kt] on cp.async fallback.
      cp_async_wait<0>();
      __syncthreads();
      issue_tile_cp(smem_K, K_head, next_kt);
#endif
    } else {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 900)
      cp_async_wait<0>();
      __syncthreads();
#endif
    }

    // 2b. Unscaled raw tile max + tail mask + conditional online softmax rescale (overlaps with V[kt] TMA!)
    float raw_m0;
    float raw_m1;
    if constexpr (!HAS_TAIL) {
      raw_m0 = fmaxf(s[0][0], s[0][1]);
      raw_m1 = fmaxf(s[0][2], s[0][3]);
      #pragma unroll
      for (int ni = 1; ni < 8; ++ni) {
        raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
        raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
      }
    } else {
      const int k_base = kt * BF_BN;
      if (k_base + BF_BN > eff_len) {
        raw_m0 = MASK_VAL;
        raw_m1 = MASK_VAL;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int c0 = k_base + ni * 8 + tid_in_group * 2;
          if (c0 >= eff_len) { s[ni][0] = MASK_VAL; s[ni][2] = MASK_VAL; }
          if (c0 + 1 >= eff_len) { s[ni][1] = MASK_VAL; s[ni][3] = MASK_VAL; }
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      } else {
        raw_m0 = fmaxf(s[0][0], s[0][1]);
        raw_m1 = fmaxf(s[0][2], s[0][3]);
        #pragma unroll
        for (int ni = 1; ni < 8; ++ni) {
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      }
    }
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 1));
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 2));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 1));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 2));

    const float tm0 = (!HAS_TAIL || raw_m0 > MASK_HALF) ? (raw_m0 * sm_scale_log2e) : MASK_VAL;
    const float tm1 = (!HAS_TAIL || raw_m1 > MASK_HALF) ? (raw_m1 * sm_scale_log2e) : MASK_VAL;
    const float m0_new = fmaxf(m0, tm0);
    const float m1_new = fmaxf(m1, tm1);

    if (m0_new > m0 && m0 > MASK_HALF) {
      const float alpha0 = ex2_approx(m0 - m0_new);
      l0 *= alpha0;
      #pragma unroll
      for (int di = 0; di < 16; ++di) {
        o_acc[di][0] *= alpha0;
        o_acc[di][1] *= alpha0;
      }
    }
    if (m1_new > m1 && m1 > MASK_HALF) {
      const float alpha1 = ex2_approx(m1 - m1_new);
      l1 *= alpha1;
      #pragma unroll
      for (int di = 0; di < 16; ++di) {
        o_acc[di][2] *= alpha1;
        o_acc[di][3] *= alpha1;
      }
    }
    m0 = m0_new;
    m1 = m1_new;

    const float sc0_eff = (!HAS_TAIL || m0 > MASK_HALF) ? sm_scale_log2e : 0.0f;
    const float sc1_eff = (!HAS_TAIL || m1 > MASK_HALF) ? sm_scale_log2e : 0.0f;
    const float neg_m0 = (!HAS_TAIL || m0 > MASK_HALF) ? (-m0) : -1e9f;
    const float neg_m1 = (!HAS_TAIL || m1 > MASK_HALF) ? (-m1) : -1e9f;

    auto exp_and_pack_q = [&](int kv_idx, int q, uint32_t& dst) __attribute__((always_inline)) {
      const int n = 2 * kv_idx + (q >> 1);
      if ((q & 1) == 0) {
        const float a = ex2_approx(fmaf(s[n][0], sc0_eff, neg_m0));
        const float b = ex2_approx(fmaf(s[n][1], sc0_eff, neg_m0));
        l0 += a + b;
        dst = pack_bf16x2_u32(a, b);
      } else {
        const float a = ex2_approx(fmaf(s[n][2], sc1_eff, neg_m1));
        const float b = ex2_approx(fmaf(s[n][3], sc1_eff, neg_m1));
        l1 += a + b;
        dst = pack_bf16x2_u32(a, b);
      }
    };

    // Hoist kv=0 SFU ex2+pack BEFORE mbar_V wait so it hides behind V[kt] TMA latency!
    uint32_t p_buf[2][4];
    exp_and_pack_q(0, 0, p_buf[0][0]);
    exp_and_pack_q(0, 1, p_buf[0][1]);
    exp_and_pack_q(0, 2, p_buf[0][2]);
    exp_and_pack_q(0, 3, p_buf[0][3]);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    mbarrier_wait_parity(&mbar_V, v_phase);
    v_phase ^= 1u;
#endif

    // 2c. Fine-grained 4-way interleaved SFU FMA ex2_approx + ping-pong p_buf[2][4] + ldmatrix_x4_trans_u32 P@V MMAs
    {
      uint32_t vb[2][4];
      ldmatrix_x4_trans_u32<0>(vb[0][0], vb[0][1], vb[0][2], vb[0][3], v_addr_h0);

      unroll_for<32>([&](auto step_c) {
        constexpr int step = step_c.value;
        constexpr int kv = step >> 3;
        constexpr int dp = step & 7;
        constexpr int b = step & 1;
        constexpr int pb = kv & 1;
        if constexpr (step + 1 < 32) {
          constexpr int nkv = (step + 1) >> 3;
          constexpr int ndp = (step + 1) & 7;
          constexpr int nhf = ndp >> 2;
          constexpr int ndp_h = ndp & 3;
          ldmatrix_x4_trans_u32<nhf * 8192 + nkv * 2048>(
              vb[b ^ 1][0], vb[b ^ 1][1], vb[b ^ 1][2], vb[b ^ 1][3],
              v_addr_h0 ^ (static_cast<uint32_t>(ndp_h) << 5));
        }
        mma_bf16_m16n8k16_f32(o_acc[2 * dp + 0][0], o_acc[2 * dp + 0][1], o_acc[2 * dp + 0][2], o_acc[2 * dp + 0][3],
                              p_buf[pb][0], p_buf[pb][1], p_buf[pb][2], p_buf[pb][3],
                              vb[b][0], vb[b][1],
                              o_acc[2 * dp + 0][0], o_acc[2 * dp + 0][1], o_acc[2 * dp + 0][2], o_acc[2 * dp + 0][3]);
        mma_bf16_m16n8k16_f32(o_acc[2 * dp + 1][0], o_acc[2 * dp + 1][1], o_acc[2 * dp + 1][2], o_acc[2 * dp + 1][3],
                              p_buf[pb][0], p_buf[pb][1], p_buf[pb][2], p_buf[pb][3],
                              vb[b][2], vb[b][3],
                              o_acc[2 * dp + 1][0], o_acc[2 * dp + 1][1], o_acc[2 * dp + 1][2], o_acc[2 * dp + 1][3]);
        if constexpr (kv + 1 < 4) {
          if constexpr (dp == 0) exp_and_pack_q(kv + 1, 0, p_buf[pb ^ 1][0]);
          else if constexpr (dp == 2) exp_and_pack_q(kv + 1, 1, p_buf[pb ^ 1][1]);
          else if constexpr (dp == 4) exp_and_pack_q(kv + 1, 2, p_buf[pb ^ 1][2]);
          else if constexpr (dp == 6) exp_and_pack_q(kv + 1, 3, p_buf[pb ^ 1][3]);
        }
      });
    }

    if (idx + 1 < num_tiles) {
      __syncthreads();
    }
    kt = next_kt;
  }

  // 3. Epilogue: single quad reduction for l0/l1, store BF16 O_shd [S, H, 128], optional out_scale.
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  float local_amax = 0.0f;
  if (!HAS_TAIL || q_row0 < eff_len) {
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(O_shd + (static_cast<size_t>(q_row0) * H + h) * D);
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
      const float v0 = o_acc[di][0] * inv_l0;
      const float v1 = o_acc[di][1] * inv_l0;
      dst0[di * 4 + tid_in_group] = pack_bf16x2_u32(v0, v1);
      if (out_scale != nullptr) local_amax = fmaxf(local_amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
  }
  if (!HAS_TAIL || q_row1 < eff_len) {
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(O_shd + (static_cast<size_t>(q_row1) * H + h) * D);
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
      const float v2 = o_acc[di][2] * inv_l1;
      const float v3 = o_acc[di][3] * inv_l1;
      dst1[di * 4 + tid_in_group] = pack_bf16x2_u32(v2, v3);
      if (out_scale != nullptr) local_amax = fmaxf(local_amax, fmaxf(fabsf(v2), fabsf(v3)));
    }
  }

  if (out_scale != nullptr) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
    }
    float* smem_amax = reinterpret_cast<float*>(&smem_K[0][0]);
    if (lane == 0) smem_amax[wid] = local_amax;
    __syncthreads();
    if (wid == 0) {
      float bmax = (lane < 4) ? smem_amax[lane] : 0.0f;
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
      if (lane == 0) {
        const float sc = fmaxf(bmax * (1.0f / 448.0f), 1e-12f);
        atomicMax(reinterpret_cast<uint32_t*>(out_scale), __float_as_uint(sc));
      }
    }
  }
}

// Peak-throughput Blackwell sm_120a Dense BF16 FlashAttention-2 (BM=128, BN=64, D=128, 8 warps/CTA, 64 KiB dyn SMEM):
//   - 2x lower K/V L2/GDDR7 bandwidth vs BM=64 (128 Q-rows share each 64-token K/V tile)
//   - Double-buffered 2D TMA K+V (1 __syncthreads()/tile, full-tile TMA latency hiding)
//   - Zero register spills (~196 regs, 1 CTA/SM = 8 warps/SM) + fine-grained 4-way SFU/MMA interleaving
template <bool HAS_TAIL>
__global__ void __launch_bounds__(256, 1)
flash_attn_bf16_d128_dense_bm128_sm120_kernel(
    __grid_constant__ const CUtensorMap tma_Q,
    __grid_constant__ const CUtensorMap tma_K,
    __grid_constant__ const CUtensorMap tma_V,
    __nv_bfloat16* __restrict__ O_shd,  // [S, H, 128]
    float* __restrict__ out_scale,      // Optional [1] per-tensor FP8 scale (amax / 448.0f)
    int H, int eff_len, int S_pad, float sm_scale_log2e) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BF_BM = 128;
  constexpr int BF_BN = 64;
  constexpr int D = 128;
  constexpr int HALF_BYTES = 128;

  const int qb = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;

  const int q_tile_start = qb * BF_BM;
  const int q_row0 = q_tile_start + wid * 16 + groupID;
  const int q_row1 = q_row0 + 8;

  // 65,568 B dynamic SMEM: 32 KiB double-buffered K (also stages 128x128 Q) + 32 KiB double-buffered V + 24 B mbar.
  extern __shared__ __align__(1024) uint8_t dyn_smem[];
  auto smem_K = reinterpret_cast<uint8_t (*)[2][BF_BN * HALF_BYTES]>(dyn_smem);
  auto smem_V = reinterpret_cast<uint8_t (*)[2][BF_BN * HALF_BYTES]>(dyn_smem + 32768);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(dyn_smem + 65536);
  uint64_t& mbar_Q = *reinterpret_cast<uint64_t*>(dyn_smem + 65552);

  const int32_t head_row = static_cast<int32_t>(static_cast<size_t>(h) * S_pad);
  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_init(&mbar_Q, 1);
    fence_proxy_async_shared_cta();
  }
  __syncthreads();

  auto load_KV = [&](int ti, int st) __attribute__((always_inline)) {
    mbarrier_arrive_expect_tx(&mbar[st], 32768u);
    const int32_t row = head_row + ti * BF_BN;
    tma_load_2d(&smem_K[st][0][0], &tma_K, &mbar[st], 0, row);
    tma_load_2d(&smem_K[st][1][0], &tma_K, &mbar[st], 128, row);
    tma_load_2d(&smem_V[st][0][0], &tma_V, &mbar[st], 0, row);
    tma_load_2d(&smem_V[st][1][0], &tma_V, &mbar[st], 128, row);
  };

  // 1. Stage Q [128, 128] BF16 into smem_K[0..1] (32 KiB) -> q_frag[8][4].
  if (tid == 0) {
    const int32_t r0 = head_row + q_tile_start;
    const bool has_hi = (q_tile_start + 64 < S_pad);
    mbarrier_arrive_expect_tx(&mbar_Q, has_hi ? 32768u : 16384u);
    tma_load_2d(&smem_K[0][0][0], &tma_Q, &mbar_Q, 0, r0);
    tma_load_2d(&smem_K[0][1][0], &tma_Q, &mbar_Q, 128, r0);
    if (has_hi) {
      tma_load_2d(&smem_K[1][0][0], &tma_Q, &mbar_Q, 0, r0 + 64);
      tma_load_2d(&smem_K[1][1][0], &tma_Q, &mbar_Q, 128, r0 + 64);
    }
  }
  mbarrier_wait_parity(&mbar_Q, 0u);

  uint32_t q_frag[8][4];
  {
    const int q_stage = wid >> 2;
    const int q_row_in_stage = (wid & 3) * 16 + (lane & 15);
    const int m_sub = (lane >> 4) << 4;
    const uint32_t q_addr_h0 =
        smem_u32(&smem_K[q_stage][0][0]) + static_cast<uint32_t>(swizzle_128B(q_row_in_stage, m_sub));
    unroll_for<8>([&](auto kd_c) {
      constexpr int kd = kd_c.value;
      constexpr int hf = kd >> 2;
      constexpr int kd_h = kd & 3;
      ldmatrix_x4_u32<hf * 8192>(q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                                 q_addr_h0 ^ (static_cast<uint32_t>(kd_h) << 5));
    });
  }
  __syncthreads();

  const int num_tiles = (eff_len + BF_BN - 1) / BF_BN;
  if (num_tiles > 0 && tid == 0) {
    load_KV(0, 0);
  }

  float o_acc[16][4];
  #pragma unroll
  for (int di = 0; di < 16; ++di) {
    o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
  }
  float m0 = MASK_VAL, m1 = MASK_VAL;
  float l0 = 0.0f, l1 = 0.0f;

  const uint32_t k_off = static_cast<uint32_t>(swizzle_128B(((lane >> 4) << 3) + (lane & 7), ((lane >> 3) & 1) << 4));
  const uint32_t v_off = static_cast<uint32_t>(swizzle_128B(lane & 15, (lane >> 4) << 4));
  const uint32_t ka0 = smem_u32(&smem_K[0][0][0]) + k_off;
  const uint32_t ka1 = smem_u32(&smem_K[1][0][0]) + k_off;
  const uint32_t va0 = smem_u32(&smem_V[0][0][0]) + v_off;
  const uint32_t va1 = smem_u32(&smem_V[1][0][0]) + v_off;

  for (int kt = 0; kt < num_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < num_tiles && tid == 0) {
      load_KV(kt + 1, nxt);
    }
    mbarrier_wait_parity(&mbar[cur], static_cast<uint32_t>((kt >> 1) & 1));

    const uint32_t ka = (cur == 0) ? ka0 : ka1;
    const uint32_t va = (cur == 0) ? va0 : va1;

    // 2a. S = Q @ K^T [16, 64]
    float s[8][4] = {};
    {
      uint32_t kb[2][4];
      ldmatrix_x4_u32<0>(kb[0][0], kb[0][1], kb[0][2], kb[0][3], ka);
      unroll_for<32>([&](auto step_c) {
        constexpr int step = step_c.value;
        constexpr int kd = step >> 2;
        constexpr int qtr = step & 3;
        constexpr int b = step & 1;
        if constexpr (step + 1 < 32) {
          constexpr int nkd = (step + 1) >> 2;
          constexpr int nqtr = (step + 1) & 3;
          constexpr int nhf = nkd >> 2;
          constexpr int nkd_h = nkd & 3;
          ldmatrix_x4_u32<nhf * 8192 + nqtr * 2048>(
              kb[b ^ 1][0], kb[b ^ 1][1], kb[b ^ 1][2], kb[b ^ 1][3],
              ka ^ (static_cast<uint32_t>(nkd_h) << 5));
        }
        mma_bf16_m16n8k16_f32(s[2 * qtr + 0][0], s[2 * qtr + 0][1], s[2 * qtr + 0][2], s[2 * qtr + 0][3],
                              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                              kb[b][0], kb[b][1],
                              s[2 * qtr + 0][0], s[2 * qtr + 0][1], s[2 * qtr + 0][2], s[2 * qtr + 0][3]);
        mma_bf16_m16n8k16_f32(s[2 * qtr + 1][0], s[2 * qtr + 1][1], s[2 * qtr + 1][2], s[2 * qtr + 1][3],
                              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                              kb[b][2], kb[b][3],
                              s[2 * qtr + 1][0], s[2 * qtr + 1][1], s[2 * qtr + 1][2], s[2 * qtr + 1][3]);
      });
    }

    // 2b. Unscaled raw tile max + tail mask + conditional rescale
    float raw_m0;
    float raw_m1;
    if constexpr (!HAS_TAIL) {
      raw_m0 = fmaxf(s[0][0], s[0][1]);
      raw_m1 = fmaxf(s[0][2], s[0][3]);
      #pragma unroll
      for (int ni = 1; ni < 8; ++ni) {
        raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
        raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
      }
    } else {
      const int k_base = kt * BF_BN;
      if (k_base + BF_BN > eff_len) {
        raw_m0 = MASK_VAL;
        raw_m1 = MASK_VAL;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int c0 = k_base + ni * 8 + tid_in_group * 2;
          if (c0 >= eff_len) { s[ni][0] = MASK_VAL; s[ni][2] = MASK_VAL; }
          if (c0 + 1 >= eff_len) { s[ni][1] = MASK_VAL; s[ni][3] = MASK_VAL; }
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      } else {
        raw_m0 = fmaxf(s[0][0], s[0][1]);
        raw_m1 = fmaxf(s[0][2], s[0][3]);
        #pragma unroll
        for (int ni = 1; ni < 8; ++ni) {
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      }
    }
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 1));
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 2));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 1));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 2));

    const float tm0 = (!HAS_TAIL || raw_m0 > MASK_HALF) ? (raw_m0 * sm_scale_log2e) : MASK_VAL;
    const float tm1 = (!HAS_TAIL || raw_m1 > MASK_HALF) ? (raw_m1 * sm_scale_log2e) : MASK_VAL;
    const float m0_new = fmaxf(m0, tm0);
    const float m1_new = fmaxf(m1, tm1);

    if (m0_new > m0 && m0 > MASK_HALF) {
      const float alpha0 = ex2_approx(m0 - m0_new);
      l0 *= alpha0;
      #pragma unroll
      for (int di = 0; di < 16; ++di) {
        o_acc[di][0] *= alpha0;
        o_acc[di][1] *= alpha0;
      }
    }
    if (m1_new > m1 && m1 > MASK_HALF) {
      const float alpha1 = ex2_approx(m1 - m1_new);
      l1 *= alpha1;
      #pragma unroll
      for (int di = 0; di < 16; ++di) {
        o_acc[di][2] *= alpha1;
        o_acc[di][3] *= alpha1;
      }
    }
    m0 = m0_new;
    m1 = m1_new;

    const float sc0_eff = (!HAS_TAIL || m0 > MASK_HALF) ? sm_scale_log2e : 0.0f;
    const float sc1_eff = (!HAS_TAIL || m1 > MASK_HALF) ? sm_scale_log2e : 0.0f;
    const float neg_m0 = (!HAS_TAIL || m0 > MASK_HALF) ? (-m0) : -1e9f;
    const float neg_m1 = (!HAS_TAIL || m1 > MASK_HALF) ? (-m1) : -1e9f;

    auto exp_and_pack_q = [&](int kv_idx, int q, uint32_t& dst) __attribute__((always_inline)) {
      const int n = 2 * kv_idx + (q >> 1);
      if ((q & 1) == 0) {
        const float a = ex2_approx(fmaf(s[n][0], sc0_eff, neg_m0));
        const float b = ex2_approx(fmaf(s[n][1], sc0_eff, neg_m0));
        l0 += a + b;
        dst = pack_bf16x2_u32(a, b);
      } else {
        const float a = ex2_approx(fmaf(s[n][2], sc1_eff, neg_m1));
        const float b = ex2_approx(fmaf(s[n][3], sc1_eff, neg_m1));
        l1 += a + b;
        dst = pack_bf16x2_u32(a, b);
      }
    };

    // 2c. Fine-grained 4-way interleaved SFU ex2_approx + P@V MMAs
    {
      uint32_t vb[2][4];
      uint32_t p_buf[2][4];
      ldmatrix_x4_trans_u32<0>(vb[0][0], vb[0][1], vb[0][2], vb[0][3], va);
      exp_and_pack_q(0, 0, p_buf[0][0]);
      exp_and_pack_q(0, 1, p_buf[0][1]);
      exp_and_pack_q(0, 2, p_buf[0][2]);
      exp_and_pack_q(0, 3, p_buf[0][3]);

      unroll_for<32>([&](auto step_c) {
        constexpr int step = step_c.value;
        constexpr int kv = step >> 3;
        constexpr int dp = step & 7;
        constexpr int b = step & 1;
        constexpr int pb = kv & 1;
        if constexpr (step + 1 < 32) {
          constexpr int nkv = (step + 1) >> 3;
          constexpr int ndp = (step + 1) & 7;
          constexpr int nhf = ndp >> 2;
          constexpr int ndp_h = ndp & 3;
          ldmatrix_x4_trans_u32<nhf * 8192 + nkv * 2048>(
              vb[b ^ 1][0], vb[b ^ 1][1], vb[b ^ 1][2], vb[b ^ 1][3],
              va ^ (static_cast<uint32_t>(ndp_h) << 5));
        }
        mma_bf16_m16n8k16_f32(o_acc[2 * dp + 0][0], o_acc[2 * dp + 0][1], o_acc[2 * dp + 0][2], o_acc[2 * dp + 0][3],
                              p_buf[pb][0], p_buf[pb][1], p_buf[pb][2], p_buf[pb][3],
                              vb[b][0], vb[b][1],
                              o_acc[2 * dp + 0][0], o_acc[2 * dp + 0][1], o_acc[2 * dp + 0][2], o_acc[2 * dp + 0][3]);
        mma_bf16_m16n8k16_f32(o_acc[2 * dp + 1][0], o_acc[2 * dp + 1][1], o_acc[2 * dp + 1][2], o_acc[2 * dp + 1][3],
                              p_buf[pb][0], p_buf[pb][1], p_buf[pb][2], p_buf[pb][3],
                              vb[b][2], vb[b][3],
                              o_acc[2 * dp + 1][0], o_acc[2 * dp + 1][1], o_acc[2 * dp + 1][2], o_acc[2 * dp + 1][3]);
        if constexpr (kv + 1 < 4) {
          if constexpr (dp == 0) exp_and_pack_q(kv + 1, 0, p_buf[pb ^ 1][0]);
          else if constexpr (dp == 2) exp_and_pack_q(kv + 1, 1, p_buf[pb ^ 1][1]);
          else if constexpr (dp == 4) exp_and_pack_q(kv + 1, 2, p_buf[pb ^ 1][2]);
          else if constexpr (dp == 6) exp_and_pack_q(kv + 1, 3, p_buf[pb ^ 1][3]);
        }
      });
    }

    if (kt + 1 < num_tiles) {
      __syncthreads();
    }
  }

  // 3. Epilogue: quad reduction for l0/l1, write BF16 O_shd [S, H, 128], optional 8-warp out_scale.
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  float local_amax = 0.0f;
  if (!HAS_TAIL || q_row0 < eff_len) {
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(O_shd + (static_cast<size_t>(q_row0) * H + h) * D);
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
      const float v0 = o_acc[di][0] * inv_l0;
      const float v1 = o_acc[di][1] * inv_l0;
      dst0[di * 4 + tid_in_group] = pack_bf16x2_u32(v0, v1);
      if (out_scale != nullptr) local_amax = fmaxf(local_amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
  }
  if (!HAS_TAIL || q_row1 < eff_len) {
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(O_shd + (static_cast<size_t>(q_row1) * H + h) * D);
    #pragma unroll
    for (int di = 0; di < 16; ++di) {
      const float v2 = o_acc[di][2] * inv_l1;
      const float v3 = o_acc[di][3] * inv_l1;
      dst1[di * 4 + tid_in_group] = pack_bf16x2_u32(v2, v3);
      if (out_scale != nullptr) local_amax = fmaxf(local_amax, fmaxf(fabsf(v2), fabsf(v3)));
    }
  }

  if (out_scale != nullptr) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
    }
    __syncthreads();
    float* smem_amax = reinterpret_cast<float*>(dyn_smem);
    if (lane == 0) smem_amax[wid] = local_amax;
    __syncthreads();
    if (wid == 0) {
      float bmax = (lane < 8) ? smem_amax[lane] : 0.0f;
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 4));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
      if (lane == 0) {
        const float sc = fmaxf(bmax * (1.0f / 448.0f), 1e-12f);
        atomicMax(reinterpret_cast<uint32_t*>(out_scale), __float_as_uint(sc));
      }
    }
  }
#else
  (void)tma_Q; (void)tma_K; (void)tma_V; (void)O_shd; (void)out_scale;
  (void)H; (void)eff_len; (void)S_pad; (void)sm_scale_log2e;
#endif
}

}  // namespace

PreppedQkvBf16 alloc_prepped_qkv_bf16(int S, int H, int D, int valid_len, bool alloc_spark_means, Arena& scratch) {
  if (D != 128) throw std::invalid_argument("alloc_prepped_qkv_bf16: only D=128 supported");
  PreppedQkvBf16 out{};
  out.S = S;
  out.H = H;
  out.D = D;
  out.eff_len = (valid_len > 0) ? std::min(valid_len, S) : S;
  out.S_pad = (out.eff_len > 0) ? static_cast<int>(align_up(static_cast<size_t>(out.eff_len), 64)) : 0;
  if (out.S_pad == 0 || H <= 0) return out;

  const size_t qkv_elems = static_cast<size_t>(H) * out.S_pad * D;
  const size_t base_used = scratch.used();
  out.Q_bf16 = scratch.alloc<__nv_bfloat16>(qkv_elems);
  out.K_bf16 = scratch.alloc<__nv_bfloat16>(qkv_elems);
  out.V_bf16 = scratch.alloc<__nv_bfloat16>(qkv_elems);
  const size_t end_used = scratch.used();
  out.qkv_slab_bytes = end_used - base_used;
  if (alloc_spark_means) {
    const int num_blocks = out.S_pad / 64;
    out.mean_Q = scratch.alloc<float>(static_cast<size_t>(H) * num_blocks * D);
    out.mean_K = scratch.alloc<float>(static_cast<size_t>(H) * num_blocks * D);
  }
  return out;
}

void q_qknorm_rope_to_bf16_chunk_d128_sm120(const __nv_bfloat16* q_chunk, const __nv_bfloat16* q_norm_w,
                                            const __nv_bfloat16* rope_table, int rot_dim, float eps,
                                            int m0, int chunk_m, const PreppedQkvBf16& out, cudaStream_t stream) {
  if (out.eff_len <= 0 || chunk_m <= 0 || m0 >= out.S_pad) return;
  const int eff_chunk = std::min(chunk_m, out.S_pad - m0);
  const int num_chunk_blocks = (eff_chunk + 63) / 64;
  const dim3 grid(num_chunk_blocks, out.H);
  if (out.mean_Q != nullptr) {
    qk_chunk_qknorm_rope_to_bf16_d128_kernel<true><<<grid, 256, 0, stream>>>(
        q_chunk, q_norm_w, rope_table, rot_dim, out.Q_bf16, out.mean_Q, out.H, out.eff_len, out.S_pad, m0, chunk_m, eps);
  } else {
    qk_chunk_qknorm_rope_to_bf16_d128_kernel<false><<<grid, 256, 0, stream>>>(
        q_chunk, q_norm_w, rope_table, rot_dim, out.Q_bf16, nullptr, out.H, out.eff_len, out.S_pad, m0, chunk_m, eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void k_qknorm_rope_to_bf16_chunk_d128_sm120(const __nv_bfloat16* k_chunk, const __nv_bfloat16* k_norm_w,
                                            const __nv_bfloat16* rope_table, int rot_dim, float eps,
                                            int m0, int chunk_m, const PreppedQkvBf16& out, cudaStream_t stream) {
  if (out.eff_len <= 0 || chunk_m <= 0 || m0 >= out.S_pad) return;
  const int eff_chunk = std::min(chunk_m, out.S_pad - m0);
  const int num_chunk_blocks = (eff_chunk + 63) / 64;
  const dim3 grid(num_chunk_blocks, out.H);
  if (out.mean_K != nullptr) {
    qk_chunk_qknorm_rope_to_bf16_d128_kernel<true><<<grid, 256, 0, stream>>>(
        k_chunk, k_norm_w, rope_table, rot_dim, out.K_bf16, out.mean_K, out.H, out.eff_len, out.S_pad, m0, chunk_m, eps);
  } else {
    qk_chunk_qknorm_rope_to_bf16_d128_kernel<false><<<grid, 256, 0, stream>>>(
        k_chunk, k_norm_w, rope_table, rot_dim, out.K_bf16, nullptr, out.H, out.eff_len, out.S_pad, m0, chunk_m, eps);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void v_to_bf16_hsd_chunk_d128_sm120(const __nv_bfloat16* v_chunk, int m0, int chunk_m,
                                    const PreppedQkvBf16& out, cudaStream_t stream) {
  if (out.eff_len <= 0 || chunk_m <= 0 || m0 >= out.S_pad) return;
  const int eff_chunk = std::min(chunk_m, out.S_pad - m0);
  const int num_chunk_blocks = (eff_chunk + 63) / 64;
  const dim3 grid(num_chunk_blocks, out.H);
  v_chunk_to_bf16_hsd_d128_kernel<<<grid, 256, 0, stream>>>(
      v_chunk, out.V_bf16, out.H, out.eff_len, out.S_pad, m0, chunk_m);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void v_to_bf16_hsd_d128_sm120(const __nv_bfloat16* v_buf, const PreppedQkvBf16& out, cudaStream_t stream) {
  if (out.eff_len <= 0) return;
  const int num_blocks = out.S_pad / 64;
  const dim3 grid(num_blocks, out.H);
  v_shd_to_hsd_bf16_d128_kernel<<<grid, 256, 0, stream>>>(v_buf, out.V_bf16, out.H, out.eff_len, out.S_pad);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void qkv_split_qknorm_rope_to_bf16_sm120(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                         const __nv_bfloat16* k_norm_w, const __nv_bfloat16* rope_table,
                                         int rot_dim, float eps, bool head_interleaved_qkv,
                                         const PreppedQkvBf16& out, cudaStream_t stream) {
  if (out.eff_len <= 0) return;
  const int num_blocks = out.S_pad / 64;
  const dim3 grid(num_blocks, out.H);
  const bool need_means = (out.mean_Q != nullptr && out.mean_K != nullptr);
  if (head_interleaved_qkv) {
    if (need_means) {
      qkv_split_qknorm_rope_to_bf16_d128_kernel<true, true><<<grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim, out.Q_bf16, out.K_bf16, out.V_bf16, out.mean_Q, out.mean_K,
          out.H, out.eff_len, out.S_pad, eps);
    } else {
      qkv_split_qknorm_rope_to_bf16_d128_kernel<true, false><<<grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim, out.Q_bf16, out.K_bf16, out.V_bf16, nullptr, nullptr,
          out.H, out.eff_len, out.S_pad, eps);
    }
  } else {
    if (need_means) {
      qkv_split_qknorm_rope_to_bf16_d128_kernel<false, true><<<grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim, out.Q_bf16, out.K_bf16, out.V_bf16, out.mean_Q, out.mean_K,
          out.H, out.eff_len, out.S_pad, eps);
    } else {
      qkv_split_qknorm_rope_to_bf16_d128_kernel<false, false><<<grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim, out.Q_bf16, out.K_bf16, out.V_bf16, nullptr, nullptr,
          out.H, out.eff_len, out.S_pad, eps);
    }
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void attend_dense_bf16_prepped_sm120(const PreppedQkvBf16& qkv_bf16, __nv_bfloat16* O,
                                     float* out_scale, cudaStream_t stream) {
  if (qkv_bf16.S <= 0 || qkv_bf16.H <= 0) return;
  if (qkv_bf16.eff_len <= 0) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(O, 0, static_cast<size_t>(qkv_bf16.S) * qkv_bf16.H * 128 * sizeof(__nv_bfloat16), stream));
    if (out_scale != nullptr) {
      set_min_scale_attn_kernel<><<<1, 1, 0, stream>>>(out_scale);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }
  if (out_scale != nullptr) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  }
  const float sm_scale_log2e = (1.0f / std::sqrt(128.0f)) * LOG2E;
  CUtensorMap tma_Q{}, tma_K{}, tma_V{};
  make_bf16_qkv_tma_descs<128, 64>(tma_Q, tma_K, tma_V, qkv_bf16.Q_bf16, qkv_bf16.K_bf16, qkv_bf16.V_bf16,
                                   /*B=*/1, qkv_bf16.H, qkv_bf16.S_pad);
  if (device_supports_tma()) {
    constexpr int kDynSmem = 65568;
    static const bool configured = []() {
      H3CUDA_CUDA_CHECK(cudaFuncSetAttribute(
          flash_attn_bf16_d128_dense_bm128_sm120_kernel<false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmem));
      H3CUDA_CUDA_CHECK(cudaFuncSetAttribute(
          flash_attn_bf16_d128_dense_bm128_sm120_kernel<true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmem));
      return true;
    }();
    (void)configured;
    const dim3 grid_128((qkv_bf16.S_pad + 127) / 128, qkv_bf16.H);
    if ((qkv_bf16.eff_len & 127) == 0) {
      flash_attn_bf16_d128_dense_bm128_sm120_kernel<false><<<grid_128, 256, kDynSmem, stream>>>(
          tma_Q, tma_K, tma_V, O, out_scale, qkv_bf16.H, qkv_bf16.eff_len, qkv_bf16.S_pad, sm_scale_log2e);
    } else {
      flash_attn_bf16_d128_dense_bm128_sm120_kernel<true><<<grid_128, 256, kDynSmem, stream>>>(
          tma_Q, tma_K, tma_V, O, out_scale, qkv_bf16.H, qkv_bf16.eff_len, qkv_bf16.S_pad, sm_scale_log2e);
    }
  } else {
    const int num_blocks = qkv_bf16.S_pad / 64;
    const dim3 grid(num_blocks, qkv_bf16.H);
    if ((qkv_bf16.eff_len & 63) == 0) {
      flash_attn_bf16_d128_sm120_kernel<false, false><<<grid, 128, 0, stream>>>(
          qkv_bf16.Q_bf16, qkv_bf16.K_bf16, qkv_bf16.V_bf16, tma_Q, tma_K, tma_V, nullptr, O, out_scale,
          qkv_bf16.H, qkv_bf16.eff_len, qkv_bf16.S_pad, 0, 0, sm_scale_log2e);
    } else {
      flash_attn_bf16_d128_sm120_kernel<false, true><<<grid, 128, 0, stream>>>(
          qkv_bf16.Q_bf16, qkv_bf16.K_bf16, qkv_bf16.V_bf16, tma_Q, tma_K, tma_V, nullptr, O, out_scale,
          qkv_bf16.H, qkv_bf16.eff_len, qkv_bf16.S_pad, 0, 0, sm_scale_log2e);
    }
  }
  if (qkv_bf16.eff_len < qkv_bf16.S) {
    launch_zero_tail_bf16(O, 1, qkv_bf16.S, qkv_bf16.eff_len, qkv_bf16.H, 128, stream);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void attend_spark_bf16_prepped_sm120(const PreppedQkvBf16& qkv_bf16, __nv_bfloat16* O,
                                     const SparkConfig& cfg, float* out_scale,
                                     Arena& scratch, cudaStream_t stream, BlasEngine* blas) {
  if (qkv_bf16.S <= 0 || qkv_bf16.H <= 0) return;
  if (cfg.block_size != BM) {
    throw std::invalid_argument("attend_spark_bf16_prepped_sm120: unsupported block_size (expected 64)");
  }
  if (qkv_bf16.eff_len <= 0) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(O, 0, static_cast<size_t>(qkv_bf16.S) * qkv_bf16.H * 128 * sizeof(__nv_bfloat16), stream));
    if (out_scale != nullptr) {
      set_min_scale_attn_kernel<><<<1, 1, 0, stream>>>(out_scale);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }

  Arena::Scope scope(scratch);
  const int S = qkv_bf16.S;
  const int H = qkv_bf16.H;
  const int eff_len = qkv_bf16.eff_len;
  const int S_pad = qkv_bf16.S_pad;
  const int num_blocks = S_pad / BM;
  if (num_blocks > 65535) {
    throw std::invalid_argument("attend_spark_bf16_prepped_sm120: sequence too long for uint16_t block IDs");
  }

  const int mask_blocks = num_blocks;
  const int mask_row_stride =
      spark_mask_row_stride(eff_len, cfg.topk_ratio, cfg.block_size, cfg.pinned_prefix_blocks);
  uint16_t* mask_buf = scratch.alloc<uint16_t>(static_cast<size_t>(H) * mask_blocks * mask_row_stride);

  const int k_sel = compute_spark_k_sel(num_blocks, cfg.topk_ratio, cfg.pinned_prefix_blocks);
  if (k_sel < num_blocks && (qkv_bf16.mean_Q == nullptr || qkv_bf16.mean_K == nullptr)) {
    throw std::invalid_argument("attend_spark_bf16_prepped_sm120: mean_Q/mean_K required when computing Spark mask");
  }
  launch_spark_topk_u16<128>(qkv_bf16.mean_Q, qkv_bf16.mean_K, mask_buf, H, num_blocks, mask_blocks,
                             mask_row_stride, k_sel, cfg.pinned_prefix_blocks, blas, scratch, stream);

  if (out_scale != nullptr) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  }

  const float sm_scale_log2e = (1.0f / std::sqrt(128.0f)) * LOG2E;
  const dim3 grid(num_blocks, H);
  CUtensorMap tma_Q{}, tma_K{}, tma_V{};
  make_bf16_qkv_tma_descs<128, 64>(tma_Q, tma_K, tma_V, qkv_bf16.Q_bf16, qkv_bf16.K_bf16, qkv_bf16.V_bf16,
                                   /*B=*/1, H, S_pad);
  if ((eff_len & 63) == 0) {
    flash_attn_bf16_d128_sm120_kernel<true, false><<<grid, 128, 0, stream>>>(
        qkv_bf16.Q_bf16, qkv_bf16.K_bf16, qkv_bf16.V_bf16, tma_Q, tma_K, tma_V, mask_buf, O, out_scale,
        H, eff_len, S_pad, mask_blocks, mask_row_stride, sm_scale_log2e);
  } else {
    flash_attn_bf16_d128_sm120_kernel<true, true><<<grid, 128, 0, stream>>>(
        qkv_bf16.Q_bf16, qkv_bf16.K_bf16, qkv_bf16.V_bf16, tma_Q, tma_K, tma_V, mask_buf, O, out_scale,
        H, eff_len, S_pad, mask_blocks, mask_row_stride, sm_scale_log2e);
  }
  if (eff_len < S) {
    launch_zero_tail_bf16(O, 1, S, eff_len, H, 128, stream);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
// Zero-Quantization Blackwell sm_120a BF16 FlashAttention-2 for D=64 (Video VAE)
// =============================================================================
namespace {

// 1-pass head-interleaved QKV [B, N, H, 3*64] -> unit QK-RMSNorm + 3D GPT-NeoX RoPE -> Q/K/V [B, H, S_pad, 64] BF16.
// Grid: (num_tiles, H, B), Block: 256 (32 subgroups of 8 threads, 2 iterations = 64 tokens/tile).
__global__ void __launch_bounds__(256)
fused_qkv_to_bf16_d64_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [B, N, H, 3 * 64]
    const __nv_bfloat16* __restrict__ rope_table,  // optional [N, rot_dim]
    int rot_dim,
    __nv_bfloat16* __restrict__ Q_bf16,            // [B, H, S_pad, 64]
    __nv_bfloat16* __restrict__ K_bf16,            // [B, H, S_pad, 64]
    __nv_bfloat16* __restrict__ V_bf16,            // [B, H, S_pad, 64]
    int N, int H, int S_pad, float eps) {
  const int kt = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int group = tid >> 3;       // 0..31 (token within 32-token half-tile)
  const int sublane = tid & 7;      // 0..7  (8 contiguous BF16 dims = 1 uint4)
  const int base_lane = lane & ~7;
  const uint32_t sub_mask = 0xFFu << base_lane;

  const size_t bh = static_cast<size_t>(b) * H + h;
  const size_t row_stride = static_cast<size_t>(H) * (3 * 64);
  const __nv_bfloat16* qkv_b = qkv + static_cast<size_t>(b) * N * row_stride;
  const size_t q_head_off = (static_cast<size_t>(h) * 3 + 0) * 64;
  const size_t k_head_off = (static_cast<size_t>(h) * 3 + 1) * 64;
  const size_t v_head_off = (static_cast<size_t>(h) * 3 + 2) * 64;

  const bool has_rope = (rope_table != nullptr && rot_dim > 0);
  const int half_chunks = rot_dim >> 4;  // 3 for rot_dim=48
  const int rot_chunks = rot_dim >> 3;   // 6 for rot_dim=48
  const bool do_rot = has_rope && (sublane < rot_chunks);
  const int r_chunk = (sublane < half_chunks) ? sublane : (sublane - half_chunks);
  const int partner_sublane =
      (sublane < half_chunks) ? (sublane + half_chunks)
                              : ((sublane < rot_chunks) ? (sublane - half_chunks) : sublane);
  const int partner_lane = base_lane + partner_sublane;
  const float sign_s = (sublane < half_chunks) ? -1.0f : 1.0f;

  unroll_for<2>([&](auto t_c) {
    constexpr int t_iter = t_c.value;
    const int n = kt * 64 + t_iter * 32 + group;
    const size_t out_row = bh * S_pad + n;
    uint4* q_dst = reinterpret_cast<uint4*>(Q_bf16 + out_row * 64);
    uint4* k_dst = reinterpret_cast<uint4*>(K_bf16 + out_row * 64);
    uint4* v_dst = reinterpret_cast<uint4*>(V_bf16 + out_row * 64);

    if (n < N) {
      const __nv_bfloat16* qkv_n = qkv_b + static_cast<size_t>(n) * row_stride;
      v_dst[sublane] = __ldg(reinterpret_cast<const uint4*>(qkv_n + v_head_off) + sublane);

      uint4 c_vec = make_uint4(0u, 0u, 0u, 0u);
      uint4 s_vec = make_uint4(0u, 0u, 0u, 0u);
      if (do_rot) {
        const uint4* rope_u4 = reinterpret_cast<const uint4*>(rope_table + static_cast<size_t>(n) * rot_dim);
        c_vec = __ldg(rope_u4 + r_chunk);
        s_vec = __ldg(rope_u4 + half_chunks + r_chunk);
      }

      auto norm_rope_pack = [&](const uint4& vec) -> uint4 {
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
        sq += __shfl_xor_sync(sub_mask, sq, 4);
        sq += __shfl_xor_sync(sub_mask, sq, 2);
        sq += __shfl_xor_sync(sub_mask, sq, 1);
        const float inv_rms = (eps >= 0.0f) ? rsqrtf(sq * (1.0f / 64.0f) + eps) : 1.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) f[j] *= inv_rms;
        if (has_rope) {
          const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&c_vec);
          const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&s_vec);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float p0 = __shfl_sync(sub_mask, f[2 * j + 0], partner_lane);
            const float p1 = __shfl_sync(sub_mask, f[2 * j + 1], partner_lane);
            if (do_rot) {
              const float2 cf = __bfloat1622float2(cb[j]);
              const float2 sf = __bfloat1622float2(sb[j]);
              f[2 * j + 0] = fmaf(p0, sign_s * sf.x, f[2 * j + 0] * cf.x);
              f[2 * j + 1] = fmaf(p1, sign_s * sf.y, f[2 * j + 1] * cf.y);
            }
          }
        }
        uint4 out_v;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          ob[j] = __floats2bfloat162_rn(f[2 * j + 0], f[2 * j + 1]);
        }
        return out_v;
      };

      const uint4 q_vec = __ldg(reinterpret_cast<const uint4*>(qkv_n + q_head_off) + sublane);
      const uint4 k_vec = __ldg(reinterpret_cast<const uint4*>(qkv_n + k_head_off) + sublane);
      q_dst[sublane] = norm_rope_pack(q_vec);
      k_dst[sublane] = norm_rope_pack(k_vec);
    } else if (n < S_pad) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      q_dst[sublane] = z;
      k_dst[sublane] = z;
      v_dst[sublane] = z;
    }
  });
}

// Zero-spill Blackwell sm_120a BF16 FlashAttention-2 for Video VAE (BM=128, BN=64, D=64, 8 warps/CTA, 32 KiB SMEM):
//   - Double-buffered 128B-swizzled 2D TMA K+V (1 __syncthreads()/tile, 2x lower K/V bandwidth vs BM=64)
//   - Zero register spills (~138 regs, __launch_bounds__(256, 1))
//   - Unscaled raw tile max + conditional skip-rescale + fine-grained 4-way interleaved SFU ex2_approx / P@V QMMAs
template <bool HAS_TAIL>
__global__ void __launch_bounds__(256, 1)
flash_attn_bf16_d64_sm120_kernel(
    const __nv_bfloat16* __restrict__ Q_bhsd,  // [B, H, S_pad, 64] (< sm_90 fallback)
    const __nv_bfloat16* __restrict__ K_bhsd,  // [B, H, S_pad, 64] (< sm_90 fallback)
    const __nv_bfloat16* __restrict__ V_bhsd,  // [B, H, S_pad, 64] (< sm_90 fallback)
    __grid_constant__ const CUtensorMap tma_Q,
    __grid_constant__ const CUtensorMap tma_K,
    __grid_constant__ const CUtensorMap tma_V,
    __nv_bfloat16* __restrict__ O_bnhd,        // [B, N, H, 64]
    int N, int H, int S_pad, float sm_scale_log2e) {
  constexpr int BF_BM = 128;
  constexpr int BF_BN = 64;
  constexpr int D = 64;
  constexpr int ROW_BYTES = D * 2;  // 128 B

  const int qb = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const size_t bh = static_cast<size_t>(b) * H + h;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;

  const int q_tile_start = qb * BF_BM;
  const int q_row0 = q_tile_start + wid * 16 + groupID;
  const int q_row1 = q_row0 + 8;

  // 32 KiB double-buffered SMEM (smem_K[0..1] also stages 128x64 Q!).
  __shared__ alignas(1024) uint8_t smem_K[2][BF_BN * ROW_BYTES];  // 16 KiB
  __shared__ alignas(1024) uint8_t smem_V[2][BF_BN * ROW_BYTES];  // 16 KiB
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ alignas(8) uint64_t mbar[2];
  __shared__ alignas(8) uint64_t mbar_Q;

  (void)Q_bhsd;
  (void)K_bhsd;
  (void)V_bhsd;
  const int32_t head_row = static_cast<int32_t>(bh * S_pad);

  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    mbarrier_init(&mbar_Q, 1);
    fence_proxy_async_shared_cta();
  }
  __syncthreads();

  auto load_KV_tma = [&](int kt, int st) __attribute__((always_inline)) {
    mbarrier_arrive_expect_tx(&mbar[st], 16384u);
    const int32_t row = head_row + kt * BF_BN;
    tma_load_2d(&smem_K[st][0], &tma_K, &mbar[st], 0, row);
    tma_load_2d(&smem_V[st][0], &tma_V, &mbar[st], 0, row);
  };

  // 1. Stage Q [128, 64] BF16 via 2D TMA into smem_K[0..1] -> q_frag[4][4].
  if (tid == 0) {
    const bool has_hi = (q_tile_start + 64 < S_pad);
    mbarrier_arrive_expect_tx(&mbar_Q, has_hi ? 16384u : 8192u);
    tma_load_2d(&smem_K[0][0], &tma_Q, &mbar_Q, 0, head_row + q_tile_start);
    if (has_hi) {
      tma_load_2d(&smem_K[1][0], &tma_Q, &mbar_Q, 0, head_row + q_tile_start + 64);
    }
  }
  mbarrier_wait_parity(&mbar_Q, 0u);
#else
  (void)tma_Q;
  (void)tma_K;
  (void)tma_V;
  const int base_row = tid >> 3;         // 0..31
  const int col_bytes = (tid & 7) << 4;  // 0..112
  const int base_swiz = swizzle_128B(base_row, col_bytes);

  const uint8_t* Q_head = reinterpret_cast<const uint8_t*>(Q_bhsd + bh * S_pad * D);
  const uint8_t* K_head = reinterpret_cast<const uint8_t*>(K_bhsd + bh * S_pad * D);
  const uint8_t* V_head = reinterpret_cast<const uint8_t*>(V_bhsd + bh * S_pad * D);

  auto load_KV_cp = [&](int kt, int st) __attribute__((always_inline)) {
    const uint8_t* K_tile = K_head + static_cast<size_t>(kt * BF_BN) * ROW_BYTES;
    const uint8_t* V_tile = V_head + static_cast<size_t>(kt * BF_BN) * ROW_BYTES;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t g_off = static_cast<size_t>(base_row + i * 32) * ROW_BYTES + col_bytes;
      const int s_off = base_swiz + i * (32 * ROW_BYTES);
      cp_async_16B(&smem_K[st][s_off], K_tile + g_off);
      cp_async_16B(&smem_V[st][s_off], V_tile + g_off);
    }
    cp_async_commit();
  };

  {
    const uint8_t* Q_lo = Q_head + static_cast<size_t>(q_tile_start) * ROW_BYTES;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      cp_async_16B(&smem_K[0][base_swiz + i * (32 * ROW_BYTES)],
                   Q_lo + static_cast<size_t>(base_row + i * 32) * ROW_BYTES + col_bytes);
    }
    if (q_tile_start + 64 < S_pad) {
      const uint8_t* Q_hi = Q_head + static_cast<size_t>(q_tile_start + 64) * ROW_BYTES;
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        cp_async_16B(&smem_K[1][base_swiz + i * (32 * ROW_BYTES)],
                     Q_hi + static_cast<size_t>(base_row + i * 32) * ROW_BYTES + col_bytes);
      }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
  }
#endif

  uint32_t q_frag[4][4];
  {
    const int q_stage = wid >> 2;
    const int m_row = (wid & 3) * 16 + (lane & 15);
    const int m_sub = (lane >> 4) << 4;
    const uint32_t q_addr0 = smem_u32(&smem_K[q_stage][0]) + static_cast<uint32_t>(swizzle_128B(m_row, m_sub));
    unroll_for<4>([&](auto kd_c) {
      constexpr int kd = kd_c.value;
      ldmatrix_x4_u32<0>(q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                         q_addr0 ^ (static_cast<uint32_t>(kd) << 5));
    });
  }
  __syncthreads();

  float o_acc[8][4];
  #pragma unroll
  for (int di = 0; di < 8; ++di) {
    o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
  }
  float m0 = MASK_VAL, m1 = MASK_VAL;
  float l0 = 0.0f, l1 = 0.0f;

  const int num_tiles = (N + BF_BN - 1) / BF_BN;

  if (num_tiles > 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (tid == 0) load_KV_tma(0, 0);
#else
    load_KV_cp(0, 0);
#endif
  }

  const uint32_t k_off = static_cast<uint32_t>(swizzle_128B(((lane >> 4) << 3) + (lane & 7), ((lane >> 3) & 1) << 4));
  const uint32_t v_off = static_cast<uint32_t>(swizzle_128B(lane & 15, (lane >> 4) << 4));
  const uint32_t ka0 = smem_u32(&smem_K[0][0]) + k_off;
  const uint32_t ka1 = smem_u32(&smem_K[1][0]) + k_off;
  const uint32_t va0 = smem_u32(&smem_V[0][0]) + v_off;
  const uint32_t va1 = smem_u32(&smem_V[1][0]) + v_off;

  for (int kt = 0; kt < num_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (kt + 1 < num_tiles && tid == 0) load_KV_tma(kt + 1, nxt);
    mbarrier_wait_parity(&mbar[cur], static_cast<uint32_t>((kt >> 1) & 1));
#else
    if (kt + 1 < num_tiles) {
      load_KV_cp(kt + 1, nxt);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
#endif

    const uint32_t ka = (cur == 0) ? ka0 : ka1;
    const uint32_t va = (cur == 0) ? va0 : va1;

    // 2a. S = Q @ K^T [16, 64] (16 steps: kd=0..3 x qtr=0..3)
    float s[8][4] = {};
    {
      uint32_t kb[2][4];
      ldmatrix_x4_u32<0>(kb[0][0], kb[0][1], kb[0][2], kb[0][3], ka);
      unroll_for<16>([&](auto step_c) {
        constexpr int step = step_c.value;
        constexpr int kd = step >> 2;
        constexpr int qtr = step & 3;
        constexpr int rb = step & 1;
        if constexpr (step + 1 < 16) {
          constexpr int nkd = (step + 1) >> 2;
          constexpr int nqtr = (step + 1) & 3;
          ldmatrix_x4_u32<nqtr * 2048>(kb[rb ^ 1][0], kb[rb ^ 1][1], kb[rb ^ 1][2], kb[rb ^ 1][3],
                                       ka ^ (static_cast<uint32_t>(nkd) << 5));
        }
        mma_bf16_m16n8k16_f32(s[2 * qtr + 0][0], s[2 * qtr + 0][1], s[2 * qtr + 0][2], s[2 * qtr + 0][3],
                              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                              kb[rb][0], kb[rb][1],
                              s[2 * qtr + 0][0], s[2 * qtr + 0][1], s[2 * qtr + 0][2], s[2 * qtr + 0][3]);
        mma_bf16_m16n8k16_f32(s[2 * qtr + 1][0], s[2 * qtr + 1][1], s[2 * qtr + 1][2], s[2 * qtr + 1][3],
                              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                              kb[rb][2], kb[rb][3],
                              s[2 * qtr + 1][0], s[2 * qtr + 1][1], s[2 * qtr + 1][2], s[2 * qtr + 1][3]);
      });
    }

    // 2b. Unscaled raw tile max + tail mask + conditional online softmax rescale
    float raw_m0;
    float raw_m1;
    if constexpr (!HAS_TAIL) {
      raw_m0 = fmaxf(s[0][0], s[0][1]);
      raw_m1 = fmaxf(s[0][2], s[0][3]);
      #pragma unroll
      for (int ni = 1; ni < 8; ++ni) {
        raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
        raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
      }
    } else {
      const int k_base = kt * BF_BN;
      if (k_base + BF_BN > N) {
        raw_m0 = MASK_VAL;
        raw_m1 = MASK_VAL;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int c0 = k_base + ni * 8 + tid_in_group * 2;
          if (c0 >= N) { s[ni][0] = MASK_VAL; s[ni][2] = MASK_VAL; }
          if (c0 + 1 >= N) { s[ni][1] = MASK_VAL; s[ni][3] = MASK_VAL; }
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      } else {
        raw_m0 = fmaxf(s[0][0], s[0][1]);
        raw_m1 = fmaxf(s[0][2], s[0][3]);
        #pragma unroll
        for (int ni = 1; ni < 8; ++ni) {
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      }
    }
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 1));
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 2));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 1));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 2));

    const float tm0 = (!HAS_TAIL || raw_m0 > MASK_HALF) ? (raw_m0 * sm_scale_log2e) : MASK_VAL;
    const float tm1 = (!HAS_TAIL || raw_m1 > MASK_HALF) ? (raw_m1 * sm_scale_log2e) : MASK_VAL;
    const float m0_new = fmaxf(m0, tm0);
    const float m1_new = fmaxf(m1, tm1);

    if (m0_new > m0 && m0 > MASK_HALF) {
      const float alpha0 = ex2_approx(m0 - m0_new);
      l0 *= alpha0;
      #pragma unroll
      for (int di = 0; di < 8; ++di) {
        o_acc[di][0] *= alpha0;
        o_acc[di][1] *= alpha0;
      }
    }
    if (m1_new > m1 && m1 > MASK_HALF) {
      const float alpha1 = ex2_approx(m1 - m1_new);
      l1 *= alpha1;
      #pragma unroll
      for (int di = 0; di < 8; ++di) {
        o_acc[di][2] *= alpha1;
        o_acc[di][3] *= alpha1;
      }
    }
    m0 = m0_new;
    m1 = m1_new;

    const float sc0_eff = (!HAS_TAIL || m0 > MASK_HALF) ? sm_scale_log2e : 0.0f;
    const float sc1_eff = (!HAS_TAIL || m1 > MASK_HALF) ? sm_scale_log2e : 0.0f;
    const float neg_m0 = (!HAS_TAIL || m0 > MASK_HALF) ? (-m0) : -1e9f;
    const float neg_m1 = (!HAS_TAIL || m1 > MASK_HALF) ? (-m1) : -1e9f;

    auto exp_and_pack_q = [&](int kv_idx, int q, uint32_t& dst) __attribute__((always_inline)) {
      const int n = 2 * kv_idx + (q >> 1);
      if ((q & 1) == 0) {
        const float a = ex2_approx(fmaf(s[n][0], sc0_eff, neg_m0));
        const float b = ex2_approx(fmaf(s[n][1], sc0_eff, neg_m0));
        l0 += a + b;
        dst = pack_bf16x2_u32(a, b);
      } else {
        const float a = ex2_approx(fmaf(s[n][2], sc1_eff, neg_m1));
        const float b = ex2_approx(fmaf(s[n][3], sc1_eff, neg_m1));
        l1 += a + b;
        dst = pack_bf16x2_u32(a, b);
      }
    };

    // 2c. O += P @ V [16, 64] fine-grained 4-way interleaved with SFU ex2_approx (16 steps: kv=0..3 x dp=0..3)
    {
      uint32_t vb[2][4];
      uint32_t p_buf[2][4];
      ldmatrix_x4_trans_u32<0>(vb[0][0], vb[0][1], vb[0][2], vb[0][3], va);
      exp_and_pack_q(0, 0, p_buf[0][0]);
      exp_and_pack_q(0, 1, p_buf[0][1]);
      exp_and_pack_q(0, 2, p_buf[0][2]);
      exp_and_pack_q(0, 3, p_buf[0][3]);

      unroll_for<16>([&](auto step_c) {
        constexpr int step = step_c.value;
        constexpr int kv = step >> 2;
        constexpr int dp = step & 3;
        constexpr int rb = step & 1;
        constexpr int pb = kv & 1;
        if constexpr (step + 1 < 16) {
          constexpr int nkv = (step + 1) >> 2;
          constexpr int ndp = (step + 1) & 3;
          ldmatrix_x4_trans_u32<nkv * 2048>(vb[rb ^ 1][0], vb[rb ^ 1][1], vb[rb ^ 1][2], vb[rb ^ 1][3],
                                            va ^ (static_cast<uint32_t>(ndp) << 5));
        }
        mma_bf16_m16n8k16_f32(o_acc[2 * dp + 0][0], o_acc[2 * dp + 0][1], o_acc[2 * dp + 0][2], o_acc[2 * dp + 0][3],
                              p_buf[pb][0], p_buf[pb][1], p_buf[pb][2], p_buf[pb][3],
                              vb[rb][0], vb[rb][1],
                              o_acc[2 * dp + 0][0], o_acc[2 * dp + 0][1], o_acc[2 * dp + 0][2], o_acc[2 * dp + 0][3]);
        mma_bf16_m16n8k16_f32(o_acc[2 * dp + 1][0], o_acc[2 * dp + 1][1], o_acc[2 * dp + 1][2], o_acc[2 * dp + 1][3],
                              p_buf[pb][0], p_buf[pb][1], p_buf[pb][2], p_buf[pb][3],
                              vb[rb][2], vb[rb][3],
                              o_acc[2 * dp + 1][0], o_acc[2 * dp + 1][1], o_acc[2 * dp + 1][2], o_acc[2 * dp + 1][3]);
        if constexpr (kv + 1 < 4) {
          exp_and_pack_q(kv + 1, dp, p_buf[pb ^ 1][dp]);
        }
      });
    }

    if (kt + 1 < num_tiles) {
      __syncthreads();
    }
  }

  // 3. Epilogue: single quad reduction for l0/l1, write O [B, N, H, 64] BF16.
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  if (!HAS_TAIL || q_row0 < N) {
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(O_bnhd + ((static_cast<size_t>(b) * N + q_row0) * H + h) * D);
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
      dst0[di * 4 + tid_in_group] = pack_bf16x2_u32(o_acc[di][0] * inv_l0, o_acc[di][1] * inv_l0);
    }
  }
  if (!HAS_TAIL || q_row1 < N) {
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(O_bnhd + ((static_cast<size_t>(b) * N + q_row1) * H + h) * D);
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
      dst1[di * 4 + tid_in_group] = pack_bf16x2_u32(o_acc[di][2] * inv_l1, o_acc[di][3] * inv_l1);
    }
  }
}

}  // namespace

void attend_dense_from_qkv_d64_bf16_sm120(
    const __nv_bfloat16* qkv, const __nv_bfloat16* rope_table, int rot_dim,
    __nv_bfloat16* O, int B, int N, int H, float eps,
    Arena& arena, cudaStream_t stream) {
  if (B <= 0 || N <= 0 || H <= 0) return;
  if (rot_dim > 0 && (rot_dim % 16) != 0) {
    throw std::invalid_argument("attend_dense_from_qkv_d64_bf16_sm120: rot_dim must be a multiple of 16");
  }
  const int S_pad = static_cast<int>(align_up(static_cast<size_t>(N), 64));
  const int num_tiles = S_pad / 64;
  const int num_q_tiles_128 = (N + 127) / 128;
  const size_t per_b_elems = static_cast<size_t>(H) * S_pad * 64;
  const size_t per_b_bytes = 3ULL * align_up(per_b_elems * sizeof(__nv_bfloat16), 256) + 1024ULL;
  const size_t avail = (arena.capacity() > arena.used()) ? (arena.capacity() - arena.used()) : 0;
  const int b_micro = std::max(1, std::min(B, std::min(7, static_cast<int>(avail / std::max<size_t>(1, per_b_bytes)))));

  const float sm_scale_log2e = (1.0f / std::sqrt(64.0f)) * LOG2E;
  const size_t qkv_b_stride = static_cast<size_t>(N) * H * (3 * 64);
  const size_t o_b_stride = static_cast<size_t>(N) * H * 64;

  Arena::Scope scope(arena);
  auto* Q_bf16 = arena.alloc<__nv_bfloat16>(static_cast<size_t>(b_micro) * per_b_elems);
  auto* K_bf16 = arena.alloc<__nv_bfloat16>(static_cast<size_t>(b_micro) * per_b_elems);
  auto* V_bf16 = arena.alloc<__nv_bfloat16>(static_cast<size_t>(b_micro) * per_b_elems);

  for (int b0 = 0; b0 < B; b0 += b_micro) {
    const int cur_b = std::min(b_micro, B - b0);
    const dim3 prep_grid(num_tiles, H, cur_b);
    fused_qkv_to_bf16_d64_kernel<<<prep_grid, 256, 0, stream>>>(
        qkv + static_cast<size_t>(b0) * qkv_b_stride, rope_table, rot_dim,
        Q_bf16, K_bf16, V_bf16, N, H, S_pad, eps);

    CUtensorMap tma_Q{}, tma_K{}, tma_V{};
    make_bf16_qkv_tma_descs<64, 64>(tma_Q, tma_K, tma_V, Q_bf16, K_bf16, V_bf16, cur_b, H, S_pad);

    const dim3 attn_grid(num_q_tiles_128, H, cur_b);
    __nv_bfloat16* O_cur = O + static_cast<size_t>(b0) * o_b_stride;
    if ((N & 127) == 0) {
      flash_attn_bf16_d64_sm120_kernel<false><<<attn_grid, 256, 0, stream>>>(
          Q_bf16, K_bf16, V_bf16, tma_Q, tma_K, tma_V, O_cur, N, H, S_pad, sm_scale_log2e);
    } else {
      flash_attn_bf16_d64_sm120_kernel<true><<<attn_grid, 256, 0, stream>>>(
          Q_bf16, K_bf16, V_bf16, tma_Q, tma_K, tma_V, O_cur, N, H, S_pad, sm_scale_log2e);
    }
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3cuda
