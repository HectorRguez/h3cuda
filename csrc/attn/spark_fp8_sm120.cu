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
constexpr int BN = 64;
constexpr int NUM_THREADS = 128;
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

// Step 1a: Mean-pool Q and K per 64-token block into FP32 summaries using vectorized 128-bit BF16 loads.
//   Input:  Q, K [S, H, D] BF16 (B == 1)
//   Output: mean_Q, mean_K [H, num_blocks, D] FP32
// Launch: block = 256, grid = (num_blocks, H, 2)  (z=0: Q, z=1: K).
template <int D>
__global__ void spark_pool_qk_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    float* __restrict__ mean_Q,
    float* __restrict__ mean_K,
    int H, int eff_len, int num_blocks) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  constexpr int D_CHUNKS = D / 8;           // 16 for D=128, 8 for D=64
  constexpr int K_LANES  = 256 / D_CHUNKS;  // 16 for D=128, 32 for D=64

  const int blk = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int is_k = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int d_chunk = tid & (D_CHUNKS - 1);
  const int k_lane = tid / D_CHUNKS;

  const __nv_bfloat16* src = is_k ? K : Q;
  float* dst = is_k ? mean_K : mean_Q;

  const int t_start = blk * BM;
  const int t_end = min(eff_len, t_start + BM);
  const int count = t_end - t_start;
  const float inv_count = (count > 0) ? (1.0f / static_cast<float>(count)) : 0.0f;

  const size_t row_stride = static_cast<size_t>(H) * D;
  const __nv_bfloat16* base = src + static_cast<size_t>(h) * D + d_chunk * 8;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int t = t_start + k_lane; t < t_end; t += K_LANES) {
    const uint4 raw = *reinterpret_cast<const uint4*>(base + static_cast<size_t>(t) * row_stride);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    acc[0] += f01.x;
    acc[1] += f01.y;
    acc[2] += f23.x;
    acc[3] += f23.y;
    acc[4] += f45.x;
    acc[5] += f45.y;
    acc[6] += f67.x;
    acc[7] += f67.y;
  }

  __shared__ float smem_sum[K_LANES][D];
  float* s_row = &smem_sum[k_lane][d_chunk * 8];
  *reinterpret_cast<float4*>(s_row + 0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(s_row + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
  __syncthreads();

  if (tid < D) {
    float total = smem_sum[0][tid];
    #pragma unroll
    for (int kl = 1; kl < K_LANES; ++kl) {
      total += smem_sum[kl][tid];
    }
    dst[(static_cast<size_t>(h) * num_blocks + blk) * D + tid] = total * inv_count;
  }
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
    int num_blocks, int mask_blocks, int mask_row_stride, int K_sel) {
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
      keys[kb] = (kb == 0 || kb == qb) ? 0xFFFFFFFFu : float_to_ordered_u32(score_row[kb]);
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
        keys[kb] = (kb == 0 || kb == qb) ? 0xFFFFFFFFu : float_to_ordered_u32(dot);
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

// Step 2: Blackwell sm_120a Block-Sparse Spark FP8 FlashAttention kernel.
// Iterates exclusively over the compact uint16_t active K-block list selected for each (h, qb).
// Optimizations:
//   - Hardware 2D TMA (CUtensorMap + mbarrier) double-buffered K/V loads with single __syncthreads()/tile.
//   - Zero-shuffle P@V via k-permuted V_fp8_T (plain pack_fp8x4, zero __shfl_sync / zero __byte_perm).
//   - 3 CTAs/SM for D=128 (12 warps/SM, 168-reg budget, 0 spills) / 4 CTAs/SM for D=64.
//   - Double-buffered ldmatrix_x4_u32 (kb[2][4], vb[2][4]) overlapping SMEM loads with Tensor Core MMAs & SFU ex2.
//   - Per-64-token-tile K-scale, epilogue-only l0/l1 quad reduction, and compile-time HAS_TAIL peel.
template <int D, bool HAS_TAIL>
__global__ void __launch_bounds__(NUM_THREADS, (D == 128 ? 3 : 4))
flash_attn_spark_fp8_sm120_kernel(
    const uint8_t* __restrict__ Q_fp8,         // [H, S_pad, D]
    const float* __restrict__ q_scale,         // [H, S_pad]
    const uint8_t* __restrict__ K_fp8,         // [H, S_pad, D] (< sm_90 fallback)
    const float* __restrict__ k_tile_scale,    // [H, total_k_tiles]
    const uint8_t* __restrict__ V_fp8_T,       // [H, total_k_tiles, D, 64] (< sm_90 fallback)
    const float* __restrict__ v_scale,         // [H, D]
    __grid_constant__ const CUtensorMap tma_K,
    __grid_constant__ const CUtensorMap tma_V,
    const uint16_t* __restrict__ mask_buf,     // [H, mask_blocks, mask_row_stride]
    __nv_bfloat16* __restrict__ O,             // [S, H, D]
    float* __restrict__ out_scale,             // Optional [1] per-tensor FP8 scale (amax / 448.0f)
    int H, int eff_len, int S_pad, int mask_blocks, int mask_row_stride, float sm_scale) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  constexpr int KD_STEPS = D / 32;
  constexpr int DN_TILES = D / 8;
  constexpr int QUARTER_DN = DN_TILES / 4;  // 4 for D=128, 2 for D=64
  static_assert(((DN_TILES / 2 - 1) & 1) == 1, "Last P_lo iteration must use vb[1] so vb[0] can prefetch V_hi[0]");

  const int qb = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;

  const int q_tile_start = qb * BM;
  const int q_row0 = q_tile_start + wid * 16 + groupID;
  const int q_row1 = q_row0 + 8;

  // 32,784 bytes (32.02 KB) for D=128 (alignas(1024) matches TMA swizzle atoms).
  __shared__ alignas(1024) uint8_t smem_K[2][BN * D];
  __shared__ alignas(1024) uint8_t smem_V[2][D * BN];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ alignas(8)    uint64_t mbar[2];
#endif

  // Stage Q tile [BM=64, D] through smem_K[0] into warp-persistent registers.
  {
    const uint8_t* Q_tile = Q_fp8 + (static_cast<size_t>(h) * S_pad + q_tile_start) * D;
    constexpr int Q_ROW_CHUNKS = D / 16;                    // 8 for D=128, 4 for D=64
    constexpr int Q_ITERS = ((BM * D) / 16) / NUM_THREADS;  // 4 for D=128, 2 for D=64
    constexpr int ROW_STEP = NUM_THREADS / Q_ROW_CHUNKS;    // 16 for D=128, 32 for D=64
    const int base_row = tid / Q_ROW_CHUNKS;
    const int col_bytes = (tid % Q_ROW_CHUNKS) << 4;
    const int base_swiz = swizzle_tile<D>(base_row, col_bytes);
    #pragma unroll
    for (int i = 0; i < Q_ITERS; ++i) {
      cp_async_16B(&smem_K[0][base_swiz + i * (ROW_STEP * D)],
                   Q_tile + (base_row + i * ROW_STEP) * D + col_bytes);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
  }

  uint32_t q_frag[KD_STEPS][4];
  {
    const int q_base = wid * 16;
    #pragma unroll
    for (int kd = 0; kd < KD_STEPS; ++kd) {
      const int m_row = q_base + (lane & 15);
      const int m_col = kd * 32 + ((lane >> 4) << 4);
      ldmatrix_x4(q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
                  &smem_K[0][swizzle_tile<D>(m_row, m_col)]);
    }
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (tid == 0) {
    mbarrier_init(&mbar[0], 1);
    mbarrier_init(&mbar[1], 1);
    fence_proxy_async_shared_cta();
  }
#endif
  __syncthreads();

  const float* qs_ptr = q_scale + static_cast<size_t>(h) * S_pad;
  const float qs0 = (!HAS_TAIL || q_row0 < eff_len) ? (qs_ptr[q_row0] * sm_scale * LOG2E) : 0.0f;
  const float qs1 = (!HAS_TAIL || q_row1 < eff_len) ? (qs_ptr[q_row1] * sm_scale * LOG2E) : 0.0f;

  // Read compact uint16_t active K-block list for (h, qb).
  const uint16_t* mask_row =
      mask_buf + (static_cast<size_t>(h) * mask_blocks + qb) * static_cast<size_t>(mask_row_stride);
  const int num_active = static_cast<int>(mask_row[0]);
  const uint16_t* active_blocks = mask_row + 1;

  const int total_k_tiles = S_pad / BN;
  const float* kscale_head = k_tile_scale + static_cast<size_t>(h) * total_k_tiles;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  (void)K_fp8;
  (void)V_fp8_T;
  const int32_t k_head_row = static_cast<int32_t>(static_cast<size_t>(h) * S_pad);
  const int32_t v_head_row = static_cast<int32_t>(static_cast<size_t>(h) * total_k_tiles * D);
  auto load_kv_tile_tma = [&](int tile_k, int st) {
    mbarrier_arrive_expect_tx(&mbar[st], static_cast<uint32_t>(BN * D + D * BN));
    tma_load_2d(&smem_K[st][0], &tma_K, &mbar[st], 0, k_head_row + tile_k * BN);
    tma_load_2d(&smem_V[st][0], &tma_V, &mbar[st], 0, v_head_row + tile_k * D);
  };
#else
  (void)tma_K;
  (void)tma_V;
  const uint8_t* K_head = K_fp8 + static_cast<size_t>(h) * S_pad * D;
  const uint8_t* V_head = V_fp8_T + static_cast<size_t>(h) * total_k_tiles * (static_cast<size_t>(D) * BN);
  auto load_kv_tile_cp = [&](int tile_k, int st) {
    const uint8_t* K_tile = K_head + static_cast<size_t>(tile_k) * (BN * D) + tid * 16;
    const uint8_t* V_tile = V_head + static_cast<size_t>(tile_k) * (D * BN) + tid * 16;

    constexpr int K_ROW_CHUNKS = D / 16;
    constexpr int K_ITERS = ((BN * D) / 16) / NUM_THREADS;  // 4 for D=128, 2 for D=64
    constexpr int V_ITERS = ((D * BN) / 16) / NUM_THREADS;  // 4 for D=128, 2 for D=64
    const int k_cp_swiz = swizzle_tile<D>(tid / K_ROW_CHUNKS, (tid % K_ROW_CHUNKS) << 4);
    const int v_cp_swiz = swizzle_64B(tid >> 2, (tid & 3) << 4);

    #pragma unroll
    for (int i = 0; i < K_ITERS; ++i) {
      cp_async_16B(&smem_K[st][k_cp_swiz + i * (NUM_THREADS * 16)], K_tile + i * (NUM_THREADS * 16));
    }
    #pragma unroll
    for (int i = 0; i < V_ITERS; ++i) {
      cp_async_16B(&smem_V[st][v_cp_swiz + i * (NUM_THREADS * 16)], V_tile + i * (NUM_THREADS * 16));
    }
    cp_async_commit();
  };
#endif

  float o_acc[DN_TILES][4];
  #pragma unroll
  for (int di = 0; di < DN_TILES; ++di) {
    o_acc[di][0] = 0.0f;
    o_acc[di][1] = 0.0f;
    o_acc[di][2] = 0.0f;
    o_acc[di][3] = 0.0f;
  }
  float m0 = MASK_VAL, m1 = MASK_VAL;
  float l0 = 0.0f, l1 = 0.0f;

  const int lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int lane_col = ((lane >> 3) & 1) << 4;
  const uint32_t k_base_off = static_cast<uint32_t>(swizzle_tile<D>(lane_row, lane_col));
  const uint32_t v_base_off = static_cast<uint32_t>(swizzle_64B(lane_row, lane_col));

  int kt = 0;
  if (num_active > 0) {
    kt = static_cast<int>(active_blocks[0]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (tid == 0) {
      load_kv_tile_tma(kt, 0);
    }
#else
    load_kv_tile_cp(kt, 0);
#endif
  }

  for (int idx = 0; idx < num_active; ++idx) {
    const int cur = idx & 1;
    const int nxt = cur ^ 1;
    int next_kt = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t phase = static_cast<uint32_t>((idx >> 1) & 1);
    if (idx + 1 < num_active) {
      next_kt = static_cast<int>(active_blocks[idx + 1]);
      if (tid == 0) {
        load_kv_tile_tma(next_kt, nxt);
      }
    }
    mbarrier_wait_parity(&mbar[cur], phase);
#else
    if (idx + 1 < num_active) {
      next_kt = static_cast<int>(active_blocks[idx + 1]);
      load_kv_tile_cp(next_kt, nxt);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
#endif

    // Hoist scalar K-tile scale load before Q@K^T so latency hides behind 32 MMAs.
    const float ks = kscale_head[kt];
    const int k_tile_start = kt * BN;

    // --- S = Q_fp8 @ K_fp8^T (16 x 64 per warp) with double-buffered ldmatrix_x4 ---
    float s[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      s[ni][0] = 0.0f;
      s[ni][1] = 0.0f;
      s[ni][2] = 0.0f;
      s[ni][3] = 0.0f;
    }

    {
      const uint32_t smem_k_cur = smem_u32(&smem_K[cur][0]);
      uint32_t kb[2][4];
      ldmatrix_x4_u32<0>(kb[0][0], kb[0][1], kb[0][2], kb[0][3], smem_k_cur + k_base_off);
      unroll_for<KD_STEPS>([&](auto kd_c) {
        constexpr int kd = kd_c.value;
        const uint32_t k_addr = smem_k_cur + (k_base_off ^ (static_cast<uint32_t>(kd) << 5));
        const uint32_t k_addr_next = smem_k_cur + (k_base_off ^ (static_cast<uint32_t>(kd + 1) << 5));
        unroll_for<4>([&](auto ni2_c) {
          constexpr int ni2 = ni2_c.value;
          constexpr int cur_b = (kd * 4 + ni2) & 1;
          constexpr int nxt_b = cur_b ^ 1;
          if constexpr (ni2 + 1 < 4) {
            ldmatrix_x4_u32<(ni2 + 1) * (16 * D)>(kb[nxt_b][0], kb[nxt_b][1], kb[nxt_b][2], kb[nxt_b][3], k_addr);
          } else if constexpr (kd + 1 < KD_STEPS) {
            ldmatrix_x4_u32<0>(kb[nxt_b][0], kb[nxt_b][1], kb[nxt_b][2], kb[nxt_b][3], k_addr_next);
          }
          mma_fp8_m16n8k32_f32(
              s[2 * ni2][0], s[2 * ni2][1], s[2 * ni2][2], s[2 * ni2][3],
              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
              kb[cur_b][0], kb[cur_b][1],
              s[2 * ni2][0], s[2 * ni2][1], s[2 * ni2][2], s[2 * ni2][3]);
          mma_fp8_m16n8k32_f32(
              s[2 * ni2 + 1][0], s[2 * ni2 + 1][1], s[2 * ni2 + 1][2], s[2 * ni2 + 1][3],
              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
              kb[cur_b][2], kb[cur_b][3],
              s[2 * ni2 + 1][0], s[2 * ni2 + 1][1], s[2 * ni2 + 1][2], s[2 * ni2 + 1][3]);
        });
      });
    }

    // --- Unscaled tile max (+ compile-time peeled tail mask) + single scalar multiply by sc = qs * ks ---
    const float sc0 = qs0 * ks;
    const float sc1 = qs1 * ks;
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
      const bool need_mask = (k_tile_start + BN > eff_len);
      if (!need_mask) {
        raw_m0 = fmaxf(s[0][0], s[0][1]);
        raw_m1 = fmaxf(s[0][2], s[0][3]);
        #pragma unroll
        for (int ni = 1; ni < 8; ++ni) {
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      } else {
        raw_m0 = MASK_VAL;
        raw_m1 = MASK_VAL;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int gk0 = k_tile_start + ni * 8 + tid_in_group * 2;
          const int gk1 = gk0 + 1;
          if (gk0 >= eff_len) {
            s[ni][0] = MASK_VAL;
            s[ni][2] = MASK_VAL;
          }
          if (gk1 >= eff_len) {
            s[ni][1] = MASK_VAL;
            s[ni][3] = MASK_VAL;
          }
          raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
          raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
        }
      }
    }
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 1));
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 2));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 1));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 2));

    const float tile_m0 = (!HAS_TAIL || raw_m0 > MASK_HALF) ? (raw_m0 * sc0) : MASK_VAL;
    const float tile_m1 = (!HAS_TAIL || raw_m1 > MASK_HALF) ? (raw_m1 * sc1) : MASK_VAL;

    // --- Online softmax rescale (skip o_acc rescale when max did not grow) ---
    const float m_new0 = fmaxf(m0, tile_m0);
    const float m_new1 = fmaxf(m1, tile_m1);
    if (m_new0 > m0 && m0 > MASK_HALF) {
      const float alpha0 = ex2_approx(m0 - m_new0);
      l0 *= alpha0;
      #pragma unroll
      for (int di = 0; di < DN_TILES; ++di) {
        o_acc[di][0] *= alpha0;
        o_acc[di][1] *= alpha0;
      }
    }
    if (m_new1 > m1 && m1 > MASK_HALF) {
      const float alpha1 = ex2_approx(m1 - m_new1);
      l1 *= alpha1;
      #pragma unroll
      for (int di = 0; di < DN_TILES; ++di) {
        o_acc[di][2] *= alpha1;
        o_acc[di][3] *= alpha1;
      }
    }
    m0 = m_new0;
    m1 = m_new1;

    // --- Interleaved SFU ex2(fmaf(s, sc, neg_m_sub)) + FP8 packing + double-buffered P@V QMMAs ---
    const float sc0_eff = (!HAS_TAIL || m_new0 > MASK_HALF) ? sc0 : 0.0f;
    const float sc1_eff = (!HAS_TAIL || m_new1 > MASK_HALF) ? sc1 : 0.0f;
    const float neg_m0_sub = (!HAS_TAIL || m_new0 > MASK_HALF) ? (LOG2_448 - m_new0) : -1e9f;
    const float neg_m1_sub = (!HAS_TAIL || m_new1 > MASK_HALF) ? (LOG2_448 - m_new1) : -1e9f;
    float tile_l0 = 0.0f;
    float tile_l1 = 0.0f;

    auto exp_and_pack = [&](int n0, int n1, uint32_t& p_row0, uint32_t& p_row1) {
      const float p00 = ex2_approx(fmaf(s[n0][0], sc0_eff, neg_m0_sub));
      const float p01 = ex2_approx(fmaf(s[n0][1], sc0_eff, neg_m0_sub));
      const float p10 = ex2_approx(fmaf(s[n1][0], sc0_eff, neg_m0_sub));
      const float p11 = ex2_approx(fmaf(s[n1][1], sc0_eff, neg_m0_sub));
      tile_l0 += (p00 + p01) + (p10 + p11);
      p_row0 = pack_fp8x4(p00, p01, p10, p11);

      const float p02 = ex2_approx(fmaf(s[n0][2], sc1_eff, neg_m1_sub));
      const float p03 = ex2_approx(fmaf(s[n0][3], sc1_eff, neg_m1_sub));
      const float p12 = ex2_approx(fmaf(s[n1][2], sc1_eff, neg_m1_sub));
      const float p13 = ex2_approx(fmaf(s[n1][3], sc1_eff, neg_m1_sub));
      tile_l1 += (p02 + p03) + (p12 + p13);
      p_row1 = pack_fp8x4(p02, p03, p12, p13);
    };

    {
      const uint32_t v_addr0 = smem_u32(&smem_V[cur][0]) + v_base_off;
      const uint32_t v_addr1 = v_addr0 ^ 32u;

      // Prefetch V_lo[0] so LDS latency hides behind SFU ex2_approx for pa0..pa3.
      uint32_t vb[2][4];
      ldmatrix_x4_u32<0>(vb[0][0], vb[0][1], vb[0][2], vb[0][3], v_addr0);

      // (a) Exp + pack first 32 K-cols -> pa0..pa3
      uint32_t pa0, pa1, pa2, pa3;
      exp_and_pack(0, 1, pa0, pa1);
      exp_and_pack(2, 3, pa2, pa3);

      // (b1) First half of P_lo @ V_lo (double-buffered ldmatrix_x4)
      unroll_for<QUARTER_DN>([&](auto di2_c) {
        constexpr int di2 = di2_c.value;
        constexpr int cur_b = di2 & 1;
        constexpr int nxt_b = cur_b ^ 1;
        ldmatrix_x4_u32<(di2 + 1) * 1024>(vb[nxt_b][0], vb[nxt_b][1], vb[nxt_b][2], vb[nxt_b][3], v_addr0);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pa0, pa1, pa2, pa3, vb[cur_b][0], vb[cur_b][1],
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pa0, pa1, pa2, pa3, vb[cur_b][2], vb[cur_b][3],
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
      });

      // (b2) Exp + pack K-cols 32..47 -> pb0, pb1 (overlaps with Tensor Core QMMAs!)
      uint32_t pb0, pb1, pb2, pb3;
      exp_and_pack(4, 5, pb0, pb1);

      // (b3) Second half of P_lo @ V_lo (last iter prefetches V_hi[0] into vb[0])
      unroll_for<DN_TILES / 2 - QUARTER_DN>([&](auto di2_off_c) {
        constexpr int di2 = QUARTER_DN + di2_off_c.value;
        constexpr int cur_b = di2 & 1;
        constexpr int nxt_b = cur_b ^ 1;
        if constexpr (di2 + 1 < DN_TILES / 2) {
          ldmatrix_x4_u32<(di2 + 1) * 1024>(vb[nxt_b][0], vb[nxt_b][1], vb[nxt_b][2], vb[nxt_b][3], v_addr0);
        } else {
          ldmatrix_x4_u32<0>(vb[0][0], vb[0][1], vb[0][2], vb[0][3], v_addr1);
        }
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pa0, pa1, pa2, pa3, vb[cur_b][0], vb[cur_b][1],
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pa0, pa1, pa2, pa3, vb[cur_b][2], vb[cur_b][3],
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
      });

      // (b4) Exp + pack K-cols 48..63 -> pb2, pb3 (overlaps with Tensor Core QMMAs!)
      exp_and_pack(6, 7, pb2, pb3);

      // Accumulate lane-local l0/l1; single quad reduction happens once in epilogue.
      l0 += tile_l0;
      l1 += tile_l1;

      // (c) Full P_hi @ V_hi (vb[0] already prefetched!)
      unroll_for<DN_TILES / 2>([&](auto di2_c) {
        constexpr int di2 = di2_c.value;
        constexpr int cur_b = di2 & 1;
        constexpr int nxt_b = cur_b ^ 1;
        if constexpr (di2 + 1 < DN_TILES / 2) {
          ldmatrix_x4_u32<(di2 + 1) * 1024>(vb[nxt_b][0], vb[nxt_b][1], vb[nxt_b][2], vb[nxt_b][3], v_addr1);
        }
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pb0, pb1, pb2, pb3, vb[cur_b][0], vb[cur_b][1],
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pb0, pb1, pb2, pb3, vb[cur_b][2], vb[cur_b][3],
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
      });
    }
    kt = next_kt;
    __syncthreads();
  }

  // Epilogue: single quad reduction for l0/l1 (mathematically exact since alpha is quad-uniform),
  // normalize (448 already folded into l), store BF16 to O [S, H, D], and optionally record global out_scale.
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const float* vs_head = v_scale + static_cast<size_t>(h) * D;

  float local_amax = 0.0f;
  if (!HAS_TAIL || q_row0 < eff_len) {
    __nv_bfloat16* o_row = O + (static_cast<size_t>(q_row0) * H + h) * D;
    #pragma unroll
    for (int di = 0; di < DN_TILES; ++di) {
      const int d0 = di * 8 + tid_in_group * 2;
      const float2 vs = *reinterpret_cast<const float2*>(vs_head + d0);
      const float v0 = o_acc[di][0] * inv_l0 * vs.x;
      const float v1 = o_acc[di][1] * inv_l0 * vs.y;
      *reinterpret_cast<__nv_bfloat162*>(o_row + d0) = __floats2bfloat162_rn(v0, v1);
      if (out_scale != nullptr) {
        local_amax = fmaxf(local_amax, fmaxf(fabsf(v0), fabsf(v1)));
      }
    }
  }
  if (!HAS_TAIL || q_row1 < eff_len) {
    __nv_bfloat16* o_row = O + (static_cast<size_t>(q_row1) * H + h) * D;
    #pragma unroll
    for (int di = 0; di < DN_TILES; ++di) {
      const int d0 = di * 8 + tid_in_group * 2;
      const float2 vs = *reinterpret_cast<const float2*>(vs_head + d0);
      const float v2 = o_acc[di][2] * inv_l1 * vs.x;
      const float v3 = o_acc[di][3] * inv_l1 * vs.y;
      *reinterpret_cast<__nv_bfloat162*>(o_row + d0) = __floats2bfloat162_rn(v2, v3);
      if (out_scale != nullptr) {
        local_amax = fmaxf(local_amax, fmaxf(fabsf(v2), fabsf(v3)));
      }
    }
  }

  if (out_scale != nullptr) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
    }
    float* smem_amax = reinterpret_cast<float*>(&smem_K[0][0]);
    if (lane == 0) {
      smem_amax[wid] = local_amax;
    }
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

template <int D>
void launch_spark_topk_u16(const float* mean_Q, const float* mean_K, uint16_t* mask_buf,
                           int H, int num_blocks, int mask_blocks, int mask_row_stride, int k_sel,
                           BlasEngine* blas, Arena& scratch, cudaStream_t stream) {
  const dim3 topk_grid(num_blocks, H);
  if (k_sel >= num_blocks) {
    spark_score_and_topk_u16_kernel<D><<<topk_grid, TOPK_THREADS, 0, stream>>>(
        nullptr, nullptr, nullptr, mask_buf, nullptr, num_blocks, mask_blocks, mask_row_stride, k_sel);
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
      scores_f32, mean_Q, mean_K, mask_buf, keys_fallback, num_blocks, mask_blocks, mask_row_stride, k_sel);
}

template <int D>
void attend_spark_sm120_dispatch(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
    int S, int H, int eff_len, const SparkConfig& cfg, uint16_t* cached_mask_buf,
    bool compute_mask, Arena& scratch, cudaStream_t stream, BlasEngine* blas) {
  Arena::Scope scope(scratch);

  const int num_blocks = (eff_len + BM - 1) / BM;
  const int max_blocks = (S + BM - 1) / BM;
  if (max_blocks > 65535) {
    throw std::invalid_argument("attend_spark_sm120: sequence too long for uint16_t block IDs");
  }
  const int S_pad = num_blocks * BM;

  const bool use_cached = (cached_mask_buf != nullptr);
  const bool should_compute = compute_mask || !use_cached || !cfg.reuse_mask;
  const int mask_blocks = use_cached ? max_blocks : num_blocks;
  const int mask_row_stride =
      use_cached ? spark_mask_row_stride(S, cfg.topk_ratio, cfg.block_size)
                 : spark_mask_row_stride(eff_len, cfg.topk_ratio, cfg.block_size);

  uint16_t* mask_buf = use_cached
                           ? cached_mask_buf
                           : scratch.alloc<uint16_t>(static_cast<size_t>(H) * mask_blocks * mask_row_stride);

  // Step 1: Compute compact uint16_t block-sparse routing mask when requested or uncached.
  if (should_compute) {
    const float ratio = std::clamp(cfg.topk_ratio, 0.0f, 1.0f);
    const int k_sel = std::min(num_blocks, std::max(4, static_cast<int>(std::ceil(ratio * num_blocks))));

    if (k_sel >= num_blocks) {
      launch_spark_topk_u16<D>(nullptr, nullptr, mask_buf, H, num_blocks, mask_blocks, mask_row_stride, k_sel,
                               nullptr, scratch, stream);
    } else {
      Arena::Scope pool_scope(scratch);
      float* mean_Q = scratch.alloc<float>(static_cast<size_t>(H) * num_blocks * D);
      float* mean_K = scratch.alloc<float>(static_cast<size_t>(H) * num_blocks * D);

      const dim3 pool_grid(num_blocks, H, 2);
      spark_pool_qk_kernel<D><<<pool_grid, 256, 0, stream>>>(Q, K, mean_Q, mean_K, H, eff_len, num_blocks);

      launch_spark_topk_u16<D>(mean_Q, mean_K, mask_buf, H, num_blocks, mask_blocks, mask_row_stride, k_sel,
                               blas, scratch, stream);
    }
  }

  // Step 2: Quantize Q/K/V to FP8 with per-row Q, per-64-token-tile K, & per-channel V scales.
  uint8_t* Q_fp8        = scratch.alloc<uint8_t>(static_cast<size_t>(H) * S_pad * D);
  float*   q_scale      = scratch.alloc<float>(static_cast<size_t>(H) * S_pad);
  uint8_t* K_fp8        = scratch.alloc<uint8_t>(static_cast<size_t>(H) * S_pad * D);
  float*   k_tile_scale = scratch.alloc<float>(static_cast<size_t>(H) * num_blocks);
  uint8_t* V_fp8_T      = scratch.alloc<uint8_t>(static_cast<size_t>(H) * S_pad * D);
  float*   v_amax       = scratch.alloc<float>(static_cast<size_t>(H) * D);
  float*   v_scale      = scratch.alloc<float>(static_cast<size_t>(H) * D);

  launch_prep_qkv_fp8<D>(
      Q, K, V, Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_amax, v_scale,
      1, S, S, H, H, eff_len, eff_len, S_pad, S_pad, stream);

  alignas(64) CUtensorMap tma_K{};
  alignas(64) CUtensorMap tma_V{};
  make_kv_tma_descs<D, BN>(tma_K, tma_V, K_fp8, V_fp8_T, 1, H, S_pad);

  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  const dim3 attn_grid(num_blocks, H);
  if ((eff_len & (BN - 1)) == 0) {
    flash_attn_spark_fp8_sm120_kernel<D, false><<<attn_grid, NUM_THREADS, 0, stream>>>(
        Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, mask_buf, O, /*out_scale=*/nullptr,
        H, eff_len, S_pad, mask_blocks, mask_row_stride, sm_scale);
  } else {
    flash_attn_spark_fp8_sm120_kernel<D, true><<<attn_grid, NUM_THREADS, 0, stream>>>(
        Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, mask_buf, O, /*out_scale=*/nullptr,
        H, eff_len, S_pad, mask_blocks, mask_row_stride, sm_scale);
  }

  if (eff_len < S) {
    launch_zero_tail_bf16(O, 1, S, eff_len, H, D, stream);
  }

  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int spark_mask_row_stride(int S, float topk_ratio, int block_size) noexcept {
  if (S <= 0) return 0;
  const int bs = (block_size > 0) ? block_size : BM;
  const int max_blocks = (S + bs - 1) / bs;
  const float ratio = std::clamp(topk_ratio, 0.0f, 1.0f);
  const int max_k_sel = std::min(max_blocks, std::max(4, static_cast<int>(std::ceil(ratio * max_blocks))));
  return (1 + max_k_sel + 3) & ~3;
}

std::size_t spark_mask_u16_count(int S, int H, float topk_ratio, int block_size) noexcept {
  if (S <= 0 || H <= 0) return 0;
  const int bs = (block_size > 0) ? block_size : BM;
  const std::size_t num_blocks = static_cast<std::size_t>((S + bs - 1) / bs);
  const std::size_t row_stride = static_cast<std::size_t>(spark_mask_row_stride(S, topk_ratio, bs));
  return static_cast<std::size_t>(H) * num_blocks * row_stride;
}

void attend_spark_sm120(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
                        int S, int H, int D, int valid_len, const SparkConfig& cfg, uint16_t* cached_mask_buf,
                        bool compute_mask, Arena& scratch, cudaStream_t stream, BlasEngine* blas) {
  if (S <= 0 || H <= 0) return;
  if (D != 128 && D != 64) {
    throw std::invalid_argument("attend_spark_sm120: unsupported head dim D=" + std::to_string(D) +
                                " (expected 64 or 128)");
  }
  if (cfg.block_size != BM) {
    throw std::invalid_argument("attend_spark_sm120: unsupported block_size=" + std::to_string(cfg.block_size) +
                                " (expected 64)");
  }

  const int eff_len = (valid_len > 0) ? std::min(valid_len, S) : S;
  if (eff_len <= 0) {
    const size_t o_bytes = static_cast<size_t>(S) * H * D * sizeof(__nv_bfloat16);
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(O, 0, o_bytes, stream));
    return;
  }

  if (D == 128) {
    attend_spark_sm120_dispatch<128>(Q, K, V, O, S, H, eff_len, cfg, cached_mask_buf, compute_mask, scratch, stream,
                                     blas);
  } else {
    attend_spark_sm120_dispatch<64>(Q, K, V, O, S, H, eff_len, cfg, cached_mask_buf, compute_mask, scratch, stream,
                                    blas);
  }
}

void attend_spark_fp8_prepped_sm120(const PreppedQkvFp8& qkv_fp8, __nv_bfloat16* O,
                                    const SparkConfig& cfg, uint16_t* cached_mask_buf,
                                    bool compute_mask, float* out_scale,
                                    Arena& scratch, cudaStream_t stream, BlasEngine* blas) {
  if (qkv_fp8.S <= 0 || qkv_fp8.H <= 0) return;
  if (qkv_fp8.D != 128) {
    throw std::invalid_argument("attend_spark_fp8_prepped_sm120: only D=128 supported");
  }
  if (qkv_fp8.S_q_pad != qkv_fp8.S_k_pad) {
    throw std::invalid_argument("attend_spark_fp8_prepped_sm120: S_q_pad must equal S_k_pad (q_pad_align=64)");
  }
  if (cfg.block_size != BM) {
    throw std::invalid_argument("attend_spark_fp8_prepped_sm120: unsupported block_size=" +
                                std::to_string(cfg.block_size) + " (expected 64)");
  }
  if (qkv_fp8.eff_len <= 0) {
    const size_t o_bytes = static_cast<size_t>(qkv_fp8.S) * qkv_fp8.H * qkv_fp8.D * sizeof(__nv_bfloat16);
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(O, 0, o_bytes, stream));
    if (out_scale != nullptr) {
      set_min_scale_attn_kernel<><<<1, 1, 0, stream>>>(out_scale);
      H3CUDA_CUDA_CHECK(cudaGetLastError());
    }
    return;
  }

  Arena::Scope scope(scratch);

  const int S = qkv_fp8.S;
  const int H = qkv_fp8.H;
  const int eff_len = qkv_fp8.eff_len;
  const int S_pad = qkv_fp8.S_k_pad;  // equals S_q_pad when q_pad_align == 64
  const int num_blocks = S_pad / BM;
  const int max_blocks = (S + BM - 1) / BM;
  if (max_blocks > 65535) {
    throw std::invalid_argument("attend_spark_fp8_prepped_sm120: sequence too long for uint16_t block IDs");
  }

  const bool use_cached = (cached_mask_buf != nullptr);
  const bool should_compute = compute_mask || !use_cached || !cfg.reuse_mask;
  const int mask_blocks = use_cached ? max_blocks : num_blocks;
  const int mask_row_stride =
      use_cached ? spark_mask_row_stride(S, cfg.topk_ratio, cfg.block_size)
                 : spark_mask_row_stride(eff_len, cfg.topk_ratio, cfg.block_size);

  uint16_t* mask_buf = use_cached
                           ? cached_mask_buf
                           : scratch.alloc<uint16_t>(static_cast<size_t>(H) * mask_blocks * mask_row_stride);

  if (should_compute) {
    const float ratio = std::clamp(cfg.topk_ratio, 0.0f, 1.0f);
    const int k_sel = std::min(num_blocks, std::max(4, static_cast<int>(std::ceil(ratio * num_blocks))));

    if (k_sel < num_blocks && (qkv_fp8.mean_Q == nullptr || qkv_fp8.mean_K == nullptr)) {
      throw std::invalid_argument(
          "attend_spark_fp8_prepped_sm120: mean_Q/mean_K required when computing Spark mask");
    }
    launch_spark_topk_u16<128>(qkv_fp8.mean_Q, qkv_fp8.mean_K, mask_buf, H, num_blocks, mask_blocks,
                               mask_row_stride, k_sel, blas, scratch, stream);
  }

  if (out_scale != nullptr) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  }

  alignas(64) CUtensorMap tma_K{};
  alignas(64) CUtensorMap tma_V{};
  make_kv_tma_descs<128, BN>(tma_K, tma_V, qkv_fp8.K_fp8, qkv_fp8.V_fp8_T, 1, H, S_pad);

  const float sm_scale = 1.0f / std::sqrt(128.0f);
  const dim3 attn_grid(num_blocks, H);
  if ((eff_len & (BN - 1)) == 0) {
    flash_attn_spark_fp8_sm120_kernel<128, false><<<attn_grid, NUM_THREADS, 0, stream>>>(
        qkv_fp8.Q_fp8, qkv_fp8.q_scale, qkv_fp8.K_fp8, qkv_fp8.k_tile_scale,
        qkv_fp8.V_fp8_T, qkv_fp8.v_scale, tma_K, tma_V, mask_buf, O, out_scale,
        H, eff_len, S_pad, mask_blocks, mask_row_stride, sm_scale);
  } else {
    flash_attn_spark_fp8_sm120_kernel<128, true><<<attn_grid, NUM_THREADS, 0, stream>>>(
        qkv_fp8.Q_fp8, qkv_fp8.q_scale, qkv_fp8.K_fp8, qkv_fp8.k_tile_scale,
        qkv_fp8.V_fp8_T, qkv_fp8.v_scale, tma_K, tma_V, mask_buf, O, out_scale,
        H, eff_len, S_pad, mask_blocks, mask_row_stride, sm_scale);
  }

  if (eff_len < S) {
    launch_zero_tail_bf16(O, 1, S, eff_len, H, 128, stream);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3cuda
