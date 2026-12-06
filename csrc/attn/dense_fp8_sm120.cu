#include "attn/attn.h"
#include "attn/tma_utils.cuh"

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
constexpr int NUM_THREADS = 128;  // 4 warps x 32 threads (16 Q-rows per warp)
constexpr float LOG2E = 1.4426950408889634074f;
constexpr float MASK_VAL = -1e38f;
constexpr float MASK_HALF = -5e37f;

// Blackwell sm_120a FP8 FlashAttention kernel (BM=64, BN=64, 4 warps/CTA, D=128 or D=64, GQA, causal/bidirectional).
// Optimizations:
//   - Hardware 2D TMA (CUtensorMap + mbarrier) double-buffered K/V loads with single __syncthreads()/tile.
//   - Zero-shuffle P@V via k-permuted V_fp8_T (plain pack_fp8x4, zero __shfl_sync / zero __byte_perm).
//   - 32,784 bytes (32.02 KB) SMEM for D=128 (smem_K[2] + smem_V[2] + mbar[2]) -> 3 CTAs/SM = 12 warps/SM,
//     168-reg/thread budget with ZERO register spills!
//   - Per-64-token-tile K-scale (k_tile_scale[B, H_kv, total_k_tiles]): eliminates smem_kscale, inner LDS,
//     and 32 (qs*ks) multiplies; folds sc directly into fmaf(s, sc, neg_m_sub) before ex2.approx.
//   - Optional online skip-softmax (USE_SKIP_SOFTMAX): skips exp2/pack/V-loads/P@V MMAs when a warp's tile max
//     lies more than skip_softmax_tau log2-units below the running max, while preserving CTA barriers/TMA.
//   - Interleaved SFU ex2.approx + FP8 packing with Tensor Core P@V QMMAs.
//   - Direct L1-cached v_scale epilogue read + optional fused per-tensor output amax->scale recording.
template <int D, bool CAUSAL, bool USE_SKIP_SOFTMAX = false>
__global__ void __launch_bounds__(NUM_THREADS, 3)
flash_attn_dense_fp8_sm120_kernel(
    const uint8_t* __restrict__ Q_fp8,         // [B, H_q,  S_q_pad, D]
    const float* __restrict__ q_scale,         // [B, H_q,  S_q_pad]
    const uint8_t* __restrict__ K_fp8,         // [B, H_kv, S_k_pad, D] (< sm_90 fallback)
    const float* __restrict__ k_tile_scale,    // [B, H_kv, total_k_tiles]
    const uint8_t* __restrict__ V_fp8_T,       // [B, H_kv, total_k_tiles, D, 64] (< sm_90 fallback)
    const float* __restrict__ v_scale,         // [B, H_kv, D]
    __grid_constant__ const CUtensorMap tma_K,
    __grid_constant__ const CUtensorMap tma_V,
    __nv_bfloat16* __restrict__ O,             // [B, S_q,  H_q, D]
    float* __restrict__ out_scale,             // Optional [1] per-tensor FP8 scale (amax / 448.0f)
    int S_q, int H_q, int H_kv, int gqa_ratio,
    int eff_q, int eff_k, int S_q_pad, int S_k_pad,
    float sm_scale, float skip_softmax_tau) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  constexpr int KD_STEPS = D / 32;
  constexpr int DN_TILES = D / 8;
  constexpr int QUARTER_DN = DN_TILES / 4;  // 4 for D=128, 2 for D=64

  const int qb = static_cast<int>(blockIdx.x);
  const int h_q = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int h_kv = h_q / gqa_ratio;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;

  const int q_tile_start = qb * BM;
  const int q_row0 = q_tile_start + wid * 16 + groupID;
  const int q_row1 = q_row0 + 8;

  // Double-buffered SMEM tiles (alignas(1024) matches hardware TMA swizzle atoms;
  // D=128: 32,784 B -> 3 CTAs/SM = 12 warps/SM; D=64: 16,400 B -> >= 3 CTAs/SM).
  __shared__ alignas(1024) uint8_t smem_K[2][BN * D];
  __shared__ alignas(1024) uint8_t smem_V[2][D * BN];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ alignas(8)    uint64_t mbar[2];
#endif

  const size_t bh_q = static_cast<size_t>(b) * H_q + h_q;
  const size_t bh_kv = static_cast<size_t>(b) * H_kv + h_kv;

  // 1. Stage Q tile [BM=64, D] through smem_K[0] into warp-persistent registers q_frag[KD_STEPS][4].
  {
    const uint8_t* Q_tile = Q_fp8 + (bh_q * S_q_pad + q_tile_start) * D;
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

  // 2. Load per-row Q scale (folded with sm_scale * log2(e)) directly into registers.
  const float* qs_ptr = q_scale + bh_q * S_q_pad;
  const float qs0 = (q_row0 < eff_q) ? (qs_ptr[q_row0] * sm_scale * LOG2E) : 0.0f;
  const float qs1 = (q_row1 < eff_q) ? (qs_ptr[q_row1] * sm_scale * LOG2E) : 0.0f;

  // 3. Determine active K-tile range (causal early-exit).
  const int causal_offset = eff_k - eff_q;
  const int total_k_tiles = S_k_pad / BN;
  const int q_tile_end = min(q_tile_start + BM, eff_q);
  const int max_k_excl = CAUSAL ? max(0, min(eff_k, q_tile_end + causal_offset)) : eff_k;
  const int num_k_tiles = (max_k_excl + BN - 1) / BN;

  const float* kscale_head = k_tile_scale + bh_kv * total_k_tiles;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  (void)K_fp8;
  (void)V_fp8_T;
  const int32_t k_head_row = static_cast<int32_t>(bh_kv * S_k_pad);
  const int32_t v_head_row = static_cast<int32_t>(bh_kv * total_k_tiles * D);
  auto load_kv_tile_tma = [&](int kt, int st) {
    mbarrier_arrive_expect_tx(&mbar[st], static_cast<uint32_t>(BN * D + D * BN));
    tma_load_2d(&smem_K[st][0], &tma_K, &mbar[st], 0, k_head_row + kt * BN);
    tma_load_2d(&smem_V[st][0], &tma_V, &mbar[st], 0, v_head_row + kt * D);
  };
#else
  (void)tma_K;
  (void)tma_V;
  const uint8_t* K_head = K_fp8 + bh_kv * S_k_pad * D;
  const uint8_t* V_head = V_fp8_T + bh_kv * total_k_tiles * (static_cast<size_t>(D) * BN);
  auto load_kv_tile_cp = [&](int kt, int st) {
    const uint8_t* K_tile = K_head + static_cast<size_t>(kt) * (BN * D) + tid * 16;
    const uint8_t* V_tile = V_head + static_cast<size_t>(kt) * (D * BN) + tid * 16;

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

  // 4. Double-buffered FlashAttention main loop.
  if (num_k_tiles > 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (tid == 0) {
      load_kv_tile_tma(0, 0);
    }
#else
    load_kv_tile_cp(0, 0);
#endif
  }

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t phase = static_cast<uint32_t>((kt >> 1) & 1);
    if (kt + 1 < num_k_tiles && tid == 0) {
      load_kv_tile_tma(kt + 1, nxt);
    }
    mbarrier_wait_parity(&mbar[cur], phase);
#else
    if (kt + 1 < num_k_tiles) {
      load_kv_tile_cp(kt + 1, nxt);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
#endif

    // Hoist CTA-uniform scalar K-tile scale load before Q@K^T so latency hides behind 32 MMAs.
    const float ks = kscale_head[kt];
    const int k_tile_start = kt * BN;

    // --- 4a. S = Q_fp8 @ K_fp8^T (16 x 64 per warp) ---
    float s[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      s[ni][0] = 0.0f;
      s[ni][1] = 0.0f;
      s[ni][2] = 0.0f;
      s[ni][3] = 0.0f;
    }

    {
      const int lane_row = ((lane >> 4) << 3) + (lane & 7);
      const int lane_col = ((lane >> 3) & 1) << 4;
      const uint32_t k_base_off = static_cast<uint32_t>(swizzle_tile<D>(lane_row, lane_col));
      const uint32_t smem_k_cur = smem_u32(&smem_K[cur][0]);
      unroll_for<KD_STEPS>([&](auto kd_c) {
        constexpr int kd = kd_c.value;
        const uint32_t k_addr = smem_k_cur + (k_base_off ^ (static_cast<uint32_t>(kd) << 5));
        unroll_for<4>([&](auto ni2_c) {
          constexpr int ni2 = ni2_c.value;
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_u32<ni2 * (16 * D)>(b0, b1, b2, b3, k_addr);
          mma_fp8_m16n8k32_f32(
              s[2 * ni2][0], s[2 * ni2][1], s[2 * ni2][2], s[2 * ni2][3],
              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
              b0, b1,
              s[2 * ni2][0], s[2 * ni2][1], s[2 * ni2][2], s[2 * ni2][3]);
          mma_fp8_m16n8k32_f32(
              s[2 * ni2 + 1][0], s[2 * ni2 + 1][1], s[2 * ni2 + 1][2], s[2 * ni2 + 1][3],
              q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
              b2, b3,
              s[2 * ni2 + 1][0], s[2 * ni2 + 1][1], s[2 * ni2 + 1][2], s[2 * ni2 + 1][3]);
        });
      });
    }

    // --- 4b. Unscaled tile max + boundary/causal mask + single scalar multiply by sc = qs * ks ---
    const float sc0 = qs0 * ks;
    const float sc1 = qs1 * ks;
    const bool need_mask = (k_tile_start + BN > eff_k) ||
                           (CAUSAL && (k_tile_start + BN > q_tile_start + causal_offset + 1));
    float raw_m0;
    float raw_m1;

    if (!need_mask) {
      raw_m0 = fmaxf(s[0][0], s[0][1]);
      raw_m1 = fmaxf(s[0][2], s[0][3]);
      #pragma unroll
      for (int ni = 1; ni < 8; ++ni) {
        raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
        raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
      }
    } else if constexpr (CAUSAL) {
      const int lim0 = min(eff_k, q_row0 + causal_offset + 1);
      const int lim1 = min(eff_k, q_row1 + causal_offset + 1);
      raw_m0 = MASK_VAL;
      raw_m1 = MASK_VAL;
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int gk0 = k_tile_start + ni * 8 + tid_in_group * 2;
        const int gk1 = gk0 + 1;
        if (gk0 >= lim0) s[ni][0] = MASK_VAL;
        if (gk1 >= lim0) s[ni][1] = MASK_VAL;
        if (gk0 >= lim1) s[ni][2] = MASK_VAL;
        if (gk1 >= lim1) s[ni][3] = MASK_VAL;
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
        if (gk0 >= eff_k) {
          s[ni][0] = MASK_VAL;
          s[ni][2] = MASK_VAL;
        }
        if (gk1 >= eff_k) {
          s[ni][1] = MASK_VAL;
          s[ni][3] = MASK_VAL;
        }
        raw_m0 = fmaxf(raw_m0, fmaxf(s[ni][0], s[ni][1]));
        raw_m1 = fmaxf(raw_m1, fmaxf(s[ni][2], s[ni][3]));
      }
    }
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 1));
    raw_m0 = fmaxf(raw_m0, __shfl_xor_sync(0xffffffffu, raw_m0, 2));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 1));
    raw_m1 = fmaxf(raw_m1, __shfl_xor_sync(0xffffffffu, raw_m1, 2));

    const float tile_m0 = (raw_m0 <= MASK_HALF) ? MASK_VAL : (raw_m0 * sc0);
    const float tile_m1 = (raw_m1 <= MASK_HALF) ? MASK_VAL : (raw_m1 * sc1);

    // Optional warp-uniform online skip-softmax: skip exp2, FP8 packing, V SMEM loads, and P@V MMAs
    // when all 16 Q-rows in this warp fall > skip_softmax_tau log2-units below the running max.
    // Compiled out completely when USE_SKIP_SOFTMAX == false (zero extra instructions).
    bool skip_tile = false;
    if constexpr (USE_SKIP_SOFTMAX) {
      if (kt > 0) {
        skip_tile = (__all_sync(0xffffffffu,
            (tile_m0 < m0 - skip_softmax_tau) && (tile_m1 < m1 - skip_softmax_tau)) != 0);
      }
    } else {
      (void)skip_softmax_tau;
    }

    if (!skip_tile) {
      // --- 4c. Online softmax rescale (skip o_acc rescale when max did not grow) ---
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

      // --- 4d + 4e. Interleaved SFU ex2(fmaf(s, sc, neg_m_sub)) + FP8 packing + Tensor Core P@V QMMAs ---
      const float sc0_eff = (m_new0 <= MASK_HALF) ? 0.0f : sc0;
      const float sc1_eff = (m_new1 <= MASK_HALF) ? 0.0f : sc1;
      const float neg_m0_sub = (m_new0 <= MASK_HALF) ? -1e9f : (LOG2_448 - m_new0);
      const float neg_m1_sub = (m_new1 <= MASK_HALF) ? -1e9f : (LOG2_448 - m_new1);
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

      // (a) Exp + pack first 32 K-cols -> pa0..pa3
      uint32_t pa0, pa1, pa2, pa3;
      exp_and_pack(0, 1, pa0, pa1);
      exp_and_pack(2, 3, pa2, pa3);

      const int lane_row = ((lane >> 4) << 3) + (lane & 7);
      const int lane_col = ((lane >> 3) & 1) << 4;
      const uint32_t v_addr0 = smem_u32(&smem_V[cur][0]) +
                               static_cast<uint32_t>(swizzle_64B(lane_row, lane_col));

      // (b1) First half of P_lo @ V_lo
      unroll_for<QUARTER_DN>([&](auto di2_c) {
        constexpr int di2 = di2_c.value;
        uint32_t vb0, vb1, vb2, vb3;
        ldmatrix_x4_u32<di2 * 1024>(vb0, vb1, vb2, vb3, v_addr0);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pa0, pa1, pa2, pa3, vb0, vb1,
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pa0, pa1, pa2, pa3, vb2, vb3,
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
      });

      // (b2) Exp + pack K-cols 32..47 -> pb0, pb1 (overlaps with Tensor Core QMMAs!)
      uint32_t pb0, pb1, pb2, pb3;
      exp_and_pack(4, 5, pb0, pb1);

      // (b3) Second half of P_lo @ V_lo
      unroll_for<DN_TILES / 2 - QUARTER_DN>([&](auto di2_off_c) {
        constexpr int di2 = QUARTER_DN + di2_off_c.value;
        uint32_t vb0, vb1, vb2, vb3;
        ldmatrix_x4_u32<di2 * 1024>(vb0, vb1, vb2, vb3, v_addr0);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pa0, pa1, pa2, pa3, vb0, vb1,
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pa0, pa1, pa2, pa3, vb2, vb3,
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
      });

      // (b4) Exp + pack K-cols 48..63 -> pb2, pb3 (overlaps with Tensor Core QMMAs!)
      exp_and_pack(6, 7, pb2, pb3);

      tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
      tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
      tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
      tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);
      l0 += tile_l0;
      l1 += tile_l1;

      // (c) Full P_hi @ V_hi (smem_V is alignas(128), so v_addr0 ^ 32u == smem_v_cur + (v_base_off ^ 32u))
      const uint32_t v_addr1 = v_addr0 ^ 32u;
      unroll_for<DN_TILES / 2>([&](auto di2_c) {
        constexpr int di2 = di2_c.value;
        uint32_t vb0, vb1, vb2, vb3;
        ldmatrix_x4_u32<di2 * 1024>(vb0, vb1, vb2, vb3, v_addr1);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pb0, pb1, pb2, pb3, vb0, vb1,
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pb0, pb1, pb2, pb3, vb2, vb3,
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
      });
    }
    __syncthreads();
  }

  // 5. Epilogue: dequantize by (v_scale / l) [448 already folded into l], store BF16 to O [B, S_q, H_q, D],
  //    and optionally record global output FP8 scale (amax / 448.0f) reusing smem_K[0] (ZERO extra SMEM).
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const size_t o_batch_off = static_cast<size_t>(b) * S_q * H_q * D;
  const float* vs_head = v_scale + bh_kv * D;

  float local_amax = 0.0f;
  if (q_row0 < eff_q) {
    __nv_bfloat16* o_row = O + o_batch_off + (static_cast<size_t>(q_row0) * H_q + h_q) * D;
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
  if (q_row1 < eff_q) {
    __nv_bfloat16* o_row = O + o_batch_off + (static_cast<size_t>(q_row1) * H_q + h_q) * D;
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

// -----------------------------------------------------------------------------
// Fused DiT QKV Split + Per-Head QK-RMSNorm + 3D GPT-NeoX RoPE -> Prepped FP8
// -----------------------------------------------------------------------------

// Pass 1 (D=128): Reads qkv_buf [S, 3*H*128] ONCE per 64-token block (blk, h):
//   - Q: RMSNorm + warp-shuffle 3D RoPE -> Q_fp8[H, S_q_pad, 128] + q_scale[H, S_q_pad]
//   - K: RMSNorm + warp-shuffle 3D RoPE -> K_fp8[H, S_k_pad, 128] + k_tile_scale[H, num_k_tiles]
//   - V: accumulates per-head-per-channel v_amax[H, 128] via atomicMax
//   - Optional (COMPUTE_MEANS=true): writes 64-token mean_Q/mean_K[H, num_k_tiles, 128] for Spark!
// Zero intermediate BF16 Q/K/V, zero SMEM for RoPE, 100% coalesced I/O.
// Launch: block = 256 (8 warps x 32 lanes, 4 dims/lane), grid = (S_q_pad / 64, H).
template <bool HEAD_INTERLEAVED, bool COMPUTE_MEANS>
__global__ void fused_qkv_qk_fp8_v_amax_d128_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [S, 3 * H * 128]
    const __nv_bfloat16* __restrict__ q_norm_w,    // optional [128]
    const __nv_bfloat16* __restrict__ k_norm_w,    // optional [128]
    const __nv_bfloat16* __restrict__ rope_table,  // optional [S, rot_dim]
    int rot_dim,
    uint8_t* __restrict__ Q_fp8,                   // [H, S_q_pad, 128]
    float* __restrict__ q_scale,                   // [H, S_q_pad]
    uint8_t* __restrict__ K_fp8,                   // [H, S_k_pad, 128]
    float* __restrict__ k_tile_scale,              // [H, num_k_tiles]
    float* __restrict__ v_amax,                    // [H, 128]
    float* __restrict__ mean_Q,                    // optional [H, num_k_tiles, 128]
    float* __restrict__ mean_K,                    // optional [H, num_k_tiles, 128]
    int H, int eff_len, int S_q_pad, int S_k_pad, int num_k_tiles, float eps) {
  const int blk  = static_cast<int>(blockIdx.x);
  const int h    = static_cast<int>(blockIdx.y);
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  // Tail Q-padding tile (only when Dense BM=128 adds 64 extra Q rows beyond S_k_pad).
  if (blk >= num_k_tiles) {
    uint32_t* Q_blk = reinterpret_cast<uint32_t*>(
        Q_fp8 + (static_cast<size_t>(h) * S_q_pad + blk * 64) * 128);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int r = t * 8 + wid;
      Q_blk[r * 32 + lane] = 0u;
      if (lane == 0) {
        q_scale[static_cast<size_t>(h) * S_q_pad + blk * 64 + r] = 0.0f;
      }
    }
    return;
  }

  // Load per-head RMSNorm weights ONCE per CTA into 8 registers.
  float qw0 = 1.0f, qw1 = 1.0f, qw2 = 1.0f, qw3 = 1.0f;
  if (q_norm_w != nullptr) {
    const uint2 raw_qw = reinterpret_cast<const uint2*>(q_norm_w)[lane];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_qw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_qw.y));
    qw0 = a.x; qw1 = a.y; qw2 = b.x; qw3 = b.y;
  }
  float kw0 = 1.0f, kw1 = 1.0f, kw2 = 1.0f, kw3 = 1.0f;
  if (k_norm_w != nullptr) {
    const uint2 raw_kw = reinterpret_cast<const uint2*>(k_norm_w)[lane];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_kw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_kw.y));
    kw0 = a.x; kw1 = a.y; kw2 = b.x; kw3 = b.y;
  }

  const bool has_rope = (rope_table != nullptr && rot_dim > 0);
  const int half_v = rot_dim >> 3;  // 12 for rot_dim=96 (4 dims/lane)
  const int rot_v  = rot_dim >> 2;  // 24 for rot_dim=96
  const int partner = (lane < half_v) ? (lane + half_v) : ((lane < rot_v) ? (lane - half_v) : lane);
  const int cos_idx = (lane < half_v) ? lane : (lane - half_v);
  const int sin_idx = (lane < half_v) ? (lane + half_v) : lane;

  const size_t HD = static_cast<size_t>(H) * 128;
  const size_t row_stride = 3 * HD;
  const size_t q_head_off = HEAD_INTERLEAVED ? (static_cast<size_t>(h) * 3 * 128) : (static_cast<size_t>(h) * 128);
  const size_t k_head_off = HEAD_INTERLEAVED ? ((static_cast<size_t>(h) * 3 + 1) * 128) : (HD + static_cast<size_t>(h) * 128);
  const size_t v_head_off = HEAD_INTERLEAVED ? ((static_cast<size_t>(h) * 3 + 2) * 128) : (2 * HD + static_cast<size_t>(h) * 128);

  float k_reg[8][4];
  float k_tile_amax = 0.0f;
  float v_max[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float mq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float mk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  unroll_for<8>([&](auto t_c) {
    constexpr int t_iter = t_c.value;
    const int m = blk * 64 + t_iter * 8 + wid;
    const size_t q_row_out = static_cast<size_t>(h) * S_q_pad + m;
    uint32_t* Q_dst = reinterpret_cast<uint32_t*>(Q_fp8 + q_row_out * 128);

    if (m < eff_len) {
      const __nv_bfloat16* qkv_m = qkv + static_cast<size_t>(m) * row_stride;
      const uint2 q_raw = reinterpret_cast<const uint2*>(qkv_m + q_head_off)[lane];
      const uint2 k_raw = reinterpret_cast<const uint2*>(qkv_m + k_head_off)[lane];
      const uint2 v_raw = reinterpret_cast<const uint2*>(qkv_m + v_head_off)[lane];

      // Accumulate V per-channel amax from v_raw (0 extra global reads for Pass 1 of V!).
      {
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
        v_max[0] = fmaxf(v_max[0], fabsf(vf0.x));
        v_max[1] = fmaxf(v_max[1], fabsf(vf0.y));
        v_max[2] = fmaxf(v_max[2], fabsf(vf1.x));
        v_max[3] = fmaxf(v_max[3], fabsf(vf1.y));
      }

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
      const float inv_rms_q = (eps >= 0.0f) ? rsqrtf(sq_q * (1.0f / 128.0f) + eps) : 1.0f;
      const float inv_rms_k = (eps >= 0.0f) ? rsqrtf(sq_k * (1.0f / 128.0f) + eps) : 1.0f;

      float q0 = qf0.x * (inv_rms_q * qw0);
      float q1 = qf0.y * (inv_rms_q * qw1);
      float q2 = qf1.x * (inv_rms_q * qw2);
      float q3 = qf1.y * (inv_rms_q * qw3);

      float k0 = kf0.x * (inv_rms_k * kw0);
      float k1 = kf0.y * (inv_rms_k * kw1);
      float k2 = kf1.x * (inv_rms_k * kw2);
      float k3 = kf1.y * (inv_rms_k * kw3);

      // Zero-SMEM 3D GPT-NeoX partial RoPE via warp shuffle (exact match with ops.cu).
      if (has_rope) {
        const float pq0 = __shfl_sync(0xffffffffu, q0, partner);
        const float pq1 = __shfl_sync(0xffffffffu, q1, partner);
        const float pq2 = __shfl_sync(0xffffffffu, q2, partner);
        const float pq3 = __shfl_sync(0xffffffffu, q3, partner);

        const float pk0 = __shfl_sync(0xffffffffu, k0, partner);
        const float pk1 = __shfl_sync(0xffffffffu, k1, partner);
        const float pk2 = __shfl_sync(0xffffffffu, k2, partner);
        const float pk3 = __shfl_sync(0xffffffffu, k3, partner);

        if (lane < rot_v) {
          const uint2* rope_v = reinterpret_cast<const uint2*>(rope_table + static_cast<size_t>(m) * rot_dim);
          const uint2 rc = rope_v[cos_idx];
          const uint2 rs = rope_v[sin_idx];
          const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rc.x));
          const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rc.y));
          const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rs.x));
          const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rs.y));
          const float sgn = (lane < half_v) ? -1.0f : 1.0f;
          q0 = fmaf(sgn * pq0, s0.x, q0 * c0.x);
          q1 = fmaf(sgn * pq1, s0.y, q1 * c0.y);
          q2 = fmaf(sgn * pq2, s1.x, q2 * c1.x);
          q3 = fmaf(sgn * pq3, s1.y, q3 * c1.y);
          k0 = fmaf(sgn * pk0, s0.x, k0 * c0.x);
          k1 = fmaf(sgn * pk1, s0.y, k1 * c0.y);
          k2 = fmaf(sgn * pk2, s1.x, k2 * c1.x);
          k3 = fmaf(sgn * pk3, s1.y, k3 * c1.y);
        }
      }

      // Per-row Q quantization -> Q_fp8 + q_scale
      float q_amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, off));
      }
      const float q_sc = fmaxf(q_amax * (1.0f / 448.0f), 1e-12f);
      const float inv_q_sc = 1.0f / q_sc;
      if (lane == 0) {
        q_scale[q_row_out] = q_sc;
      }
      Q_dst[lane] = pack_fp8x4(q0 * inv_q_sc, q1 * inv_q_sc, q2 * inv_q_sc, q3 * inv_q_sc);

      // Hold K in registers for per-64-token-tile scale reduction
      k_reg[t_iter][0] = k0;
      k_reg[t_iter][1] = k1;
      k_reg[t_iter][2] = k2;
      k_reg[t_iter][3] = k3;
      k_tile_amax = fmaxf(k_tile_amax, fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));

      if constexpr (COMPUTE_MEANS) {
        mq_acc[0] += q0; mq_acc[1] += q1; mq_acc[2] += q2; mq_acc[3] += q3;
        mk_acc[0] += k0; mk_acc[1] += k1; mk_acc[2] += k2; mk_acc[3] += k3;
      }
    } else {
      Q_dst[lane] = 0u;
      if (lane == 0) {
        q_scale[q_row_out] = 0.0f;
      }
      k_reg[t_iter][0] = 0.0f;
      k_reg[t_iter][1] = 0.0f;
      k_reg[t_iter][2] = 0.0f;
      k_reg[t_iter][3] = 0.0f;
    }
  });

  // Reduce per-tile K amax across all 8 warps (64 tokens x 128 dims).
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    k_tile_amax = fmaxf(k_tile_amax, __shfl_xor_sync(0xffffffffu, k_tile_amax, off));
  }
  __shared__ float smem_red[8][128];  // 4 KB SMEM reused for k_amax, v_amax, mean_Q, mean_K
  if (lane == 0) {
    smem_red[wid][0] = k_tile_amax;
  }
  __syncthreads();
  if (wid == 0) {
    float wm = (lane < 8) ? smem_red[lane][0] : 0.0f;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    if (lane == 0) smem_red[0][0] = wm;
  }
  __syncthreads();

  const float k_sc = fmaxf(smem_red[0][0] * (1.0f / 448.0f), 1e-12f);
  const float inv_k_sc = 1.0f / k_sc;
  if (tid == 0) {
    k_tile_scale[static_cast<size_t>(h) * num_k_tiles + blk] = k_sc;
  }

  // Write K_fp8 directly from registers (coalesced 128B cache-line writes).
  unroll_for<8>([&](auto t_c) {
    constexpr int t_iter = t_c.value;
    const int m = blk * 64 + t_iter * 8 + wid;
    uint32_t* K_dst = reinterpret_cast<uint32_t*>(K_fp8 + (static_cast<size_t>(h) * S_k_pad + m) * 128);
    if (m < eff_len) {
      K_dst[lane] = pack_fp8x4(
          k_reg[t_iter][0] * inv_k_sc, k_reg[t_iter][1] * inv_k_sc,
          k_reg[t_iter][2] * inv_k_sc, k_reg[t_iter][3] * inv_k_sc);
    } else {
      K_dst[lane] = 0u;
    }
  });

  // Reduce V per-channel amax across 8 warps and atomicMax into v_amax[h, 0..127].
  __syncthreads();
  *reinterpret_cast<float4*>(&smem_red[wid][lane * 4]) = make_float4(v_max[0], v_max[1], v_max[2], v_max[3]);
  __syncthreads();
  if (tid < 128) {
    float cmax = smem_red[0][tid];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      cmax = fmaxf(cmax, smem_red[w][tid]);
    }
    if (cmax > 0.0f) {
      atomicMax(reinterpret_cast<uint32_t*>(v_amax + static_cast<size_t>(h) * 128 + tid), __float_as_uint(cmax));
    }
  }

  // Optional fused Spark 64-token mean_Q and mean_K (ZERO extra global reads of Q/K!).
  if constexpr (COMPUTE_MEANS) {
    const int valid_cnt = min(64, max(0, eff_len - blk * 64));
    const float inv_cnt = (valid_cnt > 0) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;

    __syncthreads();
    *reinterpret_cast<float4*>(&smem_red[wid][lane * 4]) = make_float4(mq_acc[0], mq_acc[1], mq_acc[2], mq_acc[3]);
    __syncthreads();
    if (tid < 128) {
      float sum = smem_red[0][tid];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        sum += smem_red[w][tid];
      }
      mean_Q[(static_cast<size_t>(h) * num_k_tiles + blk) * 128 + tid] = sum * inv_cnt;
    }

    __syncthreads();
    *reinterpret_cast<float4*>(&smem_red[wid][lane * 4]) = make_float4(mk_acc[0], mk_acc[1], mk_acc[2], mk_acc[3]);
    __syncthreads();
    if (tid < 128) {
      float sum = smem_red[0][tid];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        sum += smem_red[w][tid];
      }
      mean_K[(static_cast<size_t>(h) * num_k_tiles + blk) * 128 + tid] = sum * inv_cnt;
    }
  }
}

// Pass 2 for V (D=128): reads ONLY the V-slice directly from qkv_buf [S, 3*H*128] BF16,
// quantizes using v_amax[H, 128], writes v_scale[H, 128] and pre-transposed V_fp8_T[H, num_k_tiles, 128, 64].
// Launch: block = 256, grid = (num_k_tiles, H).
template <bool HEAD_INTERLEAVED>
__global__ void prep_v_from_qkv_quant_transpose_d128_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [S, 3 * H * 128]
    const float* __restrict__ v_amax,       // [H, 128]
    uint8_t* __restrict__ V_fp8_T,          // [H, num_k_tiles, 128, 64]
    float* __restrict__ v_scale,            // [H, 128]
    int H, int eff_len, int num_k_tiles) {
  constexpr int D = 128;
  constexpr int D_CHUNKS = D / 8;         // 16
  constexpr int V_THREADS = 16 * D_CHUNKS; // 256

  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int d_chunk = tid & (D_CHUNKS - 1);
  const int k_group = tid / D_CHUNKS;  // 0..15 (4 consecutive tokens per group)

  const float* am_ptr = v_amax + static_cast<size_t>(h) * D + d_chunk * 8;
  const float4 am0 = *reinterpret_cast<const float4*>(am_ptr + 0);
  const float4 am1 = *reinterpret_cast<const float4*>(am_ptr + 4);

  float sc[8];
  sc[0] = fmaxf(am0.x * (1.0f / 448.0f), 1e-12f);
  sc[1] = fmaxf(am0.y * (1.0f / 448.0f), 1e-12f);
  sc[2] = fmaxf(am0.z * (1.0f / 448.0f), 1e-12f);
  sc[3] = fmaxf(am0.w * (1.0f / 448.0f), 1e-12f);
  sc[4] = fmaxf(am1.x * (1.0f / 448.0f), 1e-12f);
  sc[5] = fmaxf(am1.y * (1.0f / 448.0f), 1e-12f);
  sc[6] = fmaxf(am1.z * (1.0f / 448.0f), 1e-12f);
  sc[7] = fmaxf(am1.w * (1.0f / 448.0f), 1e-12f);

  if (t == 0 && k_group == 0) {
    float* vs_ptr = v_scale + static_cast<size_t>(h) * D + d_chunk * 8;
    *reinterpret_cast<float4*>(vs_ptr + 0) = make_float4(sc[0], sc[1], sc[2], sc[3]);
    *reinterpret_cast<float4*>(vs_ptr + 4) = make_float4(sc[4], sc[5], sc[6], sc[7]);
  }

  float inv_sc[8];
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    inv_sc[c] = 1.0f / sc[c];
  }

  __shared__ uint32_t smem_t[16][D_CHUNKS + 1][9];

  const int k0 = t * 64 + k_group * 4;
  const size_t HD = static_cast<size_t>(H) * D;
  const size_t row_stride = 3 * HD;
  const size_t v_head_off = HEAD_INTERLEAVED ? ((static_cast<size_t>(h) * 3 + 2) * D) : (2 * HD + static_cast<size_t>(h) * D);
  const __nv_bfloat16* V_base = qkv + v_head_off + d_chunk * 8;

  uint4 r0, r1, r2, r3;
  if (k0 + 3 < eff_len) {
    r0 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 0) * row_stride);
    r1 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 1) * row_stride);
    r2 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 2) * row_stride);
    r3 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 3) * row_stride);
  } else {
    r0 = (k0 + 0 < eff_len) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 0) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r1 = (k0 + 1 < eff_len) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 1) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r2 = (k0 + 2 < eff_len) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 2) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r3 = (k0 + 3 < eff_len) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 3) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
  }

  auto pack_pair = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int c_base) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w3));
    const float is0 = inv_sc[c_base];
    const float is1 = inv_sc[c_base + 1];
    smem_t[k_group][d_chunk][c_base]     = pack_fp8x4(a0.x * is0, a1.x * is0, a2.x * is0, a3.x * is0);
    smem_t[k_group][d_chunk][c_base + 1] = pack_fp8x4(a0.y * is1, a1.y * is1, a2.y * is1, a3.y * is1);
  };

  pack_pair(r0.x, r1.x, r2.x, r3.x, 0);
  pack_pair(r0.y, r1.y, r2.y, r3.y, 2);
  pack_pair(r0.z, r1.z, r2.z, r3.z, 4);
  pack_pair(r0.w, r1.w, r2.w, r3.w, 6);
  __syncthreads();

  uint4* V_out = reinterpret_cast<uint4*>(
      V_fp8_T + (static_cast<size_t>(h) * num_k_tiles + t) * (static_cast<size_t>(D) * 64));
  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int chunk_idx = step * V_THREADS + tid;
    const int d_out = chunk_idx >> 2;
    const int c_out = chunk_idx & 3;
    const int dc = d_out >> 3;
    const int ch = d_out & 7;
    V_out[chunk_idx] = permute_v_k16(
        smem_t[c_out * 4 + 0][dc][ch],
        smem_t[c_out * 4 + 1][dc][ch],
        smem_t[c_out * 4 + 2][dc][ch],
        smem_t[c_out * 4 + 3][dc][ch]);
  }
}

// -----------------------------------------------------------------------------
// Fused Video VAE D=64 QKV Split + Unit QK-RMSNorm + 3D GPT-NeoX RoPE -> FP8
// -----------------------------------------------------------------------------

// Pass 1 (D=64, Video VAE): reads head-interleaved qkv [B, N, H, 3*64] BF16 ONCE per 64-token tile (kt, h, b):
//   - Q: unit-weight RMSNorm + warp-shuffle GPT-NeoX RoPE -> Q_fp8[B, H, S_pad, 64] + q_scale[B, H, S_pad]
//   - K: unit-weight RMSNorm + warp-shuffle GPT-NeoX RoPE -> K_fp8[B, H, S_pad, 64] + k_tile_scale[B, H, num_tiles]
//   - V: accumulates per-(B, H, D) v_amax[B, H, 64] via warp-shuffle + SMEM reduce + atomicMax
// Matches video_vae_kernels.cu qkv_split_qknorm_rope_d64_r48_kernel math bit-for-bit.
// Launch: block = 256 (32 sub-warps x 8 lanes, 8 dims/lane, 2 tokens/sub-warp), grid = (num_tiles, H, B).
__global__ void __launch_bounds__(256)
fused_qkv_qk_fp8_v_amax_d64_r48_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [B, N, H, 3 * 64]
    const __nv_bfloat16* __restrict__ rope_table,  // optional [N, rot_dim] (cos[0..half-1], sin[0..half-1])
    int rot_dim,
    uint8_t* __restrict__ Q_fp8,                   // [B, H, S_pad, 64]
    float* __restrict__ q_scale,                   // [B, H, S_pad]
    uint8_t* __restrict__ K_fp8,                   // [B, H, S_pad, 64]
    float* __restrict__ k_tile_scale,              // [B, H, num_tiles]
    float* __restrict__ v_amax,                    // [B, H, 64]
    int N, int H, int S_pad, int num_tiles, float eps) {
  const int kt = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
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
  const int half_chunks = rot_dim >> 4;  // 3 for rot_dim=48 (8 dims per sublane)
  const int rot_chunks = rot_dim >> 3;   // 6 for rot_dim=48
  const bool do_rot = has_rope && (sublane < rot_chunks);
  const int r_chunk = (sublane < half_chunks) ? sublane : (sublane - half_chunks);
  const int partner_sublane =
      (sublane < half_chunks) ? (sublane + half_chunks)
                              : ((sublane < rot_chunks) ? (sublane - half_chunks) : sublane);
  const int partner_lane = base_lane + partner_sublane;
  const float sign_s = (sublane < half_chunks) ? -1.0f : 1.0f;

  float k_reg[2][8];
  float k_tile_amax = 0.0f;
  float v_max[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  unroll_for<2>([&](auto t_c) {
    constexpr int t_iter = t_c.value;
    const int n = kt * 64 + t_iter * 32 + group;
    const size_t q_row_out = bh * S_pad + n;
    uint2* Q_dst = reinterpret_cast<uint2*>(Q_fp8 + q_row_out * 64);

    if (n < N) {
      const __nv_bfloat16* qkv_n = qkv_b + static_cast<size_t>(n) * row_stride;

      // Accumulate V per-channel amax directly from v_vec (release v_vec registers immediately).
      {
        const uint4 v_vec = __ldg(reinterpret_cast<const uint4*>(qkv_n + v_head_off) + sublane);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_vec);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 vf = __bfloat1622float2(vb[j]);
          v_max[2 * j + 0] = fmaxf(v_max[2 * j + 0], fabsf(vf.x));
          v_max[2 * j + 1] = fmaxf(v_max[2 * j + 1], fabsf(vf.y));
        }
      }

      // Load RoPE cos/sin row (rope_idx = n % N == n).
      uint4 c_vec = make_uint4(0u, 0u, 0u, 0u);
      uint4 s_vec = make_uint4(0u, 0u, 0u, 0u);
      if (do_rot) {
        const uint4* rope_u4 = reinterpret_cast<const uint4*>(rope_table + static_cast<size_t>(n) * rot_dim);
        c_vec = __ldg(rope_u4 + r_chunk);
        s_vec = __ldg(rope_u4 + half_chunks + r_chunk);
      }

      auto norm_and_rope = [&](const uint4& vec, float out_f[8]) {
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vec);
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 p = __bfloat1622float2(vb[j]);
          out_f[2 * j + 0] = p.x;
          out_f[2 * j + 1] = p.y;
          sq = fmaf(p.x, p.x, sq);
          sq = fmaf(p.y, p.y, sq);
        }
        sq += __shfl_xor_sync(sub_mask, sq, 4);
        sq += __shfl_xor_sync(sub_mask, sq, 2);
        sq += __shfl_xor_sync(sub_mask, sq, 1);
        const float inv_rms = (eps >= 0.0f) ? rsqrtf(sq * (1.0f / 64.0f) + eps) : 1.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          out_f[j] *= inv_rms;
        }
        if (has_rope) {
          const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&c_vec);
          const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&s_vec);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float p0 = __shfl_sync(sub_mask, out_f[2 * j + 0], partner_lane);
            const float p1 = __shfl_sync(sub_mask, out_f[2 * j + 1], partner_lane);
            if (do_rot) {
              const float2 cf = __bfloat1622float2(cb[j]);
              const float2 sf = __bfloat1622float2(sb[j]);
              out_f[2 * j + 0] = fmaf(p0, sign_s * sf.x, out_f[2 * j + 0] * cf.x);
              out_f[2 * j + 1] = fmaf(p1, sign_s * sf.y, out_f[2 * j + 1] * cf.y);
            }
          }
        }
      };

      // Q: RMSNorm + RoPE -> per-row FP8 quantization -> Q_fp8 + q_scale
      {
        const uint4 q_vec = __ldg(reinterpret_cast<const uint4*>(qkv_n + q_head_off) + sublane);
        float qf[8];
        norm_and_rope(q_vec, qf);
        float q_amax = fmaxf(
            fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3]))),
            fmaxf(fmaxf(fabsf(qf[4]), fabsf(qf[5])), fmaxf(fabsf(qf[6]), fabsf(qf[7]))));
        q_amax = fmaxf(q_amax, __shfl_xor_sync(sub_mask, q_amax, 4));
        q_amax = fmaxf(q_amax, __shfl_xor_sync(sub_mask, q_amax, 2));
        q_amax = fmaxf(q_amax, __shfl_xor_sync(sub_mask, q_amax, 1));
        const float q_sc = fmaxf(q_amax * (1.0f / 448.0f), 1e-12f);
        const float inv_q_sc = 1.0f / q_sc;
        if (sublane == 0) {
          q_scale[q_row_out] = q_sc;
        }
        const uint32_t q_lo = pack_fp8x4(
            qf[0] * inv_q_sc, qf[1] * inv_q_sc, qf[2] * inv_q_sc, qf[3] * inv_q_sc);
        const uint32_t q_hi = pack_fp8x4(
            qf[4] * inv_q_sc, qf[5] * inv_q_sc, qf[6] * inv_q_sc, qf[7] * inv_q_sc);
        Q_dst[sublane] = make_uint2(q_lo, q_hi);
      }

      // K: RMSNorm + RoPE -> hold in registers for per-64-token-tile scale reduction
      {
        const uint4 k_vec = __ldg(reinterpret_cast<const uint4*>(qkv_n + k_head_off) + sublane);
        norm_and_rope(k_vec, k_reg[t_iter]);
        const float km0 = fmaxf(fmaxf(fabsf(k_reg[t_iter][0]), fabsf(k_reg[t_iter][1])),
                                fmaxf(fabsf(k_reg[t_iter][2]), fabsf(k_reg[t_iter][3])));
        const float km1 = fmaxf(fmaxf(fabsf(k_reg[t_iter][4]), fabsf(k_reg[t_iter][5])),
                                fmaxf(fabsf(k_reg[t_iter][6]), fabsf(k_reg[t_iter][7])));
        k_tile_amax = fmaxf(k_tile_amax, fmaxf(km0, km1));
      }
    } else {
      Q_dst[sublane] = make_uint2(0u, 0u);
      if (sublane == 0) {
        q_scale[q_row_out] = 0.0f;
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        k_reg[t_iter][j] = 0.0f;
      }
    }
  });

  // Reduce per-tile K amax across all 8 warps (64 tokens x 64 dims).
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    k_tile_amax = fmaxf(k_tile_amax, __shfl_xor_sync(0xffffffffu, k_tile_amax, off));
  }
  __shared__ float smem_red[8][64];  // 2 KB SMEM reused for k_tile_amax and v_amax
  if (lane == 0) {
    smem_red[wid][0] = k_tile_amax;
  }
  __syncthreads();
  if (wid == 0) {
    float wm = (lane < 8) ? smem_red[lane][0] : 0.0f;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    if (lane == 0) smem_red[0][0] = wm;
  }
  __syncthreads();

  const float k_sc = fmaxf(smem_red[0][0] * (1.0f / 448.0f), 1e-12f);
  const float inv_k_sc = 1.0f / k_sc;
  if (tid == 0) {
    k_tile_scale[bh * num_tiles + kt] = k_sc;
  }

  // Write K_fp8 directly from registers (coalesced 64-byte token stores).
  unroll_for<2>([&](auto t_c) {
    constexpr int t_iter = t_c.value;
    const int n = kt * 64 + t_iter * 32 + group;
    uint2* K_dst = reinterpret_cast<uint2*>(K_fp8 + (bh * S_pad + n) * 64);
    if (n < N) {
      const uint32_t k_lo = pack_fp8x4(
          k_reg[t_iter][0] * inv_k_sc, k_reg[t_iter][1] * inv_k_sc,
          k_reg[t_iter][2] * inv_k_sc, k_reg[t_iter][3] * inv_k_sc);
      const uint32_t k_hi = pack_fp8x4(
          k_reg[t_iter][4] * inv_k_sc, k_reg[t_iter][5] * inv_k_sc,
          k_reg[t_iter][6] * inv_k_sc, k_reg[t_iter][7] * inv_k_sc);
      K_dst[sublane] = make_uint2(k_lo, k_hi);
    } else {
      K_dst[sublane] = make_uint2(0u, 0u);
    }
  });

  // Reduce V per-channel amax across 4 groups/warp via shuffle, then 8 warps via SMEM -> atomicMax.
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    v_max[j] = fmaxf(v_max[j], __shfl_xor_sync(0xffffffffu, v_max[j], 8));
    v_max[j] = fmaxf(v_max[j], __shfl_xor_sync(0xffffffffu, v_max[j], 16));
  }
  __syncthreads();
  if (lane < 8) {
    *reinterpret_cast<float4*>(&smem_red[wid][lane * 8 + 0]) =
        make_float4(v_max[0], v_max[1], v_max[2], v_max[3]);
    *reinterpret_cast<float4*>(&smem_red[wid][lane * 8 + 4]) =
        make_float4(v_max[4], v_max[5], v_max[6], v_max[7]);
  }
  __syncthreads();
  if (tid < 64) {
    float cmax = smem_red[0][tid];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      cmax = fmaxf(cmax, smem_red[w][tid]);
    }
    if (cmax > 0.0f) {
      atomicMax(reinterpret_cast<uint32_t*>(v_amax + bh * 64 + tid), __float_as_uint(cmax));
    }
  }
}

// Pass 2 for V (D=64, Video VAE): reads ONLY the V-slice directly from head-interleaved qkv [B, N, H, 3*64] BF16,
// quantizes using v_amax[B, H, 64], writes v_scale[B, H, 64] and k-permuted V_fp8_T[B, H, num_tiles, 64, 64].
// Launch: block = 128 (16 k_groups x 8 d_chunks), grid = (num_tiles, H, B).
__global__ void __launch_bounds__(128)
prep_v_from_qkv_quant_transpose_d64_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [B, N, H, 3 * 64]
    const float* __restrict__ v_amax,       // [B, H, 64]
    uint8_t* __restrict__ V_fp8_T,          // [B, H, num_tiles, 64, 64]
    float* __restrict__ v_scale,            // [B, H, 64]
    int N, int H, int num_tiles) {
  constexpr int D = 64;
  constexpr int D_CHUNKS = D / 8;           // 8
  constexpr int V_THREADS = 16 * D_CHUNKS;  // 128

  const int t = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int d_chunk = tid & (D_CHUNKS - 1);
  const int k_group = tid / D_CHUNKS;       // 0..15 (4 consecutive tokens per group)

  const size_t bh = static_cast<size_t>(b) * H + h;
  const float* am_ptr = v_amax + bh * D + d_chunk * 8;
  const float4 am0 = *reinterpret_cast<const float4*>(am_ptr + 0);
  const float4 am1 = *reinterpret_cast<const float4*>(am_ptr + 4);

  float sc[8];
  sc[0] = fmaxf(am0.x * (1.0f / 448.0f), 1e-12f);
  sc[1] = fmaxf(am0.y * (1.0f / 448.0f), 1e-12f);
  sc[2] = fmaxf(am0.z * (1.0f / 448.0f), 1e-12f);
  sc[3] = fmaxf(am0.w * (1.0f / 448.0f), 1e-12f);
  sc[4] = fmaxf(am1.x * (1.0f / 448.0f), 1e-12f);
  sc[5] = fmaxf(am1.y * (1.0f / 448.0f), 1e-12f);
  sc[6] = fmaxf(am1.z * (1.0f / 448.0f), 1e-12f);
  sc[7] = fmaxf(am1.w * (1.0f / 448.0f), 1e-12f);

  if (t == 0 && k_group == 0) {
    float* vs_ptr = v_scale + bh * D + d_chunk * 8;
    *reinterpret_cast<float4*>(vs_ptr + 0) = make_float4(sc[0], sc[1], sc[2], sc[3]);
    *reinterpret_cast<float4*>(vs_ptr + 4) = make_float4(sc[4], sc[5], sc[6], sc[7]);
  }

  float inv_sc[8];
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    inv_sc[c] = 1.0f / sc[c];
  }

  __shared__ uint32_t smem_t[16][D_CHUNKS + 1][9];

  const int k0 = t * 64 + k_group * 4;
  const size_t row_stride = static_cast<size_t>(H) * (3 * D);
  const size_t v_head_off = (static_cast<size_t>(h) * 3 + 2) * D;
  const __nv_bfloat16* V_base = qkv + static_cast<size_t>(b) * N * row_stride + v_head_off + d_chunk * 8;

  uint4 r0, r1, r2, r3;
  if (k0 + 3 < N) {
    r0 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 0) * row_stride);
    r1 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 1) * row_stride);
    r2 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 2) * row_stride);
    r3 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 3) * row_stride);
  } else {
    r0 = (k0 + 0 < N) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 0) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r1 = (k0 + 1 < N) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 1) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r2 = (k0 + 2 < N) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 2) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r3 = (k0 + 3 < N) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 3) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
  }

  auto pack_pair = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int c_base) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w3));
    const float is0 = inv_sc[c_base];
    const float is1 = inv_sc[c_base + 1];
    smem_t[k_group][d_chunk][c_base]     = pack_fp8x4(a0.x * is0, a1.x * is0, a2.x * is0, a3.x * is0);
    smem_t[k_group][d_chunk][c_base + 1] = pack_fp8x4(a0.y * is1, a1.y * is1, a2.y * is1, a3.y * is1);
  };

  pack_pair(r0.x, r1.x, r2.x, r3.x, 0);
  pack_pair(r0.y, r1.y, r2.y, r3.y, 2);
  pack_pair(r0.z, r1.z, r2.z, r3.z, 4);
  pack_pair(r0.w, r1.w, r2.w, r3.w, 6);
  __syncthreads();

  uint4* V_out = reinterpret_cast<uint4*>(
      V_fp8_T + (bh * num_tiles + t) * (static_cast<size_t>(D) * 64));
  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int chunk_idx = step * V_THREADS + tid;
    const int d_out = chunk_idx >> 2;
    const int c_out = chunk_idx & 3;
    const int dc = d_out >> 3;
    const int ch = d_out & 7;
    V_out[chunk_idx] = permute_v_k16(
        smem_t[c_out * 4 + 0][dc][ch],
        smem_t[c_out * 4 + 1][dc][ch],
        smem_t[c_out * 4 + 2][dc][ch],
        smem_t[c_out * 4 + 3][dc][ch]);
  }
}

// Single-pass vectorized BF16 -> FP8 E4M3 quantization using precomputed device scale_ptr.
__global__ void quantize_bf16_to_fp8_prescaled_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ out,
    const float* __restrict__ scale_ptr,
    int64_t numel) {
  const float inv_scale = 1.0f / (*scale_ptr);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  const bool aligned8 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0);
  if (aligned8) {
    const int64_t vec_n = numel >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint2* ov = reinterpret_cast<uint2*>(out);
    for (int64_t i = tid; i < vec_n; i += stride) {
      const uint4 raw = xv[i];
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
      const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
      const uint32_t lo = pack_fp8x4(
          f01.x * inv_scale, f01.y * inv_scale, f23.x * inv_scale, f23.y * inv_scale);
      const uint32_t hi = pack_fp8x4(
          f45.x * inv_scale, f45.y * inv_scale, f67.x * inv_scale, f67.y * inv_scale);
      ov[i] = make_uint2(lo, hi);
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      const float v = fminf(fmaxf(__bfloat162float(x[i]) * inv_scale, -448.0f), 448.0f);
      out[i] = __nv_fp8_e4m3(v);
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      const float v = fminf(fmaxf(__bfloat162float(x[i]) * inv_scale, -448.0f), 448.0f);
      out[i] = __nv_fp8_e4m3(v);
    }
  }
}

template <int D>
void attend_dense_sm120_dispatch(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
    int B, int S_q, int S_k, int H_q, int H_kv, int eff_q, int eff_k, bool causal,
    float skip_softmax_tau, Arena& scratch, cudaStream_t stream) {
  Arena::Scope scope(scratch);

  const int S_q_pad = static_cast<int>(align_up(static_cast<size_t>(eff_q), BM));
  const int S_k_pad = static_cast<int>(align_up(static_cast<size_t>(eff_k), BN));
  const int num_k_tiles = S_k_pad / BN;

  uint8_t* Q_fp8        = scratch.alloc<uint8_t>(static_cast<size_t>(B) * H_q * S_q_pad * D);
  float*   q_scale      = scratch.alloc<float>(static_cast<size_t>(B) * H_q * S_q_pad);
  uint8_t* K_fp8        = scratch.alloc<uint8_t>(static_cast<size_t>(B) * H_kv * S_k_pad * D);
  float*   k_tile_scale = scratch.alloc<float>(static_cast<size_t>(B) * H_kv * num_k_tiles);
  uint8_t* V_fp8_T      = scratch.alloc<uint8_t>(static_cast<size_t>(B) * H_kv * S_k_pad * D);
  float*   v_amax       = scratch.alloc<float>(static_cast<size_t>(B) * H_kv * D);
  float*   v_scale      = scratch.alloc<float>(static_cast<size_t>(B) * H_kv * D);

  launch_prep_qkv_fp8<D>(
      Q, K, V, Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_amax, v_scale,
      B, S_q, S_k, H_q, H_kv, eff_q, eff_k, S_q_pad, S_k_pad, stream);

  alignas(64) CUtensorMap tma_K{};
  alignas(64) CUtensorMap tma_V{};
  make_kv_tma_descs<D, BN>(tma_K, tma_V, K_fp8, V_fp8_T, B, H_kv, S_k_pad);

  const int num_q_tiles = S_q_pad / BM;
  const int gqa_ratio = H_q / H_kv;
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  const dim3 grid(num_q_tiles, H_q, B);
  const bool use_skip = (skip_softmax_tau > 0.0f);

  if (causal) {
    if (use_skip) {
      flash_attn_dense_fp8_sm120_kernel<D, true, true><<<grid, NUM_THREADS, 0, stream>>>(
          Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, O, /*out_scale=*/nullptr,
          S_q, H_q, H_kv, gqa_ratio, eff_q, eff_k, S_q_pad, S_k_pad, sm_scale, skip_softmax_tau);
    } else {
      flash_attn_dense_fp8_sm120_kernel<D, true, false><<<grid, NUM_THREADS, 0, stream>>>(
          Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, O, /*out_scale=*/nullptr,
          S_q, H_q, H_kv, gqa_ratio, eff_q, eff_k, S_q_pad, S_k_pad, sm_scale, 0.0f);
    }
  } else {
    if (use_skip) {
      flash_attn_dense_fp8_sm120_kernel<D, false, true><<<grid, NUM_THREADS, 0, stream>>>(
          Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, O, /*out_scale=*/nullptr,
          S_q, H_q, H_kv, gqa_ratio, eff_q, eff_k, S_q_pad, S_k_pad, sm_scale, skip_softmax_tau);
    } else {
      flash_attn_dense_fp8_sm120_kernel<D, false, false><<<grid, NUM_THREADS, 0, stream>>>(
          Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, O, /*out_scale=*/nullptr,
          S_q, H_q, H_kv, gqa_ratio, eff_q, eff_k, S_q_pad, S_k_pad, sm_scale, 0.0f);
    }
  }

  if (eff_q < S_q) {
    launch_zero_tail_bf16(O, B, S_q, eff_q, H_q, D, stream);
  }

  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void attend_dense_sm120(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
                        int B, int S_q, int S_k, int H_q, int H_kv, int D, int valid_len, bool causal,
                        Arena& scratch, cudaStream_t stream, float skip_softmax_tau) {
  if (B <= 0 || S_q <= 0 || H_q <= 0 || H_kv <= 0) return;
  if (D != 128 && D != 64) {
    throw std::invalid_argument("attend_dense_sm120: unsupported head dim D=" + std::to_string(D) +
                                " (expected 64 or 128)");
  }
  if (H_q % H_kv != 0) {
    throw std::invalid_argument("attend_dense_sm120: H_q=" + std::to_string(H_q) +
                                " must be divisible by H_kv=" + std::to_string(H_kv));
  }

  const int eff_q = (valid_len > 0) ? std::min(valid_len, S_q) : S_q;
  const int eff_k = (valid_len > 0) ? std::min(valid_len, S_k) : S_k;
  if (eff_q <= 0 || eff_k <= 0) {
    const size_t o_bytes = static_cast<size_t>(B) * S_q * H_q * D * sizeof(__nv_bfloat16);
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(O, 0, o_bytes, stream));
    return;
  }

  if (D == 128) {
    attend_dense_sm120_dispatch<128>(
        Q, K, V, O, B, S_q, S_k, H_q, H_kv, eff_q, eff_k, causal, skip_softmax_tau, scratch, stream);
  } else {
    attend_dense_sm120_dispatch<64>(
        Q, K, V, O, B, S_q, S_k, H_q, H_kv, eff_q, eff_k, causal, skip_softmax_tau, scratch, stream);
  }
}

PreppedQkvFp8 alloc_prepped_qkv_fp8(int S, int H, int D, int valid_len, int q_pad_align,
                                    bool alloc_spark_means, Arena& scratch) {
  if (D != 128) {
    throw std::invalid_argument("alloc_prepped_qkv_fp8: only D=128 supported, got D=" + std::to_string(D));
  }
  if (q_pad_align != 64 && q_pad_align != 128) {
    throw std::invalid_argument("alloc_prepped_qkv_fp8: q_pad_align must be 64 or 128");
  }
  PreppedQkvFp8 p{};
  p.S = S;
  p.H = H;
  p.D = D;
  p.eff_len = (valid_len > 0) ? std::min(valid_len, S) : S;
  if (S <= 0 || H <= 0 || p.eff_len <= 0) {
    p.eff_len = 0;
    return p;
  }

  p.S_q_pad = static_cast<int>(align_up(static_cast<size_t>(p.eff_len), static_cast<size_t>(q_pad_align)));
  p.S_k_pad = static_cast<int>(align_up(static_cast<size_t>(p.eff_len), BN));
  const int num_k_tiles = p.S_k_pad / BN;

  p.Q_fp8        = scratch.alloc<uint8_t>(static_cast<size_t>(H) * p.S_q_pad * D);
  p.q_scale      = scratch.alloc<float>(static_cast<size_t>(H) * p.S_q_pad);
  p.K_fp8        = scratch.alloc<uint8_t>(static_cast<size_t>(H) * p.S_k_pad * D);
  p.k_tile_scale = scratch.alloc<float>(static_cast<size_t>(H) * num_k_tiles);
  p.V_fp8_T      = scratch.alloc<uint8_t>(static_cast<size_t>(H) * p.S_k_pad * D);
  p.v_scale      = scratch.alloc<float>(static_cast<size_t>(H) * D);
  if (alloc_spark_means) {
    p.mean_Q = scratch.alloc<float>(static_cast<size_t>(H) * num_k_tiles * D);
    p.mean_K = scratch.alloc<float>(static_cast<size_t>(H) * num_k_tiles * D);
  }
  return p;
}

void qkv_split_qknorm_rope_to_fp8_sm120(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                        const __nv_bfloat16* k_norm_w, const __nv_bfloat16* rope_table,
                                        int rot_dim, float eps, bool head_interleaved_qkv,
                                        const PreppedQkvFp8& out, Arena& scratch, cudaStream_t stream) {
  if (out.S <= 0 || out.H <= 0 || out.eff_len <= 0) return;
  if (out.D != 128) {
    throw std::invalid_argument("qkv_split_qknorm_rope_to_fp8_sm120: only D=128 supported");
  }
  if (rope_table != nullptr && rot_dim > 0 && ((rot_dim & 7) != 0 || rot_dim > out.D)) {
    throw std::invalid_argument("qkv_split_qknorm_rope_to_fp8_sm120: rot_dim must be a multiple of 8 <= D");
  }

  Arena::Scope tmp_scope(scratch);
  const int H = out.H;
  const int num_k_tiles = out.S_k_pad / BN;
  const int num_q_tiles64 = out.S_q_pad / BN;
  const bool compute_means = (out.mean_Q != nullptr && out.mean_K != nullptr);

  float* v_amax = scratch.alloc<float>(static_cast<size_t>(H) * 128);
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(v_amax, 0, static_cast<size_t>(H) * 128 * sizeof(float), stream));

  const dim3 qk_grid(num_q_tiles64, H);
  const dim3 v_grid(num_k_tiles, H);

  if (head_interleaved_qkv) {
    if (compute_means) {
      fused_qkv_qk_fp8_v_amax_d128_kernel<true, true><<<qk_grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim,
          out.Q_fp8, out.q_scale, out.K_fp8, out.k_tile_scale, v_amax,
          out.mean_Q, out.mean_K, H, out.eff_len, out.S_q_pad, out.S_k_pad, num_k_tiles, eps);
    } else {
      fused_qkv_qk_fp8_v_amax_d128_kernel<true, false><<<qk_grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim,
          out.Q_fp8, out.q_scale, out.K_fp8, out.k_tile_scale, v_amax,
          nullptr, nullptr, H, out.eff_len, out.S_q_pad, out.S_k_pad, num_k_tiles, eps);
    }
    prep_v_from_qkv_quant_transpose_d128_kernel<true><<<v_grid, 256, 0, stream>>>(
        qkv, v_amax, out.V_fp8_T, out.v_scale, H, out.eff_len, num_k_tiles);
  } else {
    if (compute_means) {
      fused_qkv_qk_fp8_v_amax_d128_kernel<false, true><<<qk_grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim,
          out.Q_fp8, out.q_scale, out.K_fp8, out.k_tile_scale, v_amax,
          out.mean_Q, out.mean_K, H, out.eff_len, out.S_q_pad, out.S_k_pad, num_k_tiles, eps);
    } else {
      fused_qkv_qk_fp8_v_amax_d128_kernel<false, false><<<qk_grid, 256, 0, stream>>>(
          qkv, q_norm_w, k_norm_w, rope_table, rot_dim,
          out.Q_fp8, out.q_scale, out.K_fp8, out.k_tile_scale, v_amax,
          nullptr, nullptr, H, out.eff_len, out.S_q_pad, out.S_k_pad, num_k_tiles, eps);
    }
    prep_v_from_qkv_quant_transpose_d128_kernel<false><<<v_grid, 256, 0, stream>>>(
        qkv, v_amax, out.V_fp8_T, out.v_scale, H, out.eff_len, num_k_tiles);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void attend_dense_fp8_prepped_sm120(const PreppedQkvFp8& qkv_fp8, __nv_bfloat16* O,
                                    float* out_scale, cudaStream_t stream,
                                    float skip_softmax_tau) {
  if (qkv_fp8.S <= 0 || qkv_fp8.H <= 0) return;
  if (qkv_fp8.D != 128) {
    throw std::invalid_argument("attend_dense_fp8_prepped_sm120: only D=128 supported");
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
  if ((qkv_fp8.S_q_pad % BM) != 0) {
    throw std::invalid_argument("attend_dense_fp8_prepped_sm120: S_q_pad must be a multiple of 64");
  }

  if (out_scale != nullptr) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  }

  alignas(64) CUtensorMap tma_K{};
  alignas(64) CUtensorMap tma_V{};
  make_kv_tma_descs<128, BN>(tma_K, tma_V, qkv_fp8.K_fp8, qkv_fp8.V_fp8_T, 1, qkv_fp8.H, qkv_fp8.S_k_pad);

  const int num_q_tiles = (qkv_fp8.eff_len + BM - 1) / BM;
  const float sm_scale = 1.0f / std::sqrt(128.0f);
  const dim3 grid(num_q_tiles, qkv_fp8.H, 1);

  if (skip_softmax_tau > 0.0f) {
    flash_attn_dense_fp8_sm120_kernel<128, false, true><<<grid, NUM_THREADS, 0, stream>>>(
        qkv_fp8.Q_fp8, qkv_fp8.q_scale, qkv_fp8.K_fp8, qkv_fp8.k_tile_scale,
        qkv_fp8.V_fp8_T, qkv_fp8.v_scale, tma_K, tma_V, O, out_scale,
        qkv_fp8.S, qkv_fp8.H, qkv_fp8.H, /*gqa_ratio=*/1,
        qkv_fp8.eff_len, qkv_fp8.eff_len, qkv_fp8.S_q_pad, qkv_fp8.S_k_pad, sm_scale, skip_softmax_tau);
  } else {
    flash_attn_dense_fp8_sm120_kernel<128, false, false><<<grid, NUM_THREADS, 0, stream>>>(
        qkv_fp8.Q_fp8, qkv_fp8.q_scale, qkv_fp8.K_fp8, qkv_fp8.k_tile_scale,
        qkv_fp8.V_fp8_T, qkv_fp8.v_scale, tma_K, tma_V, O, out_scale,
        qkv_fp8.S, qkv_fp8.H, qkv_fp8.H, /*gqa_ratio=*/1,
        qkv_fp8.eff_len, qkv_fp8.eff_len, qkv_fp8.S_q_pad, qkv_fp8.S_k_pad, sm_scale, 0.0f);
  }

  if (qkv_fp8.eff_len < qkv_fp8.S) {
    launch_zero_tail_bf16(O, 1, qkv_fp8.S, qkv_fp8.eff_len, qkv_fp8.H, 128, stream);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void attend_dense_from_qkv_d64_sm120(
    const __nv_bfloat16* qkv, const __nv_bfloat16* rope_table, int rot_dim,
    __nv_bfloat16* O, int B, int N, int H, float eps,
    Arena& arena, cudaStream_t stream) {
  if (B <= 0 || N <= 0 || H <= 0) return;
  if (rope_table != nullptr && rot_dim > 0 && ((rot_dim & 15) != 0 || rot_dim > 64)) {
    throw std::invalid_argument("attend_dense_from_qkv_d64_sm120: rot_dim must be a multiple of 16 <= 64");
  }

  Arena::Scope scope(arena);
  constexpr int D = 64;
  const int S_pad = static_cast<int>(align_up(static_cast<size_t>(N), BN));
  const int num_tiles = S_pad / BN;

  uint8_t* Q_fp8        = arena.alloc<uint8_t>(static_cast<size_t>(B) * H * S_pad * D);
  float*   q_scale      = arena.alloc<float>(static_cast<size_t>(B) * H * S_pad);
  uint8_t* K_fp8        = arena.alloc<uint8_t>(static_cast<size_t>(B) * H * S_pad * D);
  float*   k_tile_scale = arena.alloc<float>(static_cast<size_t>(B) * H * num_tiles);
  uint8_t* V_fp8_T      = arena.alloc<uint8_t>(static_cast<size_t>(B) * H * S_pad * D);
  float*   v_amax       = arena.alloc<float>(static_cast<size_t>(B) * H * D);
  float*   v_scale      = arena.alloc<float>(static_cast<size_t>(B) * H * D);

  H3CUDA_CUDA_CHECK(cudaMemsetAsync(v_amax, 0, static_cast<size_t>(B) * H * D * sizeof(float), stream));

  const dim3 tile_grid(num_tiles, H, B);
  fused_qkv_qk_fp8_v_amax_d64_r48_kernel<<<tile_grid, 256, 0, stream>>>(
      qkv, rope_table, rot_dim, Q_fp8, q_scale, K_fp8, k_tile_scale, v_amax,
      N, H, S_pad, num_tiles, eps);

  prep_v_from_qkv_quant_transpose_d64_kernel<<<tile_grid, 128, 0, stream>>>(
      qkv, v_amax, V_fp8_T, v_scale, N, H, num_tiles);

  alignas(64) CUtensorMap tma_K{};
  alignas(64) CUtensorMap tma_V{};
  make_kv_tma_descs<D, BN>(tma_K, tma_V, K_fp8, V_fp8_T, B, H, S_pad);

  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  flash_attn_dense_fp8_sm120_kernel<D, false, false><<<tile_grid, NUM_THREADS, 0, stream>>>(
      Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, O, /*out_scale=*/nullptr,
      N, H, H, /*gqa_ratio=*/1, N, N, S_pad, S_pad, sm_scale, 0.0f);

  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_fp8_prescaled_sm120(const __nv_bfloat16* x, __nv_fp8_e4m3* out,
                                          const float* scale_ptr, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const int64_t vec_n = (numel + 7) >> 3;
  const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
  quantize_bf16_to_fp8_prescaled_kernel<<<blocks, kThreads, 0, stream>>>(x, out, scale_ptr, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3cuda
