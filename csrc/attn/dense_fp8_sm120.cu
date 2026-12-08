#include "attn/attn.h"
#include "attn/tma_utils.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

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
//   - 3 CTAs/SM launch bounds for D=128 (12 warps/SM, 168-reg budget) and 4 CTAs/SM for D=64.
//   - Double-buffered ldmatrix.x4 in BOTH Q@K^T and P@V + interleaved SFU ex2.approx / FP8 pack with P@V QMMAs.
//   - Epilogue-only quad reduction for softmax denominator l (removes 4 warp shuffles per K-tile).
//   - Peeled tail/causal mask loop so interior tiles execute zero mask branches.
//   - Per-64-token-tile K-scale (k_tile_scale[B, H_kv, total_k_tiles]): eliminates smem_kscale & inner LDS.
template <int D, bool CAUSAL>
__global__ void __launch_bounds__(NUM_THREADS, (D == 128 ? 3 : 4))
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
    float sm_scale) {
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

  // 4. Double-buffered FlashAttention main loop with peeled mask-free interior path.
  const int full_k_tiles =
      CAUSAL ? max(0, min(eff_k, q_tile_start + causal_offset + 1) / BN) : (eff_k / BN);

  if (num_k_tiles > 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (tid == 0) {
      load_kv_tile_tma(0, 0);
    }
#else
    load_kv_tile_cp(0, 0);
#endif
  }

  const int k_lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int k_lane_col = ((lane >> 3) & 1) << 4;
  const uint32_t k_base_off = static_cast<uint32_t>(swizzle_tile<D>(k_lane_row, k_lane_col));
  const uint32_t v_base_off = static_cast<uint32_t>(swizzle_64B(k_lane_row, k_lane_col));

  auto run_k_tile = [&](int kt, auto need_mask_c) __attribute__((always_inline)) {
    constexpr bool NEED_MASK = decltype(need_mask_c)::value;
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

    // --- 4a. S = Q_fp8 @ K_fp8^T (16 x 64 per warp) with double-buffered ldmatrix.x4 ---
    float s[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      s[ni][0] = 0.0f;
      s[ni][1] = 0.0f;
      s[ni][2] = 0.0f;
      s[ni][3] = 0.0f;
    }

    {
      constexpr int TOTAL_QK_STEPS = KD_STEPS * 4;
      const uint32_t smem_k_cur = smem_u32(&smem_K[cur][0]);
      uint32_t kb[2][4];
      ldmatrix_x4_u32<0>(kb[0][0], kb[0][1], kb[0][2], kb[0][3], smem_k_cur + k_base_off);
      unroll_for<TOTAL_QK_STEPS>([&](auto step_c) {
        constexpr int step = step_c.value;
        constexpr int kd = step >> 2;
        constexpr int ni2 = step & 3;
        constexpr int buf = step & 1;
        if constexpr (step + 1 < TOTAL_QK_STEPS) {
          constexpr int nkd = (step + 1) >> 2;
          constexpr int nni2 = (step + 1) & 3;
          const uint32_t nk_addr = smem_k_cur + (k_base_off ^ (static_cast<uint32_t>(nkd) << 5));
          ldmatrix_x4_u32<nni2 * (16 * D)>(kb[buf ^ 1][0], kb[buf ^ 1][1], kb[buf ^ 1][2], kb[buf ^ 1][3], nk_addr);
        }
        mma_fp8_m16n8k32_f32(
            s[2 * ni2][0], s[2 * ni2][1], s[2 * ni2][2], s[2 * ni2][3],
            q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
            kb[buf][0], kb[buf][1],
            s[2 * ni2][0], s[2 * ni2][1], s[2 * ni2][2], s[2 * ni2][3]);
        mma_fp8_m16n8k32_f32(
            s[2 * ni2 + 1][0], s[2 * ni2 + 1][1], s[2 * ni2 + 1][2], s[2 * ni2 + 1][3],
            q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3],
            kb[buf][2], kb[buf][3],
            s[2 * ni2 + 1][0], s[2 * ni2 + 1][1], s[2 * ni2 + 1][2], s[2 * ni2 + 1][3]);
      });
    }

    // --- 4b. Unscaled tile max + boundary/causal mask + single scalar multiply by sc = qs * ks ---
    const float sc0 = qs0 * ks;
    const float sc1 = qs1 * ks;
    float raw_m0;
    float raw_m1;

    if constexpr (!NEED_MASK) {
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

    const float tile_m0 = (!NEED_MASK || raw_m0 > MASK_HALF) ? (raw_m0 * sc0) : MASK_VAL;
    const float tile_m1 = (!NEED_MASK || raw_m1 > MASK_HALF) ? (raw_m1 * sc1) : MASK_VAL;

    {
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

      // --- 4d + 4e. Interleaved SFU ex2 + FP8 pack + double-buffered ldmatrix.x4 P@V QMMAs ---
      const float sc0_eff = (!NEED_MASK || m_new0 > MASK_HALF) ? sc0 : 0.0f;
      const float sc1_eff = (!NEED_MASK || m_new1 > MASK_HALF) ? sc1 : 0.0f;
      const float neg_m0_sub = (!NEED_MASK || m_new0 > MASK_HALF) ? (LOG2_448 - m_new0) : -1e9f;
      const float neg_m1_sub = (!NEED_MASK || m_new1 > MASK_HALF) ? (LOG2_448 - m_new1) : -1e9f;

      auto exp_and_pack = [&](int n0, int n1, uint32_t& p_row0, uint32_t& p_row1) __attribute__((always_inline)) {
        const float p00 = ex2_approx(fmaf(s[n0][0], sc0_eff, neg_m0_sub));
        const float p01 = ex2_approx(fmaf(s[n0][1], sc0_eff, neg_m0_sub));
        const float p10 = ex2_approx(fmaf(s[n1][0], sc0_eff, neg_m0_sub));
        const float p11 = ex2_approx(fmaf(s[n1][1], sc0_eff, neg_m0_sub));
        l0 += (p00 + p01) + (p10 + p11);
        p_row0 = pack_fp8x4(p00, p01, p10, p11);

        const float p02 = ex2_approx(fmaf(s[n0][2], sc1_eff, neg_m1_sub));
        const float p03 = ex2_approx(fmaf(s[n0][3], sc1_eff, neg_m1_sub));
        const float p12 = ex2_approx(fmaf(s[n1][2], sc1_eff, neg_m1_sub));
        const float p13 = ex2_approx(fmaf(s[n1][3], sc1_eff, neg_m1_sub));
        l1 += (p02 + p03) + (p12 + p13);
        p_row1 = pack_fp8x4(p02, p03, p12, p13);
      };

      const uint32_t v_addr0 = smem_u32(&smem_V[cur][0]) + v_base_off;
      const uint32_t v_addr1 = v_addr0 ^ 32u;

      // Prefetch first V_lo tile so SMEM latency overlaps with pa0..pa3 SFU ex2s.
      uint32_t vb[2][4];
      ldmatrix_x4_u32<0>(vb[0][0], vb[0][1], vb[0][2], vb[0][3], v_addr0);

      // (a) Exp + pack first 32 K-cols -> pa0..pa3
      uint32_t pa0, pa1, pa2, pa3;
      exp_and_pack(0, 1, pa0, pa1);
      exp_and_pack(2, 3, pa2, pa3);

      // (b) Double-buffered P_lo @ V_lo interleaved with pb0..pb3 exp_and_pack!
      uint32_t pb0, pb1, pb2, pb3;
      constexpr int HALF_DN = DN_TILES / 2;
      unroll_for<HALF_DN>([&](auto di2_c) {
        constexpr int di2 = di2_c.value;
        constexpr int buf = di2 & 1;
        if constexpr (di2 + 1 < HALF_DN) {
          ldmatrix_x4_u32<(di2 + 1) * 1024>(vb[buf ^ 1][0], vb[buf ^ 1][1], vb[buf ^ 1][2], vb[buf ^ 1][3], v_addr0);
        } else {
          // Overlap first V_hi tile prefetch with final P_lo MMAs!
          ldmatrix_x4_u32<0>(vb[buf ^ 1][0], vb[buf ^ 1][1], vb[buf ^ 1][2], vb[buf ^ 1][3], v_addr1);
        }
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pa0, pa1, pa2, pa3, vb[buf][0], vb[buf][1],
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pa0, pa1, pa2, pa3, vb[buf][2], vb[buf][3],
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
        if constexpr (di2 == QUARTER_DN - 1) {
          exp_and_pack(4, 5, pb0, pb1);
        } else if constexpr (di2 == HALF_DN - 1) {
          exp_and_pack(6, 7, pb2, pb3);
        }
      });

      // (c) Double-buffered P_hi @ V_hi (vb[HALF_DN & 1] already holds V_hi[0]!)
      unroll_for<HALF_DN>([&](auto di2_c) {
        constexpr int di2 = di2_c.value;
        constexpr int buf = (HALF_DN + di2) & 1;
        if constexpr (di2 + 1 < HALF_DN) {
          ldmatrix_x4_u32<(di2 + 1) * 1024>(vb[buf ^ 1][0], vb[buf ^ 1][1], vb[buf ^ 1][2], vb[buf ^ 1][3], v_addr1);
        }
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3],
            pb0, pb1, pb2, pb3, vb[buf][0], vb[buf][1],
            o_acc[2 * di2][0], o_acc[2 * di2][1], o_acc[2 * di2][2], o_acc[2 * di2][3]);
        mma_fp8_m16n8k32_f32(
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3],
            pb0, pb1, pb2, pb3, vb[buf][2], vb[buf][3],
            o_acc[2 * di2 + 1][0], o_acc[2 * di2 + 1][1], o_acc[2 * di2 + 1][2], o_acc[2 * di2 + 1][3]);
      });
    }
    __syncthreads();
  };

  for (int kt = 0; kt < full_k_tiles; ++kt) {
    run_k_tile(kt, std::false_type{});
  }
  for (int kt = full_k_tiles; kt < num_k_tiles; ++kt) {
    run_k_tile(kt, std::true_type{});
  }

  // Epilogue-only quad reduction of per-lane softmax denominator l (mathematically identical since alpha is quad-uniform).
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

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
    Arena& scratch, cudaStream_t stream) {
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

  if (causal) {
    flash_attn_dense_fp8_sm120_kernel<D, true><<<grid, NUM_THREADS, 0, stream>>>(
        Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, O, /*out_scale=*/nullptr,
        S_q, H_q, H_kv, gqa_ratio, eff_q, eff_k, S_q_pad, S_k_pad, sm_scale);
  } else {
    flash_attn_dense_fp8_sm120_kernel<D, false><<<grid, NUM_THREADS, 0, stream>>>(
        Q_fp8, q_scale, K_fp8, k_tile_scale, V_fp8_T, v_scale, tma_K, tma_V, O, /*out_scale=*/nullptr,
        S_q, H_q, H_kv, gqa_ratio, eff_q, eff_k, S_q_pad, S_k_pad, sm_scale);
  }

  if (eff_q < S_q) {
    launch_zero_tail_bf16(O, B, S_q, eff_q, H_q, D, stream);
  }

  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void attend_dense_sm120(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
                        int B, int S_q, int S_k, int H_q, int H_kv, int D, int valid_len, bool causal,
                        Arena& scratch, cudaStream_t stream) {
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
        Q, K, V, O, B, S_q, S_k, H_q, H_kv, eff_q, eff_k, causal, scratch, stream);
  } else {
    attend_dense_sm120_dispatch<64>(
        Q, K, V, O, B, S_q, S_k, H_q, H_kv, eff_q, eff_k, causal, scratch, stream);
  }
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
