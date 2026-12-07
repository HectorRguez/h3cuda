#include "core/fp8_fused_sm120.h"

#include "attn/tma_utils.cuh"
#include "core/cuda_utils.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace h3cuda {
namespace {

using namespace attn_detail;

constexpr int kBM = 128;
constexpr int kBK = 64;
constexpr int kStages = 3;
constexpr int kThreads = 128;  // 4 warps (2x2 warp grid)
constexpr int kSmemBytes = kStages * (kBM * kBK + 128 * kBK) + 32;  // 49184 B (dynamic SMEM -> 2 CTAs/SM on sm_120a!)
constexpr float kFp8MinScale = 1e-12f;
constexpr float kFp8InvMax = 1.0f / 448.0f;

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
  return (g / (1.0f + __expf(-g))) * u;
}

__device__ __forceinline__ void atomic_max_pos_float_u32(float* addr, float val) {
  atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
}

// Swizzled 2D CTA tile coordinate (GROUP_M = 8) for high L2 reuse of both A and W.
__device__ __forceinline__ void swizzle_tile_coord(int grid_m, int grid_n, int& bm, int& bn) {
  constexpr int kGroupM = 8;
  const int lin = static_cast<int>(blockIdx.x);
  const int tiles_per_group = kGroupM * grid_n;
  const int group_id = lin / tiles_per_group;
  const int first_m = group_id * kGroupM;
  const int group_m = min(grid_m - first_m, kGroupM);
  const int local = lin - group_id * tiles_per_group;
  bm = first_m + (local % group_m);
  bn = local / group_m;
}

// -----------------------------------------------------------------------------
// Clean-Room Blackwell sm_120a TMA FP8 DualSwiGLU GEMM
//   Tile: BM=128, BN_HALF=64 (64 gate + 64 up = 128 total N), BK=64
//   Warps: 4 (2x2): wm in {0,1} -> 64 M-rows; wn in {0,1} -> 32 gate + 32 up cols
//   Pipeline: 3-stage 2D TMA with 64B hardware swizzle (48.02 KiB SMEM -> 2 CTAs/SM!)
//   Epilogue: In-register SwiGLU (ZERO cross-warp SMEM sync!) + coalesced 128-bit stores
// -----------------------------------------------------------------------------
template <bool OUTPUT_FP8, bool HAS_BIAS>
__global__ void __launch_bounds__(kThreads, 2)
fp8_dual_swiglu_sm120_kernel(
    __grid_constant__ const CUtensorMap tma_A,
    __grid_constant__ const CUtensorMap tma_W,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,       // [2 * H] BF16 (optional)
    __nv_fp8_e4m3* __restrict__ out_fp8,          // [M, H] FP8 (when OUTPUT_FP8)
    __nv_bfloat16* __restrict__ out_bf16,         // [M, H] BF16 (when !OUTPUT_FP8)
    const float* __restrict__ out_scale_cur,      // [1] FP32 (when OUTPUT_FP8)
    float* __restrict__ out_amax_or_scale,        // [1] FP32 (amax_next when OUTPUT_FP8, exact scale when !OUTPUT_FP8)
    float amax_thresh_factor,
    int M, int H, int K, int grid_m, int grid_n) {
  int bm, bn;
  swizzle_tile_coord(grid_m, grid_n, bm, bn);
  const int m_tile = bm * kBM;
  const int h_tile = bn * 64;
  if (m_tile >= M || h_tile >= H) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;      // 0..1 (64 M-rows/warp)
  const int wn = wid & 1;       // 0..1 (32 H-cols/warp)
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;

  // 3 stages x (8 KB A + 4 KB Bg + 4 KB Bu) + 32 B mbar = 49,184 B dynamic SMEM (2 CTAs/SM on sm_120a!)
  extern __shared__ uint8_t dyn_smem[];
  uint8_t* smem_A_base = dyn_smem;
  uint8_t* smem_Bg_base = smem_A_base + kStages * (kBM * kBK);
  uint8_t* smem_Bu_base = smem_Bg_base + kStages * (64 * kBK);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_Bu_base + kStages * (64 * kBK));

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&mbar[s], 1);
    }
    fence_proxy_async_shared_cta();
  }
  __syncthreads();

  const int num_k_tiles = K / kBK;
  constexpr uint32_t kTxBytes = static_cast<uint32_t>(kBM * kBK + 64 * kBK + 64 * kBK);
  auto issue_tma = [&](int kt, int st) __attribute__((always_inline)) {
    const int32_t k_off = kt * kBK;
    mbarrier_arrive_expect_tx(&mbar[st], kTxBytes);
    tma_load_2d(smem_A_base + st * (kBM * kBK), &tma_A, &mbar[st], k_off, m_tile);
    tma_load_2d(smem_Bg_base + st * (64 * kBK), &tma_W, &mbar[st], k_off, h_tile);
    tma_load_2d(smem_Bu_base + st * (64 * kBK), &tma_W, &mbar[st], k_off, H + h_tile);
  };

  // Prologue: prime first 2 TMA stages
  if (tid == 0) {
    if (num_k_tiles > 0) issue_tma(0, 0);
    if (num_k_tiles > 1) issue_tma(1, 1);
  }

  // Accumulators: 4 mi (64 M) x 4 ni (32 H) x 4 floats = 64 regs gate + 64 regs up = 128 regs
  float g_acc[4][4][4];
  float u_acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      g_acc[mi][ni][0] = 0.0f; g_acc[mi][ni][1] = 0.0f;
      g_acc[mi][ni][2] = 0.0f; g_acc[mi][ni][3] = 0.0f;
      u_acc[mi][ni][0] = 0.0f; u_acc[mi][ni][1] = 0.0f;
      u_acc[mi][ni][2] = 0.0f; u_acc[mi][ni][3] = 0.0f;
    }
  }

  // Precompute 64B-swizzled ldmatrix base offsets (invariant across K-tiles!)
  const uint32_t a_base_off = static_cast<uint32_t>(swizzle_64B(wm * 64 + (lane & 15), (lane >> 4) << 4));
  const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int b_lane_col = ((lane >> 3) & 1) << 4;
  const uint32_t b_base_off = static_cast<uint32_t>(swizzle_64B(wn * 32 + b_lane_row, b_lane_col));

  // Main K-loop (3-stage TMA pipeline, 64 m16n8k32 FP8 Tensor Core MMAs per K-tile)
  int st_cur = 0;
  int st_pref = 2;
  uint32_t phase_cur = 0u;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    if (kt + 2 < num_k_tiles && tid == 0) {
      issue_tma(kt + 2, st_pref);
    }
    mbarrier_wait_parity(&mbar[st_cur], phase_cur);

    const uint32_t sa_base = smem_u32(smem_A_base + st_cur * (kBM * kBK));
    const uint32_t sbg_base = smem_u32(smem_Bg_base + st_cur * (64 * kBK));
    const uint32_t sbu_base = smem_u32(smem_Bu_base + st_cur * (64 * kBK));

    unroll_for<2>([&](auto ki_c) {
      constexpr uint32_t k_xor = static_cast<uint32_t>(ki_c.value) * 32u;
      const uint32_t sa = sa_base + (a_base_off ^ k_xor);
      const uint32_t sbg = sbg_base + (b_base_off ^ k_xor);
      const uint32_t sbu = sbu_base + (b_base_off ^ k_xor);

      uint32_t a_frag[4][4];
      ldmatrix_x4_u32<0>(a_frag[0][0], a_frag[0][1], a_frag[0][2], a_frag[0][3], sa);
      ldmatrix_x4_u32<1024>(a_frag[1][0], a_frag[1][1], a_frag[1][2], a_frag[1][3], sa);
      ldmatrix_x4_u32<2048>(a_frag[2][0], a_frag[2][1], a_frag[2][2], a_frag[2][3], sa);
      ldmatrix_x4_u32<3072>(a_frag[3][0], a_frag[3][1], a_frag[3][2], a_frag[3][3], sa);

      uint32_t bg0[4], bu0[4], bg1[4], bu1[4];
      ldmatrix_x4_u32<0>(bg0[0], bg0[1], bg0[2], bg0[3], sbg);
      ldmatrix_x4_u32<0>(bu0[0], bu0[1], bu0[2], bu0[3], sbu);
      // Prefetch second half of B (cols 16..31) while Tensor Cores chew on cols 0..15
      ldmatrix_x4_u32<1024>(bg1[0], bg1[1], bg1[2], bg1[3], sbg);
      ldmatrix_x4_u32<1024>(bu1[0], bu1[1], bu1[2], bu1[3], sbu);

      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_fp8_m16n8k32_f32(
            g_acc[mi][0][0], g_acc[mi][0][1], g_acc[mi][0][2], g_acc[mi][0][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bg0[0], bg0[1],
            g_acc[mi][0][0], g_acc[mi][0][1], g_acc[mi][0][2], g_acc[mi][0][3]);
        mma_fp8_m16n8k32_f32(
            u_acc[mi][0][0], u_acc[mi][0][1], u_acc[mi][0][2], u_acc[mi][0][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bu0[0], bu0[1],
            u_acc[mi][0][0], u_acc[mi][0][1], u_acc[mi][0][2], u_acc[mi][0][3]);
        mma_fp8_m16n8k32_f32(
            g_acc[mi][1][0], g_acc[mi][1][1], g_acc[mi][1][2], g_acc[mi][1][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bg0[2], bg0[3],
            g_acc[mi][1][0], g_acc[mi][1][1], g_acc[mi][1][2], g_acc[mi][1][3]);
        mma_fp8_m16n8k32_f32(
            u_acc[mi][1][0], u_acc[mi][1][1], u_acc[mi][1][2], u_acc[mi][1][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bu0[2], bu0[3],
            u_acc[mi][1][0], u_acc[mi][1][1], u_acc[mi][1][2], u_acc[mi][1][3]);
      }
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_fp8_m16n8k32_f32(
            g_acc[mi][2][0], g_acc[mi][2][1], g_acc[mi][2][2], g_acc[mi][2][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bg1[0], bg1[1],
            g_acc[mi][2][0], g_acc[mi][2][1], g_acc[mi][2][2], g_acc[mi][2][3]);
        mma_fp8_m16n8k32_f32(
            u_acc[mi][2][0], u_acc[mi][2][1], u_acc[mi][2][2], u_acc[mi][2][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bu1[0], bu1[1],
            u_acc[mi][2][0], u_acc[mi][2][1], u_acc[mi][2][2], u_acc[mi][2][3]);
        mma_fp8_m16n8k32_f32(
            g_acc[mi][3][0], g_acc[mi][3][1], g_acc[mi][3][2], g_acc[mi][3][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bg1[2], bg1[3],
            g_acc[mi][3][0], g_acc[mi][3][1], g_acc[mi][3][2], g_acc[mi][3][3]);
        mma_fp8_m16n8k32_f32(
            u_acc[mi][3][0], u_acc[mi][3][1], u_acc[mi][3][2], u_acc[mi][3][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            bu1[2], bu1[3],
            u_acc[mi][3][0], u_acc[mi][3][1], u_acc[mi][3][2], u_acc[mi][3][3]);
      }
    });

    __syncthreads();
    st_pref = st_cur;
    ++st_cur;
    if (st_cur == kStages) {
      st_cur = 0;
      phase_cur ^= 1u;
    }
  }

  // --- Epilogue: In-register SwiGLU -> coalesced 128-bit FP8 or BF16 store (reusing smem_A[0]!) ---
  const float scale_ab = __ldg(a_scale) * __ldg(w_scale);
  float inv_out_scale = 1.0f;
  float amax_thresh = 0.0f;
  if constexpr (OUTPUT_FP8) {
    const float cur_sc = fmaxf(__ldg(out_scale_cur), kFp8MinScale);
    inv_out_scale = 1.0f / cur_sc;
    amax_thresh = cur_sc * amax_thresh_factor;
  }

  float bg0[4], bg1[4], bu0[4], bu1[4];
  const int h_warp_base = h_tile + wn * 32;
  if constexpr (HAS_BIAS) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c = h_warp_base + ni * 8 + tid_in_group * 2;
      const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c));
      const float2 ub = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + H + c));
      bg0[ni] = gb.x; bg1[ni] = gb.y;
      bu0[ni] = ub.x; bu1[ni] = ub.y;
    }
  }

  float local_max = 0.0f;
  const int m_warp_base = m_tile + wm * 64;

  if constexpr (OUTPUT_FP8) {
    // 4 warps x 16 rows x 32 bytes = 2048 B inside smem_A_base
    uint8_t* epi_warp = smem_A_base + wid * (16 * 32);
    const int r_st = lane >> 1;          // 0..15
    const int c_st = (lane & 1) * 16;    // 0 or 16 bytes
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = m_warp_base + mi * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0 = (r0 < M);
      const bool v1 = (r1 < M);
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int c_loc = ni * 8 + tid_in_group * 2;
        float ga0 = g_acc[mi][ni][0] * scale_ab;
        float ga1 = g_acc[mi][ni][1] * scale_ab;
        float ua0 = u_acc[mi][ni][0] * scale_ab;
        float ua1 = u_acc[mi][ni][1] * scale_ab;
        float ga2 = g_acc[mi][ni][2] * scale_ab;
        float ga3 = g_acc[mi][ni][3] * scale_ab;
        float ua2 = u_acc[mi][ni][2] * scale_ab;
        float ua3 = u_acc[mi][ni][3] * scale_ab;
        if constexpr (HAS_BIAS) {
          ga0 += bg0[ni]; ga1 += bg1[ni]; ua0 += bu0[ni]; ua1 += bu1[ni];
          ga2 += bg0[ni]; ga3 += bg1[ni]; ua2 += bu0[ni]; ua3 += bu1[ni];
        }
        const float y0 = silu_mul_f32(ga0, ua0);
        const float y1 = silu_mul_f32(ga1, ua1);
        const float y2 = silu_mul_f32(ga2, ua2);
        const float y3 = silu_mul_f32(ga3, ua3);
        if (v0) local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
        if (v1) local_max = fmaxf(local_max, fmaxf(fabsf(y2), fabsf(y3)));
        *reinterpret_cast<uint16_t*>(epi_warp + groupID * 32 + c_loc) =
            pack_fp8x2(y0 * inv_out_scale, y1 * inv_out_scale);
        *reinterpret_cast<uint16_t*>(epi_warp + (groupID + 8) * 32 + c_loc) =
            pack_fp8x2(y2 * inv_out_scale, y3 * inv_out_scale);
      }
      __syncwarp();
      const int r_glob = m_warp_base + mi * 16 + r_st;
      if (r_glob < M) {
        *reinterpret_cast<uint4*>(out_fp8 + static_cast<int64_t>(r_glob) * H + h_warp_base + c_st) =
            *reinterpret_cast<const uint4*>(epi_warp + r_st * 32 + c_st);
      }
      __syncwarp();
    }

    if (out_amax_or_scale != nullptr && __syncthreads_or(local_max > amax_thresh)) {
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
      }
      float* smem_max = reinterpret_cast<float*>(smem_A_base + (kBM * kBK));
      if (lane == 0) smem_max[wid] = local_max;
      __syncthreads();
      if (wid == 0) {
        float bmax = (lane < 4) ? smem_max[lane] : 0.0f;
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        if (lane == 0 && bmax > __ldcg(out_amax_or_scale)) {
          atomic_max_pos_float_u32(out_amax_or_scale, bmax);
        }
      }
    }
  } else {
    // BF16 output: 4 warps x 16 rows x 32 bf16 (64 B) = 4096 B inside smem_A_base
    __nv_bfloat16* epi_warp = reinterpret_cast<__nv_bfloat16*>(smem_A_base + wid * (16 * 64));
    const int r_half = lane >> 2;         // 0..7
    const int c_u4 = (lane & 3) * 8;      // 0, 8, 16, 24 bf16 (16 B each)
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = m_warp_base + mi * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0 = (r0 < M);
      const bool v1 = (r1 < M);
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int c_loc = ni * 8 + tid_in_group * 2;
        float ga0 = g_acc[mi][ni][0] * scale_ab;
        float ga1 = g_acc[mi][ni][1] * scale_ab;
        float ua0 = u_acc[mi][ni][0] * scale_ab;
        float ua1 = u_acc[mi][ni][1] * scale_ab;
        float ga2 = g_acc[mi][ni][2] * scale_ab;
        float ga3 = g_acc[mi][ni][3] * scale_ab;
        float ua2 = u_acc[mi][ni][2] * scale_ab;
        float ua3 = u_acc[mi][ni][3] * scale_ab;
        if constexpr (HAS_BIAS) {
          ga0 += bg0[ni]; ga1 += bg1[ni]; ua0 += bu0[ni]; ua1 += bu1[ni];
          ga2 += bg0[ni]; ga3 += bg1[ni]; ua2 += bu0[ni]; ua3 += bu1[ni];
        }
        const float y0 = silu_mul_f32(ga0, ua0);
        const float y1 = silu_mul_f32(ga1, ua1);
        const float y2 = silu_mul_f32(ga2, ua2);
        const float y3 = silu_mul_f32(ga3, ua3);
        if (out_amax_or_scale != nullptr) {
          if (v0) local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
          if (v1) local_max = fmaxf(local_max, fmaxf(fabsf(y2), fabsf(y3)));
        }
        *reinterpret_cast<__nv_bfloat162*>(epi_warp + groupID * 32 + c_loc) = __floats2bfloat162_rn(y0, y1);
        *reinterpret_cast<__nv_bfloat162*>(epi_warp + (groupID + 8) * 32 + c_loc) = __floats2bfloat162_rn(y2, y3);
      }
      __syncwarp();
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = p * 8 + r_half;
        const int r_glob = m_warp_base + mi * 16 + r_loc;
        if (r_glob < M) {
          *reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(r_glob) * H + h_warp_base + c_u4) =
              *reinterpret_cast<const uint4*>(epi_warp + r_loc * 32 + c_u4);
        }
      }
      __syncwarp();
    }

    if (out_amax_or_scale != nullptr) {
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
      }
      float* smem_max = reinterpret_cast<float*>(smem_A_base + (kBM * kBK));
      if (lane == 0) smem_max[wid] = local_max;
      __syncthreads();
      if (wid == 0) {
        float bmax = (lane < 4) ? smem_max[lane] : 0.0f;
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        if (lane == 0) {
          const float sc = fmaxf(bmax * kFp8InvMax, kFp8MinScale);
          if (sc > __ldcg(out_amax_or_scale)) {
            atomic_max_pos_float_u32(out_amax_or_scale, sc);
          }
        }
      }
    }
  }
#else
  (void)tma_A; (void)tma_W; (void)a_scale; (void)w_scale; (void)bias;
  (void)out_fp8; (void)out_bf16; (void)out_scale_cur; (void)out_amax_or_scale;
  (void)amax_thresh_factor; (void)M; (void)H; (void)K;
#endif
}

// -----------------------------------------------------------------------------
// Clean-Room Blackwell sm_120a TMA FP8 GEMM + Fused Gated / LayerScale Residual Add
//   Tile: BM=128, BN=128, BK=64, 3-stage TMA (48 KiB SMEM -> 2 CTAs/SM, 0 spills!)
//   Warps: 4 (2x2): wm in {0,1} -> 64 M-rows; wn in {0,1} -> 64 N-cols
// -----------------------------------------------------------------------------
template <bool IS_ADALN_GATE, bool HAS_BIAS>
__global__ void __launch_bounds__(kThreads, 2)
fp8_gemm_residual_add_sm120_kernel(
    __grid_constant__ const CUtensorMap tma_A,
    __grid_constant__ const CUtensorMap tma_W,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,          // [N] BF16 (optional)
    const __nv_bfloat16* __restrict__ adaln_chunks,  // [M_t*3, 6*N] BF16 (when IS_ADALN_GATE)
    const int32_t* __restrict__ combined_indices,    // [M] int32 (when IS_ADALN_GATE)
    int gate_chunk_offset,
    const float* __restrict__ layer_scale,           // [N] FP32 (when !IS_ADALN_GATE)
    __nv_bfloat16* __restrict__ h_inout,             // [M, N] BF16 (updated in place)
    int M, int N, int K, int grid_m, int grid_n) {
  int bm, bn;
  swizzle_tile_coord(grid_m, grid_n, bm, bn);
  const int m_tile = bm * kBM;
  const int n_tile = bn * 128;
  if (m_tile >= M || n_tile >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;      // 0..1 (64 M-rows)
  const int wn = wid & 1;       // 0..1 (64 N-cols)
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;

  // 3 stages x (8 KB A + 8 KB B) + 32 B mbar = 49,184 B dynamic SMEM -> 2 CTAs/SM!
  extern __shared__ uint8_t dyn_smem[];
  uint8_t* smem_A_base = dyn_smem;
  uint8_t* smem_B_base = smem_A_base + kStages * (kBM * kBK);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_B_base + kStages * (128 * kBK));

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&mbar[s], 1);
    }
    fence_proxy_async_shared_cta();
  }
  __syncthreads();

  const int num_k_tiles = K / kBK;
  constexpr uint32_t kTxBytes = static_cast<uint32_t>(kBM * kBK + 128 * kBK);
  auto issue_tma = [&](int kt, int st) __attribute__((always_inline)) {
    const int32_t k_off = kt * kBK;
    mbarrier_arrive_expect_tx(&mbar[st], kTxBytes);
    tma_load_2d(smem_A_base + st * (kBM * kBK), &tma_A, &mbar[st], k_off, m_tile);
    tma_load_2d(smem_B_base + st * (128 * kBK), &tma_W, &mbar[st], k_off, n_tile);
  };

  if (tid == 0) {
    if (num_k_tiles > 0) issue_tma(0, 0);
    if (num_k_tiles > 1) issue_tma(1, 1);
  }

  float acc[4][8][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }
  }

  const uint32_t a_base_off = static_cast<uint32_t>(swizzle_64B(wm * 64 + (lane & 15), (lane >> 4) << 4));
  const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int b_lane_col = ((lane >> 3) & 1) << 4;
  const uint32_t b_base_off = static_cast<uint32_t>(swizzle_64B(wn * 64 + b_lane_row, b_lane_col));

  int st_cur = 0;
  int st_pref = 2;
  uint32_t phase_cur = 0u;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    if (kt + 2 < num_k_tiles && tid == 0) {
      issue_tma(kt + 2, st_pref);
    }
    mbarrier_wait_parity(&mbar[st_cur], phase_cur);

    const uint32_t sa_base = smem_u32(smem_A_base + st_cur * (kBM * kBK));
    const uint32_t sb_base = smem_u32(smem_B_base + st_cur * (128 * kBK));

    unroll_for<2>([&](auto ki_c) {
      constexpr uint32_t k_xor = static_cast<uint32_t>(ki_c.value) * 32u;
      const uint32_t sa = sa_base + (a_base_off ^ k_xor);
      const uint32_t sb = sb_base + (b_base_off ^ k_xor);

      uint32_t a_frag[4][4];
      ldmatrix_x4_u32<0>(a_frag[0][0], a_frag[0][1], a_frag[0][2], a_frag[0][3], sa);
      ldmatrix_x4_u32<1024>(a_frag[1][0], a_frag[1][1], a_frag[1][2], a_frag[1][3], sa);
      ldmatrix_x4_u32<2048>(a_frag[2][0], a_frag[2][1], a_frag[2][2], a_frag[2][3], sa);
      ldmatrix_x4_u32<3072>(a_frag[3][0], a_frag[3][1], a_frag[3][2], a_frag[3][3], sa);

      uint32_t b_buf[2][4];
      ldmatrix_x4_u32<0>(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], sb);
      unroll_for<4>([&](auto ni2_c) {
        constexpr int ni2 = ni2_c.value;
        constexpr int cur_b = ni2 & 1;
        if constexpr (ni2 + 1 < 4) {
          ldmatrix_x4_u32<(ni2 + 1) * 1024>(
              b_buf[cur_b ^ 1][0], b_buf[cur_b ^ 1][1], b_buf[cur_b ^ 1][2], b_buf[cur_b ^ 1][3], sb);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          mma_fp8_m16n8k32_f32(
              acc[mi][2 * ni2][0], acc[mi][2 * ni2][1], acc[mi][2 * ni2][2], acc[mi][2 * ni2][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b_buf[cur_b][0], b_buf[cur_b][1],
              acc[mi][2 * ni2][0], acc[mi][2 * ni2][1], acc[mi][2 * ni2][2], acc[mi][2 * ni2][3]);
          mma_fp8_m16n8k32_f32(
              acc[mi][2 * ni2 + 1][0], acc[mi][2 * ni2 + 1][1], acc[mi][2 * ni2 + 1][2], acc[mi][2 * ni2 + 1][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b_buf[cur_b][2], b_buf[cur_b][3],
              acc[mi][2 * ni2 + 1][0], acc[mi][2 * ni2 + 1][1], acc[mi][2 * ni2 + 1][2], acc[mi][2 * ni2 + 1][3]);
        }
      });
    });

    __syncthreads();
    st_pref = st_cur;
    ++st_cur;
    if (st_cur == kStages) {
      st_cur = 0;
      phase_cur ^= 1u;
    }
  }

  // --- Epilogue: stage 16x64 FP32/BF16 tile per warp in smem_A[0..1] (16 KB) -> coalesced 128-bit RMW on h_inout ---
  const float scale_ab = __ldg(a_scale) * __ldg(w_scale);
  const int m_warp_base = m_tile + wm * 64;
  const int n_warp_base = n_tile + wn * 64;

  float bias0[8], bias1[8];
  if constexpr (HAS_BIAS) {
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c = n_warp_base + ni * 8 + tid_in_group * 2;
      const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c));
      bias0[ni] = bp.x;
      bias1[ni] = bp.y;
    }
  }

  // Re-use smem_A_base (24 KB): 4 warps x 16 rows x 64 bf16 (128 B) = 8192 B
  __nv_bfloat16* epi_warp = reinterpret_cast<__nv_bfloat16*>(smem_A_base + wid * (16 * 128));
  const int r_quarter = lane >> 3;     // 0..3 (4 rows/step x 4 steps = 16 rows)
  const int c_u4 = (lane & 7) * 8;     // 0, 8, ..., 56 bf16 (8 lanes x 8 bf16 = 64 cols!)

  // Preload LayerScale weights for the 8 cols handled by this lane (when !IS_ADALN_GATE)
  float ls_v[8];
  if constexpr (!IS_ADALN_GATE) {
    const float4 l0 = __ldg(reinterpret_cast<const float4*>(layer_scale + n_warp_base + c_u4));
    const float4 l1 = __ldg(reinterpret_cast<const float4*>(layer_scale + n_warp_base + c_u4 + 4));
    ls_v[0] = l0.x; ls_v[1] = l0.y; ls_v[2] = l0.z; ls_v[3] = l0.w;
    ls_v[4] = l1.x; ls_v[5] = l1.y; ls_v[6] = l1.z; ls_v[7] = l1.w;
  }

  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = ni * 8 + tid_in_group * 2;
      float v0 = acc[mi][ni][0] * scale_ab;
      float v1 = acc[mi][ni][1] * scale_ab;
      float v2 = acc[mi][ni][2] * scale_ab;
      float v3 = acc[mi][ni][3] * scale_ab;
      if constexpr (HAS_BIAS) {
        v0 += bias0[ni]; v1 += bias1[ni];
        v2 += bias0[ni]; v3 += bias1[ni];
      }
      // Exact BF16 rounding of GEMM output matches baseline `proj_out` BF16 intermediate bit-for-bit!
      *reinterpret_cast<__nv_bfloat162*>(epi_warp + groupID * 64 + c_loc) = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(epi_warp + (groupID + 8) * 64 + c_loc) = __floats2bfloat162_rn(v2, v3);
    }
    __syncwarp();

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int r_loc = p * 4 + r_quarter;
      const int r_glob = m_warp_base + mi * 16 + r_loc;
      if (r_glob < M) {
        const uint4 y_pack = *reinterpret_cast<const uint4*>(epi_warp + r_loc * 64 + c_u4);
        uint4* h_ptr = reinterpret_cast<uint4*>(h_inout + static_cast<int64_t>(r_glob) * N + n_warp_base + c_u4);
        const uint4 h_pack = *h_ptr;

        const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&y_pack);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&h_pack);
        uint4 out_pack;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_pack);

        if constexpr (IS_ADALN_GATE) {
          const int64_t gidx =
              (combined_indices != nullptr) ? static_cast<int64_t>(__ldg(combined_indices + r_glob)) : 0;
          const __nv_bfloat16* g_ptr =
              adaln_chunks + (gidx * 6LL + static_cast<int64_t>(gate_chunk_offset)) * N + n_warp_base + c_u4;
          const uint4 g_pack = __ldg(reinterpret_cast<const uint4*>(g_ptr));
          const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_pack);
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 yf = __bfloat1622float2(yb[k]);
            const float2 hf = __bfloat1622float2(hb[k]);
            const float2 gf = __bfloat1622float2(gb[k]);
            ob[k] = __floats2bfloat162_rn(fmaf(yf.x, gf.x, hf.x), fmaf(yf.y, gf.y, hf.y));
          }
        } else {
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 yf = __bfloat1622float2(yb[k]);
            const float2 hf = __bfloat1622float2(hb[k]);
            ob[k] = __floats2bfloat162_rn(fmaf(yf.x, ls_v[2 * k], hf.x), fmaf(yf.y, ls_v[2 * k + 1], hf.y));
          }
        }
        *h_ptr = out_pack;
      }
    }
    __syncwarp();
  }
#else
  (void)tma_A; (void)tma_W; (void)a_scale; (void)w_scale; (void)bias;
  (void)adaln_chunks; (void)combined_indices; (void)gate_chunk_offset;
  (void)layer_scale; (void)h_inout; (void)M; (void)N; (void)K;
#endif
}

void ensure_fused_gemm_smem_attr() noexcept {
  static std::once_flag once;
  std::call_once(once, []() {
    auto set_attr = [](const void* fn) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    };
    set_attr(reinterpret_cast<const void*>(fp8_dual_swiglu_sm120_kernel<true, true>));
    set_attr(reinterpret_cast<const void*>(fp8_dual_swiglu_sm120_kernel<true, false>));
    set_attr(reinterpret_cast<const void*>(fp8_dual_swiglu_sm120_kernel<false, true>));
    set_attr(reinterpret_cast<const void*>(fp8_dual_swiglu_sm120_kernel<false, false>));
    set_attr(reinterpret_cast<const void*>(fp8_gemm_residual_add_sm120_kernel<true, true>));
    set_attr(reinterpret_cast<const void*>(fp8_gemm_residual_add_sm120_kernel<true, false>));
    set_attr(reinterpret_cast<const void*>(fp8_gemm_residual_add_sm120_kernel<false, true>));
    set_attr(reinterpret_cast<const void*>(fp8_gemm_residual_add_sm120_kernel<false, false>));
  });
}

}  // namespace

bool supports_fp8_dual_swiglu_sm120(int M, int H, int K, const void* A, const void* W, const void* out) noexcept {
  if (!device_supports_tma()) return false;
  if (M <= 0 || H <= 0 || K <= 0) return false;
  if ((H & 63) != 0 || (K & 63) != 0) return false;
  if (((reinterpret_cast<std::uintptr_t>(A) | reinterpret_cast<std::uintptr_t>(W) |
        reinterpret_cast<std::uintptr_t>(out)) &
       15u) != 0) {
    return false;
  }
  ensure_fused_gemm_smem_attr();
  return true;
}

bool supports_fp8_gemm_fused_epilogue_sm120(int M, int N, int K, const void* A, const void* W, const void* h) noexcept {
  if (!device_supports_tma()) return false;
  if (M <= 0 || N <= 0 || K <= 0) return false;
  if ((N & 127) != 0 || (K & 63) != 0) return false;
  if (((reinterpret_cast<std::uintptr_t>(A) | reinterpret_cast<std::uintptr_t>(W) |
        reinterpret_cast<std::uintptr_t>(h)) &
       15u) != 0) {
    return false;
  }
  ensure_fused_gemm_smem_attr();
  return true;
}

void fp8_dual_swiglu_delayed_sm120(
    int M, int H, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_fp8_e4m3* out_fp8,
    const float* out_scale_cur, float* out_amax_next,
    float amax_thresh_factor,
    cudaStream_t stream) {
  if (M <= 0 || H <= 0 || K <= 0) return;
  if (!supports_fp8_dual_swiglu_sm120(M, H, K, A, W, out_fp8)) {
    throw std::invalid_argument("fp8_dual_swiglu_delayed_sm120: unsupported shape or alignment");
  }

  alignas(64) CUtensorMap tma_A{};
  alignas(64) CUtensorMap tma_W{};
  make_tma_desc_2d(tma_A, const_cast<__nv_fp8_e4m3*>(A), static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                   static_cast<uint64_t>(K), kBK, kBM, CU_TENSOR_MAP_SWIZZLE_64B);
  make_tma_desc_2d(tma_W, const_cast<__nv_fp8_e4m3*>(W), static_cast<uint64_t>(K), static_cast<uint64_t>(2) * H,
                   static_cast<uint64_t>(K), kBK, 64, CU_TENSOR_MAP_SWIZZLE_64B);

  const int grid_m = (M + kBM - 1) / kBM;
  const int grid_n = H / 64;
  const dim3 grid(static_cast<unsigned int>(grid_m * grid_n));
  if (bias != nullptr) {
    fp8_dual_swiglu_sm120_kernel<true, true><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, bias, out_fp8, nullptr, out_scale_cur, out_amax_next,
        amax_thresh_factor, M, H, K, grid_m, grid_n);
  } else {
    fp8_dual_swiglu_sm120_kernel<true, false><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, nullptr, out_fp8, nullptr, out_scale_cur, out_amax_next,
        amax_thresh_factor, M, H, K, grid_m, grid_n);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void fp8_dual_swiglu_bf16_sm120(
    int M, int H, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out_bf16,
    float* out_scale,
    cudaStream_t stream) {
  if (M <= 0 || H <= 0 || K <= 0) return;
  if (!supports_fp8_dual_swiglu_sm120(M, H, K, A, W, out_bf16)) {
    throw std::invalid_argument("fp8_dual_swiglu_bf16_sm120: unsupported shape or alignment");
  }
  if (out_scale != nullptr) {
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(out_scale, 0, sizeof(float), stream));
  }

  alignas(64) CUtensorMap tma_A{};
  alignas(64) CUtensorMap tma_W{};
  make_tma_desc_2d(tma_A, const_cast<__nv_fp8_e4m3*>(A), static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                   static_cast<uint64_t>(K), kBK, kBM, CU_TENSOR_MAP_SWIZZLE_64B);
  make_tma_desc_2d(tma_W, const_cast<__nv_fp8_e4m3*>(W), static_cast<uint64_t>(K), static_cast<uint64_t>(2) * H,
                   static_cast<uint64_t>(K), kBK, 64, CU_TENSOR_MAP_SWIZZLE_64B);

  const int grid_m = (M + kBM - 1) / kBM;
  const int grid_n = H / 64;
  const dim3 grid(static_cast<unsigned int>(grid_m * grid_n));
  if (bias != nullptr) {
    fp8_dual_swiglu_sm120_kernel<false, true><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, bias, nullptr, out_bf16, nullptr, out_scale,
        0.0f, M, H, K, grid_m, grid_n);
  } else {
    fp8_dual_swiglu_sm120_kernel<false, false><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, nullptr, nullptr, out_bf16, nullptr, out_scale,
        0.0f, M, H, K, grid_m, grid_n);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void fp8_gemm_adaln_gate_add_sm120(
    int M, int N, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* adaln_chunks,
    const int32_t* combined_indices,
    int gate_chunk_offset,
    __nv_bfloat16* h_inout,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (!supports_fp8_gemm_fused_epilogue_sm120(M, N, K, A, W, h_inout)) {
    throw std::invalid_argument("fp8_gemm_adaln_gate_add_sm120: unsupported shape or alignment");
  }

  alignas(64) CUtensorMap tma_A{};
  alignas(64) CUtensorMap tma_W{};
  make_tma_desc_2d(tma_A, const_cast<__nv_fp8_e4m3*>(A), static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                   static_cast<uint64_t>(K), kBK, kBM, CU_TENSOR_MAP_SWIZZLE_64B);
  make_tma_desc_2d(tma_W, const_cast<__nv_fp8_e4m3*>(W), static_cast<uint64_t>(K), static_cast<uint64_t>(N),
                   static_cast<uint64_t>(K), kBK, 128, CU_TENSOR_MAP_SWIZZLE_64B);

  const int grid_m = (M + kBM - 1) / kBM;
  const int grid_n = N / 128;
  const dim3 grid(static_cast<unsigned int>(grid_m * grid_n));
  if (bias != nullptr) {
    fp8_gemm_residual_add_sm120_kernel<true, true><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, bias, adaln_chunks, combined_indices, gate_chunk_offset,
        nullptr, h_inout, M, N, K, grid_m, grid_n);
  } else {
    fp8_gemm_residual_add_sm120_kernel<true, false><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, nullptr, adaln_chunks, combined_indices, gate_chunk_offset,
        nullptr, h_inout, M, N, K, grid_m, grid_n);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void fp8_gemm_layerscale_add_sm120(
    int M, int N, int K,
    const __nv_fp8_e4m3* A, const float* a_scale,
    const __nv_fp8_e4m3* W, const float* w_scale,
    const __nv_bfloat16* bias,
    const float* layer_scale,
    __nv_bfloat16* x_inout,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (!supports_fp8_gemm_fused_epilogue_sm120(M, N, K, A, W, x_inout)) {
    throw std::invalid_argument("fp8_gemm_layerscale_add_sm120: unsupported shape or alignment");
  }

  alignas(64) CUtensorMap tma_A{};
  alignas(64) CUtensorMap tma_W{};
  make_tma_desc_2d(tma_A, const_cast<__nv_fp8_e4m3*>(A), static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                   static_cast<uint64_t>(K), kBK, kBM, CU_TENSOR_MAP_SWIZZLE_64B);
  make_tma_desc_2d(tma_W, const_cast<__nv_fp8_e4m3*>(W), static_cast<uint64_t>(K), static_cast<uint64_t>(N),
                   static_cast<uint64_t>(K), kBK, 128, CU_TENSOR_MAP_SWIZZLE_64B);

  const int grid_m = (M + kBM - 1) / kBM;
  const int grid_n = N / 128;
  const dim3 grid(static_cast<unsigned int>(grid_m * grid_n));
  if (bias != nullptr) {
    fp8_gemm_residual_add_sm120_kernel<false, true><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, bias, nullptr, nullptr, 0,
        layer_scale, x_inout, M, N, K, grid_m, grid_n);
  } else {
    fp8_gemm_residual_add_sm120_kernel<false, false><<<grid, kThreads, kSmemBytes, stream>>>(
        tma_A, tma_W, a_scale, w_scale, nullptr, nullptr, nullptr, 0,
        layer_scale, x_inout, M, N, K, grid_m, grid_n);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3cuda
