#pragma once

#include "core/cuda_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace h3cuda {
namespace attn_detail {

template <int N, typename Fn>
__device__ __forceinline__ void unroll_for(Fn&& fn) {
  [&]<int... Is>(std::integer_sequence<int, Is...>) {
    (fn(std::integral_constant<int, Is>{}), ...);
  }(std::make_integer_sequence<int, N>{});
}

// -----------------------------------------------------------------------------
// Clean-room Blackwell sm_120a PTX, MMA, Swizzle & Async Copy / TMA Helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Fast base-2 exponential in FTZ mode (hardware SFU ex2.approx.ftz.f32).
// Pure scalar arithmetic (non-volatile) so PTXAS freely overlaps SFU with Tensor Core QMMAs.
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

constexpr float LOG2_448 = 8.807354922057604f;

// Pack 2 FP32 values into 2 x FP8 E4M3 inside uint16_t:
//   bits [7:0]  = f0 (e4m3)
//   bits [15:8] = f1 (e4m3)
// Note PTX operand order: cvt.rn.satfinite.e4m3x2.f32 d, hi, lo.
__device__ __forceinline__ uint16_t pack_fp8x2(float f0, float f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(out)
      : "f"(f0), "f"(f1));
  return out;
#else
  __nv_fp8_e4m3 e0(f0);
  __nv_fp8_e4m3 e1(f1);
  return static_cast<uint16_t>(e0.__x) | (static_cast<uint16_t>(e1.__x) << 8);
#endif
}

// Pack 4 FP32 values into 4 x FP8 E4M3 inside uint32_t:
//   byte 0 = f0, byte 1 = f1, byte 2 = f2, byte 3 = f3.
__device__ __forceinline__ uint32_t pack_fp8x4(float f0, float f1, float f2, float f3) {
  const uint16_t lo = pack_fp8x2(f0, f1);
  const uint16_t hi = pack_fp8x2(f2, f3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Blackwell sm_120a FP8 E4M3 Tensor Core MMA:
//   D[16x8, f32] = A[16x32, e4m3, row-major] * B[32x8, e4m3, col-major] + C[16x8, f32]
//
// Fragment lane mapping (groupID = lane >> 2, tid = lane & 3):
//   A (16x32 row-major, 4 fp8/reg):
//     a0: row = groupID,     k = 4*tid + 0..3
//     a1: row = groupID + 8, k = 4*tid + 0..3
//     a2: row = groupID,     k = 4*tid + 16..19
//     a3: row = groupID + 8, k = 4*tid + 16..19
//   B (32x8 col-major == 8x32 row-major, 4 fp8/reg):
//     b0: col = groupID,     k = 4*tid + 0..3
//     b1: col = groupID,     k = 4*tid + 16..19
//   C/D (16x8 fp32):
//     c0: (groupID,     2*tid)
//     c1: (groupID,     2*tid + 1)
//     c2: (groupID + 8, 2*tid)
//     c3: (groupID + 8, 2*tid + 1)
__device__ __forceinline__ void mma_fp8_m16n8k32_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
  d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// Exact 16-element k-bijection for zero-shuffle P@V:
// In mma.m16n8k32, two adjacent Q@K^T C-output N-tiles across a 4-lane quad (tid = lane & 3)
// already hold:
//   tid=0: cols (0, 1,  8,  9)
//   tid=1: cols (2, 3, 10, 11)
//   tid=2: cols (4, 5, 12, 13)
//   tid=3: cols (6, 7, 14, 15)
// Permuting V_fp8_T within each 16-token group via perm_v_k(k) lets P@V pack directly with
// plain pack_fp8x4 (ZERO __shfl_sync, ZERO __byte_perm in the hot inner loop).
// Given 4 consecutive uint32 words w0..w3 holding tokens [0..3], [4..7], [8..11], [12..15],
// returns the permuted uint4 for coalesced 128-bit store into V_fp8_T.
__device__ __forceinline__ uint4 permute_v_k16(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  uint4 out;
  out.x = __byte_perm(w0, w2, 0x5410u);  // tokens {0, 1,  8,  9} -> slots {0..3}
  out.y = __byte_perm(w0, w2, 0x7632u);  // tokens {2, 3, 10, 11} -> slots {4..7}
  out.z = __byte_perm(w1, w3, 0x5410u);  // tokens {4, 5, 12, 13} -> slots {8..11}
  out.w = __byte_perm(w1, w3, 0x7632u);  // tokens {6, 7, 14, 15} -> slots {12..15}
  return out;
}

// Warp-level shared memory matrix loads (4 x 8x8 b16 == 4 x 8x16B).
template <int IMM = 0>
__device__ __forceinline__ void ldmatrix_x4_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  if constexpr (IMM == 0) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4 + %5];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr), "n"(IMM));
  }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  ldmatrix_x4_u32(r0, r1, r2, r3, smem_u32(smem_ptr));
}

template <int IMM = 0>
__device__ __forceinline__ void ldmatrix_x4_trans_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  if constexpr (IMM == 0) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4 + %5];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr), "n"(IMM));
  }
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  ldmatrix_x4_trans_u32(r0, r1, r2, r3, smem_u32(smem_ptr));
}

// 16-byte global -> shared async copy with L2 128B cache hint.
__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t saddr = smem_u32(smem_ptr);
  asm volatile(
      "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
      :: "r"(saddr), "l"(gmem_ptr)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

// Hopper/Blackwell TMA mbarrier & 2D tensor bulk copy helpers.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
  const uint32_t addr = smem_u32(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  const uint32_t addr = smem_u32(mbar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(addr), "r"(tx_bytes)
               : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase_parity) {
  const uint32_t addr = smem_u32(mbar);
  const uint32_t ticks = 0x989680u;  // 10 ms suspend hint so waiting warps yield SM issue slots
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "LAB_WAIT:\n"
      "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "  @!p bra LAB_WAIT;\n"
      "}\n"
      :: "r"(addr), "r"(phase_parity), "r"(ticks)
      : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_ptr, const void* tma_desc, uint64_t* mbar, int32_t crd0, int32_t crd1) {
  const uint32_t saddr = smem_u32(smem_ptr);
  const uint32_t maddr = smem_u32(mbar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(saddr), "l"(tma_desc), "r"(maddr), "r"(crd0), "r"(crd1)
      : "memory");
}
#endif

// Host-side 2D TMA descriptor helpers (pure CPU encoding, 100% CUDA Graph safe).
inline bool device_supports_tma() {
  static const bool supported = []() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
      return false;
    }
    return major >= 9;
  }();
  return supported;
}

inline void make_tma_desc_2d(
    CUtensorMap& desc, void* global_ptr,
    uint64_t dim0, uint64_t dim1, uint64_t stride1_bytes,
    uint32_t box0, uint32_t box1, CUtensorMapSwizzle swizzle) {
  const cuuint64_t global_dim[2] = {dim0, dim1};
  const cuuint64_t global_strides[1] = {stride1_bytes};
  const cuuint32_t box_dim[2] = {box0, box1};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  H3CUDA_CU_CHECK(cuTensorMapEncodeTiled(
      &desc,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      2,
      global_ptr,
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

template <int D, int BN = 64>
inline void make_kv_tma_descs(
    CUtensorMap& tma_K, CUtensorMap& tma_V,
    uint8_t* K_fp8, uint8_t* V_fp8_T,
    int B, int H_kv, int S_k_pad) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  if (!device_supports_tma()) return;

  const uint64_t bh_kv = static_cast<uint64_t>(B) * static_cast<uint64_t>(H_kv);
  const uint64_t k_total_rows = bh_kv * static_cast<uint64_t>(S_k_pad);
  const uint64_t num_k_tiles = static_cast<uint64_t>(S_k_pad / BN);
  const uint64_t v_total_rows = bh_kv * num_k_tiles * static_cast<uint64_t>(D);
  constexpr CUtensorMapSwizzle k_swizzle =
      (D == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;

  make_tma_desc_2d(tma_K, K_fp8,
                   static_cast<uint64_t>(D), k_total_rows, static_cast<uint64_t>(D),
                   static_cast<uint32_t>(D), static_cast<uint32_t>(BN), k_swizzle);
  make_tma_desc_2d(tma_V, V_fp8_T,
                   static_cast<uint64_t>(BN), v_total_rows, static_cast<uint64_t>(BN),
                   static_cast<uint32_t>(BN), static_cast<uint32_t>(D), CU_TENSOR_MAP_SWIZZLE_64B);
}

template <int D, int BN = 64>
inline void make_bf16_qkv_tma_descs(
    CUtensorMap& tma_Q, CUtensorMap& tma_K, CUtensorMap& tma_V,
    __nv_bfloat16* Q_bf16, __nv_bfloat16* K_bf16, __nv_bfloat16* V_bf16,
    int B, int H, int S_pad) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  if (!device_supports_tma()) return;

  const uint64_t row_bytes = static_cast<uint64_t>(D) * 2u;  // 256B for D=128 (2x128B boxes), 128B for D=64 (1x128B box)
  const uint64_t total_rows = static_cast<uint64_t>(B) * static_cast<uint64_t>(H) * static_cast<uint64_t>(S_pad);
  make_tma_desc_2d(tma_Q, Q_bf16, row_bytes, total_rows, row_bytes, 128u, static_cast<uint32_t>(BN),
                   CU_TENSOR_MAP_SWIZZLE_128B);
  make_tma_desc_2d(tma_K, K_bf16, row_bytes, total_rows, row_bytes, 128u, static_cast<uint32_t>(BN),
                   CU_TENSOR_MAP_SWIZZLE_128B);
  make_tma_desc_2d(tma_V, V_bf16, row_bytes, total_rows, row_bytes, 128u, static_cast<uint32_t>(BN),
                   CU_TENSOR_MAP_SWIZZLE_128B);
}

// -----------------------------------------------------------------------------
// Bank-conflict-free XOR SMEM Swizzle Helpers (16-byte granularity)
// -----------------------------------------------------------------------------

// Row stride = 128 bytes (8 x 16B chunks = 32 SMEM banks).
// swizzled_chunk = chunk ^ (row & 7) -> all 8 rows in a group hit all 32 banks.
__device__ __forceinline__ int swizzle_128B(int row, int col_bytes) {
  const int chunk = col_bytes >> 4;
  const int swiz_chunk = chunk ^ (row & 7);
  return (row << 7) | (swiz_chunk << 4) | (col_bytes & 15);
}

// Row stride = 64 bytes (4 x 16B chunks = 16 SMEM banks).
// Even rows occupy banks 0..15, odd rows occupy banks 16..31.
// swizzled_chunk = chunk ^ ((row >> 1) & 3) -> all 8 rows in a group hit all 32 banks.
__device__ __forceinline__ int swizzle_64B(int row, int col_bytes) {
  const int chunk = col_bytes >> 4;
  const int swiz_chunk = chunk ^ ((row >> 1) & 3);
  return (row << 6) | (swiz_chunk << 4) | (col_bytes & 15);
}

template <int D>
__device__ __forceinline__ int swizzle_tile(int row, int col_bytes) {
  if constexpr (D == 128) {
    return swizzle_128B(row, col_bytes);
  } else {
    return swizzle_64B(row, col_bytes);
  }
}

// -----------------------------------------------------------------------------
// Shared Fused FP8 Prep Kernels (100% CUDA Graph Safe, Zero Host Sync)
// -----------------------------------------------------------------------------

// Converts Q or K from [B, S, H, D] BF16 -> per-head contiguous [B, H, S_pad, D] FP8 E4M3
// with per-row FP32 scales x_scale[B, H, S_pad].
// Rows in [eff_len .. S_pad) are zeroed.
// Vectorized 128-bit BF16 loads (uint4 = 8 BF16/lane) & 64-bit FP8 stores (uint2 = 8 FP8/lane):
//   D=128: 16 lanes/row -> 8 rows per 128-thread CTA
//   D=64:   8 lanes/row -> 16 rows per 128-thread CTA
template <int D>
__global__ void prep_qk_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,   // [B, S, H, D]
    uint8_t* __restrict__ X_fp8,           // [B, H, S_pad, D]
    float* __restrict__ x_scale,           // [B, H, S_pad]
    int S, int H, int eff_len, int S_pad) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  constexpr int LANES_PER_ROW = D / 8;         // 16 for D=128, 8 for D=64
  constexpr int ROWS_PER_CTA  = 128 / LANES_PER_ROW;  // 8 for D=128, 16 for D=64

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub_row  = tid / LANES_PER_ROW;
  const int sub_lane = tid & (LANES_PER_ROW - 1);
  const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + sub_row;
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  if (row >= S_pad) return;

  const size_t bh = static_cast<size_t>(b) * H + h;
  const size_t out_row_idx = bh * S_pad + row;

  if (row >= eff_len) {
    if (sub_lane == 0) {
      x_scale[out_row_idx] = 0.0f;
    }
    reinterpret_cast<uint2*>(X_fp8 + out_row_idx * D)[sub_lane] = make_uint2(0u, 0u);
    return;
  }

  const __nv_bfloat16* src = X + ((static_cast<size_t>(b) * S + row) * H + h) * D;
  // 8 BF16 elements per lane (uint4 = 16B -> 256B/128B fully coalesced per sub-warp).
  const uint4 raw = reinterpret_cast<const uint4*>(src)[sub_lane];
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
  const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))),
      fmaxf(fmaxf(fabsf(f45.x), fabsf(f45.y)), fmaxf(fabsf(f67.x), fabsf(f67.y))));

  // Exact sub-warp active mask so divergent eff_len tails across sub-warps never deadlock.
  const uint32_t sub_mask = (D == 128)
                                ? ((lane < 16) ? 0x0000FFFFu : 0xFFFF0000u)
                                : (0xFFu << (lane & ~7));
  #pragma unroll
  for (int off = LANES_PER_ROW / 2; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, off, LANES_PER_ROW));
  }

  const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
  const float inv_scale = 1.0f / scale;
  if (sub_lane == 0) {
    x_scale[out_row_idx] = scale;
  }
  const uint32_t lo = pack_fp8x4(
      f01.x * inv_scale, f01.y * inv_scale, f23.x * inv_scale, f23.y * inv_scale);
  const uint32_t hi = pack_fp8x4(
      f45.x * inv_scale, f45.y * inv_scale, f67.x * inv_scale, f67.y * inv_scale);
  reinterpret_cast<uint2*>(X_fp8 + out_row_idx * D)[sub_lane] = make_uint2(lo, hi);
}

// Converts K from [B, S_k, H_kv, D] BF16 -> per-head contiguous [B, H_kv, S_k_pad, D] FP8 E4M3
// with a SINGLE per-64-token-tile FP32 scale k_tile_scale[B, H_kv, num_k_tiles].
// Single-pass in registers (0 redundant global reads!):
//   D=128: 16 D_CHUNKS x 16 K_LANES = 256 threads, 4 rows/thread
//   D=64:   8 D_CHUNKS x 32 K_LANES = 256 threads, 2 rows/thread
// Launch: block = 256, grid = (num_k_tiles, H_kv, B).
template <int D>
__global__ void prep_k_tile_fp8_kernel(
    const __nv_bfloat16* __restrict__ K,   // [B, S_k, H_kv, D]
    uint8_t* __restrict__ K_fp8,           // [B, H_kv, S_k_pad, D]
    float* __restrict__ k_tile_scale,      // [B, H_kv, num_k_tiles]
    int S_k, int H_kv, int eff_k, int S_k_pad, int num_k_tiles) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  constexpr int D_CHUNKS        = D / 8;            // 16 for D=128, 8 for D=64
  constexpr int K_LANES         = 256 / D_CHUNKS;   // 16 for D=128, 32 for D=64
  constexpr int ROWS_PER_THREAD = 64 / K_LANES;     // 4 for D=128, 2 for D=64

  const int kt   = static_cast<int>(blockIdx.x);
  const int h_kv = static_cast<int>(blockIdx.y);
  const int b    = static_cast<int>(blockIdx.z);
  const int tid  = static_cast<int>(threadIdx.x);
  const int d_chunk = tid & (D_CHUNKS - 1);
  const int k_lane  = tid / D_CHUNKS;

  const size_t bh = static_cast<size_t>(b) * H_kv + h_kv;
  const __nv_bfloat16* K_base =
      K + (static_cast<size_t>(b) * S_k * H_kv + h_kv) * D + d_chunk * 8;
  const size_t row_stride = static_cast<size_t>(H_kv) * D;

  uint4 raw[ROWS_PER_THREAD];
  float local_amax = 0.0f;
  #pragma unroll
  for (int r = 0; r < ROWS_PER_THREAD; ++r) {
    const int k = kt * 64 + r * K_LANES + k_lane;
    if (k < eff_k) {
      raw[r] = *reinterpret_cast<const uint4*>(K_base + static_cast<size_t>(k) * row_stride);
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].x));
      const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].y));
      const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].z));
      const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].w));
      const float m0 = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
      const float m1 = fmaxf(fmaxf(fabsf(f45.x), fabsf(f45.y)), fmaxf(fabsf(f67.x), fabsf(f67.y)));
      local_amax = fmaxf(local_amax, fmaxf(m0, m1));
    } else {
      raw[r] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
  }
  __shared__ float smem_wmax[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) smem_wmax[wid] = local_amax;
  __syncthreads();

  if (wid == 0) {
    float wm = (lane < 8) ? smem_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    if (lane == 0) smem_wmax[0] = wm;
  }
  __syncthreads();

  const float scale = fmaxf(smem_wmax[0] * (1.0f / 448.0f), 1e-12f);
  const float inv_scale = 1.0f / scale;
  if (tid == 0) {
    k_tile_scale[bh * num_k_tiles + kt] = scale;
  }

  uint8_t* K_out_base = K_fp8 + (bh * S_k_pad) * D + d_chunk * 8;
  #pragma unroll
  for (int r = 0; r < ROWS_PER_THREAD; ++r) {
    const int k = kt * 64 + r * K_LANES + k_lane;
    if (k < eff_k) {
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].x));
      const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].y));
      const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].z));
      const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[r].w));
      const uint32_t lo = pack_fp8x4(
          f01.x * inv_scale, f01.y * inv_scale, f23.x * inv_scale, f23.y * inv_scale);
      const uint32_t hi = pack_fp8x4(
          f45.x * inv_scale, f45.y * inv_scale, f67.x * inv_scale, f67.y * inv_scale);
      *reinterpret_cast<uint2*>(K_out_base + static_cast<size_t>(k) * D) = make_uint2(lo, hi);
    } else {
      *reinterpret_cast<uint2*>(K_out_base + static_cast<size_t>(k) * D) = make_uint2(0u, 0u);
    }
  }
}

// Pass 1 for V: computes per-head-per-channel amax[B, H_kv, D] over k in [0 .. eff_k)
// using vectorized 128-bit BF16 loads (uint4 = 8 channels/thread, 16/32 tokens in parallel).
// Launch: block = 256, grid = (num_chunks, H_kv, B). v_amax must be zero-initialized.
template <int D>
__global__ void prep_v_amax_kernel(
    const __nv_bfloat16* __restrict__ V,  // [B, S_k, H_kv, D]
    float* __restrict__ v_amax,           // [B, H_kv, D]
    int S_k, int H_kv, int eff_k) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  constexpr int D_CHUNKS = D / 8;         // 16 for D=128, 8 for D=64
  constexpr int K_LANES  = 256 / D_CHUNKS; // 16 for D=128, 32 for D=64

  const int chunk = static_cast<int>(blockIdx.x);
  const int num_chunks = static_cast<int>(gridDim.x);
  const int h_kv = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int d_chunk = tid & (D_CHUNKS - 1);
  const int k_lane = tid / D_CHUNKS;

  const int tokens_per_chunk = (eff_k + num_chunks - 1) / num_chunks;
  const int k_start = chunk * tokens_per_chunk;
  const int k_end = min(eff_k, k_start + tokens_per_chunk);

  const __nv_bfloat16* V_base =
      V + (static_cast<size_t>(b) * S_k * H_kv + h_kv) * D + d_chunk * 8;
  const size_t row_stride = static_cast<size_t>(H_kv) * D;

  float lmax[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = k_start + k_lane; k < k_end; k += K_LANES) {
    const uint4 raw = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k) * row_stride);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    lmax[0] = fmaxf(lmax[0], fabsf(f01.x));
    lmax[1] = fmaxf(lmax[1], fabsf(f01.y));
    lmax[2] = fmaxf(lmax[2], fabsf(f23.x));
    lmax[3] = fmaxf(lmax[3], fabsf(f23.y));
    lmax[4] = fmaxf(lmax[4], fabsf(f45.x));
    lmax[5] = fmaxf(lmax[5], fabsf(f45.y));
    lmax[6] = fmaxf(lmax[6], fabsf(f67.x));
    lmax[7] = fmaxf(lmax[7], fabsf(f67.y));
  }

  __shared__ float smem_max[K_LANES][D];
  float* s_row = &smem_max[k_lane][d_chunk * 8];
  *reinterpret_cast<float4*>(s_row + 0) = make_float4(lmax[0], lmax[1], lmax[2], lmax[3]);
  *reinterpret_cast<float4*>(s_row + 4) = make_float4(lmax[4], lmax[5], lmax[6], lmax[7]);
  __syncthreads();

  if (tid < D) {
    float cmax = smem_max[0][tid];
    #pragma unroll
    for (int kl = 1; kl < K_LANES; ++kl) {
      cmax = fmaxf(cmax, smem_max[kl][tid]);
    }
    if (cmax > 0.0f) {
      const size_t out_idx = (static_cast<size_t>(b) * H_kv + h_kv) * D + tid;
      atomicMax(reinterpret_cast<uint32_t*>(v_amax + out_idx), __float_as_uint(cmax));
    }
  }
}

// Pass 2 for V: quantizes V [B, S_k, H_kv, D] BF16 -> pre-transposed FP8 tiles
// V_fp8_T [B, H_kv, num_k_tiles, D, 64] and stores v_scale [B, H_kv, D].
// Vectorized 128-bit BF16 loads (uint4 = 8 channels/thread, 4 consecutive tokens/thread)
// and 128-bit FP8 stores (uint4).
// Launch: block = 16 * (D / 8) (256 for D=128, 128 for D=64), grid = (num_k_tiles, H_kv, B).
template <int D>
__global__ void prep_v_quant_transpose_kernel(
    const __nv_bfloat16* __restrict__ V,   // [B, S_k, H_kv, D]
    const float* __restrict__ v_amax,      // [B, H_kv, D]
    uint8_t* __restrict__ V_fp8_T,         // [B, H_kv, num_k_tiles, D, 64]
    float* __restrict__ v_scale,           // [B, H_kv, D]
    int S_k, int H_kv, int eff_k, int num_k_tiles) {
  static_assert(D == 64 || D == 128, "Only D=64 and D=128 supported");
  constexpr int D_CHUNKS  = D / 8;           // 16 for D=128, 8 for D=64
  constexpr int V_THREADS = 16 * D_CHUNKS;   // 256 for D=128, 128 for D=64

  const int t = static_cast<int>(blockIdx.x);
  const int h_kv = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int d_chunk = tid & (D_CHUNKS - 1);
  const int k_group = tid / D_CHUNKS;  // 0..15 (4 consecutive tokens per group)

  const size_t bh = static_cast<size_t>(b) * H_kv + h_kv;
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

  // Bank-conflict-free write layout: [16 k_groups][D_CHUNKS+1][9 channels] (~9.5 KB for D=128).
  __shared__ uint32_t smem_t[16][D_CHUNKS + 1][9];

  const int k0 = t * 64 + k_group * 4;
  const __nv_bfloat16* V_base =
      V + (static_cast<size_t>(b) * S_k * H_kv + h_kv) * D + d_chunk * 8;
  const size_t row_stride = static_cast<size_t>(H_kv) * D;

  uint4 r0, r1, r2, r3;
  if (k0 + 3 < eff_k) {
    r0 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 0) * row_stride);
    r1 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 1) * row_stride);
    r2 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 2) * row_stride);
    r3 = *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 3) * row_stride);
  } else {
    r0 = (k0 + 0 < eff_k) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 0) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r1 = (k0 + 1 < eff_k) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 1) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r2 = (k0 + 2 < eff_k) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 2) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
    r3 = (k0 + 3 < eff_k) ? *reinterpret_cast<const uint4*>(V_base + static_cast<size_t>(k0 + 3) * row_stride) : make_uint4(0u, 0u, 0u, 0u);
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

  // Coalesced 16-byte stores: 4*D chunks total -> exactly 2 uint4 stores per thread.
  uint4* V_out = reinterpret_cast<uint4*>(
      V_fp8_T + (bh * num_k_tiles + t) * (static_cast<size_t>(D) * 64));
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

// Zeros O[b, eff_q..S_q-1, :, :] for arbitrary B >= 1.
template <int = 0>
__global__ void zero_tail_bf16_kernel(
    __nv_bfloat16* __restrict__ O, int B, int S_q, int eff_q, int row_elems) {
  const int tail_rows = S_q - eff_q;
  const size_t total_vec = static_cast<size_t>(B) * tail_rows * (row_elems / 8);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;

  const size_t vec_per_row = static_cast<size_t>(row_elems / 8);
  const size_t row_linear = idx / vec_per_row;
  const size_t vec_col = idx - row_linear * vec_per_row;
  const int b = static_cast<int>(row_linear / tail_rows);
  const int r = eff_q + static_cast<int>(row_linear % tail_rows);

  uint4* dst = reinterpret_cast<uint4*>(
      O + (static_cast<size_t>(b) * S_q + r) * row_elems);
  dst[vec_col] = make_uint4(0u, 0u, 0u, 0u);
}

template <int = 0>
__global__ void set_min_scale_attn_kernel(float* out_scale) {
  *out_scale = 1e-12f;
}

template <int D>
inline void launch_prep_qkv_fp8(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    uint8_t* Q_fp8, float* q_scale,
    uint8_t* K_fp8, float* k_tile_scale,
    uint8_t* V_fp8_T, float* v_amax, float* v_scale,
    int B, int S_q, int S_k, int H_q, int H_kv,
    int eff_q, int eff_k, int S_q_pad, int S_k_pad,
    cudaStream_t stream) {
  constexpr int QK_ROWS_PER_CTA = (D == 128) ? 8 : 16;
  const int num_k_tiles = S_k_pad / 64;
  // 1. Q -> FP8 + per-row scale
  {
    const dim3 grid((S_q_pad + QK_ROWS_PER_CTA - 1) / QK_ROWS_PER_CTA, H_q, B);
    prep_qk_fp8_kernel<D><<<grid, 128, 0, stream>>>(Q, Q_fp8, q_scale, S_q, H_q, eff_q, S_q_pad);
  }
  // 2. K -> FP8 + per-64-token-tile scale (single-pass in registers)
  {
    const dim3 grid(num_k_tiles, H_kv, B);
    prep_k_tile_fp8_kernel<D><<<grid, 256, 0, stream>>>(
        K, K_fp8, k_tile_scale, S_k, H_kv, eff_k, S_k_pad, num_k_tiles);
  }
  // 3. V -> per-head-per-channel amax -> pre-transposed FP8 tiles [B, H_kv, num_k_tiles, D, 64]
  H3CUDA_CUDA_CHECK(cudaMemsetAsync(
      v_amax, 0, static_cast<size_t>(B) * H_kv * D * sizeof(float), stream));
  {
    const int num_chunks = std::max(1, std::min((eff_k + 255) / 256, 64));
    const dim3 grid(num_chunks, H_kv, B);
    prep_v_amax_kernel<D><<<grid, 256, 0, stream>>>(V, v_amax, S_k, H_kv, eff_k);
  }
  {
    constexpr int V_THREADS = 16 * (D / 8);
    const dim3 grid(num_k_tiles, H_kv, B);
    prep_v_quant_transpose_kernel<D><<<grid, V_THREADS, 0, stream>>>(
        V, v_amax, V_fp8_T, v_scale, S_k, H_kv, eff_k, num_k_tiles);
  }
}

inline void launch_zero_tail_bf16(
    __nv_bfloat16* O, int B, int S_q, int eff_q, int H_q, int D, cudaStream_t stream) {
  if (eff_q >= S_q) return;
  if (B == 1) {
    const size_t tail_bytes = static_cast<size_t>(S_q - eff_q) * H_q * D * sizeof(__nv_bfloat16);
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(
        O + static_cast<size_t>(eff_q) * H_q * D, 0, tail_bytes, stream));
  } else {
    const int row_elems = H_q * D;
    const size_t total_vec = static_cast<size_t>(B) * (S_q - eff_q) * (row_elems / 8);
    const int threads = 256;
    const int blocks = static_cast<int>((total_vec + threads - 1) / threads);
    zero_tail_bf16_kernel<><<<blocks, threads, 0, stream>>>(O, B, S_q, eff_q, row_elems);
  }
}

}  // namespace attn_detail
}  // namespace h3cuda
