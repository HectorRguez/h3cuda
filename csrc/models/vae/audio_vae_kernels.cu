#include "core/cuda_utils.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace h3cuda {
namespace audio_vae_kernels {

namespace {

__global__ void transpose_cl_to_lc_f32_kernel(const float* __restrict__ src_cl, float* __restrict__ dst_lc, int C,
                                              int L) {
  int64_t total = static_cast<int64_t>(C) * L;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int t = static_cast<int>(idx % L);
  int c = static_cast<int>(idx / L);
  dst_lc[static_cast<int64_t>(t) * C + c] = src_cl[idx];
}

__global__ void transpose_lc_to_cl_slice_f32_kernel(const float* __restrict__ src_lc, float* __restrict__ dst_cl,
                                                    int t_start, int t_count, int L_total, int C) {
  int64_t total = static_cast<int64_t>(t_count) * C;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int c = static_cast<int>(idx % C);
  int lt = static_cast<int>(idx / C);
  dst_cl[static_cast<int64_t>(c) * L_total + (t_start + lt)] = src_lc[idx];
}

// Builds col [t_count, C_in * K] from x_cl [C_in, L_in] with zero padding.
__global__ void im2col_1d_cl_f32_kernel(const float* __restrict__ x_cl, float* __restrict__ col, int C_in, int L_in,
                                        int t_start, int t_count, int K, int stride, int pad, int dilation) {
  int col_w = C_in * K;
  int64_t total = static_cast<int64_t>(t_count) * col_w;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int ck = static_cast<int>(idx % col_w);
  int lt = static_cast<int>(idx / col_w);
  int t_out = t_start + lt;

  int k = ck % K;
  int ic = ck / K;
  int t_in = t_out * stride + k * dilation - pad;
  float v = (t_in >= 0 && t_in < L_in) ? x_cl[static_cast<int64_t>(ic) * L_in + t_in] : 0.0f;
  col[idx] = v;
}

// Gather-based col2im for ConvTranspose1d (zero atomics, coalesced writes).
// col_chunk has shape [t_in_count, out_c * K], covering input indices [t_in_start .. t_in_start + t_in_count).
// Writes out_cl[:, t_out_start .. t_out_start + t_out_count).
__global__ void col2im_1d_cl_slice_f32_kernel(const float* __restrict__ col_chunk, const float* __restrict__ bias,
                                              float* __restrict__ out_cl, int out_c, int t_in_start, int t_in_count,
                                              int L_in, int t_out_start, int t_out_count, int L_out, int K, int stride,
                                              int pad) {
  int64_t total = static_cast<int64_t>(out_c) * t_out_count;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int lt_out = static_cast<int>(idx % t_out_count);
  int oc = static_cast<int>(idx / t_out_count);
  int t_out = t_out_start + lt_out;

  float acc = (bias != nullptr) ? bias[oc] : 0.0f;
  int p = t_out + pad;
  int k0 = p % stride;
  if (k0 < 0) k0 += stride;
  int row_stride = out_c * K;

  for (int k = k0; k < K; k += stride) {
    int num = p - k;
    int t_in = num / stride;
    if (t_in >= 0 && t_in < L_in) {
      int rel = t_in - t_in_start;
      if (rel >= 0 && rel < t_in_count) {
        acc += col_chunk[static_cast<int64_t>(rel) * row_stride + oc * K + k];
      }
    }
  }
  out_cl[static_cast<int64_t>(oc) * L_out + t_out] = acc;
}

// Fused alias-free UpSample1d (ratio=2, kernel=12, replicate pad=5, crop [15:-15]) + SnakeBeta(logscale=true).
// Input x_cl: [C, L], Output y_cl: [C, 2*L].
// Uses double precision inside sin() to stay accurate under --use_fast_math.
__global__ void upsample1d_snakebeta_f32_kernel(const float* __restrict__ x_cl, const float* __restrict__ filter12,
                                                const float* __restrict__ alpha_exp,
                                                const float* __restrict__ inv_beta_exp_eps, float* __restrict__ y_cl,
                                                int C, int L) {
  int L2 = L * 2;
  int64_t total = static_cast<int64_t>(C) * L2;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int t_out = static_cast<int>(idx % L2);
  int c = static_cast<int>(idx / L2);

  // u = t_out + pad_left (15). Only taps k with same parity as u contribute (6 taps).
  int u = t_out + 15;
  int k0 = u & 1;
  const float* x_row = x_cl + static_cast<int64_t>(c) * L;

  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    int k = k0 + (j << 1);
    int idx_pad = (u - k) >> 1;
    int idx_src = idx_pad - 5;
    if (idx_src < 0) idx_src = 0;
    if (idx_src >= L) idx_src = L - 1;
    acc += x_row[idx_src] * filter12[k];
  }
  float val = 2.0f * acc;

  double a = static_cast<double>(alpha_exp[c]);
  double s = sin(a * static_cast<double>(val));
  float out_val = val + inv_beta_exp_eps[c] * static_cast<float>(s * s);
  y_cl[idx] = out_val;
}

// Alias-free DownSample1d (ratio=2, kernel=12, replicate pad_left=5, pad_right=6, stride=2).
// Input x_cl: [C, 2*L_out], Output out_cl: [C, L_out].
__global__ void downsample1d_2x_f32_kernel(const float* __restrict__ x_cl, const float* __restrict__ filter12,
                                           float* __restrict__ out_cl, int C, int L_out) {
  int L_in = L_out * 2;
  int64_t total = static_cast<int64_t>(C) * L_out;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int t_out = static_cast<int>(idx % L_out);
  int c = static_cast<int>(idx / L_out);
  const float* x_row = x_cl + static_cast<int64_t>(c) * L_in;

  int base = 2 * t_out - 5;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    int s = base + k;
    if (s < 0) s = 0;
    if (s >= L_in) s = L_in - 1;
    acc += x_row[s] * filter12[k];
  }
  out_cl[idx] = acc;
}

// DAC Encoder Snake1d (linear alpha): x + sin(alpha * x)^2 / (alpha + 1e-9).
__global__ void snake1d_f32_kernel(const float* __restrict__ x_cl, const float* __restrict__ alpha,
                                   float* __restrict__ out_cl, int C, int L) {
  int64_t total = static_cast<int64_t>(C) * L;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int c = static_cast<int>(idx / L);
  float x = x_cl[idx];
  float a = alpha[c];
  double s = sin(static_cast<double>(a) * static_cast<double>(x));
  out_cl[idx] = x + static_cast<float>(s * s) / (a + 1e-9f);
}

__global__ void add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  dst[idx] += src[idx];
}

__global__ void scale_f32_kernel(float* __restrict__ dst, float s, int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  dst[idx] *= s;
}

__global__ void clamp_f32_kernel(float* __restrict__ dst, float lo, float hi, int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float v = dst[idx];
  dst[idx] = fminf(fmaxf(v, lo), hi);
}

// FP32 Causal SDPA for AudioVAE AttnProjection (num_heads=8, head_dim=256).
// qkv layout: [T, 3, num_heads, head_dim], attn_out layout: [T, num_heads, head_dim].
// Launched with grid=(T, num_heads), block=head_dim (256).
__global__ void causal_sdpa_f32_kernel(const float* __restrict__ qkv, float* __restrict__ attn_out, int T,
                                       int num_heads, int head_dim) {
  int t_q = blockIdx.x;
  int h = blockIdx.y;
  int d = threadIdx.x;
  if (t_q >= T || h >= num_heads || d >= head_dim) return;

  int inner = num_heads * head_dim;
  int qkv_stride = 3 * inner;
  float scale = rsqrtf(static_cast<float>(head_dim));

  float q_val = qkv[static_cast<int64_t>(t_q) * qkv_stride + h * head_dim + d];

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc = 0.0f;

  __shared__ float s_warp[32];
  __shared__ float s_dot;
  unsigned mask = 0xffffffffu;
  int lane = d & 31;
  int warp = d >> 5;
  int num_warps = (blockDim.x + 31) >> 5;

  for (int t_k = 0; t_k <= t_q; ++t_k) {
    const float* k_ptr = qkv + static_cast<int64_t>(t_k) * qkv_stride + inner + h * head_dim;
    const float* v_ptr = qkv + static_cast<int64_t>(t_k) * qkv_stride + 2 * inner + h * head_dim;

    float prod = q_val * k_ptr[d];
    for (int offset = 16; offset > 0; offset >>= 1) {
      prod += __shfl_down_sync(mask, prod, offset);
    }
    if (lane == 0) s_warp[warp] = prod;
    __syncthreads();

    if (warp == 0) {
      float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(mask, v, offset);
      }
      if (lane == 0) s_dot = v * scale;
    }
    __syncthreads();

    float score = s_dot;
    float m_new = fmaxf(m_max, score);
    float alpha = expf(m_max - m_new);
    float p = expf(score - m_new);
    l_sum = l_sum * alpha + p;
    acc = acc * alpha + p * v_ptr[d];
    m_max = m_new;
  }

  attn_out[(static_cast<int64_t>(t_q) * num_heads + h) * head_dim + d] = acc / l_sum;
}

// Mean over num_heads followed by adaptive_avg_pool1d(head_dim -> out_dim).
__global__ void mean_heads_adaptive_pool_f32_kernel(const float* __restrict__ attn_out, float* __restrict__ pooled,
                                                    int T, int num_heads, int head_dim, int out_dim) {
  int total = T * out_dim;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int o = idx % out_dim;
  int t = idx / out_dim;

  int d_start = (o * head_dim) / out_dim;
  int d_end = ((o + 1) * head_dim + out_dim - 1) / out_dim;
  int d_cnt = d_end - d_start;

  float sum = 0.0f;
  for (int h = 0; h < num_heads; ++h) {
    const float* row = attn_out + (static_cast<int64_t>(t) * num_heads + h) * head_dim;
    for (int d = d_start; d < d_end; ++d) {
      sum += row[d];
    }
  }
  pooled[idx] = sum / static_cast<float>(num_heads * d_cnt);
}

// Exact PyTorch nn.GELU(approximate="tanh")(gate) * up.
__global__ void geglu_tanh_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      float* __restrict__ out, int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  float x = gate[idx];
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  float gelu = 0.5f * x * (1.0f + tanhf(inner));
  out[idx] = gelu * up[idx];
}

}  // namespace

void transpose_cl_to_lc_f32(const float* src_cl, float* dst_lc, int C, int L, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(C) * L;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  transpose_cl_to_lc_f32_kernel<<<blocks, threads, 0, stream>>>(src_cl, dst_lc, C, L);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void transpose_lc_to_cl_slice_f32(const float* src_lc, float* dst_cl, int t_start, int t_count, int L_total, int C,
                                  cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(t_count) * C;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  transpose_lc_to_cl_slice_f32_kernel<<<blocks, threads, 0, stream>>>(src_lc, dst_cl, t_start, t_count, L_total, C);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void im2col_1d_cl_f32(const float* x_cl, float* col, int C_in, int L_in, int t_start, int t_count, int K, int stride,
                      int pad, int dilation, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(t_count) * C_in * K;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  im2col_1d_cl_f32_kernel<<<blocks, threads, 0, stream>>>(x_cl, col, C_in, L_in, t_start, t_count, K, stride, pad,
                                                          dilation);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void col2im_1d_cl_slice_f32(const float* col_chunk, const float* bias, float* out_cl, int out_c, int t_in_start,
                            int t_in_count, int L_in, int t_out_start, int t_out_count, int L_out, int K, int stride,
                            int pad, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(out_c) * t_out_count;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  col2im_1d_cl_slice_f32_kernel<<<blocks, threads, 0, stream>>>(col_chunk, bias, out_cl, out_c, t_in_start, t_in_count,
                                                                L_in, t_out_start, t_out_count, L_out, K, stride, pad);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void upsample1d_snakebeta_f32(const float* x_cl, const float* filter12, const float* alpha_exp,
                              const float* inv_beta_exp_eps, float* y_cl, int C, int L, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(C) * (L * 2);
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  upsample1d_snakebeta_f32_kernel<<<blocks, threads, 0, stream>>>(x_cl, filter12, alpha_exp, inv_beta_exp_eps, y_cl, C,
                                                                  L);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void downsample1d_2x_f32(const float* x_cl, const float* filter12, float* out_cl, int C, int L_out,
                         cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(C) * L_out;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  downsample1d_2x_f32_kernel<<<blocks, threads, 0, stream>>>(x_cl, filter12, out_cl, C, L_out);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void snake1d_f32(const float* x_cl, const float* alpha, float* out_cl, int C, int L, cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(C) * L;
  int threads = 256;
  int blocks = static_cast<int>((total + threads - 1) / threads);
  snake1d_f32_kernel<<<blocks, threads, 0, stream>>>(x_cl, alpha, out_cl, C, L);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void add_inplace_f32(float* dst, const float* src, int64_t numel, cudaStream_t stream) {
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  add_inplace_f32_kernel<<<blocks, threads, 0, stream>>>(dst, src, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void scale_f32(float* dst, float s, int64_t numel, cudaStream_t stream) {
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  scale_f32_kernel<<<blocks, threads, 0, stream>>>(dst, s, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void clamp_f32(float* dst, float lo, float hi, int64_t numel, cudaStream_t stream) {
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  clamp_f32_kernel<<<blocks, threads, 0, stream>>>(dst, lo, hi, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void causal_sdpa_f32(const float* qkv, float* attn_out, int T, int num_heads, int head_dim, cudaStream_t stream) {
  dim3 grid(T, num_heads);
  causal_sdpa_f32_kernel<<<grid, head_dim, 0, stream>>>(qkv, attn_out, T, num_heads, head_dim);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void mean_heads_adaptive_pool_f32(const float* attn_out, float* pooled, int T, int num_heads, int head_dim, int out_dim,
                                  cudaStream_t stream) {
  int total = T * out_dim;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
  mean_heads_adaptive_pool_f32_kernel<<<blocks, threads, 0, stream>>>(attn_out, pooled, T, num_heads, head_dim,
                                                                      out_dim);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

void geglu_tanh_f32(const float* gate, const float* up, float* out, int64_t numel, cudaStream_t stream) {
  int threads = 256;
  int blocks = static_cast<int>((numel + threads - 1) / threads);
  geglu_tanh_f32_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, numel);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace audio_vae_kernels
}  // namespace h3cuda
