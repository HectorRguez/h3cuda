#include "models/qwen3vl/qwen3vl.h"

#include "attn/attn.h"
#include "core/ops.h"
#include "core/safetensors.h"
#include "models/qwen3vl/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3cuda {

namespace qwen3vl_kernels {
void embed_lookup_bf16(const __nv_bfloat16* table, const int32_t* token_ids, __nv_bfloat16* out, int seq_len,
                       int hidden_size, cudaStream_t stream);
void scatter_add_rows_bf16(const __nv_bfloat16* src, const int32_t* dst_indices, __nv_bfloat16* dst, int num_rows,
                           int D, cudaStream_t stream);
void qwen3_qk_norm_mrope_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* q_norm_w,
                              const __nv_bfloat16* k_norm_w, const float* cos_table, const float* sin_table,
                              int seq_len, int H_q, int H_kv, float eps, cudaStream_t stream);
void swiglu_split_to_fp8(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_fp8_e4m3* out_fp8, float* out_scale,
                         int64_t numel, cudaStream_t stream);
void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out_bf16, int64_t numel,
                       cudaStream_t stream);
void layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, __nv_bfloat16* out,
                    int M, int D, float eps, cudaStream_t stream);
void vision_qkv_split_rope_bf16(const __nv_bfloat16* qkv, const float* cos_table, const float* sin_table,
                                __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, int S, int H, int D,
                                cudaStream_t stream);
void vision_attn_bf16(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O, int S,
                      int H, int D, cudaStream_t stream);
void gelu_tanh_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);
void gelu_exact_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);
}  // namespace qwen3vl_kernels

namespace {

constexpr int kLmHidden = 5120;
constexpr int kLmNumLayers = 50;
constexpr int kLmHeadsQ = 64;
constexpr int kLmHeadsKV = 8;
constexpr int kLmHeadDim = 128;
constexpr int kLmIntermediate = 25600;
constexpr float kLmRmsEps = 1e-6f;
constexpr double kLmRopeTheta = 5000000.0;

constexpr int kVisHidden = 1152;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 72;
constexpr int kVisIntermediate = 4304;
constexpr int kVisDepth = 27;
constexpr int kVisPatchSize = 16;
constexpr int kVisTemporalPatch = 2;
constexpr int kVisMergeSize = 2;
constexpr int kVisMergedDim = kVisHidden * kVisMergeSize * kVisMergeSize;  // 4608
constexpr float kVisNormEps = 1e-6f;
constexpr double kVisRopeTheta = 10000.0;
constexpr int kDeepstackBlockIdx[3] = {8, 16, 24};

inline __nv_bfloat16 f32_to_bf16_host(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  uint16_t raw = static_cast<uint16_t>((bits + rounding_bias) >> 16);
  __nv_bfloat16 out;
  std::memcpy(static_cast<void*>(&out), &raw, sizeof(out));
  return out;
}

struct LinearWeight {
  DeviceBuffer weight;
  DeviceBuffer scale;  // [1] FP32 device scale when is_fp8 == true
  DeviceBuffer bias;   // Optional [N] BF16
  bool is_fp8 = false;
  int N = 0;
  int K = 0;

  bool loaded() const noexcept { return static_cast<bool>(weight); }
};

struct LmLayer {
  DeviceBuffer input_layernorm;           // [5120] BF16
  DeviceBuffer post_attention_layernorm;  // [5120] BF16
  DeviceBuffer q_norm;                    // [128] BF16
  DeviceBuffer k_norm;                    // [128] BF16
  LinearWeight q_proj;                    // [8192, 5120]
  LinearWeight k_proj;                    // [1024, 5120]
  LinearWeight v_proj;                    // [1024, 5120]
  LinearWeight o_proj;                    // [5120, 8192]
  LinearWeight gate_proj;                 // [25600, 5120]
  LinearWeight up_proj;                   // [25600, 5120]
  LinearWeight gate_up_proj;              // Optional fused [51200, 5120]
  LinearWeight down_proj;                 // [5120, 25600]
};

struct VisionBlock {
  DeviceBuffer norm1_w;
  DeviceBuffer norm1_b;
  DeviceBuffer norm2_w;
  DeviceBuffer norm2_b;
  LinearWeight qkv;
  LinearWeight proj;
  LinearWeight fc1;
  LinearWeight fc2;
};

struct VisionMerger {
  DeviceBuffer norm_w;
  DeviceBuffer norm_b;
  LinearWeight fc1;
  LinearWeight fc2;
  bool postshuffle_norm = false;  // true if norm dim == 4608, false if norm dim == 1152
};

struct VisionTower {
  bool loaded = false;
  LinearWeight patch_embed;           // [1152, 1536] + bias [1152]
  std::vector<float> pos_embed_host;  // [num_pos, 1152] FP32 on host for fast bilinear interp
  int pos_grid_size = 48;             // sqrt(2304) = 48
  std::vector<VisionBlock> blocks;    // 27 blocks
  VisionMerger merger;
  VisionMerger deepstack[3];
  bool has_deepstack = false;
};

std::string find_key(const SafeTensorsReader& r, const std::vector<std::string>& candidates) {
  for (const auto& k : candidates) {
    if (r.has(k)) return k;
  }
  return {};
}

DeviceBuffer load_bf16_tensor(const SafeTensorsReader& r, const std::string& key, cudaStream_t stream) {
  const TensorMeta& m = r.meta(key);
  DeviceBuffer buf;
  if (m.dtype == DType::BF16) {
    buf.alloc(m.nbytes);
    r.load_to_device(key, buf.data(), stream);
  } else {
    auto f32 = r.load_f32(key);
    std::vector<__nv_bfloat16> bf16(f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) bf16[i] = f32_to_bf16_host(f32[i]);
    buf.copy_from_host(bf16.data(), bf16.size() * sizeof(__nv_bfloat16), stream);
  }
  return buf;
}

LinearWeight load_linear(const SafeTensorsReader& r, const std::vector<std::string>& base_candidates,
                         cudaStream_t stream, bool required = true) {
  LinearWeight lw;
  std::string base;
  for (const auto& cand : base_candidates) {
    if (r.has(cand + ".weight")) {
      base = cand;
      break;
    }
  }
  if (base.empty()) {
    if (required) {
      throw std::runtime_error("Missing required Qwen3-VL linear weight: " + base_candidates.front() + ".weight");
    }
    return lw;
  }

  const std::string wkey = base + ".weight";
  const TensorMeta& wm = r.meta(wkey);
  if (wm.shape.size() < 2) {
    throw std::runtime_error("Unexpected weight rank for " + wkey);
  }
  lw.N = static_cast<int>(wm.shape[0]);
  int64_t k_prod = 1;
  for (std::size_t i = 1; i < wm.shape.size(); ++i) k_prod *= wm.shape[i];
  lw.K = static_cast<int>(k_prod);

  if (wm.dtype == DType::FP8_E4M3) {
    lw.is_fp8 = true;
    lw.weight.alloc(wm.nbytes);
    r.load_to_device(wkey, lw.weight.data(), stream);

    std::string skey = find_key(r, {base + ".weight_scale", base + ".scale", base + ".weight.scale",
                                    base + ".weight_scale_inv", base + ".scale_inv"});
    float scale_val = 1.0f;
    if (!skey.empty()) {
      auto sv = r.load_f32(skey);
      if (!sv.empty()) scale_val = sv[0];
    }
    lw.scale.copy_from_host(&scale_val, sizeof(float), stream);
  } else {
    lw.is_fp8 = false;
    lw.weight = load_bf16_tensor(r, wkey, stream);
  }

  const std::string bkey = base + ".bias";
  if (r.has(bkey)) {
    lw.bias = load_bf16_tensor(r, bkey, stream);
  }
  return lw;
}

void run_linear(const LinearWeight& w, const __nv_bfloat16* x_bf16, const __nv_fp8_e4m3* x_fp8, const float* x_scale,
                __nv_bfloat16* out, int M, BlasEngine& blas, cudaStream_t stream) {
  const __nv_bfloat16* bias_ptr = w.bias ? w.bias.data<__nv_bfloat16>() : nullptr;
  if (w.is_fp8) {
    blas.gemm_fp8_tn(M, w.N, w.K, x_fp8, x_scale, w.weight.data<__nv_fp8_e4m3>(), w.scale.data<float>(), out, bias_ptr,
                     stream);
  } else {
    blas.gemm_bf16_tn(M, w.N, w.K, x_bf16, w.weight.data<__nv_bfloat16>(), out, bias_ptr, stream);
  }
}

void run_linear_auto(const LinearWeight& w, const __nv_bfloat16* x_bf16, __nv_bfloat16* out, int M, BlasEngine& blas,
                     Arena& arena, cudaStream_t stream) {
  if (!w.is_fp8) {
    const __nv_bfloat16* bias_ptr = w.bias ? w.bias.data<__nv_bfloat16>() : nullptr;
    blas.gemm_bf16_tn(M, w.N, w.K, x_bf16, w.weight.data<__nv_bfloat16>(), out, bias_ptr, stream);
    return;
  }
  Arena::Scope sc(arena);
  auto* x_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(M) * w.K);
  auto* x_scale = arena.alloc<float>(1);
  quantize_bf16_to_fp8_tensor(x_bf16, x_fp8, x_scale, static_cast<int64_t>(M) * w.K, stream);
  run_linear(w, x_bf16, x_fp8, x_scale, out, M, blas, stream);
}

// Qwen3-VL smart resize dimensions (multiples of factor=32, preserving aspect ratio).
std::pair<int, int> qwen3vl_smart_resize_dims(int h, int w, int factor = 32, int64_t min_pixels = 65536,
                                              int64_t max_pixels = 1048576) {
  int h_bar = std::max(factor, static_cast<int>(std::llround(double(h) / factor)) * factor);
  int w_bar = std::max(factor, static_cast<int>(std::llround(double(w) / factor)) * factor);
  if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
    double beta = std::sqrt(double(h) * double(w) / double(max_pixels));
    h_bar = std::max(factor, static_cast<int>(std::floor(double(h) / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(double(w) / beta / factor)) * factor);
  } else if (static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
    double beta = std::sqrt(double(min_pixels) / (double(h) * double(w)));
    h_bar = std::max(factor, static_cast<int>(std::ceil(double(h) * beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::ceil(double(w) * beta / factor)) * factor);
  }
  return {h_bar, w_bar};
}

// Pillow-matching Catmull-Rom bicubic kernel (a = -0.5) for Qwen3-VL image processor resizing.
inline double bicubic_weight(double x) noexcept {
  x = std::fabs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0;
  return 0.0;
}

std::vector<uint8_t> resize_bicubic_rgb(const uint8_t* src, int in_w, int in_h, int out_w, int out_h) {
  if (in_w == out_w && in_h == out_h) {
    return std::vector<uint8_t>(src, src + static_cast<std::size_t>(in_w) * in_h * 3);
  }
  auto resample_1d = [](const uint8_t* in, int in_len, int out_len, int other_len, bool horizontal) {
    std::vector<uint8_t> dst(static_cast<std::size_t>(out_len) * other_len * 3);
    const double scale = double(in_len) / double(out_len);
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;

    std::vector<int> bounds_min(out_len), bounds_max(out_len);
    std::vector<std::vector<double>> weights(out_len);
    for (int o = 0; o < out_len; ++o) {
      double center = (o + 0.5) * scale;
      int xmin = std::max(0, static_cast<int>(std::floor(center - support + 0.5)));
      int xmax = std::min(in_len, static_cast<int>(std::ceil(center + support + 0.5)));
      bounds_min[o] = xmin;
      bounds_max[o] = xmax;
      weights[o].resize(xmax - xmin);
      double wsum = 0.0;
      for (int x = xmin; x < xmax; ++x) {
        double w = bicubic_weight((x + 0.5 - center) / filter_scale);
        weights[o][x - xmin] = w;
        wsum += w;
      }
      if (wsum != 0.0) {
        for (double& w : weights[o]) w /= wsum;
      }
    }

    if (horizontal) {
      for (int y = 0; y < other_len; ++y) {
        const uint8_t* row_in = in + static_cast<std::size_t>(y) * in_len * 3;
        uint8_t* row_out = dst.data() + static_cast<std::size_t>(y) * out_len * 3;
        for (int ox = 0; ox < out_len; ++ox) {
          double acc[3] = {0.0, 0.0, 0.0};
          const int xmin = bounds_min[ox];
          const int xmax = bounds_max[ox];
          const auto& ws = weights[ox];
          for (int ix = xmin; ix < xmax; ++ix) {
            double w = ws[ix - xmin];
            acc[0] += row_in[ix * 3 + 0] * w;
            acc[1] += row_in[ix * 3 + 1] * w;
            acc[2] += row_in[ix * 3 + 2] * w;
          }
          for (int c = 0; c < 3; ++c) {
            row_out[ox * 3 + c] = static_cast<uint8_t>(std::clamp(std::llround(acc[c]), 0LL, 255LL));
          }
        }
      }
    } else {
      for (int oy = 0; oy < out_len; ++oy) {
        uint8_t* row_out = dst.data() + static_cast<std::size_t>(oy) * other_len * 3;
        const int ymin = bounds_min[oy];
        const int ymax = bounds_max[oy];
        const auto& ws = weights[oy];
        for (int x = 0; x < other_len; ++x) {
          double acc[3] = {0.0, 0.0, 0.0};
          for (int iy = ymin; iy < ymax; ++iy) {
            double w = ws[iy - ymin];
            const uint8_t* px = in + (static_cast<std::size_t>(iy) * other_len + x) * 3;
            acc[0] += px[0] * w;
            acc[1] += px[1] * w;
            acc[2] += px[2] * w;
          }
          for (int c = 0; c < 3; ++c) {
            row_out[x * 3 + c] = static_cast<uint8_t>(std::clamp(std::llround(acc[c]), 0LL, 255LL));
          }
        }
      }
    }
    return dst;
  };

  auto tmp = resample_1d(src, in_w, out_w, in_h, true);
  return resample_1d(tmp.data(), in_h, out_h, out_w, false);
}

void run_vision_merger(const VisionMerger& m, const __nv_bfloat16* x_patches, __nv_bfloat16* out_5120, int num_patches,
                       BlasEngine& blas, Arena& arena, cudaStream_t stream) {
  Arena::Scope sc(arena);
  const int num_merged = num_patches / (kVisMergeSize * kVisMergeSize);
  auto* buf_4608 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_merged) * kVisMergedDim);
  auto* fc1_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_merged) * kVisMergedDim);

  const __nv_bfloat16* nw = m.norm_w ? m.norm_w.data<__nv_bfloat16>() : nullptr;
  const __nv_bfloat16* nb = m.norm_b ? m.norm_b.data<__nv_bfloat16>() : nullptr;

  if (m.postshuffle_norm) {
    // Patches are already in 2x2 merge-grouped order -> [num_merged, 4608] directly!
    qwen3vl_kernels::layernorm_bf16(x_patches, nw, nb, buf_4608, num_merged, kVisMergedDim, kVisNormEps, stream);
  } else {
    // Pre-shuffle LayerNorm over [num_patches, 1152], then view as [num_merged, 4608]
    qwen3vl_kernels::layernorm_bf16(x_patches, nw, nb, buf_4608, num_patches, kVisHidden, kVisNormEps, stream);
  }

  run_linear_auto(m.fc1, buf_4608, fc1_out, num_merged, blas, arena, stream);
  qwen3vl_kernels::gelu_exact_bf16(fc1_out, static_cast<int64_t>(num_merged) * kVisMergedDim, stream);
  run_linear_auto(m.fc2, fc1_out, out_5120, num_merged, blas, arena, stream);
}

struct EncodedVisionImage {
  DeviceBuffer main_embeds;        // [num_merged, 5120] BF16
  DeviceBuffer deepstack[3];       // [num_merged, 5120] BF16 each (if has_deepstack)
  int llm_grid_h = 0;
  int llm_grid_w = 0;
  int num_merged = 0;
};

EncodedVisionImage encode_single_image_vit(const VisionTower& vis, const RefImageRGB& img, BlasEngine& blas,
                                           Arena& arena, cudaStream_t stream) {
  if (!vis.loaded) {
    throw std::runtime_error("Qwen3-VL vision tower weights were not present in checkpoint, cannot encode ref images");
  }
  auto [rh, rw] = qwen3vl_smart_resize_dims(img.height, img.width);
  auto resized = resize_bicubic_rgb(img.rgb.data(), img.width, img.height, rw, rh);

  const int grid_h = rh / kVisPatchSize;
  const int grid_w = rw / kVisPatchSize;
  const int llm_h = grid_h / kVisMergeSize;
  const int llm_w = grid_w / kVisMergeSize;
  const int num_patches = grid_h * grid_w;
  const int num_merged = llm_h * llm_w;
  const int patch_dim = 3 * kVisTemporalPatch * kVisPatchSize * kVisPatchSize;  // 1536

  // 1. Pack patches in 2x2 merge-grouped order: [bh, bw, mh, mw] -> [c, t(0..1 dup), dy, dx]
  std::vector<__nv_bfloat16> patches_host(static_cast<std::size_t>(num_patches) * patch_dim);
  std::vector<__nv_bfloat16> pos_emb_host(static_cast<std::size_t>(num_patches) * kVisHidden);
  constexpr int kVisHalfDim = kVisHeadDim / 2;  // 36
  constexpr int kVisFreqDim = kVisHalfDim / 2;  // 18
  double inv_freq[kVisFreqDim];
  for (int k = 0; k < kVisFreqDim; ++k) {
    inv_freq[k] = 1.0 / std::pow(kVisRopeTheta, (2.0 * k) / double(kVisHalfDim));
  }
  std::vector<float> cos_host(static_cast<std::size_t>(num_patches) * kVisHalfDim);
  std::vector<float> sin_host(static_cast<std::size_t>(num_patches) * kVisHalfDim);

  const int g_pos = vis.pos_grid_size;
  std::vector<double> h_lin(grid_h), w_lin(grid_w);
  for (int i = 0; i < grid_h; ++i) {
    h_lin[i] = (grid_h > 1) ? (double(i) * double(g_pos - 1) / double(grid_h - 1)) : 0.0;
  }
  for (int i = 0; i < grid_w; ++i) {
    w_lin[i] = (grid_w > 1) ? (double(i) * double(g_pos - 1) / double(grid_w - 1)) : 0.0;
  }

  int p_idx = 0;
  for (int bh = 0; bh < llm_h; ++bh) {
    for (int bw = 0; bw < llm_w; ++bw) {
      for (int mh = 0; mh < kVisMergeSize; ++mh) {
        for (int mw = 0; mw < kVisMergeSize; ++mw) {
          const int ph = bh * kVisMergeSize + mh;
          const int pw = bw * kVisMergeSize + mw;

          // Patch pixels: Conv3d weight layout is [out_c, C=3, T=2, kH=16, kW=16]
          __nv_bfloat16* dst_p = patches_host.data() + static_cast<std::size_t>(p_idx) * patch_dim;
          for (int c = 0; c < 3; ++c) {
            for (int dy = 0; dy < kVisPatchSize; ++dy) {
              const int y = ph * kVisPatchSize + dy;
              for (int dx = 0; dx < kVisPatchSize; ++dx) {
                const int x = pw * kVisPatchSize + dx;
                float val = static_cast<float>(resized[(static_cast<std::size_t>(y) * rw + x) * 3 + c]) *
                                (2.0f / 255.0f) -
                            1.0f;
                __nv_bfloat16 bv = f32_to_bf16_host(val);
                // t = 0 and t = 1 duplicate the still image frame
                dst_p[((c * 2 + 0) * 16 + dy) * 16 + dx] = bv;
                dst_p[((c * 2 + 1) * 16 + dy) * 16 + dx] = bv;
              }
            }
          }

          // Bilinear interpolated 2D pos_embed
          if (!vis.pos_embed_host.empty()) {
            double hf = h_lin[ph];
            double wf = w_lin[pw];
            int h0 = std::min(static_cast<int>(std::floor(hf)), g_pos - 1);
            int w0 = std::min(static_cast<int>(std::floor(wf)), g_pos - 1);
            int h1 = std::min(h0 + 1, g_pos - 1);
            int w1 = std::min(w0 + 1, g_pos - 1);
            double dh = hf - h0;
            double dw = wf - w0;
            float w00 = static_cast<float>((1.0 - dh) * (1.0 - dw));
            float w01 = static_cast<float>((1.0 - dh) * dw);
            float w10 = static_cast<float>(dh * (1.0 - dw));
            float w11 = static_cast<float>(dh * dw);

            const float* e00 = vis.pos_embed_host.data() + static_cast<std::size_t>(h0 * g_pos + w0) * kVisHidden;
            const float* e01 = vis.pos_embed_host.data() + static_cast<std::size_t>(h0 * g_pos + w1) * kVisHidden;
            const float* e10 = vis.pos_embed_host.data() + static_cast<std::size_t>(h1 * g_pos + w0) * kVisHidden;
            const float* e11 = vis.pos_embed_host.data() + static_cast<std::size_t>(h1 * g_pos + w1) * kVisHidden;
            __nv_bfloat16* pe_dst = pos_emb_host.data() + static_cast<std::size_t>(p_idx) * kVisHidden;
            for (int d = 0; d < kVisHidden; ++d) {
              pe_dst[d] = f32_to_bf16_host(w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d]);
            }
          }

          // 2D Vision RoPE: [ph * inv_freq(0..17), pw * inv_freq(0..17)]
          float* c_dst = cos_host.data() + static_cast<std::size_t>(p_idx) * kVisHalfDim;
          float* s_dst = sin_host.data() + static_cast<std::size_t>(p_idx) * kVisHalfDim;
          for (int k = 0; k < kVisFreqDim; ++k) {
            double ah = double(ph) * inv_freq[k];
            double aw = double(pw) * inv_freq[k];
            c_dst[k] = static_cast<float>(std::cos(ah));
            s_dst[k] = static_cast<float>(std::sin(ah));
            c_dst[k + kVisFreqDim] = static_cast<float>(std::cos(aw));
            s_dst[k + kVisFreqDim] = static_cast<float>(std::sin(aw));
          }

          ++p_idx;
        }
      }
    }
  }

  EncodedVisionImage res;
  res.llm_grid_h = llm_h;
  res.llm_grid_w = llm_w;
  res.num_merged = num_merged;
  res.main_embeds.alloc(static_cast<std::size_t>(num_merged) * kLmHidden * sizeof(__nv_bfloat16));
  if (vis.has_deepstack) {
    for (int i = 0; i < 3; ++i) {
      res.deepstack[i].alloc(static_cast<std::size_t>(num_merged) * kLmHidden * sizeof(__nv_bfloat16));
    }
  }

  Arena::Scope sc(arena);
  auto* patches_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * patch_dim);
  auto* hidden_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* pos_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* cos_dev = arena.alloc<float>(static_cast<std::size_t>(num_patches) * kVisHalfDim);
  auto* sin_dev = arena.alloc<float>(static_cast<std::size_t>(num_patches) * kVisHalfDim);

  H3CUDA_CUDA_CHECK(cudaMemcpyAsync(patches_dev, patches_host.data(), patches_host.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream));
  H3CUDA_CUDA_CHECK(cudaMemcpyAsync(pos_dev, pos_emb_host.data(), pos_emb_host.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream));
  H3CUDA_CUDA_CHECK(
      cudaMemcpyAsync(cos_dev, cos_host.data(), cos_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  H3CUDA_CUDA_CHECK(
      cudaMemcpyAsync(sin_dev, sin_host.data(), sin_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  // Patch embed projection + pos_embed
  run_linear_auto(vis.patch_embed, patches_dev, hidden_dev, num_patches, blas, arena, stream);
  if (!vis.pos_embed_host.empty()) {
    residual_add_bf16(hidden_dev, pos_dev, static_cast<int64_t>(num_patches) * kVisHidden, stream);
  }

  // Reusable block scratch
  auto* norm_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* qkv_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * (3 * kVisHidden));
  auto* q_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* k_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* v_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* attn_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* mlp_mid = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisIntermediate);

  for (int b = 0; b < static_cast<int>(vis.blocks.size()); ++b) {
    const VisionBlock& blk = vis.blocks[b];
    // Self-Attention
    qwen3vl_kernels::layernorm_bf16(hidden_dev, blk.norm1_w.data<__nv_bfloat16>(), blk.norm1_b.data<__nv_bfloat16>(),
                                    norm_buf, num_patches, kVisHidden, kVisNormEps, stream);
    run_linear_auto(blk.qkv, norm_buf, qkv_buf, num_patches, blas, arena, stream);
    qwen3vl_kernels::vision_qkv_split_rope_bf16(qkv_buf, cos_dev, sin_dev, q_buf, k_buf, v_buf, num_patches, kVisHeads,
                                                kVisHeadDim, stream);
    qwen3vl_kernels::vision_attn_bf16(q_buf, k_buf, v_buf, attn_out, num_patches, kVisHeads, kVisHeadDim, stream);
    run_linear_auto(blk.proj, attn_out, proj_out, num_patches, blas, arena, stream);
    residual_add_bf16(hidden_dev, proj_out, static_cast<int64_t>(num_patches) * kVisHidden, stream);

    // MLP (GELU tanh)
    qwen3vl_kernels::layernorm_bf16(hidden_dev, blk.norm2_w.data<__nv_bfloat16>(), blk.norm2_b.data<__nv_bfloat16>(),
                                    norm_buf, num_patches, kVisHidden, kVisNormEps, stream);
    run_linear_auto(blk.fc1, norm_buf, mlp_mid, num_patches, blas, arena, stream);
    qwen3vl_kernels::gelu_tanh_bf16(mlp_mid, static_cast<int64_t>(num_patches) * kVisIntermediate, stream);
    run_linear_auto(blk.fc2, mlp_mid, proj_out, num_patches, blas, arena, stream);
    residual_add_bf16(hidden_dev, proj_out, static_cast<int64_t>(num_patches) * kVisHidden, stream);

    // DeepStack intermediate merger taps at blocks 8, 16, 24
    if (vis.has_deepstack) {
      for (int ds = 0; ds < 3; ++ds) {
        if (b == kDeepstackBlockIdx[ds]) {
          run_vision_merger(vis.deepstack[ds], hidden_dev, res.deepstack[ds].data<__nv_bfloat16>(), num_patches, blas,
                            arena, stream);
        }
      }
    }
  }

  // Final merger
  run_vision_merger(vis.merger, hidden_dev, res.main_embeds.data<__nv_bfloat16>(), num_patches, blas, arena, stream);
  return res;
}

}  // namespace

struct Qwen3VLEncoder::Impl {
  QwenTokenizer tokenizer;
  DeviceBuffer embed_tokens;  // [151936, 5120] BF16
  std::vector<LmLayer> layers;
  VisionTower visual;
  int vocab_size = 151936;
};

Qwen3VLEncoder::Qwen3VLEncoder() = default;
Qwen3VLEncoder::~Qwen3VLEncoder() = default;

void Qwen3VLEncoder::free_vram() noexcept {
  impl_.reset();
  loaded_ = false;
}

void Qwen3VLEncoder::load(const std::filesystem::path& weights_path, const std::filesystem::path& tokenizer_json,
                          cudaStream_t stream) {
  free_vram();
  auto impl = std::make_unique<Impl>();

  impl->tokenizer.load(tokenizer_json);

  SafeTensorsReader reader;
  reader.open(weights_path);

  // 1. Load embed_tokens
  std::string emb_key =
      find_key(reader, {"model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight",
                        "language_model.model.embed_tokens.weight"});
  if (emb_key.empty()) {
    throw std::runtime_error("Qwen3VLEncoder: missing embed_tokens.weight in " + weights_path.string());
  }
  const auto& emb_meta = reader.meta(emb_key);
  impl->vocab_size = static_cast<int>(emb_meta.shape[0]);
  impl->embed_tokens = load_bf16_tensor(reader, emb_key, stream);

  // 2. Load LM layers 0..49
  impl->layers.resize(kLmNumLayers);
  for (int l = 0; l < kLmNumLayers; ++l) {
    LmLayer& ly = impl->layers[l];
    const std::string ls = std::to_string(l);
    const std::vector<std::string> pfx = {
        "model.language_model.layers." + ls + ".",
        "model.layers." + ls + ".",
        "layers." + ls + ".",
        "language_model.model.layers." + ls + ".",
    };

    auto pref = [&](const std::string& suffix) {
      std::vector<std::string> out;
      out.reserve(pfx.size());
      for (const auto& p : pfx) out.push_back(p + suffix);
      return out;
    };

    std::string in_ln = find_key(reader, pref("input_layernorm.weight"));
    std::string post_ln = find_key(reader, pref("post_attention_layernorm.weight"));
    if (in_ln.empty() || post_ln.empty()) {
      throw std::runtime_error("Qwen3VLEncoder: missing layernorms for layer " + ls);
    }
    ly.input_layernorm = load_bf16_tensor(reader, in_ln, stream);
    ly.post_attention_layernorm = load_bf16_tensor(reader, post_ln, stream);

    std::string qn = find_key(reader, pref("self_attn.q_norm.weight"));
    std::string kn = find_key(reader, pref("self_attn.k_norm.weight"));
    if (!qn.empty()) ly.q_norm = load_bf16_tensor(reader, qn, stream);
    if (!kn.empty()) ly.k_norm = load_bf16_tensor(reader, kn, stream);

    ly.q_proj = load_linear(reader, pref("self_attn.q_proj"), stream);
    ly.k_proj = load_linear(reader, pref("self_attn.k_proj"), stream);
    ly.v_proj = load_linear(reader, pref("self_attn.v_proj"), stream);
    ly.o_proj = load_linear(reader, pref("self_attn.o_proj"), stream);

    ly.gate_up_proj = load_linear(reader, pref("mlp.gate_up_proj"), stream, /*required=*/false);
    if (!ly.gate_up_proj.loaded()) {
      ly.gate_proj = load_linear(reader, pref("mlp.gate_proj"), stream);
      ly.up_proj = load_linear(reader, pref("mlp.up_proj"), stream);
    }
    ly.down_proj = load_linear(reader, pref("mlp.down_proj"), stream);
  }

  // 3. Load Vision Tower (model.visual.* or visual.*) if present
  const std::vector<std::string> vpfx = {"model.visual.", "visual."};
  auto vpref = [&](const std::string& suffix) {
    std::vector<std::string> out;
    out.reserve(vpfx.size());
    for (const auto& p : vpfx) out.push_back(p + suffix);
    return out;
  };

  if (!find_key(reader, vpref("patch_embed.proj.weight")).empty()) {
    VisionTower& vis = impl->visual;
    vis.patch_embed = load_linear(reader, vpref("patch_embed.proj"), stream);

    std::string pos_key = find_key(reader, vpref("pos_embed.weight"));
    if (!pos_key.empty()) {
      vis.pos_embed_host = reader.load_f32(pos_key);
      const auto& pm = reader.meta(pos_key);
      int num_pos = static_cast<int>(pm.shape[0]);
      vis.pos_grid_size = static_cast<int>(std::llround(std::sqrt(double(num_pos))));
    }

    vis.blocks.resize(kVisDepth);
    for (int b = 0; b < kVisDepth; ++b) {
      VisionBlock& blk = vis.blocks[b];
      const std::string bs = "blocks." + std::to_string(b) + ".";
      blk.norm1_w = load_bf16_tensor(reader, find_key(reader, vpref(bs + "norm1.weight")), stream);
      std::string n1b = find_key(reader, vpref(bs + "norm1.bias"));
      if (!n1b.empty()) blk.norm1_b = load_bf16_tensor(reader, n1b, stream);

      blk.norm2_w = load_bf16_tensor(reader, find_key(reader, vpref(bs + "norm2.weight")), stream);
      std::string n2b = find_key(reader, vpref(bs + "norm2.bias"));
      if (!n2b.empty()) blk.norm2_b = load_bf16_tensor(reader, n2b, stream);

      blk.qkv = load_linear(reader, vpref(bs + "attn.qkv"), stream);
      blk.proj = load_linear(reader, vpref(bs + "attn.proj"), stream);
      blk.fc1 = load_linear(reader, vpref(bs + "mlp.linear_fc1"), stream);
      blk.fc2 = load_linear(reader, vpref(bs + "mlp.linear_fc2"), stream);
    }

    auto load_merger = [&](const std::string& mp) {
      VisionMerger m;
      std::string nw = find_key(reader, vpref(mp + ".norm.weight"));
      if (nw.empty()) nw = find_key(reader, vpref(mp + ".ln_q.weight"));
      std::string nb = find_key(reader, vpref(mp + ".norm.bias"));
      if (nb.empty()) nb = find_key(reader, vpref(mp + ".ln_q.bias"));
      if (!nw.empty()) {
        m.postshuffle_norm = (reader.meta(nw).shape[0] == kVisMergedDim);
        m.norm_w = load_bf16_tensor(reader, nw, stream);
      }
      if (!nb.empty()) m.norm_b = load_bf16_tensor(reader, nb, stream);

      m.fc1 = load_linear(reader, vpref(mp + ".linear_fc1"), stream, /*required=*/false);
      if (!m.fc1.loaded()) m.fc1 = load_linear(reader, vpref(mp + ".mlp.0"), stream);
      m.fc2 = load_linear(reader, vpref(mp + ".linear_fc2"), stream, /*required=*/false);
      if (!m.fc2.loaded()) m.fc2 = load_linear(reader, vpref(mp + ".mlp.2"), stream);
      return m;
    };

    vis.merger = load_merger("merger");

    if (!find_key(reader, vpref("deepstack_merger_list.0.linear_fc1.weight")).empty() ||
        !find_key(reader, vpref("deepstack_merger_list.0.mlp.0.weight")).empty()) {
      for (int i = 0; i < 3; ++i) {
        vis.deepstack[i] = load_merger("deepstack_merger_list." + std::to_string(i));
      }
      vis.has_deepstack = true;
    }
    vis.loaded = true;
  }

  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  impl_ = std::move(impl);
  loaded_ = true;
}

TextEncodeResult Qwen3VLEncoder::encode(const std::string& prompt, const std::string& mode,
                                        const std::vector<RefImageRGB>& ref_images, int num_ref_audios,
                                        BlasEngine& blas, Arena& arena, cudaStream_t stream) {
  if (!loaded_ || !impl_) {
    throw std::runtime_error("Qwen3VLEncoder::encode called before load()");
  }

  // 1. Run Vision Tower on all reference images (for fl2va / ref2va).
  const bool use_vision = (mode == "fl2va" || mode == "ref2va" || mode == "presenter") && !ref_images.empty();
  std::vector<EncodedVisionImage> encoded_imgs;
  if (use_vision) {
    encoded_imgs.reserve(ref_images.size());
    for (const auto& img : ref_images) {
      encoded_imgs.push_back(encode_single_image_vit(impl_->visual, img, blas, arena, stream));
    }
  }

  // 2. Assemble token sequence, token_tags (1=TEXT, 0=VISION), and 3D M-RoPE positions (t, h, w).
  std::vector<int32_t> token_ids;
  std::vector<int32_t> token_tags;
  std::vector<int32_t> pos_t, pos_h, pos_w;
  std::vector<int32_t> vision_pad_indices;

  int cur_pos = 0;
  auto push_text = [&](const std::string& s) {
    auto ids = impl_->tokenizer.encode_verbatim(s);
    for (int32_t id : ids) {
      token_ids.push_back(id);
      token_tags.push_back(1);
      pos_t.push_back(cur_pos);
      pos_h.push_back(cur_pos);
      pos_w.push_back(cur_pos);
      ++cur_pos;
    }
  };

  if (use_vision) {
    const int32_t vs_id = impl_->tokenizer.vision_start_id();
    const int32_t ve_id = impl_->tokenizer.vision_end_id();
    const int32_t ip_id = impl_->tokenizer.image_pad_id();
    for (std::size_t i = 0; i < encoded_imgs.size(); ++i) {
      push_text("<Picture " + std::to_string(i + 1) + ">: ");

      // <|vision_start|> (tag 0, 1D position)
      token_ids.push_back(vs_id);
      token_tags.push_back(0);
      pos_t.push_back(cur_pos);
      pos_h.push_back(cur_pos);
      pos_w.push_back(cur_pos);
      ++cur_pos;

      // <|image_pad|> * N_i (tag 0, 3D grid positions)
      const auto& ev = encoded_imgs[i];
      for (int h = 0; h < ev.llm_grid_h; ++h) {
        for (int w = 0; w < ev.llm_grid_w; ++w) {
          vision_pad_indices.push_back(static_cast<int32_t>(token_ids.size()));
          token_ids.push_back(ip_id);
          token_tags.push_back(0);
          pos_t.push_back(cur_pos);
          pos_h.push_back(cur_pos + h);
          pos_w.push_back(cur_pos + w);
        }
      }
      cur_pos += std::max(1, std::max(ev.llm_grid_h, ev.llm_grid_w));

      // <|vision_end|> (tag 0, 1D position)
      token_ids.push_back(ve_id);
      token_tags.push_back(0);
      pos_t.push_back(cur_pos);
      pos_h.push_back(cur_pos);
      pos_w.push_back(cur_pos);
      ++cur_pos;
    }
  }

  if (mode == "ref2va" || mode == "presenter") {
    for (int j = 0; j < num_ref_audios; ++j) {
      push_text("<Audio " + std::to_string(j + 1) + ">: ");
    }
  }

  push_text(prompt);

  if (token_ids.empty()) {
    // Guarantee at least 1 token so downstream kernels never see S=0.
    push_text(" ");
  }

  const int S = static_cast<int>(token_ids.size());

  // 3. Precompute Qwen3-VL Interleaved 3D M-RoPE table [S, 64] (mrope_section = [24, 20, 20]).
  // Indices 0..59 cycle (T, H, W) every 3; indices 60..63 are T -> 24 T, 20 H, 20 W.
  constexpr int kHalfHead = kLmHeadDim / 2;  // 64
  double inv_freq[kHalfHead];
  for (int k = 0; k < kHalfHead; ++k) {
    inv_freq[k] = 1.0 / std::pow(kLmRopeTheta, (2.0 * k) / double(kLmHeadDim));
  }
  std::vector<float> cos_host(static_cast<std::size_t>(S) * kHalfHead);
  std::vector<float> sin_host(static_cast<std::size_t>(S) * kHalfHead);
  for (int s = 0; s < S; ++s) {
    for (int k = 0; k < kHalfHead; ++k) {
      int pos = pos_t[s];
      if (k < 60) {
        const int rem = k % 3;
        if (rem == 1) pos = pos_h[s];
        else if (rem == 2) pos = pos_w[s];
      }
      double angle = double(pos) * inv_freq[k];
      cos_host[static_cast<std::size_t>(s) * kHalfHead + k] = static_cast<float>(std::cos(angle));
      sin_host[static_cast<std::size_t>(s) * kHalfHead + k] = static_cast<float>(std::sin(angle));
    }
  }

  // 4. Allocate working tensors on Arena and run LM layers 0..49!
  Arena::Scope sc(arena);
  auto* ids_dev = arena.alloc<int32_t>(S);
  auto* hidden_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * kLmHidden);
  auto* norm_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * kLmHidden);
  auto* cos_dev = arena.alloc<float>(static_cast<std::size_t>(S) * kHalfHead);
  auto* sin_dev = arena.alloc<float>(static_cast<std::size_t>(S) * kHalfHead);

  auto* x_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(S) * kLmIntermediate);
  auto* x_scale = arena.alloc<float>(1);

  auto* q_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * (kLmHeadsQ * kLmHeadDim));
  auto* k_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * (kLmHeadsKV * kLmHeadDim));
  auto* v_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * (kLmHeadsKV * kLmHeadDim));
  auto* attn_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * (kLmHeadsQ * kLmHeadDim));
  auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * kLmHidden);

  auto* gate_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * kLmIntermediate);
  auto* up_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * kLmIntermediate);

  H3CUDA_CUDA_CHECK(cudaMemcpyAsync(ids_dev, token_ids.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  H3CUDA_CUDA_CHECK(
      cudaMemcpyAsync(cos_dev, cos_host.data(), cos_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  H3CUDA_CUDA_CHECK(
      cudaMemcpyAsync(sin_dev, sin_host.data(), sin_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  // Embed lookup
  qwen3vl_kernels::embed_lookup_bf16(impl_->embed_tokens.data<__nv_bfloat16>(), ids_dev, hidden_dev, S, kLmHidden,
                                     stream);

  // Scatter merged vision embeddings into <|image_pad|> positions & prepare DeepStack buffers
  int32_t* vis_idx_dev = nullptr;
  __nv_bfloat16* ds_concat_dev[3] = {nullptr, nullptr, nullptr};
  const int total_vis_tokens = static_cast<int>(vision_pad_indices.size());
  if (total_vis_tokens > 0) {
    vis_idx_dev = arena.alloc<int32_t>(total_vis_tokens);
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(vis_idx_dev, vision_pad_indices.data(), total_vis_tokens * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream));

    auto* vis_concat_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(total_vis_tokens) * kLmHidden);
    if (impl_->visual.has_deepstack) {
      for (int ds = 0; ds < 3; ++ds) {
        ds_concat_dev[ds] = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(total_vis_tokens) * kLmHidden);
      }
    }

    int offset = 0;
    for (const auto& ev : encoded_imgs) {
      const std::size_t bytes = static_cast<std::size_t>(ev.num_merged) * kLmHidden * sizeof(__nv_bfloat16);
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(vis_concat_dev + static_cast<std::size_t>(offset) * kLmHidden,
                                      ev.main_embeds.data(), bytes, cudaMemcpyDeviceToDevice, stream));
      if (impl_->visual.has_deepstack) {
        for (int ds = 0; ds < 3; ++ds) {
          H3CUDA_CUDA_CHECK(cudaMemcpyAsync(ds_concat_dev[ds] + static_cast<std::size_t>(offset) * kLmHidden,
                                          ev.deepstack[ds].data(), bytes, cudaMemcpyDeviceToDevice, stream));
        }
      }
      offset += ev.num_merged;
    }

    scatter_rows_bf16(vis_concat_dev, vis_idx_dev, hidden_dev, total_vis_tokens, kLmHidden, stream);
  }

  // Forward layers 0..49 -> returns UNNORMALIZED hidden_states[50]
  for (int l = 0; l < kLmNumLayers; ++l) {
    const LmLayer& ly = impl_->layers[l];

    // Pre-attention RMSNorm + quantize once for Q, K, V
    rmsnorm_bf16(hidden_dev, ly.input_layernorm.data<__nv_bfloat16>(), norm_dev, S, kLmHidden, kLmRmsEps, stream);
    if (ly.q_proj.is_fp8 || ly.k_proj.is_fp8 || ly.v_proj.is_fp8) {
      quantize_bf16_to_fp8_tensor(norm_dev, x_fp8, x_scale, static_cast<int64_t>(S) * kLmHidden, stream);
    }

    run_linear(ly.q_proj, norm_dev, x_fp8, x_scale, q_dev, S, blas, stream);
    run_linear(ly.k_proj, norm_dev, x_fp8, x_scale, k_dev, S, blas, stream);
    run_linear(ly.v_proj, norm_dev, x_fp8, x_scale, v_dev, S, blas, stream);

    // Per-head QK-RMSNorm + Interleaved 3D M-RoPE
    qwen3vl_kernels::qwen3_qk_norm_mrope_bf16(
        q_dev, k_dev, ly.q_norm ? ly.q_norm.data<__nv_bfloat16>() : nullptr,
        ly.k_norm ? ly.k_norm.data<__nv_bfloat16>() : nullptr, cos_dev, sin_dev, S, kLmHeadsQ, kLmHeadsKV, kLmRmsEps,
        stream);

    // Causal GQA Attention (64Q / 8KV, head_dim=128) via Blackwell dense attention kernel
    {
      Arena::Scope attn_sc(arena);
      attend_dense_sm120(q_dev, k_dev, v_dev, attn_out, /*B=*/1, /*S_q=*/S, /*S_k=*/S, kLmHeadsQ, kLmHeadsKV,
                         kLmHeadDim, /*valid_len=*/S, /*causal=*/true, arena, stream);
    }

    // O projection + residual
    if (ly.o_proj.is_fp8) {
      quantize_bf16_to_fp8_tensor(attn_out, x_fp8, x_scale, static_cast<int64_t>(S) * (kLmHeadsQ * kLmHeadDim), stream);
    }
    run_linear(ly.o_proj, attn_out, x_fp8, x_scale, proj_out, S, blas, stream);
    residual_add_bf16(hidden_dev, proj_out, static_cast<int64_t>(S) * kLmHidden, stream);

    // Post-attention RMSNorm + SwiGLU MLP
    rmsnorm_bf16(hidden_dev, ly.post_attention_layernorm.data<__nv_bfloat16>(), norm_dev, S, kLmHidden, kLmRmsEps,
                 stream);
    if (ly.gate_up_proj.loaded()) {
      if (ly.gate_up_proj.is_fp8) {
        quantize_bf16_to_fp8_tensor(norm_dev, x_fp8, x_scale, static_cast<int64_t>(S) * kLmHidden, stream);
      }
      // gate_dev and up_dev are allocated consecutively or we allocate contiguous [S, 2*I]
      Arena::Scope mlp_sc(arena);
      auto* gate_up_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * (2 * kLmIntermediate));
      run_linear(ly.gate_up_proj, norm_dev, x_fp8, x_scale, gate_up_buf, S, blas, stream);
      if (ly.down_proj.is_fp8) {
        swiglu_to_fp8(gate_up_buf, x_fp8, x_scale, S, kLmIntermediate, stream);
        run_linear(ly.down_proj, nullptr, x_fp8, x_scale, proj_out, S, blas, stream);
      } else {
        swiglu_bf16(gate_up_buf, gate_dev, S, kLmIntermediate, stream);
        run_linear(ly.down_proj, gate_dev, nullptr, nullptr, proj_out, S, blas, stream);
      }
    } else {
      if (ly.gate_proj.is_fp8 || ly.up_proj.is_fp8) {
        quantize_bf16_to_fp8_tensor(norm_dev, x_fp8, x_scale, static_cast<int64_t>(S) * kLmHidden, stream);
      }
      run_linear(ly.gate_proj, norm_dev, x_fp8, x_scale, gate_dev, S, blas, stream);
      run_linear(ly.up_proj, norm_dev, x_fp8, x_scale, up_dev, S, blas, stream);
      if (ly.down_proj.is_fp8) {
        qwen3vl_kernels::swiglu_split_to_fp8(gate_dev, up_dev, x_fp8, x_scale,
                                             static_cast<int64_t>(S) * kLmIntermediate, stream);
        run_linear(ly.down_proj, nullptr, x_fp8, x_scale, proj_out, S, blas, stream);
      } else {
        qwen3vl_kernels::swiglu_split_bf16(gate_dev, up_dev, gate_dev, static_cast<int64_t>(S) * kLmIntermediate,
                                           stream);
        run_linear(ly.down_proj, gate_dev, nullptr, nullptr, proj_out, S, blas, stream);
      }
    }
    residual_add_bf16(hidden_dev, proj_out, static_cast<int64_t>(S) * kLmHidden, stream);

    // DeepStack visual feature injection after LM layers 0, 1, 2 at <|image_pad|> positions
    if (l < 3 && total_vis_tokens > 0 && ds_concat_dev[l] != nullptr) {
      qwen3vl_kernels::scatter_add_rows_bf16(ds_concat_dev[l], vis_idx_dev, hidden_dev, total_vis_tokens, kLmHidden,
                                             stream);
    }
  }

  TextEncodeResult out;
  out.seq_len = S;
  out.token_tags = std::move(token_tags);
  out.hidden_states.resize(static_cast<std::size_t>(S) * kLmHidden);
  H3CUDA_CUDA_CHECK(cudaMemcpyAsync(out.hidden_states.data(), hidden_dev, out.hidden_states.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost, stream));
  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace h3cuda
