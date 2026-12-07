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
#include <unordered_map>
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
void vision_qkv_split_rope_bhsd_bf16(const __nv_bfloat16* qkv, const float* cos_table, const float* sin_table,
                                     __nv_bfloat16* q_bhsd, __nv_bfloat16* k_bhsd, __nv_bfloat16* v_t_bhds, int S,
                                     int S_pad, int H, int D, cudaStream_t stream);
void softmax_f32_to_bf16_pad(const float* scores, __nv_bfloat16* probs, int rows, int S, int S_pad,
                             cudaStream_t stream);
void transpose_bhsd_to_shd_bf16(const __nv_bfloat16* in_bhsd, __nv_bfloat16* out_shd, int S, int H, int D,
                                cudaStream_t stream);
void causal_gqa_suffix_attn_bf16(const __nv_bfloat16* Q_suf, const __nv_bfloat16* K_pre, const __nv_bfloat16* V_pre,
                                 const __nv_bfloat16* K_suf, const __nv_bfloat16* V_suf, __nv_bfloat16* O_suf, int P,
                                 int S_suf, int H_q, int H_kv, int D, cudaStream_t stream);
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
  const void* weight = nullptr;  // FP8_E4M3 when is_fp8 == true, else BF16
  const float* scale = nullptr;  // [1] FP32 device scale when is_fp8 == true
  const __nv_bfloat16* bias = nullptr;  // Optional [N] BF16
  bool is_fp8 = false;
  int N = 0;
  int K = 0;

  bool loaded() const noexcept { return weight != nullptr; }
};

struct LmLayer {
  const __nv_bfloat16* input_layernorm = nullptr;           // [5120] BF16
  const __nv_bfloat16* post_attention_layernorm = nullptr;  // [5120] BF16
  const __nv_bfloat16* q_norm = nullptr;                    // [128] BF16
  const __nv_bfloat16* k_norm = nullptr;                    // [128] BF16
  LinearWeight q_proj;                                      // [8192, 5120]
  LinearWeight k_proj;                                      // [1024, 5120]
  LinearWeight v_proj;                                      // [1024, 5120]
  LinearWeight o_proj;                                      // [5120, 8192]
  LinearWeight gate_proj;                                   // [25600, 5120]
  LinearWeight up_proj;                                     // [25600, 5120]
  LinearWeight gate_up_proj;                                // Optional fused [51200, 5120]
  LinearWeight down_proj;                                   // [5120, 25600]
};

struct VisionBlock {
  const __nv_bfloat16* norm1_w = nullptr;
  const __nv_bfloat16* norm1_b = nullptr;
  const __nv_bfloat16* norm2_w = nullptr;
  const __nv_bfloat16* norm2_b = nullptr;
  LinearWeight qkv;
  LinearWeight proj;
  LinearWeight fc1;
  LinearWeight fc2;
};

struct VisionMerger {
  const __nv_bfloat16* norm_w = nullptr;
  const __nv_bfloat16* norm_b = nullptr;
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

// Plans a single contiguous 256-byte-aligned GPU slab for all Qwen3-VL LM + Vision weights:
//   - Direct FP8/BF16 safetensors weights uploaded via one multi-threaded O_DIRECT/pread batch DMA.
//   - Scalar FP32 scales & converted non-BF16 small tensors packed into one contiguous tail H2D DMA.
struct QwenSlabBuilder {
  struct PtrFixup {
    void* slot = nullptr;
    std::size_t off = 0;
    void (*apply)(void*, uint8_t*) = nullptr;
  };
  struct StItem {
    std::string key;
    std::size_t off = 0;
  };

  std::size_t st_bytes = 0;
  std::vector<StItem> st_items;
  std::vector<PtrFixup> st_fixups;

  std::vector<uint8_t> host_tail;
  std::vector<PtrFixup> host_fixups;

  template <typename T>
  static PtrFixup make_fixup(const T** slot, std::size_t off) {
    return PtrFixup{static_cast<void*>(slot), off,
                    [](void* s, uint8_t* ptr) { *static_cast<const T**>(s) = reinterpret_cast<const T*>(ptr); }};
  }

  template <typename T>
  void push_st(const SafeTensorsReader& r, const std::string& key, const T** dst_slot) {
    const TensorMeta& m = r.meta(key);
    const std::size_t off = align_up(st_bytes, 256);
    st_bytes = off + m.nbytes;
    st_items.push_back(StItem{key, off});
    st_fixups.push_back(make_fixup(dst_slot, off));
  }

  template <typename T>
  void push_host(const void* src, std::size_t nbytes, const T** dst_slot) {
    if (nbytes == 0) {
      *dst_slot = nullptr;
      return;
    }
    const std::size_t off = align_up(host_tail.size(), 256);
    host_tail.resize(off + nbytes);
    std::memcpy(host_tail.data() + off, src, nbytes);
    host_fixups.push_back(make_fixup(dst_slot, off));
  }

  void commit(const SafeTensorsReader& r, DeviceBuffer& slab, cudaStream_t stream) {
    const std::size_t host_base_off = align_up(st_bytes, 256);
    const std::size_t total_bytes = host_base_off + host_tail.size();
    if (total_bytes == 0) return;

    slab.alloc(total_bytes);
    auto* base = slab.data<uint8_t>();

    for (const auto& f : st_fixups) f.apply(f.slot, base + f.off);
    for (const auto& f : host_fixups) f.apply(f.slot, base + host_base_off + f.off);

    if (!host_tail.empty()) {
      H3CUDA_CUDA_CHECK(
          cudaMemcpyAsync(base + host_base_off, host_tail.data(), host_tail.size(), cudaMemcpyHostToDevice, stream));
    }

    if (!st_items.empty()) {
      std::vector<SafeTensorsReader::DeviceCopyItem> batch;
      batch.reserve(st_items.size());
      for (const auto& it : st_items) {
        batch.push_back(SafeTensorsReader::DeviceCopyItem{it.key, base + it.off});
      }
      r.load_batch_to_device(batch, stream, /*io_threads=*/4);
    }
  }
};

std::string find_key(const SafeTensorsReader& r, const std::vector<std::string>& candidates) {
  for (const auto& k : candidates) {
    if (r.has(k)) return k;
  }
  return {};
}

template <typename T>
void queue_bf16_tensor(const SafeTensorsReader& r, const std::string& key, QwenSlabBuilder& sb, const T** dst_slot) {
  const TensorMeta& m = r.meta(key);
  if (m.dtype == DType::BF16) {
    sb.push_st(r, key, dst_slot);
  } else {
    auto f32 = r.load_f32(key);
    std::vector<__nv_bfloat16> bf16(f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) bf16[i] = f32_to_bf16_host(f32[i]);
    sb.push_host(bf16.data(), bf16.size() * sizeof(__nv_bfloat16), dst_slot);
  }
}

bool queue_linear(const SafeTensorsReader& r, const std::vector<std::string>& base_candidates, QwenSlabBuilder& sb,
                  LinearWeight& lw, bool required = true) {
  lw = LinearWeight{};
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
    return false;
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
    sb.push_st(r, wkey, &lw.weight);

    std::string skey = find_key(r, {base + ".weight_scale", base + ".scale", base + ".weight.scale",
                                    base + ".weight_scale_inv", base + ".scale_inv"});
    float scale_val = 1.0f;
    if (!skey.empty()) {
      auto sv = r.load_f32(skey);
      if (!sv.empty()) scale_val = sv[0];
    }
    sb.push_host(&scale_val, sizeof(float), &lw.scale);
  } else {
    lw.is_fp8 = false;
    queue_bf16_tensor(r, wkey, sb, &lw.weight);
  }

  const std::string bkey = base + ".bias";
  if (r.has(bkey)) {
    queue_bf16_tensor(r, bkey, sb, &lw.bias);
  }
  return true;
}

void run_linear(const LinearWeight& w, const __nv_bfloat16* x_bf16, const __nv_fp8_e4m3* x_fp8, const float* x_scale,
                __nv_bfloat16* out, int M, BlasEngine& blas, cudaStream_t stream) {
  if (w.is_fp8) {
    blas.gemm_fp8_tn(M, w.N, w.K, x_fp8, x_scale, static_cast<const __nv_fp8_e4m3*>(w.weight), w.scale, out, w.bias,
                     stream);
  } else {
    blas.gemm_bf16_tn(M, w.N, w.K, x_bf16, static_cast<const __nv_bfloat16*>(w.weight), out, w.bias, stream);
  }
}

void run_linear_auto(const LinearWeight& w, const __nv_bfloat16* x_bf16, __nv_bfloat16* out, int M, BlasEngine& blas,
                     Arena& arena, cudaStream_t stream) {
  if (!w.is_fp8) {
    blas.gemm_bf16_tn(M, w.N, w.K, x_bf16, static_cast<const __nv_bfloat16*>(w.weight), out, w.bias, stream);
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

  if (m.postshuffle_norm) {
    // Patches are already in 2x2 merge-grouped order -> [num_merged, 4608] directly!
    qwen3vl_kernels::layernorm_bf16(x_patches, m.norm_w, m.norm_b, buf_4608, num_merged, kVisMergedDim, kVisNormEps,
                                    stream);
  } else {
    // Pre-shuffle LayerNorm over [num_patches, 1152], then view as [num_merged, 4608]
    qwen3vl_kernels::layernorm_bf16(x_patches, m.norm_w, m.norm_b, buf_4608, num_patches, kVisHidden, kVisNormEps,
                                    stream);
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

  // Reusable block scratch (Tensor Core BF16 Vision Attention with head chunking)
  const int s_pad = static_cast<int>(align_up(static_cast<std::size_t>(num_patches), 8));
  auto* norm_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* qkv_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * (3 * kVisHidden));
  auto* q_bhsd = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kVisHeads) * num_patches * kVisHeadDim);
  auto* k_bhsd = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kVisHeads) * num_patches * kVisHeadDim);
  auto* vt_bhds = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kVisHeads) * kVisHeadDim * s_pad);
  auto* o_bhsd = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kVisHeads) * num_patches * kVisHeadDim);
  auto* attn_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisHidden);
  auto* mlp_mid = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(num_patches) * kVisIntermediate);

  // Pick largest divisor of kVisHeads whose score+prob buffers stay within <= 512 MiB (and <= half of free arena).
  const std::size_t avail_bytes = (arena.capacity() > arena.used()) ? (arena.capacity() - arena.used()) : 0;
  const std::size_t budget_bytes = std::min<std::size_t>(512ULL << 20, avail_bytes / 2);
  const std::size_t per_head_bytes = static_cast<std::size_t>(num_patches) * num_patches * sizeof(float) +
                                     static_cast<std::size_t>(num_patches) * s_pad * sizeof(__nv_bfloat16);
  int h_chunk = 1;
  for (int cand : {16, 8, 4, 2, 1}) {
    if (kVisHeads % cand == 0 && static_cast<std::size_t>(cand) * per_head_bytes <= budget_bytes) {
      h_chunk = cand;
      break;
    }
  }
  auto* scores_buf = arena.alloc<float>(static_cast<std::size_t>(h_chunk) * num_patches * num_patches);
  auto* probs_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(h_chunk) * num_patches * s_pad);
  const float vis_attn_scale = 1.0f / std::sqrt(static_cast<float>(kVisHeadDim));
  const int64_t stride_qko = static_cast<int64_t>(num_patches) * kVisHeadDim;
  const int64_t stride_vt = static_cast<int64_t>(kVisHeadDim) * s_pad;
  const int64_t stride_scores = static_cast<int64_t>(num_patches) * num_patches;
  const int64_t stride_probs = static_cast<int64_t>(num_patches) * s_pad;

  for (int b = 0; b < static_cast<int>(vis.blocks.size()); ++b) {
    const VisionBlock& blk = vis.blocks[b];
    // Self-Attention via Tensor Core BF16 batched GEMMs + exact FP32 softmax
    qwen3vl_kernels::layernorm_bf16(hidden_dev, blk.norm1_w, blk.norm1_b, norm_buf, num_patches, kVisHidden,
                                    kVisNormEps, stream);
    run_linear_auto(blk.qkv, norm_buf, qkv_buf, num_patches, blas, arena, stream);
    qwen3vl_kernels::vision_qkv_split_rope_bhsd_bf16(qkv_buf, cos_dev, sin_dev, q_bhsd, k_bhsd, vt_bhds, num_patches,
                                                     s_pad, kVisHeads, kVisHeadDim, stream);
    for (int h0 = 0; h0 < kVisHeads; h0 += h_chunk) {
      const int hc = std::min(h_chunk, kVisHeads - h0);
      blas.gemm_bf16_f32_tn_batched(hc, num_patches, num_patches, kVisHeadDim, q_bhsd + h0 * stride_qko, stride_qko,
                                    k_bhsd + h0 * stride_qko, stride_qko, scores_buf, stride_scores, vis_attn_scale,
                                    stream);
      qwen3vl_kernels::softmax_f32_to_bf16_pad(scores_buf, probs_buf, hc * num_patches, num_patches, s_pad, stream);
      blas.gemm_bf16_tn_batched(hc, num_patches, kVisHeadDim, s_pad, probs_buf, stride_probs, vt_bhds + h0 * stride_vt,
                                stride_vt, o_bhsd + h0 * stride_qko, stride_qko, 1.0f, stream);
    }
    qwen3vl_kernels::transpose_bhsd_to_shd_bf16(o_bhsd, attn_out, num_patches, kVisHeads, kVisHeadDim, stream);
    run_linear_auto(blk.proj, attn_out, proj_out, num_patches, blas, arena, stream);
    residual_add_bf16(hidden_dev, proj_out, static_cast<int64_t>(num_patches) * kVisHidden, stream);

    // MLP (GELU tanh)
    qwen3vl_kernels::layernorm_bf16(hidden_dev, blk.norm2_w, blk.norm2_b, norm_buf, num_patches, kVisHidden,
                                    kVisNormEps, stream);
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

inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t f_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    f_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(float));
  return out;
}

struct PrefixHashKey {
  uint64_t lo = 0;
  uint64_t hi = 0;
  std::size_t total_rgb_bytes = 0;
  std::vector<std::pair<int, int>> img_dims;
  int num_ref_audios = 0;
  bool is_ref2va_audio_prefix = false;

  bool operator==(const PrefixHashKey& o) const noexcept {
    return lo == o.lo && hi == o.hi && total_rgb_bytes == o.total_rgb_bytes && num_ref_audios == o.num_ref_audios &&
           is_ref2va_audio_prefix == o.is_ref2va_audio_prefix && img_dims == o.img_dims;
  }
};

PrefixHashKey compute_prefix_hash(const std::vector<RefImageRGB>& ref_images, int num_ref_audios,
                                  bool is_ref2va_audio_prefix) {
  PrefixHashKey key;
  key.num_ref_audios = num_ref_audios;
  key.is_ref2va_audio_prefix = is_ref2va_audio_prefix;
  key.img_dims.reserve(ref_images.size());

  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9e3779b97f4a7c15ULL;
  auto mix64 = [&](uint64_t x) {
    h1 = (h1 ^ x) * 1099511628211ULL;
    uint64_t z = (h2 ^ x) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    h2 = z ^ (z >> 31);
  };

  mix64(static_cast<uint64_t>(num_ref_audios));
  mix64(is_ref2va_audio_prefix ? 1ULL : 0ULL);
  for (const auto& img : ref_images) {
    key.img_dims.emplace_back(img.width, img.height);
    key.total_rgb_bytes += img.rgb.size();
    mix64((static_cast<uint64_t>(img.width) << 32) | static_cast<uint32_t>(img.height));
    const uint8_t* p = img.rgb.data();
    const std::size_t n = img.rgb.size();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t word = 0;
      std::memcpy(&word, p + i, 8);
      mix64(word);
    }
    if (i < n) {
      uint64_t tail = 0;
      std::memcpy(&tail, p + i, n - i);
      mix64(tail ^ (static_cast<uint64_t>(n - i) << 56));
    }
  }
  key.lo = h1;
  key.hi = h2;
  return key;
}

struct PrefixKvCache {
  bool valid = false;
  PrefixHashKey key;
  int prefix_len = 0;
  int next_pos = 0;
  std::vector<int32_t> prefix_tags;             // [prefix_len]
  DeviceBuffer kv_slab;                         // [50, 2, prefix_len, 8, 128] BF16 (~209 MB for P=1024)
  std::vector<__nv_bfloat16> prefix_hidden_50;  // [prefix_len, 5120] BF16 on host (~10.5 MB for P=1024)

  void clear() noexcept {
    valid = false;
    prefix_len = 0;
    next_pos = 0;
    prefix_tags.clear();
    prefix_hidden_50.clear();
    kv_slab.free();
  }
};

}  // namespace

struct Qwen3VLEncoder::Impl {
  QwenTokenizer tokenizer;
  // Host-resident embed_tokens via pread (saves ~1.56 GiB VRAM + skips 1.56 GiB cold H2D).
  SafeTensorsReader emb_reader;
  std::string emb_key;
  DType emb_dtype = DType::BF16;
  int vocab_size = 151936;

  DeviceBuffer weight_slab;
  std::vector<LmLayer> layers;
  VisionTower visual;

  PrefixKvCache prefix_kv;
  bool prefix_kv_enabled = true;
  bool last_used_prefix_kv = false;

  std::vector<__nv_bfloat16> gather_embeddings_host(const std::vector<int32_t>& token_ids, int start_idx,
                                                    int count) const {
    std::vector<__nv_bfloat16> h_emb(static_cast<std::size_t>(count) * kLmHidden);
    if (count <= 0) return h_emb;

    const std::size_t bf16_row_bytes = static_cast<std::size_t>(kLmHidden) * sizeof(__nv_bfloat16);
    std::vector<float> tmp_f32;
    std::vector<uint16_t> tmp_f16;
    if (emb_dtype == DType::FP32) tmp_f32.resize(kLmHidden);
    if (emb_dtype == DType::FP16) tmp_f16.resize(kLmHidden);

    std::unordered_map<int32_t, int> seen;
    seen.reserve(static_cast<std::size_t>(count));

    for (int i = 0; i < count; ++i) {
      const int32_t tid = token_ids[static_cast<std::size_t>(start_idx + i)];
      if (tid < 0 || tid >= vocab_size) {
        throw std::out_of_range("Qwen3VLEncoder: token_id out of range: " + std::to_string(tid));
      }
      __nv_bfloat16* dst = h_emb.data() + static_cast<std::size_t>(i) * kLmHidden;
      auto it = seen.find(tid);
      if (it != seen.end()) {
        std::memcpy(dst, h_emb.data() + static_cast<std::size_t>(it->second) * kLmHidden, bf16_row_bytes);
        continue;
      }
      if (emb_dtype == DType::BF16) {
        emb_reader.read_slice_to_host(emb_key, static_cast<std::size_t>(tid) * bf16_row_bytes, dst, bf16_row_bytes);
      } else if (emb_dtype == DType::FP32) {
        const std::size_t row_bytes = static_cast<std::size_t>(kLmHidden) * sizeof(float);
        emb_reader.read_slice_to_host(emb_key, static_cast<std::size_t>(tid) * row_bytes, tmp_f32.data(), row_bytes);
        for (int d = 0; d < kLmHidden; ++d) dst[d] = f32_to_bf16_host(tmp_f32[d]);
      } else if (emb_dtype == DType::FP16) {
        const std::size_t row_bytes = static_cast<std::size_t>(kLmHidden) * sizeof(uint16_t);
        emb_reader.read_slice_to_host(emb_key, static_cast<std::size_t>(tid) * row_bytes, tmp_f16.data(), row_bytes);
        for (int d = 0; d < kLmHidden; ++d) dst[d] = f32_to_bf16_host(fp16_bits_to_f32_host(tmp_f16[d]));
      } else {
        throw std::runtime_error("Qwen3VLEncoder: unsupported embed_tokens dtype");
      }
      seen.emplace(tid, i);
    }
    return h_emb;
  }
};

Qwen3VLEncoder::Qwen3VLEncoder() = default;
Qwen3VLEncoder::~Qwen3VLEncoder() = default;

void Qwen3VLEncoder::set_prefix_kv_cache_enabled(bool enabled) noexcept {
  if (impl_) {
    impl_->prefix_kv_enabled = enabled;
    if (!enabled) impl_->prefix_kv.clear();
  }
}

void Qwen3VLEncoder::clear_prefix_kv_cache() noexcept {
  if (impl_) impl_->prefix_kv.clear();
}

bool Qwen3VLEncoder::last_encode_used_prefix_kv_cache() const noexcept {
  return impl_ ? impl_->last_used_prefix_kv : false;
}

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

  // 1. Keep embed_tokens host-resident via SafeTensorsReader::read_slice_to_host (saves 1.56 GiB VRAM + H2D!).
  std::string emb_key =
      find_key(reader, {"model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight",
                        "language_model.model.embed_tokens.weight"});
  if (emb_key.empty()) {
    throw std::runtime_error("Qwen3VLEncoder: missing embed_tokens.weight in " + weights_path.string());
  }
  const auto& emb_meta = reader.meta(emb_key);
  impl->emb_key = emb_key;
  impl->emb_dtype = emb_meta.dtype;
  impl->vocab_size = static_cast<int>(emb_meta.shape[0]);

  QwenSlabBuilder sb;

  // 2. Plan LM layers 0..49 into a single contiguous GPU slab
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
    queue_bf16_tensor(reader, in_ln, sb, &ly.input_layernorm);
    queue_bf16_tensor(reader, post_ln, sb, &ly.post_attention_layernorm);

    std::string qn = find_key(reader, pref("self_attn.q_norm.weight"));
    std::string kn = find_key(reader, pref("self_attn.k_norm.weight"));
    if (!qn.empty()) queue_bf16_tensor(reader, qn, sb, &ly.q_norm);
    if (!kn.empty()) queue_bf16_tensor(reader, kn, sb, &ly.k_norm);

    queue_linear(reader, pref("self_attn.q_proj"), sb, ly.q_proj);
    queue_linear(reader, pref("self_attn.k_proj"), sb, ly.k_proj);
    queue_linear(reader, pref("self_attn.v_proj"), sb, ly.v_proj);
    queue_linear(reader, pref("self_attn.o_proj"), sb, ly.o_proj);

    if (!queue_linear(reader, pref("mlp.gate_up_proj"), sb, ly.gate_up_proj, /*required=*/false)) {
      queue_linear(reader, pref("mlp.gate_proj"), sb, ly.gate_proj);
      queue_linear(reader, pref("mlp.up_proj"), sb, ly.up_proj);
    }
    queue_linear(reader, pref("mlp.down_proj"), sb, ly.down_proj);
  }

  // 3. Plan Vision Tower (model.visual.* or visual.*) if present
  const std::vector<std::string> vpfx = {"model.visual.", "visual."};
  auto vpref = [&](const std::string& suffix) {
    std::vector<std::string> out;
    out.reserve(vpfx.size());
    for (const auto& p : vpfx) out.push_back(p + suffix);
    return out;
  };

  if (!find_key(reader, vpref("patch_embed.proj.weight")).empty()) {
    VisionTower& vis = impl->visual;
    queue_linear(reader, vpref("patch_embed.proj"), sb, vis.patch_embed);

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
      queue_bf16_tensor(reader, find_key(reader, vpref(bs + "norm1.weight")), sb, &blk.norm1_w);
      std::string n1b = find_key(reader, vpref(bs + "norm1.bias"));
      if (!n1b.empty()) queue_bf16_tensor(reader, n1b, sb, &blk.norm1_b);

      queue_bf16_tensor(reader, find_key(reader, vpref(bs + "norm2.weight")), sb, &blk.norm2_w);
      std::string n2b = find_key(reader, vpref(bs + "norm2.bias"));
      if (!n2b.empty()) queue_bf16_tensor(reader, n2b, sb, &blk.norm2_b);

      queue_linear(reader, vpref(bs + "attn.qkv"), sb, blk.qkv);
      queue_linear(reader, vpref(bs + "attn.proj"), sb, blk.proj);
      queue_linear(reader, vpref(bs + "mlp.linear_fc1"), sb, blk.fc1);
      queue_linear(reader, vpref(bs + "mlp.linear_fc2"), sb, blk.fc2);
    }

    auto queue_merger = [&](const std::string& mp, VisionMerger& m) {
      m = VisionMerger{};
      std::string nw = find_key(reader, vpref(mp + ".norm.weight"));
      if (nw.empty()) nw = find_key(reader, vpref(mp + ".ln_q.weight"));
      std::string nb = find_key(reader, vpref(mp + ".norm.bias"));
      if (nb.empty()) nb = find_key(reader, vpref(mp + ".ln_q.bias"));
      if (!nw.empty()) {
        m.postshuffle_norm = (reader.meta(nw).shape[0] == kVisMergedDim);
        queue_bf16_tensor(reader, nw, sb, &m.norm_w);
      }
      if (!nb.empty()) queue_bf16_tensor(reader, nb, sb, &m.norm_b);

      if (!queue_linear(reader, vpref(mp + ".linear_fc1"), sb, m.fc1, /*required=*/false)) {
        queue_linear(reader, vpref(mp + ".mlp.0"), sb, m.fc1);
      }
      if (!queue_linear(reader, vpref(mp + ".linear_fc2"), sb, m.fc2, /*required=*/false)) {
        queue_linear(reader, vpref(mp + ".mlp.2"), sb, m.fc2);
      }
    };

    queue_merger("merger", vis.merger);

    if (!find_key(reader, vpref("deepstack_merger_list.0.linear_fc1.weight")).empty() ||
        !find_key(reader, vpref("deepstack_merger_list.0.mlp.0.weight")).empty()) {
      for (int i = 0; i < 3; ++i) {
        queue_merger("deepstack_merger_list." + std::to_string(i), vis.deepstack[i]);
      }
      vis.has_deepstack = true;
    }
    vis.loaded = true;
  }

  sb.commit(reader, impl->weight_slab, stream);
  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  impl->emb_reader = std::move(reader);
  impl_ = std::move(impl);
  loaded_ = true;
}

TextEncodeResult Qwen3VLEncoder::encode(const std::string& prompt, const std::string& mode,
                                        const std::vector<RefImageRGB>& ref_images, int num_ref_audios,
                                        BlasEngine& blas, Arena& arena, cudaStream_t stream) {
  if (!loaded_ || !impl_) {
    throw std::runtime_error("Qwen3VLEncoder::encode called before load()");
  }

  const bool use_vision = (mode == "fl2va" || mode == "ref2va" || mode == "presenter") && !ref_images.empty();
  const bool is_ref2va_audio_prefix = (mode == "ref2va" || mode == "presenter");
  const bool can_use_prefix_cache = impl_->prefix_kv_enabled && use_vision && !ref_images.empty();

  constexpr int kHalfHead = kLmHeadDim / 2;  // 64
  double inv_freq[kHalfHead];
  for (int k = 0; k < kHalfHead; ++k) {
    inv_freq[k] = 1.0 / std::pow(kLmRopeTheta, (2.0 * k) / double(kLmHeadDim));
  }

  PrefixHashKey prefix_key;
  bool prefix_hit = false;
  if (can_use_prefix_cache) {
    prefix_key = compute_prefix_hash(ref_images, is_ref2va_audio_prefix ? num_ref_audios : 0, is_ref2va_audio_prefix);
    prefix_hit = impl_->prefix_kv.valid && impl_->prefix_kv.prefix_len > 0 && (impl_->prefix_kv.key == prefix_key);
  }

  // Helper to run post-attention O-proj + SwiGLU MLP on `M` tokens (shared by HIT & MISS paths).
  auto run_layer_post_attn = [&](const LmLayer& ly, int M, __nv_bfloat16* hidden_dev, __nv_bfloat16* norm_dev,
                                 __nv_fp8_e4m3* x_fp8, float* x_scale, const __nv_bfloat16* attn_out,
                                 __nv_bfloat16* proj_out, __nv_bfloat16* gate_dev, __nv_bfloat16* up_dev) {
    if (ly.o_proj.is_fp8) {
      quantize_bf16_to_fp8_tensor(attn_out, x_fp8, x_scale, static_cast<int64_t>(M) * (kLmHeadsQ * kLmHeadDim), stream);
    }
    run_linear(ly.o_proj, attn_out, x_fp8, x_scale, proj_out, M, blas, stream);
    residual_add_bf16(hidden_dev, proj_out, static_cast<int64_t>(M) * kLmHidden, stream);

    rmsnorm_bf16(hidden_dev, ly.post_attention_layernorm, norm_dev, M, kLmHidden, kLmRmsEps, stream);
    if (ly.gate_up_proj.loaded()) {
      if (ly.gate_up_proj.is_fp8) {
        quantize_bf16_to_fp8_tensor(norm_dev, x_fp8, x_scale, static_cast<int64_t>(M) * kLmHidden, stream);
      }
      Arena::Scope mlp_sc(arena);
      auto* gate_up_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(M) * (2 * kLmIntermediate));
      run_linear(ly.gate_up_proj, norm_dev, x_fp8, x_scale, gate_up_buf, M, blas, stream);
      if (ly.down_proj.is_fp8) {
        swiglu_to_fp8(gate_up_buf, x_fp8, x_scale, M, kLmIntermediate, stream);
        run_linear(ly.down_proj, nullptr, x_fp8, x_scale, proj_out, M, blas, stream);
      } else {
        swiglu_bf16(gate_up_buf, gate_dev, M, kLmIntermediate, stream);
        run_linear(ly.down_proj, gate_dev, nullptr, nullptr, proj_out, M, blas, stream);
      }
    } else {
      if (ly.gate_proj.is_fp8 || ly.up_proj.is_fp8) {
        quantize_bf16_to_fp8_tensor(norm_dev, x_fp8, x_scale, static_cast<int64_t>(M) * kLmHidden, stream);
      }
      run_linear(ly.gate_proj, norm_dev, x_fp8, x_scale, gate_dev, M, blas, stream);
      run_linear(ly.up_proj, norm_dev, x_fp8, x_scale, up_dev, M, blas, stream);
      if (ly.down_proj.is_fp8) {
        qwen3vl_kernels::swiglu_split_to_fp8(gate_dev, up_dev, x_fp8, x_scale,
                                             static_cast<int64_t>(M) * kLmIntermediate, stream);
        run_linear(ly.down_proj, nullptr, x_fp8, x_scale, proj_out, M, blas, stream);
      } else {
        qwen3vl_kernels::swiglu_split_bf16(gate_dev, up_dev, gate_dev, static_cast<int64_t>(M) * kLmIntermediate,
                                           stream);
        run_linear(ly.down_proj, gate_dev, nullptr, nullptr, proj_out, M, blas, stream);
      }
    }
    residual_add_bf16(hidden_dev, proj_out, static_cast<int64_t>(M) * kLmHidden, stream);
  };

  // =========================================================================
  // FAST PATH (P10): Vision-Prefix KV Cache HIT — skip ViT + prefix prefill!
  // =========================================================================
  if (prefix_hit) {
    impl_->last_used_prefix_kv = true;
    const auto& cache = impl_->prefix_kv;
    const int P = cache.prefix_len;

    std::vector<int32_t> suf_ids = impl_->tokenizer.encode_verbatim(prompt);
    const int S_suf = static_cast<int>(suf_ids.size());
    const int S_total = P + S_suf;

    TextEncodeResult out;
    out.seq_len = S_total;
    out.token_tags = cache.prefix_tags;
    out.token_tags.insert(out.token_tags.end(), static_cast<std::size_t>(S_suf), 1);
    out.hidden_states.resize(static_cast<std::size_t>(S_total) * kLmHidden);
    std::memcpy(out.hidden_states.data(), cache.prefix_hidden_50.data(),
                cache.prefix_hidden_50.size() * sizeof(__nv_bfloat16));
    if (S_suf == 0) {
      return out;
    }

    // 1D M-RoPE table for suffix tokens [S_suf, 64] (pos_t == pos_h == pos_w == next_pos + i)
    std::vector<float> cos_host(static_cast<std::size_t>(S_suf) * kHalfHead);
    std::vector<float> sin_host(static_cast<std::size_t>(S_suf) * kHalfHead);
    for (int i = 0; i < S_suf; ++i) {
      const double pos = static_cast<double>(cache.next_pos + i);
      for (int k = 0; k < kHalfHead; ++k) {
        const double angle = pos * inv_freq[k];
        cos_host[static_cast<std::size_t>(i) * kHalfHead + k] = static_cast<float>(std::cos(angle));
        sin_host[static_cast<std::size_t>(i) * kHalfHead + k] = static_cast<float>(std::sin(angle));
      }
    }

    auto suf_emb_host = impl_->gather_embeddings_host(suf_ids, 0, S_suf);

    Arena::Scope sc(arena);
    auto* hidden_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * kLmHidden);
    auto* norm_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * kLmHidden);
    auto* cos_dev = arena.alloc<float>(static_cast<std::size_t>(S_suf) * kHalfHead);
    auto* sin_dev = arena.alloc<float>(static_cast<std::size_t>(S_suf) * kHalfHead);

    auto* x_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(S_suf) * kLmIntermediate);
    auto* x_scale = arena.alloc<float>(1);

    auto* q_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * (kLmHeadsQ * kLmHeadDim));
    auto* k_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * (kLmHeadsKV * kLmHeadDim));
    auto* v_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * (kLmHeadsKV * kLmHeadDim));
    auto* attn_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * (kLmHeadsQ * kLmHeadDim));
    auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * kLmHidden);

    auto* gate_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * kLmIntermediate);
    auto* up_dev = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_suf) * kLmIntermediate);

    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(hidden_dev, suf_emb_host.data(), suf_emb_host.size() * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice, stream));
    H3CUDA_CUDA_CHECK(
        cudaMemcpyAsync(cos_dev, cos_host.data(), cos_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    H3CUDA_CUDA_CHECK(
        cudaMemcpyAsync(sin_dev, sin_host.data(), sin_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    const std::size_t kv_half_elems = static_cast<std::size_t>(P) * kLmHeadsKV * kLmHeadDim;
    const auto* kv_base = cache.kv_slab.data<__nv_bfloat16>();

    for (int l = 0; l < kLmNumLayers; ++l) {
      const LmLayer& ly = impl_->layers[l];
      rmsnorm_bf16(hidden_dev, ly.input_layernorm, norm_dev, S_suf, kLmHidden, kLmRmsEps, stream);
      if (ly.q_proj.is_fp8 || ly.k_proj.is_fp8 || ly.v_proj.is_fp8) {
        quantize_bf16_to_fp8_tensor(norm_dev, x_fp8, x_scale, static_cast<int64_t>(S_suf) * kLmHidden, stream);
      }
      run_linear(ly.q_proj, norm_dev, x_fp8, x_scale, q_dev, S_suf, blas, stream);
      run_linear(ly.k_proj, norm_dev, x_fp8, x_scale, k_dev, S_suf, blas, stream);
      run_linear(ly.v_proj, norm_dev, x_fp8, x_scale, v_dev, S_suf, blas, stream);

      qwen3vl_kernels::qwen3_qk_norm_mrope_bf16(q_dev, k_dev, ly.q_norm, ly.k_norm, cos_dev, sin_dev, S_suf, kLmHeadsQ,
                                                kLmHeadsKV, kLmRmsEps, stream);

      const __nv_bfloat16* k_pre = kv_base + static_cast<std::size_t>(l) * (2ULL * kv_half_elems);
      const __nv_bfloat16* v_pre = k_pre + kv_half_elems;
      qwen3vl_kernels::causal_gqa_suffix_attn_bf16(q_dev, k_pre, v_pre, k_dev, v_dev, attn_out, P, S_suf, kLmHeadsQ,
                                                   kLmHeadsKV, kLmHeadDim, stream);

      run_layer_post_attn(ly, S_suf, hidden_dev, norm_dev, x_fp8, x_scale, attn_out, proj_out, gate_dev, up_dev);
    }

    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(out.hidden_states.data() + static_cast<std::size_t>(P) * kLmHidden, hidden_dev,
                                    static_cast<std::size_t>(S_suf) * kLmHidden * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToHost, stream));
    H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
  }

  // =========================================================================
  // FULL PREFILL PATH (T2V or Vision-Prefix Cache MISS)
  // =========================================================================
  impl_->last_used_prefix_kv = false;

  // 1. Run Vision Tower on all reference images (for fl2va / ref2va).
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

  if (is_ref2va_audio_prefix) {
    for (int j = 0; j < num_ref_audios; ++j) {
      push_text("<Audio " + std::to_string(j + 1) + ">: ");
    }
  }

  const int prefix_len = static_cast<int>(token_ids.size());
  const int prefix_next_pos = cur_pos;

  push_text(prompt);

  if (token_ids.empty()) {
    // Guarantee at least 1 token so downstream kernels never see S=0.
    push_text(" ");
  }

  const int S = static_cast<int>(token_ids.size());

  // 3. Precompute Qwen3-VL Interleaved 3D M-RoPE table [S, 64] (mrope_section = [24, 20, 20]).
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

  // Decide whether to record 50-layer vision-prefix KV cache (only if >= 1 GiB VRAM headroom remains).
  bool save_prefix_kv = can_use_prefix_cache && prefix_len > 0 && prefix_len <= 2048;
  const std::size_t kv_half_elems = static_cast<std::size_t>(prefix_len) * kLmHeadsKV * kLmHeadDim;
  const std::size_t kv_slab_bytes =
      static_cast<std::size_t>(kLmNumLayers) * 2ULL * kv_half_elems * sizeof(__nv_bfloat16);
  if (save_prefix_kv) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        (free_b + impl_->prefix_kv.kv_slab.bytes()) < (kv_slab_bytes + (1ULL << 30))) {
      save_prefix_kv = false;
    } else {
      impl_->prefix_kv.valid = false;
      if (impl_->prefix_kv.kv_slab.bytes() < kv_slab_bytes) {
        impl_->prefix_kv.kv_slab.alloc(kv_slab_bytes);
      }
    }
  }

  // 4. Gather host embeddings + allocate working tensors on Arena and run LM layers 0..49!
  auto emb_host = impl_->gather_embeddings_host(token_ids, 0, S);

  Arena::Scope sc(arena);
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

  H3CUDA_CUDA_CHECK(cudaMemcpyAsync(hidden_dev, emb_host.data(), emb_host.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream));
  H3CUDA_CUDA_CHECK(
      cudaMemcpyAsync(cos_dev, cos_host.data(), cos_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  H3CUDA_CUDA_CHECK(
      cudaMemcpyAsync(sin_dev, sin_host.data(), sin_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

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

  auto* kv_base = save_prefix_kv ? impl_->prefix_kv.kv_slab.data<__nv_bfloat16>() : nullptr;

  // Forward layers 0..49 -> returns UNNORMALIZED hidden_states[50]
  for (int l = 0; l < kLmNumLayers; ++l) {
    const LmLayer& ly = impl_->layers[l];

    // Pre-attention RMSNorm + quantize once for Q, K, V
    rmsnorm_bf16(hidden_dev, ly.input_layernorm, norm_dev, S, kLmHidden, kLmRmsEps, stream);
    if (ly.q_proj.is_fp8 || ly.k_proj.is_fp8 || ly.v_proj.is_fp8) {
      quantize_bf16_to_fp8_tensor(norm_dev, x_fp8, x_scale, static_cast<int64_t>(S) * kLmHidden, stream);
    }

    run_linear(ly.q_proj, norm_dev, x_fp8, x_scale, q_dev, S, blas, stream);
    run_linear(ly.k_proj, norm_dev, x_fp8, x_scale, k_dev, S, blas, stream);
    run_linear(ly.v_proj, norm_dev, x_fp8, x_scale, v_dev, S, blas, stream);

    // Per-head QK-RMSNorm + Interleaved 3D M-RoPE
    qwen3vl_kernels::qwen3_qk_norm_mrope_bf16(q_dev, k_dev, ly.q_norm, ly.k_norm, cos_dev, sin_dev, S, kLmHeadsQ,
                                              kLmHeadsKV, kLmRmsEps, stream);

    // Save prefix KV [0..prefix_len) for future prompt iterations sharing these ref images (~4 MB D2D/layer).
    if (save_prefix_kv) {
      __nv_bfloat16* k_pre = kv_base + static_cast<std::size_t>(l) * (2ULL * kv_half_elems);
      __nv_bfloat16* v_pre = k_pre + kv_half_elems;
      const std::size_t kv_half_bytes = kv_half_elems * sizeof(__nv_bfloat16);
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(k_pre, k_dev, kv_half_bytes, cudaMemcpyDeviceToDevice, stream));
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(v_pre, v_dev, kv_half_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    // Causal GQA Attention (64Q / 8KV, head_dim=128) via Blackwell dense attention kernel
    {
      Arena::Scope attn_sc(arena);
      attend_dense_sm120(q_dev, k_dev, v_dev, attn_out, /*B=*/1, /*S_q=*/S, /*S_k=*/S, kLmHeadsQ, kLmHeadsKV,
                         kLmHeadDim, /*valid_len=*/S, /*causal=*/true, arena, stream);
    }

    run_layer_post_attn(ly, S, hidden_dev, norm_dev, x_fp8, x_scale, attn_out, proj_out, gate_dev, up_dev);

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

  if (save_prefix_kv) {
    impl_->prefix_kv.key = std::move(prefix_key);
    impl_->prefix_kv.prefix_len = prefix_len;
    impl_->prefix_kv.next_pos = prefix_next_pos;
    impl_->prefix_kv.prefix_tags.assign(out.token_tags.begin(), out.token_tags.begin() + prefix_len);
    impl_->prefix_kv.prefix_hidden_50.assign(out.hidden_states.begin(),
                                             out.hidden_states.begin() + static_cast<std::size_t>(prefix_len) * kLmHidden);
    impl_->prefix_kv.valid = true;
  }

  return out;
}

}  // namespace h3cuda
