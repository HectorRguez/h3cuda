#include "models/vae/video_vae.h"

#include "attn/attn.h"
#include "core/cuda_utils.h"
#include "core/fp8_fused_sm120.h"
#include "core/fp8_gemm.h"
#include "core/ops.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3cuda {

namespace vae_kernels {
void scatter_patches_and_suffix_bf16(const float* embedded, const float* reg_tokens_f32, __nv_bfloat16* x_out,
                                     int B_batch, int num_patches, int num_reg, int D, cudaStream_t stream);
void rmsnorm_bf16_to_fp8(const __nv_bfloat16* x, const float* weight, __nv_fp8_e4m3* out_fp8, float* out_scale,
                         float* inv_rms_buf, int M, int D, float eps, cudaStream_t stream,
                         float* delayed_scale_out = nullptr);
void rmsnorm_bf16_to_fp8_delayed(const __nv_bfloat16* x, const float* weight, __nv_fp8_e4m3* out_fp8,
                                 const float* scale_cur, float* amax_next, int M, int D, float eps,
                                 cudaStream_t stream);
void residual_layerscale_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const float* scale, int M, int D,
                                  cudaStream_t stream);
void residual_layerscale_rmsnorm_bf16_to_fp8_delayed(__nv_bfloat16* x, const __nv_bfloat16* y, const float* layer_scale,
                                                     const float* norm_weight, __nv_fp8_e4m3* out_fp8,
                                                     const float* scale_cur, float* amax_next, int M, int D, float eps,
                                                     cudaStream_t stream);
void quantize_bf16_to_fp8_delayed(const __nv_bfloat16* x, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                                  float* amax_next, int64_t numel, cudaStream_t stream);
void record_delayed_scale(const float* exact_scale, float* delayed_scale_out, cudaStream_t stream);
void swiglu_to_fp8_fast(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, float* out_scale, int M, int D,
                        cudaStream_t stream, float* delayed_scale_out = nullptr);
void swiglu_to_fp8_delayed(const __nv_bfloat16* gate_up, __nv_fp8_e4m3* out_fp8, const float* scale_cur,
                           float* amax_next, int M, int D, cudaStream_t stream);
void update_delayed_scales(float* scale_cur, float* amax_next, int num_slots, cudaStream_t stream);
void layernorm_strip_suffix_bf16(const __nv_bfloat16* x, const float* weight, const float* bias, __nv_bfloat16* out,
                                 int B_batch, int num_patches, int num_suffix, int D, float eps, cudaStream_t stream);
void unpack_vit3d_patches_batched_bf16(const __nv_bfloat16* proj_out, __nv_bfloat16* tile_bf16, int B_batch, int T_t,
                                       int H_t, int W_t, cudaStream_t stream);
void blend_and_place_tile_bf16(const __nv_bfloat16* curr_tile, const __nv_bfloat16* prev_row_bottom,
                               const __nv_bfloat16* left_tile_right, __nv_bfloat16* canvas, int F, int tile_h,
                               int tile_w, int keep_h, int keep_w, int y_ov_prev, int x_ov_prev, int y_start,
                               int x_start, int full_h, int full_w, cudaStream_t stream);
void extract_tile_bottom_bf16(const __nv_bfloat16* curr_tile, __nv_bfloat16* dst_bottom, int F, int tile_h, int tile_w,
                              int y_ov, cudaStream_t stream);
void extract_tile_right_bf16(const __nv_bfloat16* curr_tile, __nv_bfloat16* dst_right, int F, int tile_h, int tile_w,
                             int x_ov, cudaStream_t stream);
void temporal_blend_bf16(__nv_bfloat16* chunk_frames, const __nv_bfloat16* prev_overlap, int overlap_frames, int H,
                         int W, cudaStream_t stream);
void imagenet_denorm_bf16_to_u8(const __nv_bfloat16* frames_bf16, uint8_t* out_u8, int num_frames, int H, int W,
                                cudaStream_t stream);
void imagenet_denorm_bf16_to_yuv420p(const __nv_bfloat16* frames_bf16, uint8_t* out_yuv420p, int num_frames, int H,
                                     int W, cudaStream_t stream);
void imagenet_norm_u8_to_hwc_f32(const uint8_t* rgb_u8, float* out_hwc, int H, int W, cudaStream_t stream);
void extract_hwc_tile_f32(const float* full_hwc, float* tile_hwc, int full_w, int y0, int x0, int tile_h, int tile_w,
                          int C, cudaStream_t stream);
void groupnorm_silu_hwc_f32(const float* x, const float* weight, const float* bias, float* out, int HW, int C,
                            int num_groups, float eps, cudaStream_t stream);
void im2col_hwc_3x3_reflect_f32(const float* x_hwc, float* col, int H_in, int W_in, int C_in, int W_out, int row_start,
                                int row_count, int stride, int pad_top, int pad_left, cudaStream_t stream);
void add_f32(float* dst, const float* a, const float* b, int64_t numel, cudaStream_t stream);
void unpatchify_denorm_latents_f32(const float* patch_latents, float* z_thwc, int latent_t, int T_padded,
                                   int H_lat, int W_lat, cudaStream_t stream);
void pack_tile_batch_latents_f32(const float* z_thwc, float* tile_in, const int* tile_y0, const int* tile_x0,
                                 int B_batch, int t0, int T_t, int H_t, int W_t, int H_lat, int W_lat,
                                 cudaStream_t stream);
}  // namespace vae_kernels

namespace {

constexpr int kLatentCh = 24;
constexpr int kSpatialRatio = 16;
constexpr int kTemporalRatio = 4;
constexpr int kClipLength = 17;
constexpr int kTokenDrop = 3;
constexpr int kFramePrePad = 3;       // (-17) % 4
constexpr int kTokensChunkSize = 5;   // ceil(17 / 4)
constexpr int kTokenOverlap = 2;      // (-3) % 5
constexpr int kFrameOverlap = 5;      // 2 * 4 - 3
constexpr int kChunkDecFrames = 20;   // 5 * 4
constexpr int kTileSize = 256;
constexpr int kTileOverlapMin = 64;
constexpr int kMaxTileBatch = 14;

constexpr int kNumLayers = 36;
constexpr int kEmbedDim = 2048;
constexpr int kNumHeads = 32;
constexpr int kDimHead = 64;
constexpr int kFfnDim = 8192;
constexpr int kNumRegTokens = 4;
constexpr int kNumSuffixTokens = 5;  // 4 register + 1 zero cls
constexpr int kRotDim = 48;          // 0.75 * 64
constexpr float kRopeTheta = 100.0f;
constexpr float kVitEps = 1e-5f;
constexpr float kEncGnEps = 1e-6f;
constexpr int kEncGnGroups = 32;

// Exact official 24-channel normalization constants from MiniMaxAI/MiniMax-H3 video_vae/config.json.
constexpr float kVideoLatentsMean[24] = {
    0.858090341091156f,   -0.9606591463088989f,  1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f,  0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f,  0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f, 0.7056031823158264f};

constexpr float kVideoLatentsStd[24] = {
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f,  0.9653137922286987f, 1.0569885969161987f,
    0.841948926448822f,  0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
    2.961095094680786f,  2.7694199085235596f, 3.0496184825897217f, 2.1088054180145264f,
    3.276226282119751f,  3.1627357006073f,    2.2816812992095947f, 2.6127843856811523f};

struct TileSplit {
  std::vector<int> starts;
  std::vector<int> lens;
  std::vector<int> overlaps;
};

// Exact port of AutoencoderKL.split_tiles from MiniMaxAI/MiniMax-H3.
TileSplit split_tiles(int input_len, int tile_size = kTileSize, int overlap_min = kTileOverlapMin) {
  TileSplit out;
  if (tile_size >= input_len) {
    out.starts = {0};
    out.lens = {input_len};
    return out;
  }
  int N = (input_len + tile_size - 1) / tile_size;
  std::vector<int> overlaps;
  int remaining = 0;
  while (true) {
    overlaps.assign(N - 1, overlap_min);
    remaining = tile_size * N - (N - 1) * overlap_min - input_len;
    if (remaining < 0) {
      ++N;
    } else {
      break;
    }
  }
  int remaining_units = remaining / kSpatialRatio;
  for (int i = 0; i < remaining_units; ++i) {
    overlaps[i % (N - 1)] += kSpatialRatio;
  }
  out.starts.reserve(N);
  out.starts.push_back(0);
  for (int i = 0; i < N - 1; ++i) {
    out.starts.push_back(out.starts.back() + tile_size - overlaps[i]);
  }
  out.lens.assign(N, tile_size);
  out.overlaps = std::move(overlaps);
  return out;
}

inline __nv_bfloat16 float_to_bf16_host(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  bits += rounding_bias;
  uint16_t b16 = static_cast<uint16_t>(bits >> 16);
  __nv_bfloat16 out;
  std::memcpy(static_cast<void*>(&out), &b16, sizeof(out));
  return out;
}

std::vector<__nv_bfloat16> build_vit3d_rope_table_bf16(int T_t, int H_t, int W_t) {
  // Exact RotaryEmbeddingND(dim=48, rotary_base=100.0, n_dim=3, use_angle=True)
  // + create_token_ids((T_t, H_t, W_t), id_type="length_normalized") + 5 zero suffix tokens.
  const int num_patches = T_t * H_t * W_t;
  const int N = num_patches + kNumSuffixTokens;
  std::vector<__nv_bfloat16> table(static_cast<std::size_t>(N) * kRotDim);

  constexpr int kAxisFreqs = kRotDim / 6;  // 8 frequencies per axis (24 cos + 24 sin)
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  double inv_freq[kAxisFreqs];
  for (int k = 0; k < kAxisFreqs; ++k) {
    double exp_v = static_cast<double>(k) * (6.0 / static_cast<double>(kRotDim));
    inv_freq[k] = 1.0 / std::pow(static_cast<double>(kRopeTheta), exp_v);
  }

  for (int t = 0; t < T_t; ++t) {
    double ct = 2.0 * ((static_cast<double>(t) + 0.5) / static_cast<double>(T_t)) - 1.0;
    for (int h = 0; h < H_t; ++h) {
      double ch = 2.0 * ((static_cast<double>(h) + 0.5) / static_cast<double>(H_t)) - 1.0;
      for (int w = 0; w < W_t; ++w) {
        double cw = 2.0 * ((static_cast<double>(w) + 0.5) / static_cast<double>(W_t)) - 1.0;
        int row = (t * H_t + h) * W_t + w;
        __nv_bfloat16* dst = table.data() + static_cast<std::size_t>(row) * kRotDim;
        for (int k = 0; k < kAxisFreqs; ++k) {
          double at = kTwoPi * ct * inv_freq[k];
          double ah = kTwoPi * ch * inv_freq[k];
          double aw = kTwoPi * cw * inv_freq[k];
          // cos[0..23] = [t_0..t_7, h_0..h_7, w_0..w_7]
          dst[0 + k] = float_to_bf16_host(static_cast<float>(std::cos(at)));
          dst[8 + k] = float_to_bf16_host(static_cast<float>(std::cos(ah)));
          dst[16 + k] = float_to_bf16_host(static_cast<float>(std::cos(aw)));
          // sin[24..47] = [t_0..t_7, h_0..h_7, w_0..w_7]
          dst[24 + 0 + k] = float_to_bf16_host(static_cast<float>(std::sin(at)));
          dst[24 + 8 + k] = float_to_bf16_host(static_cast<float>(std::sin(ah)));
          dst[24 + 16 + k] = float_to_bf16_host(static_cast<float>(std::sin(aw)));
        }
      }
    }
  }

  // Suffix tokens (4 register + 1 cls) have coords (0, 0, 0) -> cos=1, sin=0.
  const __nv_bfloat16 bf1 = float_to_bf16_host(1.0f);
  const __nv_bfloat16 bf0 = float_to_bf16_host(0.0f);
  for (int s = 0; s < kNumSuffixTokens; ++s) {
    __nv_bfloat16* dst = table.data() + static_cast<std::size_t>(num_patches + s) * kRotDim;
    for (int k = 0; k < kRotDim / 2; ++k) {
      dst[k] = bf1;
      dst[kRotDim / 2 + k] = bf0;
    }
  }
  return table;
}

struct FP8Linear {
  FP8Weight w{};
  __nv_bfloat16* bias = nullptr;
};

struct F32Linear {
  DeviceBuffer weight_buf;
  DeviceBuffer bias_buf;
  int N = 0;
  int K = 0;
};

struct BF16Linear {
  DeviceBuffer weight_buf;
  DeviceBuffer bias_buf;
  int N = 0;
  int K = 0;
};

struct VitBlockWeights {
  DeviceBuffer norm1_w;
  FP8Linear to_qkv;
  FP8Linear to_out;
  DeviceBuffer scale1;
  DeviceBuffer norm2_w;
  FP8Linear ff_w1;
  FP8Linear ff_w2;
  DeviceBuffer scale2;
};

struct EncConv3x3 {
  DeviceBuffer weight;  // [C_out, 9 * C_in] FP32 (extracted kt=2 slice, transposed [C_out, 3, 3, C_in])
  DeviceBuffer bias;    // [C_out] FP32
  int c_in = 0;
  int c_out = 0;
};

struct EncConv1x1 {
  DeviceBuffer weight;  // [C_out, C_in] FP32
  DeviceBuffer bias;    // [C_out] FP32
  int c_in = 0;
  int c_out = 0;
};

struct EncGN {
  DeviceBuffer weight;
  DeviceBuffer bias;
  int channels = 0;
};

struct EncResBlock {
  EncGN norm1;
  EncConv3x3 conv1;
  EncGN norm2;
  EncConv3x3 conv2;
  bool has_shortcut = false;
  EncConv1x1 shortcut;
};

struct EncLevel {
  EncResBlock blocks[2];
  bool has_downsample = false;
  EncConv3x3 downsample;
};

void upload_f32(const SafeTensorsReader& r, const std::string& key, DeviceBuffer& dst, cudaStream_t stream) {
  auto vec = r.load_f32(key);
  dst.copy_from_host(vec.data(), vec.size() * sizeof(float), stream);
}

void upload_bf16_from_f32(const SafeTensorsReader& r, const std::string& key, DeviceBuffer& dst, cudaStream_t stream) {
  auto vec = r.load_f32(key);
  std::vector<__nv_bfloat16> bf(vec.size());
  for (std::size_t i = 0; i < vec.size(); ++i) bf[i] = float_to_bf16_host(vec[i]);
  dst.copy_from_host(bf.data(), bf.size() * sizeof(__nv_bfloat16), stream);
}

bool find_scale_key(const SafeTensorsReader& r, const std::string& prefix, std::string& out_key) {
  const std::array<std::string, 5> candidates = {
      prefix + ".weight_scale",
      prefix + ".scale",
      prefix + ".weight.scale",
      prefix + ".weight_scale_inv",
      prefix + ".scale_weight",
  };
  for (const auto& c : candidates) {
    if (r.has(c)) {
      out_key = c;
      return true;
    }
  }
  return false;
}

struct VitFp8SlabBuilder {
  uint8_t* base = nullptr;
  std::size_t offset = 0;
  std::vector<SafeTensorsReader::DeviceCopyItem> batch;
  std::vector<std::pair<void*, std::vector<uint8_t>>> host_uploads;

  template <typename T>
  T* alloc_slice(std::size_t count) {
    const std::size_t off = align_up(offset, 256);
    offset = off + count * sizeof(T);
    return base ? reinterpret_cast<T*>(base + off) : nullptr;
  }
};

void load_fp8_linear_slab(const SafeTensorsReader& r, const std::string& prefix, int expected_N, int expected_K,
                          FP8Linear& out, VitFp8SlabBuilder& sb, DeviceBuffer& tmp_f32_dev, cudaStream_t stream) {
  const std::string wkey = prefix + ".weight";
  const std::string bkey = prefix + ".bias";
  const TensorMeta& wm = r.meta(wkey);
  if (wm.shape.size() != 2 || wm.shape[0] != expected_N || wm.shape[1] != expected_K) {
    throw std::runtime_error("VideoVAE: unexpected weight shape for " + wkey);
  }
  out.w.N = expected_N;
  out.w.K = expected_K;
  out.w.per_channel = false;

  const std::size_t numel = static_cast<std::size_t>(expected_N) * expected_K;
  __nv_fp8_e4m3* w_dst = sb.alloc_slice<__nv_fp8_e4m3>(numel);
  float* s_dst = sb.alloc_slice<float>(1);
  const bool has_bias = r.has(bkey);
  __nv_bfloat16* b_dst = has_bias ? sb.alloc_slice<__nv_bfloat16>(static_cast<std::size_t>(expected_N)) : nullptr;

  if (sb.base == nullptr) return;

  out.w.data = w_dst;
  out.w.scale = s_dst;
  out.bias = b_dst;

  if (wm.dtype == DType::FP8_E4M3) {
    sb.batch.push_back(SafeTensorsReader::DeviceCopyItem{wkey, w_dst});
    std::string skey;
    if (!find_scale_key(r, prefix, skey)) {
      throw std::runtime_error("VideoVAE: FP8 weight " + wkey + " missing scale tensor");
    }
    const TensorMeta& sm = r.meta(skey);
    if (sm.dtype == DType::FP32 && sm.numel() == 1) {
      sb.batch.push_back(SafeTensorsReader::DeviceCopyItem{skey, s_dst});
    } else {
      auto sv = r.load_f32(skey);
      if (sv.empty()) throw std::runtime_error("VideoVAE: empty scale tensor " + skey);
      std::vector<uint8_t> raw(sizeof(float));
      std::memcpy(raw.data(), &sv[0], sizeof(float));
      sb.host_uploads.emplace_back(s_dst, std::move(raw));
    }
  } else {
    auto wf = r.load_f32(wkey);
    tmp_f32_dev.copy_from_host(wf.data(), wf.size() * sizeof(float), stream);
    quantize_f32_to_fp8_tensor(tmp_f32_dev.data<float>(), w_dst, s_dst, static_cast<int64_t>(numel), stream);
    H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  if (has_bias) {
    const TensorMeta& bm = r.meta(bkey);
    if (bm.dtype == DType::BF16) {
      sb.batch.push_back(SafeTensorsReader::DeviceCopyItem{bkey, b_dst});
    } else {
      auto vec = r.load_f32(bkey);
      std::vector<uint8_t> raw(vec.size() * sizeof(__nv_bfloat16));
      auto* bp = reinterpret_cast<__nv_bfloat16*>(raw.data());
      for (std::size_t i = 0; i < vec.size(); ++i) bp[i] = float_to_bf16_host(vec[i]);
      sb.host_uploads.emplace_back(b_dst, std::move(raw));
    }
  }
}

void load_f32_linear(const SafeTensorsReader& r, const std::string& prefix, int expected_N, int expected_K,
                     F32Linear& out, cudaStream_t stream) {
  auto wf = r.load_f32(prefix + ".weight");
  if (static_cast<int64_t>(wf.size()) != static_cast<int64_t>(expected_N) * expected_K) {
    throw std::runtime_error("VideoVAE: unexpected linear weight size for " + prefix);
  }
  out.N = expected_N;
  out.K = expected_K;
  out.weight_buf.copy_from_host(wf.data(), wf.size() * sizeof(float), stream);
  upload_f32(r, prefix + ".bias", out.bias_buf, stream);
}

void load_bf16_linear(const SafeTensorsReader& r, const std::string& prefix, int expected_N, int expected_K,
                      BF16Linear& out, cudaStream_t stream) {
  auto wf = r.load_f32(prefix + ".weight");
  if (static_cast<int64_t>(wf.size()) != static_cast<int64_t>(expected_N) * expected_K) {
    throw std::runtime_error("VideoVAE: unexpected linear weight size for " + prefix);
  }
  out.N = expected_N;
  out.K = expected_K;
  std::vector<__nv_bfloat16> wb(wf.size());
  for (std::size_t i = 0; i < wf.size(); ++i) wb[i] = float_to_bf16_host(wf[i]);
  out.weight_buf.copy_from_host(wb.data(), wb.size() * sizeof(__nv_bfloat16), stream);
  upload_bf16_from_f32(r, prefix + ".bias", out.bias_buf, stream);
}

// Loads CausalConv3d weight [C_out, C_in, kT=3, 3, 3] for T=1 inference:
// With causal temporal zero-padding of (kT-1)=2 zeros in front of the single frame x_0,
// conv([0, 0, x_0], [w_0, w_1, w_2]) = x_0 * w_2 identically.
// Reorders slice kt=2 from [C_out, C_in, 3, 3] -> [C_out, 9, C_in] for coalesced HWC im2col + gemm_f32_tn.
void load_enc_conv3x3(const SafeTensorsReader& r, const std::string& prefix, EncConv3x3& out, cudaStream_t stream) {
  const std::string wkey = prefix + ".weight";
  const TensorMeta& wm = r.meta(wkey);
  if (wm.shape.size() != 5 || wm.shape[2] != 3 || wm.shape[3] != 3 || wm.shape[4] != 3) {
    throw std::runtime_error("VideoVAE: unexpected 3D conv shape for " + wkey);
  }
  const int c_out = static_cast<int>(wm.shape[0]);
  const int c_in = static_cast<int>(wm.shape[1]);
  auto wf = r.load_f32(wkey);

  std::vector<float> reordered(static_cast<std::size_t>(c_out) * 9 * c_in);
  for (int oc = 0; oc < c_out; ++oc) {
    for (int ic = 0; ic < c_in; ++ic) {
      // kt = 2 slice of [oc, ic, kt, kh, kw]
      const std::size_t src_base = ((static_cast<std::size_t>(oc) * c_in + ic) * 3 + 2) * 9;
      for (int tap = 0; tap < 9; ++tap) {
        reordered[(static_cast<std::size_t>(oc) * 9 + tap) * c_in + ic] = wf[src_base + tap];
      }
    }
  }
  out.c_in = c_in;
  out.c_out = c_out;
  out.weight.copy_from_host(reordered.data(), reordered.size() * sizeof(float), stream);
  upload_f32(r, prefix + ".bias", out.bias, stream);
}

void load_enc_conv1x1(const SafeTensorsReader& r, const std::string& prefix, EncConv1x1& out, cudaStream_t stream) {
  const std::string wkey = prefix + ".weight";
  const TensorMeta& wm = r.meta(wkey);
  const int c_out = static_cast<int>(wm.shape[0]);
  const int c_in = static_cast<int>(wm.shape[1]);
  auto wf = r.load_f32(wkey);
  if (static_cast<int64_t>(wf.size()) != static_cast<int64_t>(c_out) * c_in) {
    throw std::runtime_error("VideoVAE: unexpected 1x1 conv shape for " + wkey);
  }
  out.c_in = c_in;
  out.c_out = c_out;
  out.weight.copy_from_host(wf.data(), wf.size() * sizeof(float), stream);
  upload_f32(r, prefix + ".bias", out.bias, stream);
}

void load_enc_gn(const SafeTensorsReader& r, const std::string& prefix, EncGN& out, cudaStream_t stream) {
  const TensorMeta& wm = r.meta(prefix + ".weight");
  out.channels = static_cast<int>(wm.shape[0]);
  upload_f32(r, prefix + ".weight", out.weight, stream);
  upload_f32(r, prefix + ".bias", out.bias, stream);
}

class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  ~PinnedBuffer() { free(); }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  PinnedBuffer(PinnedBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_) {
    o.ptr_ = nullptr;
    o.bytes_ = 0;
  }
  PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
    if (this != &o) {
      free();
      ptr_ = o.ptr_;
      bytes_ = o.bytes_;
      o.ptr_ = nullptr;
      o.bytes_ = 0;
    }
    return *this;
  }

  void alloc(std::size_t bytes) {
    if (bytes == 0) {
      free();
      return;
    }
    if (bytes <= bytes_ && ptr_) return;
    free();
    H3CUDA_CUDA_CHECK(cudaHostAlloc(&ptr_, bytes, cudaHostAllocDefault));
    bytes_ = bytes;
  }

  void free() noexcept {
    if (ptr_) {
      cudaFreeHost(ptr_);
      ptr_ = nullptr;
      bytes_ = 0;
    }
  }

  template <typename T = void>
  T* data() noexcept {
    return reinterpret_cast<T*>(ptr_);
  }
  template <typename T = void>
  const T* data() const noexcept {
    return reinterpret_cast<const T*>(ptr_);
  }
  std::size_t bytes() const noexcept { return bytes_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

class CudaEvent {
 public:
  CudaEvent() { H3CUDA_CUDA_CHECK(cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming)); }
  ~CudaEvent() {
    if (ev_) cudaEventDestroy(ev_);
  }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  cudaEvent_t get() const noexcept { return ev_; }
  operator cudaEvent_t() const noexcept { return ev_; }
  void record(cudaStream_t stream) const { H3CUDA_CUDA_CHECK(cudaEventRecord(ev_, stream)); }
  void sync() const { H3CUDA_CUDA_CHECK(cudaEventSynchronize(ev_)); }

 private:
  cudaEvent_t ev_ = nullptr;
};

}  // namespace

struct VideoVAE::Impl {
  // Single contiguous VRAM slab for all 36 ViT3D block FP8 weights, scales & BF16 biases (eliminates ~432 cudaMallocs).
  DeviceBuffer vit_fp8_slab;

  // Decoder weights
  F32Linear post_quant_conv;
  F32Linear x_embedder;
  DeviceBuffer register_tokens;  // [4, 2048] FP32
  std::array<VitBlockWeights, kNumLayers> blocks;
  DeviceBuffer norm_out_w;
  DeviceBuffer norm_out_b;
  BF16Linear proj_out;

  // Encoder weights
  bool has_encoder = false;
  EncConv3x3 enc_conv_in;
  EncLevel enc_levels[6];
  EncGN enc_norm_out;
  EncConv3x3 enc_conv_out;
  EncConv1x1 quant_conv;

  // CUDA-graph-safe batched tile workspace carved deterministically from the shared RenderEngine::arena_
  // (0 permanent VRAM held across renders!).
  struct TileWorkspaceView {
    int max_patches = 0;
    int max_m_pad = 0;
    std::size_t attn_arena_bytes = 0;
    std::uintptr_t arena_base = 0;

    float* d_tile_in_f32 = nullptr;
    float* d_tile_pq_f32 = nullptr;
    __nv_bfloat16* d_x_bf16 = nullptr;
    float* d_embed_f32 = nullptr;  // [total_patches, 2048] FP32 for x_embedder; reused as BF16 norm_out staging
    float* d_inv_rms_f32 = nullptr;
    __nv_fp8_e4m3* d_norm_fp8 = nullptr;
    __nv_fp8_e4m3* d_act_fp8 = nullptr;
    float* d_act_scale = nullptr;
    float* d_act_scale2 = nullptr;
    __nv_bfloat16* d_qkv_bf16 = nullptr;
    __nv_bfloat16* d_attn_out_bf16 = nullptr;
    __nv_bfloat16* d_proj_bf16 = nullptr;
    __nv_bfloat16* d_ffn_up_bf16 = nullptr;
    bool ffn_up_half_width = false;
    __nv_bfloat16* d_tile_proj_bf16 = nullptr;
    __nv_bfloat16* d_tile_rgb_bf16 = nullptr;
    uint8_t* d_attn_scratch = nullptr;
  };

  struct CachedTileGraph {
    int B = 0;
    int T = 0;
    int H = 0;
    int W = 0;
    int max_patches = 0;
    int max_m_pad = 0;
    std::size_t attn_arena_bytes = 0;
    std::uintptr_t arena_base = 0;
    DeviceBuffer rope_table;
    CudaGraphExec graph;
  };
  std::vector<CachedTileGraph> graph_cache;

  // Persistent per-layer delayed-scale FP8 buffers for 1-pass quant inside captured CUDA Graphs:
  // 4 slots/layer: [0]=norm1, [1]=attn_out, [2]=norm2, [3]=swiglu (36 * 4 = 144 floats).
  static constexpr int kDelayedSlotsPerLayer = 4;
  static constexpr int kNumDelayedScales = kNumLayers * kDelayedSlotsPerLayer;
  DeviceBuffer d_delayed_scale_cur;  // [kNumDelayedScales] FP32
  DeviceBuffer d_delayed_amax_next;  // [kNumDelayedScales] FP32
  bool delayed_scales_initialized = false;

  // Persistent pinned host double-buffer + events for async D2H overlap (0 VRAM!).
  PinnedBuffer h_out_u8[2];
  CudaEvent ev_u8_ready[2];
  CudaEvent ev_d2h_done[2];
  CudaStream copy_stream;

  ~Impl() {
    if (copy_stream.get()) {
      cudaStreamSynchronize(copy_stream.get());
    }
  }

  void ensure_delayed_scale_buffers() {
    if (!d_delayed_scale_cur) {
      d_delayed_scale_cur.alloc(static_cast<std::size_t>(kNumDelayedScales) * sizeof(float));
      d_delayed_scale_cur.zero();
    }
    if (!d_delayed_amax_next) {
      d_delayed_amax_next.alloc(static_cast<std::size_t>(kNumDelayedScales) * sizeof(float));
      d_delayed_amax_next.zero();
    }
  }

  void reset_delayed_scales(cudaStream_t stream) {
    ensure_delayed_scale_buffers();
    d_delayed_scale_cur.zero(stream);
    d_delayed_amax_next.zero(stream);
    delayed_scales_initialized = false;
  }

  void ensure_host_output_buffers(std::size_t out_u8_bytes) {
    if (out_u8_bytes > h_out_u8[0].bytes() || out_u8_bytes > h_out_u8[1].bytes()) {
      copy_stream.sync();
      h_out_u8[0].alloc(out_u8_bytes);
      h_out_u8[1].alloc(out_u8_bytes);
    }
  }

  static std::size_t calc_tile_workspace_bytes(int max_patches, int max_m_pad, std::size_t attn_arena_target) {
    const bool half_ffn = supports_fp8_dual_swiglu_sm120(max_m_pad, kFfnDim, kEmbedDim, nullptr, nullptr, nullptr);
    std::size_t total = 0;
    auto add = [&](std::size_t bytes) { total = align_up(total, 256) + bytes; };
    add(static_cast<std::size_t>(max_patches) * kLatentCh * sizeof(float));
    add(static_cast<std::size_t>(max_patches) * kLatentCh * sizeof(float));
    add(static_cast<std::size_t>(max_m_pad) * kEmbedDim * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(max_patches) * kEmbedDim * sizeof(float));
    add(static_cast<std::size_t>(max_m_pad) * sizeof(float));
    add(static_cast<std::size_t>(max_m_pad) * kEmbedDim * sizeof(__nv_fp8_e4m3));
    add(static_cast<std::size_t>(max_m_pad) * kFfnDim * sizeof(__nv_fp8_e4m3));
    add(sizeof(float));
    add(sizeof(float));
    add(static_cast<std::size_t>(max_m_pad) * (3 * kEmbedDim) * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(max_m_pad) * kEmbedDim * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(max_m_pad) * kEmbedDim * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(max_m_pad) * (half_ffn ? kFfnDim : (2 * kFfnDim)) * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(max_patches) * 3072 * sizeof(__nv_bfloat16));
    add(static_cast<std::size_t>(max_patches) * 3072 * sizeof(__nv_bfloat16));
    add(attn_arena_target);
    return align_up(total, 256);
  }

  TileWorkspaceView carve_tile_workspace(Arena& arena, int max_patches, int max_m_pad,
                                         std::size_t attn_arena_target, cudaStream_t stream) {
    ensure_delayed_scale_buffers();
    const bool half_ffn = supports_fp8_dual_swiglu_sm120(max_m_pad, kFfnDim, kEmbedDim, nullptr, nullptr, nullptr);
    TileWorkspaceView ws{};
    ws.max_patches = max_patches;
    ws.max_m_pad = max_m_pad;
    ws.attn_arena_bytes = attn_arena_target;
    ws.arena_base = arena.base_addr();
    ws.ffn_up_half_width = half_ffn;

    ws.d_tile_in_f32 = arena.alloc<float>(static_cast<std::size_t>(max_patches) * kLatentCh);
    ws.d_tile_pq_f32 = arena.alloc<float>(static_cast<std::size_t>(max_patches) * kLatentCh);
    ws.d_x_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(max_m_pad) * kEmbedDim);
    ws.d_embed_f32 = arena.alloc<float>(static_cast<std::size_t>(max_patches) * kEmbedDim);
    ws.d_inv_rms_f32 = arena.alloc<float>(static_cast<std::size_t>(max_m_pad));
    ws.d_norm_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(max_m_pad) * kEmbedDim);
    ws.d_act_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(max_m_pad) * kFfnDim);
    ws.d_act_scale = arena.alloc<float>(1);
    ws.d_act_scale2 = arena.alloc<float>(1);
    ws.d_qkv_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(max_m_pad) * (3 * kEmbedDim));
    ws.d_attn_out_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(max_m_pad) * kEmbedDim);
    ws.d_proj_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(max_m_pad) * kEmbedDim);
    ws.d_ffn_up_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(max_m_pad) *
                                                  (half_ffn ? kFfnDim : (2 * kFfnDim)));
    ws.d_tile_proj_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(max_patches) * 3072);
    ws.d_tile_rgb_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(max_patches) * 3072);
    ws.d_attn_scratch = arena.alloc<uint8_t>(attn_arena_target);

    // Zero padding tails of FP8 activation buffers once per video decode so padded rows [total_tokens..M_fp8) stay NaN-free.
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(ws.d_norm_fp8, 0,
                                    static_cast<std::size_t>(max_m_pad) * kEmbedDim * sizeof(__nv_fp8_e4m3), stream));
    H3CUDA_CUDA_CHECK(cudaMemsetAsync(ws.d_act_fp8, 0,
                                    static_cast<std::size_t>(max_m_pad) * kFfnDim * sizeof(__nv_fp8_e4m3), stream));
    return ws;
  }

  void run_tile_batch_forward(const TileWorkspaceView& ws, int B_batch, int T_t, int H_t, int W_t,
                              const __nv_bfloat16* rope_table, BlasEngine& blas, cudaStream_t stream,
                              bool use_delayed) {
    const int num_patches = T_t * H_t * W_t;
    const int N = num_patches + kNumSuffixTokens;
    const int total_patches = B_batch * num_patches;
    const int total_tokens = B_batch * N;
    // Pad tail of FP8 GEMM activation buffer to multiple of 16 for Blackwell sm_120a cuBLASLt alignment;
    // Q/K/V/O stay contiguous [B_batch, N, 32, 64] with zero inter-tile padding.
    const int M_fp8 = static_cast<int>(align_up(static_cast<std::size_t>(total_tokens), 16));

    Arena attn_arena = Arena::make_view(ws.d_attn_scratch, ws.attn_arena_bytes);

    // 1. post_quant_conv (1x1x1, 24 -> 24, FP32)
    blas.gemm_f32_tn(total_patches, kLatentCh, kLatentCh, ws.d_tile_in_f32,
                     post_quant_conv.weight_buf.data<float>(), ws.d_tile_pq_f32,
                     post_quant_conv.bias_buf.data<float>(), stream);

    // 2. x_embedder (24 -> 2048, FP32) into d_embed_f32 staging buffer
    blas.gemm_f32_tn(total_patches, kEmbedDim, kLatentCh, ws.d_tile_pq_f32,
                     x_embedder.weight_buf.data<float>(), ws.d_embed_f32,
                     x_embedder.bias_buf.data<float>(), stream);

    // 3. Scatter embedded patches + append 4 register_tokens + 1 zero cls_token directly into BF16 residual stream
    vae_kernels::scatter_patches_and_suffix_bf16(ws.d_embed_f32, register_tokens.data<float>(),
                                                 ws.d_x_bf16, B_batch, num_patches, kNumRegTokens,
                                                 kEmbedDim, stream);

    float* scale_cur_base = d_delayed_scale_cur.data<float>();
    float* amax_next_base = d_delayed_amax_next.data<float>();

    // 4. 36 ViT3D Transformer blocks (BF16 residual stream + batched FP8 GEMMs + batched Dense sm_120a Attention)
    if (use_delayed) {
      // Layer 0 norm1 (1-pass delayed-scale RMSNorm -> FP8); layers 1..35 norm1 are fused with previous MLP residual.
      vae_kernels::rmsnorm_bf16_to_fp8_delayed(ws.d_x_bf16, blocks[0].norm1_w.data<float>(),
                                               ws.d_norm_fp8, scale_cur_base + 0, amax_next_base + 0,
                                               total_tokens, kEmbedDim, kVitEps, stream);
      for (int l = 0; l < kNumLayers; ++l) {
        const auto& blk = blocks[l];
        const int base = l * kDelayedSlotsPerLayer;

        // Attention sub-block (d_norm_fp8 holds norm1(x) quantized with scale_cur_base[base + 0]):
        // P6 fuses delayed-scale FP8 quantization directly into attention epilogue -> writes d_norm_fp8 directly!
        blas.gemm_fp8_tn(M_fp8, 3 * kEmbedDim, kEmbedDim, ws.d_norm_fp8, scale_cur_base + base + 0,
                         blk.to_qkv.w.data, blk.to_qkv.w.scale, ws.d_qkv_bf16, blk.to_qkv.bias,
                         stream);
        {
          Arena::Scope attn_scope(attn_arena);
          attend_dense_from_qkv_d64_delayed_fp8_sm120(
              ws.d_qkv_bf16, rope_table, kRotDim, ws.d_norm_fp8, scale_cur_base + base + 1,
              amax_next_base + base + 1, 448.0f / 1.20f, /*B=*/B_batch, /*N=*/N,
              /*H=*/kNumHeads, kVitEps, attn_arena, stream);
        }
        blas.gemm_fp8_tn(M_fp8, kEmbedDim, kEmbedDim, ws.d_norm_fp8, scale_cur_base + base + 1,
                         blk.to_out.w.data, blk.to_out.w.scale, ws.d_proj_bf16, blk.to_out.bias,
                         stream);

        // Fused Residual1 + Norm2 -> FP8 (1-pass!)
        vae_kernels::residual_layerscale_rmsnorm_bf16_to_fp8_delayed(
            ws.d_x_bf16, ws.d_proj_bf16, blk.scale1.data<float>(),
            blk.norm2_w.data<float>(), ws.d_norm_fp8, scale_cur_base + base + 2,
            amax_next_base + base + 2, total_tokens, kEmbedDim, kVitEps, stream);

        // FFN (SwiGLU) sub-block: fused sm_120a TMA DualSwiGLU reads d_norm_fp8 and writes d_act_fp8 directly!
        const bool use_fused_swiglu =
            supports_fp8_dual_swiglu_sm120(total_tokens, kFfnDim, kEmbedDim, ws.d_norm_fp8, blk.ff_w1.w.data,
                                           ws.d_act_fp8);
        if (use_fused_swiglu) {
          fp8_dual_swiglu_delayed_sm120(total_tokens, kFfnDim, kEmbedDim, ws.d_norm_fp8, scale_cur_base + base + 2,
                                        blk.ff_w1.w.data, blk.ff_w1.w.scale, blk.ff_w1.bias, ws.d_act_fp8,
                                        scale_cur_base + base + 3, amax_next_base + base + 3, 448.0f / 1.20f, stream);
        } else {
          blas.gemm_fp8_tn(M_fp8, 2 * kFfnDim, kEmbedDim, ws.d_norm_fp8, scale_cur_base + base + 2,
                           blk.ff_w1.w.data, blk.ff_w1.w.scale, ws.d_ffn_up_bf16, blk.ff_w1.bias,
                           stream);
          vae_kernels::swiglu_to_fp8_delayed(ws.d_ffn_up_bf16, ws.d_act_fp8,
                                             scale_cur_base + base + 3, amax_next_base + base + 3, total_tokens,
                                             kFfnDim, stream);
        }

        if (l + 1 < kNumLayers) {
          blas.gemm_fp8_tn(M_fp8, kEmbedDim, kFfnDim, ws.d_act_fp8, scale_cur_base + base + 3,
                           blk.ff_w2.w.data, blk.ff_w2.w.scale, ws.d_proj_bf16, blk.ff_w2.bias,
                           stream);
          // Fused Residual2 + Next-Layer Norm1 -> FP8 (1-pass!)
          const int next_norm1_slot = (l + 1) * kDelayedSlotsPerLayer + 0;
          vae_kernels::residual_layerscale_rmsnorm_bf16_to_fp8_delayed(
              ws.d_x_bf16, ws.d_proj_bf16, blk.scale2.data<float>(),
              blocks[l + 1].norm1_w.data<float>(), ws.d_norm_fp8, scale_cur_base + next_norm1_slot,
              amax_next_base + next_norm1_slot, total_tokens, kEmbedDim, kVitEps, stream);
        } else if (supports_fp8_gemm_fused_epilogue_sm120(total_tokens, kEmbedDim, kFfnDim, ws.d_act_fp8,
                                                          blk.ff_w2.w.data, ws.d_x_bf16)) {
          fp8_gemm_layerscale_add_sm120(total_tokens, kEmbedDim, kFfnDim, ws.d_act_fp8, scale_cur_base + base + 3,
                                        blk.ff_w2.w.data, blk.ff_w2.w.scale, blk.ff_w2.bias, blk.scale2.data<float>(),
                                        ws.d_x_bf16, stream);
        } else {
          blas.gemm_fp8_tn(M_fp8, kEmbedDim, kFfnDim, ws.d_act_fp8, scale_cur_base + base + 3,
                           blk.ff_w2.w.data, blk.ff_w2.w.scale, ws.d_proj_bf16, blk.ff_w2.bias,
                           stream);
          vae_kernels::residual_layerscale_add_bf16(ws.d_x_bf16, ws.d_proj_bf16,
                                                    blk.scale2.data<float>(), total_tokens, kEmbedDim, stream);
        }
      }
    } else {
      // Exact 2-pass warmup path (Batch 0 outside CUDA Graph): calibrates all 36 * 4 delayed scales with 1.20x headroom.
      // Layer 0 uses cuBLASLt for to_out/ff_w2 so cuBLASLt autotunes & caches their tactics before graph capture!
      for (int l = 0; l < kNumLayers; ++l) {
        const auto& blk = blocks[l];
        const int base = l * kDelayedSlotsPerLayer;

        // Attention sub-block
        vae_kernels::rmsnorm_bf16_to_fp8(ws.d_x_bf16, blk.norm1_w.data<float>(),
                                         ws.d_norm_fp8, ws.d_act_scale,
                                         ws.d_inv_rms_f32, total_tokens, kEmbedDim, kVitEps, stream,
                                         scale_cur_base + base + 0);
        blas.gemm_fp8_tn(M_fp8, 3 * kEmbedDim, kEmbedDim, ws.d_norm_fp8, ws.d_act_scale,
                         blk.to_qkv.w.data, blk.to_qkv.w.scale, ws.d_qkv_bf16, blk.to_qkv.bias,
                         stream);
        {
          Arena::Scope attn_scope(attn_arena);
          attend_dense_from_qkv_d64_sm120(ws.d_qkv_bf16, rope_table, kRotDim,
                                          ws.d_attn_out_bf16, /*B=*/B_batch, /*N=*/N,
                                          /*H=*/kNumHeads, kVitEps, attn_arena, stream, ws.d_act_scale);
        }
        quantize_bf16_to_fp8_prescaled_sm120(ws.d_attn_out_bf16, ws.d_norm_fp8, ws.d_act_scale,
                                             static_cast<int64_t>(total_tokens) * kEmbedDim, stream);
        vae_kernels::record_delayed_scale(ws.d_act_scale, scale_cur_base + base + 1, stream);
        if (l > 0 && supports_fp8_gemm_fused_epilogue_sm120(total_tokens, kEmbedDim, kEmbedDim, ws.d_norm_fp8,
                                                            blk.to_out.w.data, ws.d_x_bf16)) {
          fp8_gemm_layerscale_add_sm120(total_tokens, kEmbedDim, kEmbedDim, ws.d_norm_fp8, ws.d_act_scale,
                                        blk.to_out.w.data, blk.to_out.w.scale, blk.to_out.bias,
                                        blk.scale1.data<float>(), ws.d_x_bf16, stream);
        } else {
          blas.gemm_fp8_tn(M_fp8, kEmbedDim, kEmbedDim, ws.d_norm_fp8, ws.d_act_scale,
                           blk.to_out.w.data, blk.to_out.w.scale, ws.d_proj_bf16, blk.to_out.bias,
                           stream);
          vae_kernels::residual_layerscale_add_bf16(ws.d_x_bf16, ws.d_proj_bf16,
                                                    blk.scale1.data<float>(), total_tokens, kEmbedDim, stream);
        }

        // FFN (SwiGLU) sub-block
        vae_kernels::rmsnorm_bf16_to_fp8(ws.d_x_bf16, blk.norm2_w.data<float>(),
                                         ws.d_norm_fp8, ws.d_act_scale,
                                         ws.d_inv_rms_f32, total_tokens, kEmbedDim, kVitEps, stream,
                                         scale_cur_base + base + 2);
        const bool use_fused_swiglu =
            supports_fp8_dual_swiglu_sm120(total_tokens, kFfnDim, kEmbedDim, ws.d_norm_fp8, blk.ff_w1.w.data,
                                           ws.d_ffn_up_bf16);
        const float* ff2_scale_ptr = ws.d_act_scale;
        if (use_fused_swiglu) {
          fp8_dual_swiglu_bf16_sm120(total_tokens, kFfnDim, kEmbedDim, ws.d_norm_fp8, ws.d_act_scale,
                                     blk.ff_w1.w.data, blk.ff_w1.w.scale, blk.ff_w1.bias, ws.d_ffn_up_bf16,
                                     ws.d_act_scale2, stream);
          quantize_bf16_to_fp8_prescaled_sm120(ws.d_ffn_up_bf16, ws.d_act_fp8, ws.d_act_scale2,
                                               static_cast<int64_t>(total_tokens) * kFfnDim, stream);
          vae_kernels::record_delayed_scale(ws.d_act_scale2, scale_cur_base + base + 3, stream);
          ff2_scale_ptr = ws.d_act_scale2;
        } else {
          blas.gemm_fp8_tn(M_fp8, 2 * kFfnDim, kEmbedDim, ws.d_norm_fp8, ws.d_act_scale,
                           blk.ff_w1.w.data, blk.ff_w1.w.scale, ws.d_ffn_up_bf16, blk.ff_w1.bias,
                           stream);
          vae_kernels::swiglu_to_fp8_fast(ws.d_ffn_up_bf16, ws.d_act_fp8,
                                          ws.d_act_scale, total_tokens, kFfnDim, stream,
                                          scale_cur_base + base + 3);
        }
        if (l > 0 && supports_fp8_gemm_fused_epilogue_sm120(total_tokens, kEmbedDim, kFfnDim, ws.d_act_fp8,
                                                            blk.ff_w2.w.data, ws.d_x_bf16)) {
          fp8_gemm_layerscale_add_sm120(total_tokens, kEmbedDim, kFfnDim, ws.d_act_fp8, ff2_scale_ptr,
                                        blk.ff_w2.w.data, blk.ff_w2.w.scale, blk.ff_w2.bias, blk.scale2.data<float>(),
                                        ws.d_x_bf16, stream);
        } else {
          blas.gemm_fp8_tn(M_fp8, kEmbedDim, kFfnDim, ws.d_act_fp8, ff2_scale_ptr,
                           blk.ff_w2.w.data, blk.ff_w2.w.scale, ws.d_proj_bf16, blk.ff_w2.bias,
                           stream);
          vae_kernels::residual_layerscale_add_bf16(ws.d_x_bf16, ws.d_proj_bf16,
                                                    blk.scale2.data<float>(), total_tokens, kEmbedDim, stream);
        }
      }
    }

    // 5. norm_out (FP32 internal LayerNorm on patch rows only; drops 5 suffix tokens per tile -> BF16 staging)
    __nv_bfloat16* d_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(ws.d_embed_f32);
    vae_kernels::layernorm_strip_suffix_bf16(ws.d_x_bf16, norm_out_w.data<float>(),
                                             norm_out_b.data<float>(), d_norm_bf16, B_batch, num_patches,
                                             kNumSuffixTokens, kEmbedDim, kVitEps, stream);

    // 6. proj_out (2048 -> 3072 BF16 Tensor Core GEMM)
    blas.gemm_bf16_tn(total_patches, 3072, kEmbedDim, d_norm_bf16, proj_out.weight_buf.data<__nv_bfloat16>(),
                      ws.d_tile_proj_bf16, proj_out.bias_buf.data<__nv_bfloat16>(), stream);

    // 7. Unpatchify all B_batch tiles (B, T_t, H_t, W_t, 3, 4, 16, 16) -> [B, T_t*4, H_t*16, W_t*16, 3] BF16
    vae_kernels::unpack_vit3d_patches_batched_bf16(ws.d_tile_proj_bf16,
                                                   ws.d_tile_rgb_bf16, B_batch, T_t, H_t, W_t,
                                                   stream);
  }

  void run_tile_batch_with_graph(const TileWorkspaceView& ws, int B_batch, int T_t, int H_t, int W_t,
                                 BlasEngine& blas, cudaStream_t stream) {
    // Drop stale graphs only if shared arena base address changed.
    if (!graph_cache.empty() && graph_cache.front().arena_base != ws.arena_base) {
      graph_cache.clear();
    }

    CachedTileGraph* cached = nullptr;
    for (auto& entry : graph_cache) {
      if (entry.B == B_batch && entry.T == T_t && entry.H == H_t && entry.W == W_t &&
          entry.max_patches == ws.max_patches && entry.max_m_pad == ws.max_m_pad &&
          entry.attn_arena_bytes == ws.attn_arena_bytes && entry.arena_base == ws.arena_base) {
        cached = &entry;
        break;
      }
    }

    if (cached != nullptr) {
      if (!delayed_scales_initialized) {
        // First batch of a fresh decode_video() call when the shape's graph is already cached:
        // run exact 2-pass outside the graph to initialize d_delayed_scale_cur[0..143] with 1.20x headroom.
        run_tile_batch_forward(ws, B_batch, T_t, H_t, W_t, cached->rope_table.data<__nv_bfloat16>(), blas, stream,
                               /*use_delayed=*/false);
        delayed_scales_initialized = true;
        return;
      }
      cached->graph.launch(stream);
      vae_kernels::update_delayed_scales(d_delayed_scale_cur.data<float>(), d_delayed_amax_next.data<float>(),
                                         kNumDelayedScales, stream);
      return;
    }

    CachedTileGraph entry;
    entry.B = B_batch;
    entry.T = T_t;
    entry.H = H_t;
    entry.W = W_t;
    entry.max_patches = ws.max_patches;
    entry.max_m_pad = ws.max_m_pad;
    entry.attn_arena_bytes = ws.attn_arena_bytes;
    entry.arena_base = ws.arena_base;
    auto rope = build_vit3d_rope_table_bf16(T_t, H_t, W_t);
    entry.rope_table.copy_from_host(rope.data(), rope.size() * sizeof(__nv_bfloat16), stream);
    const __nv_bfloat16* rope_ptr = entry.rope_table.data<__nv_bfloat16>();

    // Warmup once outside graph capture: populates cuBLASLt heuristics AND calibrates d_delayed_scale_cur[0..143].
    run_tile_batch_forward(ws, B_batch, T_t, H_t, W_t, rope_ptr, blas, stream, /*use_delayed=*/false);
    delayed_scales_initialized = true;
    H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Capture 1-pass fused delayed-scale graph for all subsequent tile batches.
    entry.graph.capture(stream, [&]() {
      run_tile_batch_forward(ws, B_batch, T_t, H_t, W_t, rope_ptr, blas, stream, /*use_delayed=*/true);
    });
    if (graph_cache.size() >= 8) {
      graph_cache.erase(graph_cache.begin());
    }
    graph_cache.push_back(std::move(entry));
    // Note: warmup already computed the exact output for the current d_tile_in_f32 into d_tile_rgb_bf16.
  }

  // Runs a 2D spatial 3x3 reflect-padded conv (T=1 slice of CausalConv3d) in HWC layout using chunked im2col + FP32 GEMM.
  void run_enc_conv3x3(const EncConv3x3& conv, const float* x_hwc, float* y_hwc, int H_in, int W_in, int H_out,
                       int W_out, int stride, int pad_top, int pad_left, float* col_buf, std::size_t col_cap_floats,
                       BlasEngine& blas, cudaStream_t stream) {
    const std::size_t row_floats = static_cast<std::size_t>(W_out) * 9 * conv.c_in;
    int max_rows = static_cast<int>(std::max<std::size_t>(1, col_cap_floats / std::max<std::size_t>(1, row_floats)));
    max_rows = std::min(max_rows, H_out);

    for (int r0 = 0; r0 < H_out; r0 += max_rows) {
      int rc = std::min(max_rows, H_out - r0);
      vae_kernels::im2col_hwc_3x3_reflect_f32(x_hwc, col_buf, H_in, W_in, conv.c_in, W_out, r0, rc, stride, pad_top,
                                              pad_left, stream);
      float* y_ptr = y_hwc + static_cast<std::size_t>(r0) * W_out * conv.c_out;
      blas.gemm_f32_tn(rc * W_out, conv.c_out, 9 * conv.c_in, col_buf, conv.weight.data<float>(), y_ptr,
                       conv.bias.data<float>(), stream);
    }
  }
};

VideoVAE::VideoVAE() = default;
VideoVAE::~VideoVAE() = default;

void VideoVAE::free_vram() noexcept {
  impl_.reset();
  loaded_ = false;
}

void VideoVAE::load(const std::filesystem::path& path, cudaStream_t stream) {
  free_vram();
  SafeTensorsReader reader;
  reader.open(path);

  std::string pfx;
  if (reader.has("decoder.x_embedder.weight")) {
    pfx = "";
  } else if (reader.has("model.decoder.x_embedder.weight")) {
    pfx = "model.";
  } else {
    throw std::runtime_error("VideoVAE::load: cannot find decoder.x_embedder.weight in " + path.string());
  }

  auto impl = std::make_unique<Impl>();
  DeviceBuffer tmp_f32_dev;

  // Decoder outer layers
  load_f32_linear(reader, pfx + "post_quant_conv", kLatentCh, kLatentCh, impl->post_quant_conv, stream);
  load_f32_linear(reader, pfx + "decoder.x_embedder", kEmbedDim, kLatentCh, impl->x_embedder, stream);
  upload_f32(reader, pfx + "decoder.register_tokens", impl->register_tokens, stream);

  // 36 ViT3D Transformer blocks: 2-pass contiguous slab + single coalesced O_DIRECT/pread batch upload!
  VitFp8SlabBuilder dry_sb{};
  for (int i = 0; i < kNumLayers; ++i) {
    const std::string bp = pfx + "decoder.transformer_blocks." + std::to_string(i) + ".";
    auto& blk = impl->blocks[i];
    load_fp8_linear_slab(reader, bp + "attn.to_qkv", 3 * kEmbedDim, kEmbedDim, blk.to_qkv, dry_sb, tmp_f32_dev, stream);
    load_fp8_linear_slab(reader, bp + "attn.to_out", kEmbedDim, kEmbedDim, blk.to_out, dry_sb, tmp_f32_dev, stream);
    load_fp8_linear_slab(reader, bp + "ff.w1", 2 * kFfnDim, kEmbedDim, blk.ff_w1, dry_sb, tmp_f32_dev, stream);
    load_fp8_linear_slab(reader, bp + "ff.w2", kEmbedDim, kFfnDim, blk.ff_w2, dry_sb, tmp_f32_dev, stream);
  }
  impl->vit_fp8_slab.alloc(align_up(dry_sb.offset, 4096));

  VitFp8SlabBuilder real_sb{};
  real_sb.base = impl->vit_fp8_slab.data<uint8_t>();
  for (int i = 0; i < kNumLayers; ++i) {
    const std::string bp = pfx + "decoder.transformer_blocks." + std::to_string(i) + ".";
    auto& blk = impl->blocks[i];
    upload_f32(reader, bp + "norm1.weight", blk.norm1_w, stream);
    load_fp8_linear_slab(reader, bp + "attn.to_qkv", 3 * kEmbedDim, kEmbedDim, blk.to_qkv, real_sb, tmp_f32_dev, stream);
    load_fp8_linear_slab(reader, bp + "attn.to_out", kEmbedDim, kEmbedDim, blk.to_out, real_sb, tmp_f32_dev, stream);
    upload_f32(reader, bp + "scale1", blk.scale1, stream);

    upload_f32(reader, bp + "norm2.weight", blk.norm2_w, stream);
    load_fp8_linear_slab(reader, bp + "ff.w1", 2 * kFfnDim, kEmbedDim, blk.ff_w1, real_sb, tmp_f32_dev, stream);
    load_fp8_linear_slab(reader, bp + "ff.w2", kEmbedDim, kFfnDim, blk.ff_w2, real_sb, tmp_f32_dev, stream);
    upload_f32(reader, bp + "scale2", blk.scale2, stream);
  }
  reader.load_batch_to_device(real_sb.batch, stream, /*io_threads=*/4);
  for (const auto& [dst_ptr, bytes] : real_sb.host_uploads) {
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(dst_ptr, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream));
  }
  if (!real_sb.host_uploads.empty()) {
    H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  upload_f32(reader, pfx + "decoder.norm_out.weight", impl->norm_out_w, stream);
  upload_f32(reader, pfx + "decoder.norm_out.bias", impl->norm_out_b, stream);
  load_bf16_linear(reader, pfx + "decoder.proj_out", 3072, kEmbedDim, impl->proj_out, stream);

  // Causal 3D CNN Encoder (if present)
  if (reader.has(pfx + "encoder.conv_in.weight")) {
    impl->has_encoder = true;
    load_enc_conv3x3(reader, pfx + "encoder.conv_in", impl->enc_conv_in, stream);
    for (int l = 0; l < 6; ++l) {
      const std::string lp = pfx + "encoder.down." + std::to_string(l) + ".";
      for (int b = 0; b < 2; ++b) {
        const std::string bp = lp + "block." + std::to_string(b) + ".";
        auto& rb = impl->enc_levels[l].blocks[b];
        load_enc_gn(reader, bp + "norm1", rb.norm1, stream);
        load_enc_conv3x3(reader, bp + "conv1", rb.conv1, stream);
        load_enc_gn(reader, bp + "norm2", rb.norm2, stream);
        load_enc_conv3x3(reader, bp + "conv2", rb.conv2, stream);
        if (reader.has(bp + "nin_shortcut.weight")) {
          rb.has_shortcut = true;
          load_enc_conv1x1(reader, bp + "nin_shortcut", rb.shortcut, stream);
        }
      }
      if (reader.has(lp + "downsample.conv.weight")) {
        impl->enc_levels[l].has_downsample = true;
        load_enc_conv3x3(reader, lp + "downsample.conv", impl->enc_levels[l].downsample, stream);
      }
    }
    load_enc_gn(reader, pfx + "encoder.norm_out", impl->enc_norm_out, stream);
    load_enc_conv3x3(reader, pfx + "encoder.conv_out", impl->enc_conv_out, stream);
    load_enc_conv1x1(reader, pfx + "quant_conv", impl->quant_conv, stream);
  }

  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  impl_ = std::move(impl);
  loaded_ = true;
}

void VideoVAE::decode_video(const std::vector<float>& patch_latents, int latent_t, int H, int W, int target_frames,
                            BlasEngine& blas, Arena& arena, cudaStream_t stream, const FrameChunkCallback& on_frames,
                            bool yuv420p_output) {
  if (!loaded_ || !impl_) throw std::runtime_error("VideoVAE::decode_video called before load()");
  if (H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0) {
    throw std::runtime_error("VideoVAE::decode_video requires H and W positive multiples of 32");
  }
  if (latent_t <= 0) return;

  const int hp = H / 32;
  const int wp = W / 32;
  const std::size_t expected_elems = static_cast<std::size_t>(latent_t) * hp * wp * 96;
  if (patch_latents.size() < expected_elems) {
    throw std::runtime_error("VideoVAE::decode_video: patch_latents smaller than expected");
  }

  DeviceBuffer d_patch(expected_elems * sizeof(float));
  d_patch.copy_from_host(patch_latents.data(), expected_elems * sizeof(float), stream);
  decode_video_device(d_patch.data<float>(), latent_t, H, W, target_frames, blas, arena, stream, on_frames,
                      yuv420p_output);
}

void VideoVAE::decode_video_device(const float* d_patch_latents, int latent_t, int H, int W, int target_frames,
                                   BlasEngine& blas, Arena& arena, cudaStream_t stream,
                                   const FrameChunkCallback& on_frames, bool yuv420p_output) {
  if (!loaded_ || !impl_) throw std::runtime_error("VideoVAE::decode_video_device called before load()");
  if (H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0) {
    throw std::runtime_error("VideoVAE::decode_video_device requires H and W positive multiples of 32");
  }
  if (latent_t <= 0 || d_patch_latents == nullptr) return;

  const int H_lat = H / kSpatialRatio;
  const int W_lat = W / kSpatialRatio;

  // Exact temporal padding and chunking plan matching AutoencoderKL.decode_temporal.
  const int pseudo_total_raw = latent_t + kTokenDrop;
  const int rem = pseudo_total_raw % kTokensChunkSize;
  const int pad_tokens = (rem == 0) ? 0 : (kTokensChunkSize - rem);
  const int T_padded = latent_t + pad_tokens;
  const int num_chunks = (pseudo_total_raw + pad_tokens) / kTokensChunkSize - 1;
  if (num_chunks <= 0) {
    throw std::runtime_error("VideoVAE::decode_video_device: latent_t too small for temporal chunking");
  }

  int pad_frames = 0;
  constexpr int intra_tail = kClipLength % kTemporalRatio;  // 1
  for (int k = 0; k < pad_tokens; ++k) {
    pad_frames += (((latent_t + k) % kTokensChunkSize) == 0) ? intra_tail : kTemporalRatio;
  }
  const int total_logical_frames = num_chunks * kClipLength + kFrameOverlap;
  const int output_frames = total_logical_frames - pad_frames;
  const int final_target = (target_frames > 0 && target_frames < output_frames) ? target_frames : output_frames;
  const int skip_leading = output_frames - final_target;  // causal trim keeps last target_frames

  // 1. Compute exact official 256x256 spatial tiling (>= 64px overlap).
  const TileSplit y_split = split_tiles(H, kTileSize, kTileOverlapMin);
  const TileSplit x_split = split_tiles(W, kTileSize, kTileOverlapMin);
  const int i_max = static_cast<int>(y_split.starts.size());
  const int j_max = static_cast<int>(x_split.starts.size());

  const int chunk_lat_t = kTokensChunkSize + kTokenOverlap;  // 7
  const int chunk_vid_f = chunk_lat_t * kTemporalRatio;      // 28

  int max_y_ov = 0;
  for (int v : y_split.overlaps) max_y_ov = std::max(max_y_ov, v);
  int max_x_ov = 0;
  for (int v : x_split.overlaps) max_x_ov = std::max(max_x_ov, v);
  int max_tile_h = 0;
  for (int v : y_split.lens) max_tile_h = std::max(max_tile_h, v);
  int max_tile_w = 0;
  for (int v : x_split.lens) max_tile_w = std::max(max_tile_w, v);

  struct TileCoord {
    int i;
    int j;
  };
  std::vector<TileCoord> raster_tiles;
  raster_tiles.reserve(static_cast<std::size_t>(i_max) * j_max);
  for (int i = 0; i < i_max; ++i) {
    for (int j = 0; j < j_max; ++j) {
      raster_tiles.push_back({i, j});
    }
  }
  const int total_tiles = static_cast<int>(raster_tiles.size());
  std::size_t free_vram_b = 0;
  std::size_t total_vram_b = 0;
  const bool allow_b14 =
      (cudaMemGetInfo(&free_vram_b, &total_vram_b) == cudaSuccess) &&
      ((free_vram_b + arena.capacity()) > (4ULL << 30));

  constexpr int kFallbackMaxTileBatch = 8;
  int batch_cap = std::min(total_tiles, kFallbackMaxTileBatch);
  if (total_tiles >= kMaxTileBatch && (total_tiles % kMaxTileBatch == 0)) {
    batch_cap = allow_b14 ? kMaxTileBatch : 7;
  } else if (j_max >= 5 && j_max <= kFallbackMaxTileBatch) {
    batch_cap = j_max;
  } else if (i_max >= 5 && i_max <= kFallbackMaxTileBatch) {
    batch_cap = i_max;
  }

  // 2. Size and carve ALL transient VideoVAE buffers from shared `arena` (0 permanent VRAM!).
  const int max_h_t = max_tile_h / kSpatialRatio;
  const int max_w_t = max_tile_w / kSpatialRatio;
  const int max_tile_patches = std::max(chunk_lat_t * max_h_t * max_w_t, 7 * 16 * 16);
  const int max_patches = batch_cap * max_tile_patches;
  const int max_N = max_tile_patches + kNumSuffixTokens;
  const int max_m_pad = static_cast<int>(align_up(static_cast<std::size_t>(batch_cap) * max_N, 16));
  const int max_S_pad = static_cast<int>(align_up(static_cast<std::size_t>(max_N), 128));
  const int attn_b_micro = std::min(batch_cap, 7);
  const int max_num_tiles = max_S_pad / 64;
  const std::size_t attn_arena_need =
      static_cast<std::size_t>(attn_b_micro) * kNumHeads * max_S_pad * (3ULL * kDimHead + 8ULL) +
      static_cast<std::size_t>(attn_b_micro) * kNumHeads * max_num_tiles * kDimHead * sizeof(float) + (16ULL << 20);
  const std::size_t attn_arena_target = std::max<std::size_t>(128ULL << 20, align_up(attn_arena_need, 4096));

  const std::size_t z_thwc_elems = static_cast<std::size_t>(T_padded) * H_lat * W_lat * kLatentCh;
  const std::size_t canvas_elems = static_cast<std::size_t>(chunk_vid_f) * H * W * 3;
  const std::size_t frame_rgb_elems = static_cast<std::size_t>(H) * W * 3;
  const std::size_t frame_out_bytes = yuv420p_output ? (static_cast<std::size_t>(H) * W * 3 / 2) : frame_rgb_elems;
  const std::size_t temp_ov_elems = static_cast<std::size_t>(kFrameOverlap) * frame_rgb_elems;
  const std::size_t out_u8_bytes = static_cast<std::size_t>(kClipLength) * frame_out_bytes;
  const std::size_t row_ov_elems =
      (max_y_ov > 0) ? (static_cast<std::size_t>(chunk_vid_f) * max_y_ov * max_tile_w * 3) : 0;
  const std::size_t left_ov_elems =
      (max_x_ov > 0) ? (static_cast<std::size_t>(chunk_vid_f) * max_tile_h * max_x_ov * 3) : 0;

  const std::size_t tile_ws_bytes = Impl::calc_tile_workspace_bytes(max_patches, max_m_pad, attn_arena_target);
  const std::size_t staging_bytes =
      align_up(z_thwc_elems * sizeof(float), 256) + align_up(canvas_elems * sizeof(__nv_bfloat16), 256) +
      align_up(temp_ov_elems * sizeof(__nv_bfloat16), 256) + 2 * align_up(out_u8_bytes, 256) +
      static_cast<std::size_t>(2 * j_max) * align_up(row_ov_elems * sizeof(__nv_bfloat16), 256) +
      align_up(left_ov_elems * sizeof(__nv_bfloat16), 256) + (16ULL << 20);
  const std::size_t total_arena_need = align_up(tile_ws_bytes + staging_bytes, 1ULL << 20);
  if (arena.capacity() < total_arena_need) {
    arena.reserve(total_arena_need);
  }

  impl_->ensure_host_output_buffers(out_u8_bytes);
  impl_->reset_delayed_scales(stream);

  arena.reset();
  Arena::Scope vae_scope(arena);

  // Tile workspace sits deterministically at offset 0 of `arena` so CUDA Graph addresses stay invariant across H, W!
  const Impl::TileWorkspaceView ws =
      impl_->carve_tile_workspace(arena, max_patches, max_m_pad, attn_arena_target, stream);

  // Carve decode canvas, overlaps, unpatchified latent buffer, and double-buffered u8 staging after tile workspace.
  float* d_z_thwc = arena.alloc<float>(z_thwc_elems);
  __nv_bfloat16* d_canvas_buf = arena.alloc<__nv_bfloat16>(canvas_elems);
  __nv_bfloat16* d_temp_ov_buf = arena.alloc<__nv_bfloat16>(temp_ov_elems);
  uint8_t* d_out_u8_buf[2] = {arena.alloc<uint8_t>(out_u8_bytes), arena.alloc<uint8_t>(out_u8_bytes)};
  std::vector<__nv_bfloat16*> d_prev_row_bottom(static_cast<std::size_t>(j_max), nullptr);
  std::vector<__nv_bfloat16*> d_next_row_bottom(static_cast<std::size_t>(j_max), nullptr);
  if (row_ov_elems > 0) {
    for (int j = 0; j < j_max; ++j) {
      d_prev_row_bottom[j] = arena.alloc<__nv_bfloat16>(row_ov_elems);
      d_next_row_bottom[j] = arena.alloc<__nv_bfloat16>(row_ov_elems);
    }
  }
  __nv_bfloat16* d_left_tile_right = (left_ov_elems > 0) ? arena.alloc<__nv_bfloat16>(left_ov_elems) : nullptr;

  // 3. Unpatchify (1, 2, 2) + denormalize + tail-pad directly on GPU (bit-exact IEEE FP32, zero CPU round-trip!).
  vae_kernels::unpatchify_denorm_latents_f32(d_patch_latents, d_z_thwc, latent_t, T_padded, H_lat, W_lat, stream);

  int logical_cursor = 0;
  int emitted_total = 0;

  struct PendingEmit {
    bool active = false;
    int count = 0;
  };
  PendingEmit pending[2];
  int next_slot = 0;

  auto flush_slot = [&](int slot) {
    if (!pending[slot].active) return;
    impl_->ev_d2h_done[slot].sync();
    const int cnt = pending[slot].count;
    pending[slot].active = false;
    pending[slot].count = 0;
    if (on_frames) {
      on_frames(impl_->h_out_u8[slot].data<uint8_t>(), cnt, H, W);
    }
  };

  auto emit_device_frames = [&](const __nv_bfloat16* dev_frames_bf16, int count) {
    if (count <= 0 || emitted_total >= final_target) {
      logical_cursor += count;
      return;
    }
    // Trim pad_frames from end (logical_cursor >= output_frames) and skip_leading from start.
    const int avail_before_pad = std::max(0, std::min(count, output_frames - logical_cursor));
    const int local_start = std::max(0, skip_leading - logical_cursor);
    const int local_end = std::min(avail_before_pad, skip_leading + final_target - logical_cursor);
    const int emit_count = local_end - local_start;
    logical_cursor += count;
    if (emit_count <= 0) return;

    const int slot = next_slot;
    // Wait for any previous D2H on this slot and invoke on_frames in strict FIFO order before reusing slot.
    flush_slot(slot);

    const __nv_bfloat16* src = dev_frames_bf16 + static_cast<std::size_t>(local_start) * frame_rgb_elems;
    if (yuv420p_output) {
      vae_kernels::imagenet_denorm_bf16_to_yuv420p(src, d_out_u8_buf[slot], emit_count, H, W, stream);
    } else {
      vae_kernels::imagenet_denorm_bf16_to_u8(src, d_out_u8_buf[slot], emit_count, H, W, stream);
    }
    impl_->ev_u8_ready[slot].record(stream);

    const std::size_t nbytes = static_cast<std::size_t>(emit_count) * frame_out_bytes;
    H3CUDA_CUDA_CHECK(cudaStreamWaitEvent(impl_->copy_stream.get(), impl_->ev_u8_ready[slot].get(), 0));
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(impl_->h_out_u8[slot].data<uint8_t>(), d_out_u8_buf[slot],
                                    nbytes, cudaMemcpyDeviceToHost, impl_->copy_stream.get()));
    impl_->ev_d2h_done[slot].record(impl_->copy_stream.get());

    pending[slot].active = true;
    pending[slot].count = emit_count;
    next_slot = slot ^ 1;
    emitted_total += emit_count;
  };

  // 4. Stream-decode temporal chunks [5*c : 5*c + 7].
  int tile_y0[16];
  int tile_x0[16];
  for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
    const int t0 = c_idx * kTokensChunkSize;
    const int t1 = std::min(t0 + chunk_lat_t, T_padded);
    const int T_t = t1 - t0;
    const int F_clip = T_t * kTemporalRatio;

    for (int tile_idx = 0; tile_idx < total_tiles;) {
      const int i0 = raster_tiles[tile_idx].i;
      const int j0 = raster_tiles[tile_idx].j;
      const int tile_h = y_split.lens[i0];
      const int tile_w = x_split.lens[j0];
      const int H_t = tile_h / kSpatialRatio;
      const int W_t = tile_w / kSpatialRatio;

      // Batch up to batch_cap consecutive raster tiles sharing identical (tile_h, tile_w).
      int B_batch = 1;
      while (B_batch < batch_cap && tile_idx + B_batch < total_tiles) {
        const auto& tc = raster_tiles[tile_idx + B_batch];
        if (y_split.lens[tc.i] != tile_h || x_split.lens[tc.j] != tile_w) break;
        ++B_batch;
      }

      // Pack B_batch tile latents [B_batch, T_t, H_t, W_t, 24] directly on GPU (zero CPU loop / zero H2D!).
      for (int b = 0; b < B_batch; ++b) {
        const auto& tc = raster_tiles[tile_idx + b];
        tile_y0[b] = y_split.starts[tc.i] / kSpatialRatio;
        tile_x0[b] = x_split.starts[tc.j] / kSpatialRatio;
      }
      vae_kernels::pack_tile_batch_latents_f32(d_z_thwc, ws.d_tile_in_f32, tile_y0, tile_x0,
                                               B_batch, t0, T_t, H_t, W_t, H_lat, W_lat, stream);

      // Execute batched 36-layer ViT3D decoder (CUDA Graph replayed after first batch per shape).
      impl_->run_tile_batch_with_graph(ws, B_batch, T_t, H_t, W_t, blas, stream);

      // Blend and place each decoded tile in exact raster order (vertical first, then horizontal).
      const std::size_t tile_rgb_elems = static_cast<std::size_t>(F_clip) * tile_h * tile_w * 3;
      for (int b = 0; b < B_batch; ++b) {
        const int i = raster_tiles[tile_idx + b].i;
        const int j = raster_tiles[tile_idx + b].j;
        const int y_start = y_split.starts[i];
        const int x_start = x_split.starts[j];
        const int y_ov_prev = (i > 0) ? y_split.overlaps[i - 1] : 0;
        const int y_ov_next = (i < i_max - 1) ? y_split.overlaps[i] : 0;
        const int x_ov_prev = (j > 0) ? x_split.overlaps[j - 1] : 0;
        const int x_ov_next = (j < j_max - 1) ? x_split.overlaps[j] : 0;
        const int keep_h = tile_h - y_ov_next;
        const int keep_w = tile_w - x_ov_next;

        const __nv_bfloat16* curr_tile_rgb =
            ws.d_tile_rgb_bf16 + static_cast<std::size_t>(b) * tile_rgb_elems;
        const __nv_bfloat16* top_ov_ptr = (i > 0) ? d_prev_row_bottom[j] : nullptr;
        const __nv_bfloat16* left_ov_ptr = (j > 0) ? d_left_tile_right : nullptr;
        vae_kernels::blend_and_place_tile_bf16(curr_tile_rgb, top_ov_ptr, left_ov_ptr,
                                               d_canvas_buf, F_clip, tile_h, tile_w,
                                               keep_h, keep_w, y_ov_prev, x_ov_prev, y_start, x_start, H, W, stream);

        // Save unblended right border for tile (i, j+1) and bottom border for tile (i+1, j).
        if (x_ov_next > 0) {
          vae_kernels::extract_tile_right_bf16(curr_tile_rgb, d_left_tile_right, F_clip,
                                               tile_h, tile_w, x_ov_next, stream);
        }
        if (y_ov_next > 0) {
          vae_kernels::extract_tile_bottom_bf16(curr_tile_rgb, d_next_row_bottom[j],
                                                F_clip, tile_h, tile_w, y_ov_next, stream);
        }

        if (j == j_max - 1 && i < i_max - 1) {
          std::swap(d_prev_row_bottom, d_next_row_bottom);
        }
      }

      tile_idx += B_batch;
    }

    // Temporal chunk split matching AutoencoderKL._decode_temporal_streaming:
    // j=0: frames [0..20), drop frame_pre_padding=3 -> [3..20) (17 frames)
    const int j0_end = std::min(kChunkDecFrames, F_clip);
    const int j0_count = std::max(0, j0_end - kFramePrePad);
    __nv_bfloat16* j0_ptr =
        d_canvas_buf + static_cast<std::size_t>(kFramePrePad) * frame_rgb_elems;
    if (c_idx > 0 && j0_count > 0) {
      const int ov = std::min(kFrameOverlap, j0_count);
      vae_kernels::temporal_blend_bf16(j0_ptr, d_temp_ov_buf, ov, H, W, stream);
    }
    emit_device_frames(j0_ptr, j0_count);

    // j=1: frames [20..F_clip), drop frame_pre_padding=3 -> [23..28) (5 frames)
    const int j1_start = kChunkDecFrames + kFramePrePad;
    const int j1_count = std::max(0, F_clip - j1_start);
    if (j1_count > 0) {
      const __nv_bfloat16* j1_ptr =
          d_canvas_buf + static_cast<std::size_t>(j1_start) * frame_rgb_elems;
      if (c_idx == num_chunks - 1) {
        emit_device_frames(j1_ptr, j1_count);
      } else {
        H3CUDA_CUDA_CHECK(cudaMemcpyAsync(d_temp_ov_buf, j1_ptr,
                                        static_cast<std::size_t>(j1_count) * frame_rgb_elems * sizeof(__nv_bfloat16),
                                        cudaMemcpyDeviceToDevice, stream));
      }
    }
  }

  // Flush final pending double-buffered D2H chunks in exact FIFO order and ensure copy_stream is idle before freeing arena.
  flush_slot(next_slot);
  flush_slot(next_slot ^ 1);
  impl_->copy_stream.sync();
  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<float> VideoVAE::encode_image(const uint8_t* rgb, int H, int W, int seed, BlasEngine& blas, Arena& arena,
                                          cudaStream_t stream) {
  if (!loaded_ || !impl_) throw std::runtime_error("VideoVAE::encode_image called before load()");
  if (!impl_->has_encoder) throw std::runtime_error("VideoVAE::encode_image: checkpoint has no encoder weights");
  if (H <= 0 || W <= 0 || (H % 32) != 0 || (W % 32) != 0) {
    throw std::runtime_error("VideoVAE::encode_image requires H and W positive multiples of 32");
  }

  // Upload uint8 RGB [H, W, 3] and ImageNet-normalize to FP32 HWC on GPU.
  DeviceBuffer d_u8(static_cast<std::size_t>(H) * W * 3);
  DeviceBuffer d_full_hwc(static_cast<std::size_t>(H) * W * 3 * sizeof(float));
  d_u8.copy_from_host(rgb, static_cast<std::size_t>(H) * W * 3, stream);
  vae_kernels::imagenet_norm_u8_to_hwc_f32(d_u8.data<uint8_t>(), d_full_hwc.data<float>(), H, W, stream);

  // Exact official tiled_encode spatial tiling (256x256, >= 64px overlap).
  const TileSplit y_split = split_tiles(H, kTileSize, kTileOverlapMin);
  const TileSplit x_split = split_tiles(W, kTileSize, kTileOverlapMin);
  const int i_max = static_cast<int>(y_split.starts.size());
  const int j_max = static_cast<int>(x_split.starts.size());

  int max_tile_h = 0, max_tile_w = 0;
  for (int v : y_split.lens) max_tile_h = std::max(max_tile_h, v);
  for (int v : x_split.lens) max_tile_w = std::max(max_tile_w, v);

  // Max activation tensor size in EncoderFCN3D for a 256x256 tile:
  // Level 0: 256*256*128 = 8.39M floats (32 MiB)
  // Level 1: 128*128*256 = 4.19M floats (16 MiB)
  const std::size_t max_act_floats = static_cast<std::size_t>(max_tile_h) * max_tile_w * 128;
  // Chunked im2col buffer capped at 48 MiB (12M floats) for low VRAM footprint.
  const std::size_t col_cap_floats = 12ULL << 20;

  DeviceBuffer d_buf_x(max_act_floats * sizeof(float));
  DeviceBuffer d_buf_h(max_act_floats * sizeof(float));
  DeviceBuffer d_buf_tmp(max_act_floats * sizeof(float));
  DeviceBuffer d_buf_sc(max_act_floats * sizeof(float));
  DeviceBuffer d_col(col_cap_floats * sizeof(float));

  // Store unblended moment tiles [tile_h/16, tile_w/16, 48] on host for exact vertical-then-horizontal blending.
  std::vector<std::vector<float>> moment_tiles(static_cast<std::size_t>(i_max) * j_max);

  for (int i = 0; i < i_max; ++i) {
    const int y0 = y_split.starts[i];
    const int tile_h = y_split.lens[i];
    for (int j = 0; j < j_max; ++j) {
      const int x0 = x_split.starts[j];
      const int tile_w = x_split.lens[j];

      // Extract tile [tile_h, tile_w, 3] into d_buf_tmp
      vae_kernels::extract_hwc_tile_f32(d_full_hwc.data<float>(), d_buf_tmp.data<float>(), W, y0, x0, tile_h, tile_w,
                                        3, stream);

      int cur_h = tile_h;
      int cur_w = tile_w;

      // conv_in: 3 -> 128, k=3, pad=1 reflect
      impl_->run_enc_conv3x3(impl_->enc_conv_in, d_buf_tmp.data<float>(), d_buf_x.data<float>(), cur_h, cur_w, cur_h,
                             cur_w, /*stride=*/1, /*pad_top=*/1, /*pad_left=*/1, d_col.data<float>(), col_cap_floats,
                             blas, stream);

      // 6 encoder levels
      for (int l = 0; l < 6; ++l) {
        const auto& lvl = impl_->enc_levels[l];
        for (int b = 0; b < 2; ++b) {
          const auto& rb = lvl.blocks[b];
          const int HW = cur_h * cur_w;
          const int c_in = rb.conv1.c_in;
          const int c_out = rb.conv1.c_out;

          // norm1 + SiLU -> conv1
          vae_kernels::groupnorm_silu_hwc_f32(d_buf_x.data<float>(), rb.norm1.weight.data<float>(),
                                              rb.norm1.bias.data<float>(), d_buf_tmp.data<float>(), HW, c_in,
                                              kEncGnGroups, kEncGnEps, stream);
          impl_->run_enc_conv3x3(rb.conv1, d_buf_tmp.data<float>(), d_buf_h.data<float>(), cur_h, cur_w, cur_h, cur_w,
                                 1, 1, 1, d_col.data<float>(), col_cap_floats, blas, stream);

          // norm2 + SiLU -> conv2
          vae_kernels::groupnorm_silu_hwc_f32(d_buf_h.data<float>(), rb.norm2.weight.data<float>(),
                                              rb.norm2.bias.data<float>(), d_buf_tmp.data<float>(), HW, c_out,
                                              kEncGnGroups, kEncGnEps, stream);
          impl_->run_enc_conv3x3(rb.conv2, d_buf_tmp.data<float>(), d_buf_h.data<float>(), cur_h, cur_w, cur_h, cur_w,
                                 1, 1, 1, d_col.data<float>(), col_cap_floats, blas, stream);

          // Residual shortcut
          if (rb.has_shortcut) {
            blas.gemm_f32_tn(HW, c_out, c_in, d_buf_x.data<float>(), rb.shortcut.weight.data<float>(),
                             d_buf_sc.data<float>(), rb.shortcut.bias.data<float>(), stream);
            vae_kernels::add_f32(d_buf_x.data<float>(), d_buf_sc.data<float>(), d_buf_h.data<float>(),
                                 static_cast<int64_t>(HW) * c_out, stream);
          } else {
            vae_kernels::add_f32(d_buf_x.data<float>(), d_buf_x.data<float>(), d_buf_h.data<float>(),
                                 static_cast<int64_t>(HW) * c_out, stream);
          }
        }

        if (lvl.has_downsample) {
          // Downsample3D: right/bottom reflect pad (0, 1, 0, 1) + stride-2 3x3 conv -> pad_top=0, pad_left=0
          const int next_h = cur_h / 2;
          const int next_w = cur_w / 2;
          impl_->run_enc_conv3x3(lvl.downsample, d_buf_x.data<float>(), d_buf_h.data<float>(), cur_h, cur_w, next_h,
                                 next_w, /*stride=*/2, /*pad_top=*/0, /*pad_left=*/0, d_col.data<float>(),
                                 col_cap_floats, blas, stream);
          std::swap(d_buf_x, d_buf_h);
          cur_h = next_h;
          cur_w = next_w;
        }
      }

      // norm_out + SiLU -> conv_out (1024 -> 48) -> quant_conv (48 -> 48)
      const int lat_hw = cur_h * cur_w;
      vae_kernels::groupnorm_silu_hwc_f32(d_buf_x.data<float>(), impl_->enc_norm_out.weight.data<float>(),
                                          impl_->enc_norm_out.bias.data<float>(), d_buf_tmp.data<float>(), lat_hw,
                                          impl_->enc_norm_out.channels, kEncGnGroups, kEncGnEps, stream);
      impl_->run_enc_conv3x3(impl_->enc_conv_out, d_buf_tmp.data<float>(), d_buf_h.data<float>(), cur_h, cur_w, cur_h,
                             cur_w, 1, 1, 1, d_col.data<float>(), col_cap_floats, blas, stream);
      blas.gemm_f32_tn(lat_hw, 48, 48, d_buf_h.data<float>(), impl_->quant_conv.weight.data<float>(),
                       d_buf_x.data<float>(), impl_->quant_conv.bias.data<float>(), stream);

      auto& tile_m = moment_tiles[static_cast<std::size_t>(i) * j_max + j];
      tile_m.resize(static_cast<std::size_t>(lat_hw) * 48);
      d_buf_x.copy_to_host(tile_m.data(), tile_m.size() * sizeof(float), stream);
      H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }

  // Blend moment tiles [H_lat, W_lat, 48] vertically then horizontally (exact AutoencoderKL.tiled_encode).
  const int H_lat = H / kSpatialRatio;
  const int W_lat = W / kSpatialRatio;
  std::vector<float> moments(static_cast<std::size_t>(H_lat) * W_lat * 48, 0.0f);

  for (int i = 0; i < i_max; ++i) {
    const int y_lat0 = y_split.starts[i] / kSpatialRatio;
    const int th = y_split.lens[i] / kSpatialRatio;
    const int y_ov_prev = (i > 0) ? (y_split.overlaps[i - 1] / kSpatialRatio) : 0;
    const int y_ov_next = (i < i_max - 1) ? (y_split.overlaps[i] / kSpatialRatio) : 0;
    const int keep_h = th - y_ov_next;

    for (int j = 0; j < j_max; ++j) {
      const int x_lat0 = x_split.starts[j] / kSpatialRatio;
      const int tw = x_split.lens[j] / kSpatialRatio;
      const int x_ov_prev = (j > 0) ? (x_split.overlaps[j - 1] / kSpatialRatio) : 0;
      const int x_ov_next = (j < j_max - 1) ? (x_split.overlaps[j] / kSpatialRatio) : 0;
      const int keep_w = tw - x_ov_next;

      const auto& curr = moment_tiles[static_cast<std::size_t>(i) * j_max + j];
      const float* above = (i > 0) ? moment_tiles[static_cast<std::size_t>(i - 1) * j_max + j].data() : nullptr;
      const int above_th = (i > 0) ? (y_split.lens[i - 1] / kSpatialRatio) : 0;
      const float* left = (j > 0) ? moment_tiles[static_cast<std::size_t>(i) * j_max + (j - 1)].data() : nullptr;
      const int left_tw = (j > 0) ? (x_split.lens[j - 1] / kSpatialRatio) : 0;

      for (int ly = 0; ly < keep_h; ++ly) {
        for (int lx = 0; lx < keep_w; ++lx) {
          float* dst = moments.data() + (static_cast<std::size_t>(y_lat0 + ly) * W_lat + (x_lat0 + lx)) * 48;
          const float* src = curr.data() + (static_cast<std::size_t>(ly) * tw + lx) * 48;
          for (int c = 0; c < 48; ++c) {
            float val = src[c];
            if (above != nullptr && ly < y_ov_prev) {
              float wb = static_cast<float>(ly) / static_cast<float>(y_ov_prev);
              float wa = 1.0f - wb;
              int ay = (above_th - y_ov_prev) + ly;
              float a = above[(static_cast<std::size_t>(ay) * tw + lx) * 48 + c];
              val = a * wa + val * wb;
            }
            if (left != nullptr && lx < x_ov_prev) {
              float wb = static_cast<float>(lx) / static_cast<float>(x_ov_prev);
              float wa = 1.0f - wb;
              int ax = (left_tw - x_ov_prev) + lx;
              float a = left[(static_cast<std::size_t>(ly) * left_tw + ax) * 48 + c];
              val = a * wa + val * wb;
            }
            dst[c] = val;
          }
        }
      }
    }
  }

  // DiagonalGaussianDistribution sample + normalize (z - mean) / std + patchify (1, 2, 2) -> [(H/32)*(W/32), 96].
  // Channel order in 96-dim patch matches official einsum("nctrhpwq->nthwcrpq"): c*4 + ph*2 + pw.
  std::mt19937_64 rng(static_cast<uint64_t>(seed));
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const bool do_sample = (seed >= 0);

  std::vector<float> z_norm(static_cast<std::size_t>(kLatentCh) * H_lat * W_lat);
  for (int c = 0; c < kLatentCh; ++c) {
    const float inv_std = 1.0f / kVideoLatentsStd[c];
    const float mu_c = kVideoLatentsMean[c];
    for (int y = 0; y < H_lat; ++y) {
      for (int x = 0; x < W_lat; ++x) {
        const float* m = moments.data() + (static_cast<std::size_t>(y) * W_lat + x) * 48;
        float mean = m[c];
        float z = mean;
        if (do_sample) {
          float logvar = std::clamp(m[kLatentCh + c], -30.0f, 20.0f);
          float std_v = std::exp(0.5f * logvar);
          z = mean + std_v * normal(rng);
        }
        z_norm[(static_cast<std::size_t>(c) * H_lat + y) * W_lat + x] = (z - mu_c) * inv_std;
      }
    }
  }

  const int hp = H / 32;
  const int wp = W / 32;
  std::vector<float> out(static_cast<std::size_t>(hp) * wp * 96);
  for (int hy = 0; hy < hp; ++hy) {
    for (int wx = 0; wx < wp; ++wx) {
      float* dst = out.data() + (static_cast<std::size_t>(hy) * wp + wx) * 96;
      for (int c = 0; c < kLatentCh; ++c) {
        for (int ph = 0; ph < 2; ++ph) {
          for (int pw = 0; pw < 2; ++pw) {
            int y = hy * 2 + ph;
            int x = wx * 2 + pw;
            dst[c * 4 + ph * 2 + pw] = z_norm[(static_cast<std::size_t>(c) * H_lat + y) * W_lat + x];
          }
        }
      }
    }
  }
  return out;
}

}  // namespace h3cuda
