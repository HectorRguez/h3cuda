#include "models/vae/audio_vae.h"

#include "core/cuda_utils.h"
#include "core/fp8_gemm.h"
#include "core/ops.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3cuda {

namespace audio_vae_kernels {
void transpose_cl_to_lc_f32(const float* src_cl, float* dst_lc, int C, int L, cudaStream_t stream);
void transpose_lc_to_cl_slice_f32(const float* src_lc, float* dst_cl, int t_start, int t_count, int L_total, int C,
                                  cudaStream_t stream);
void im2col_1d_cl_f32(const float* x_cl, float* col, int C_in, int L_in, int t_start, int t_count, int K, int stride,
                      int pad, int dilation, cudaStream_t stream);
void col2im_1d_cl_slice_f32(const float* col_chunk, const float* bias, float* out_cl, int out_c, int t_in_start,
                            int t_in_count, int L_in, int t_out_start, int t_out_count, int L_out, int K, int stride,
                            int pad, cudaStream_t stream);
void upsample1d_snakebeta_f32(const float* x_cl, const float* filter12, const float* alpha_exp,
                              const float* inv_beta_exp_eps, float* y_cl, int C, int L, cudaStream_t stream);
void downsample1d_2x_f32(const float* x_cl, const float* filter12, float* out_cl, int C, int L_out,
                         cudaStream_t stream);
void snake1d_f32(const float* x_cl, const float* alpha, float* out_cl, int C, int L, cudaStream_t stream);
void add_inplace_f32(float* dst, const float* src, int64_t numel, cudaStream_t stream);
void scale_f32(float* dst, float s, int64_t numel, cudaStream_t stream);
void clamp_f32(float* dst, float lo, float hi, int64_t numel, cudaStream_t stream);
void causal_sdpa_f32(const float* qkv, float* attn_out, int T, int num_heads, int head_dim, cudaStream_t stream);
void mean_heads_adaptive_pool_f32(const float* attn_out, float* pooled, int T, int num_heads, int head_dim, int out_dim,
                                  cudaStream_t stream);
void geglu_tanh_f32(const float* gate, const float* up, float* out, int64_t numel, cudaStream_t stream);
}  // namespace audio_vae_kernels

namespace {

// Exact official 32-channel normalization constants from MiniMaxAI/MiniMax-H3 audio_vae/config.json.
constexpr float kAudioLatentsMean[32] = {
    -0.020211687488382354f,  0.3876466479950502f,   -0.04398279799186767f,  -0.28591514936373f,
     0.08179686214561671f,  -0.35782641352446604f,   0.040623809960919084f, -0.01552534501956604f,
    -0.223362481667332f,     0.1821006842509091f,    0.2941778783780663f,   -0.07901167601970885f,
    -0.056815072777201f,    -0.3699028221860095f,   -0.31616315591624855f,   0.5905951377425391f,
    -0.052139568068853864f,  0.013673160263486295f, -0.03691647864630577f,   0.09732660653298163f,
    -0.3394662328788498f,   -0.30685677538541667f,  -0.24504598907458763f,  -0.034698524462007344f,
     0.02868032184767538f,  -0.21217779266454084f,  -0.1678263169941987f,    0.3221287889040614f,
    -0.1223055851554907f,    0.4356604928128464f,   -0.0502599202236253f,    0.3979258376211797f};

constexpr float kAudioLatentsStd[32] = {
    1.6895524230479284f, 2.76263727217653f,   1.7945344281264435f, 1.6801681847309828f,
    1.6390226546605453f, 2.7788298348882177f, 1.7659090095747236f, 1.6199757612137327f,
    2.6336525640336896f, 1.8539356672817833f, 2.5056497896915633f, 1.811019237886178f,
    1.9579657790720237f, 1.6685498243529284f, 1.4922469314453364f, 3.298670198067373f,
    1.9491804496832168f, 1.8720003270431442f, 1.8334080103291832f, 1.6488070416529093f,
    1.6176957696319716f, 1.9131449234774398f, 1.5695245398428617f, 1.6943659940415912f,
    1.8318420762504692f, 1.5540637421583379f, 1.9344930328968526f, 1.599198216109855f,
    1.718045989838149f,  1.6307219190837705f, 1.8661226051202384f, 1.5613768203168363f};

constexpr int kNumUpsamples = 7;
constexpr int kUpRates[kNumUpsamples] = {5, 5, 2, 2, 2, 2, 2};
constexpr int kUpKernels[kNumUpsamples] = {9, 9, 4, 4, 4, 4, 4};
constexpr int kUpPads[kNumUpsamples] = {2, 2, 1, 1, 1, 1, 1};
constexpr int kNumResKernels = 3;
constexpr int kResKernels[kNumResKernels] = {3, 7, 11};
constexpr int kResDilations[3] = {1, 3, 5};

constexpr int kNumEncStages = 5;
constexpr int kEncRates[kNumEncStages] = {2, 4, 4, 5, 5};
constexpr int kEncResDils[3] = {1, 3, 9};
constexpr float kLayerNormEps = 1e-5f;

struct Conv1dW {
  const float* weight = nullptr;  // [out_c, in_c * K] FP32
  const float* bias = nullptr;    // [out_c] FP32 (optional)
  bool has_bias = false;
  int in_c = 0;
  int out_c = 0;
  int K = 1;
};

struct ConvTranspose1dW {
  const float* weight_t = nullptr;  // [out_c * K, in_c] FP32 (transposed from [in_c, out_c, K])
  const float* bias = nullptr;      // [out_c] FP32
  int in_c = 0;
  int out_c = 0;
  int K = 1;
};

struct AliasFreeActW {
  const float* up_filter = nullptr;         // [12] FP32
  const float* down_filter = nullptr;       // [12] FP32
  const float* alpha_exp = nullptr;         // [C] FP32 = exp(alpha)
  const float* inv_beta_exp_eps = nullptr;  // [C] FP32 = 1 / (exp(beta) + 1e-9)
  int C = 0;
};

struct AMPBlock1W {
  AliasFreeActW acts[6];
  Conv1dW convs1[3];
  Conv1dW convs2[3];
  int C = 0;
  int K = 3;
};

struct LinearW {
  const float* weight = nullptr;  // [N, K] FP32
  const float* bias = nullptr;    // [N] FP32
  int N = 0;
  int K = 0;
};

struct LayerNormW {
  const float* weight = nullptr;
  const float* bias = nullptr;
  int D = 0;
};

struct EncResUnitW {
  const float* alpha0 = nullptr;
  Conv1dW conv1;  // k=7, dil={1,3,9}
  const float* alpha2 = nullptr;
  Conv1dW conv3;  // k=1
};

struct EncBlockW {
  EncResUnitW units[3];
  const float* alpha3 = nullptr;
  Conv1dW down_conv;  // k=2*rate, stride=rate, pad=(rate+1)/2
};

// Packs all AudioVAE FP32 weights into one contiguous 256-byte-aligned GPU slab (1 cudaMalloc + 1 H2D DMA).
struct HostSlabBuilder {
  std::vector<uint8_t> bytes;
  std::vector<std::pair<const float**, std::size_t>> fixups;

  HostSlabBuilder() { bytes.reserve(256ULL << 20); }

  void push(const float* src, std::size_t count, const float** dst_ptr) {
    if (count == 0) {
      *dst_ptr = nullptr;
      return;
    }
    const std::size_t off = align_up(bytes.size(), 256);
    const std::size_t nb = count * sizeof(float);
    bytes.resize(off + nb);
    std::memcpy(bytes.data() + off, src, nb);
    fixups.emplace_back(dst_ptr, off);
  }

  void commit(DeviceBuffer& slab, cudaStream_t stream) {
    if (bytes.empty()) return;
    slab.alloc(bytes.size());
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(slab.data(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream));
    auto* base = slab.data<uint8_t>();
    for (const auto& [ptr_slot, off] : fixups) {
      *ptr_slot = reinterpret_cast<const float*>(base + off);
    }
  }
};

// Reconstructs PyTorch weight_norm(dim=0): w[d0, :] = g[d0] * v[d0, :] / ||v[d0, :]||_2.
std::vector<float> load_reconstructed_wn_weight(const SafeTensorsReader& r, const std::string& prefix,
                                                std::vector<int64_t>& out_shape) {
  std::string g_key, v_key;
  if (r.has(prefix + ".weight_g") && r.has(prefix + ".weight_v")) {
    g_key = prefix + ".weight_g";
    v_key = prefix + ".weight_v";
  } else if (r.has(prefix + ".parametrizations.weight.original0") &&
             r.has(prefix + ".parametrizations.weight.original1")) {
    g_key = prefix + ".parametrizations.weight.original0";
    v_key = prefix + ".parametrizations.weight.original1";
  } else if (r.has(prefix + ".weight")) {
    out_shape = r.meta(prefix + ".weight").shape;
    return r.load_f32(prefix + ".weight");
  } else {
    throw std::runtime_error("AudioVAE: missing weight tensors for " + prefix);
  }

  const TensorMeta& vm = r.meta(v_key);
  out_shape = vm.shape;
  auto g = r.load_f32(g_key);
  auto v = r.load_f32(v_key);

  const int64_t d0 = vm.shape[0];
  const int64_t stride0 = vm.numel() / d0;
  if (static_cast<int64_t>(g.size()) != d0) {
    throw std::runtime_error("AudioVAE: weight_g size mismatch for " + prefix);
  }

  std::vector<float> w(v.size());
  for (int64_t i = 0; i < d0; ++i) {
    double sum_sq = 0.0;
    const std::size_t base = static_cast<std::size_t>(i * stride0);
    for (int64_t j = 0; j < stride0; ++j) {
      double x = static_cast<double>(v[base + j]);
      sum_sq += x * x;
    }
    double norm = std::sqrt(sum_sq);
    double scale = (norm > 1e-12) ? (static_cast<double>(g[i]) / norm) : 0.0;
    for (int64_t j = 0; j < stride0; ++j) {
      w[base + j] = static_cast<float>(static_cast<double>(v[base + j]) * scale);
    }
  }
  return w;
}

void load_conv1d(const SafeTensorsReader& r, const std::string& prefix, Conv1dW& out, HostSlabBuilder& sb,
                 bool expect_bias = true) {
  std::vector<int64_t> shape;
  auto w = load_reconstructed_wn_weight(r, prefix, shape);
  if (shape.size() != 3) {
    throw std::runtime_error("AudioVAE: expected 3D Conv1d weight for " + prefix);
  }
  out.out_c = static_cast<int>(shape[0]);
  out.in_c = static_cast<int>(shape[1]);
  out.K = static_cast<int>(shape[2]);
  sb.push(w.data(), w.size(), &out.weight);

  const std::string bkey = prefix + ".bias";
  if (r.has(bkey)) {
    auto b = r.load_f32(bkey);
    sb.push(b.data(), b.size(), &out.bias);
    out.has_bias = true;
  } else if (expect_bias) {
    throw std::runtime_error("AudioVAE: missing bias for " + prefix);
  } else {
    out.bias = nullptr;
    out.has_bias = false;
  }
}

void load_conv_transpose1d(const SafeTensorsReader& r, const std::string& prefix, ConvTranspose1dW& out,
                           HostSlabBuilder& sb) {
  std::vector<int64_t> shape;
  auto w = load_reconstructed_wn_weight(r, prefix, shape);
  if (shape.size() != 3) {
    throw std::runtime_error("AudioVAE: expected 3D ConvTranspose1d weight for " + prefix);
  }
  const int in_c = static_cast<int>(shape[0]);
  const int out_c = static_cast<int>(shape[1]);
  const int K = static_cast<int>(shape[2]);

  // Transpose [in_c, out_c, K] -> [out_c * K, in_c] for gemm_f32_tn(t_in, out_c*K, in_c).
  std::vector<float> wt(static_cast<std::size_t>(out_c) * K * in_c);
  for (int ic = 0; ic < in_c; ++ic) {
    for (int oc = 0; oc < out_c; ++oc) {
      for (int k = 0; k < K; ++k) {
        wt[(static_cast<std::size_t>(oc) * K + k) * in_c + ic] =
            w[(static_cast<std::size_t>(ic) * out_c + oc) * K + k];
      }
    }
  }

  out.in_c = in_c;
  out.out_c = out_c;
  out.K = K;
  sb.push(wt.data(), wt.size(), &out.weight_t);

  auto b = r.load_f32(prefix + ".bias");
  sb.push(b.data(), b.size(), &out.bias);
}

void load_alias_free_act(const SafeTensorsReader& r, const std::string& prefix, AliasFreeActW& out,
                         HostSlabBuilder& sb) {
  auto alpha = r.load_f32(prefix + ".act.alpha");
  auto beta = r.load_f32(prefix + ".act.beta");
  auto up_f = r.load_f32(prefix + ".upsample.filter");
  auto down_f = r.load_f32(prefix + ".downsample.lowpass.filter");
  if (up_f.size() != 12 || down_f.size() != 12) {
    throw std::runtime_error("AudioVAE: expected 12-tap Kaiser filter for " + prefix);
  }
  out.C = static_cast<int>(alpha.size());
  std::vector<float> a_exp(out.C);
  std::vector<float> inv_b(out.C);
  for (int c = 0; c < out.C; ++c) {
    a_exp[c] = std::exp(alpha[c]);
    inv_b[c] = static_cast<float>(1.0 / (std::exp(static_cast<double>(beta[c])) + 1e-9));
  }
  sb.push(a_exp.data(), a_exp.size(), &out.alpha_exp);
  sb.push(inv_b.data(), inv_b.size(), &out.inv_beta_exp_eps);
  sb.push(up_f.data(), up_f.size(), &out.up_filter);
  sb.push(down_f.data(), down_f.size(), &out.down_filter);
}

void load_linear(const SafeTensorsReader& r, const std::string& prefix, LinearW& out, HostSlabBuilder& sb) {
  const TensorMeta& wm = r.meta(prefix + ".weight");
  out.N = static_cast<int>(wm.shape[0]);
  out.K = static_cast<int>(wm.shape[1]);
  auto w = r.load_f32(prefix + ".weight");
  auto b = r.load_f32(prefix + ".bias");
  sb.push(w.data(), w.size(), &out.weight);
  sb.push(b.data(), b.size(), &out.bias);
}

void load_layernorm(const SafeTensorsReader& r, const std::string& prefix, LayerNormW& out, HostSlabBuilder& sb) {
  auto w = r.load_f32(prefix + ".weight");
  auto b = r.load_f32(prefix + ".bias");
  out.D = static_cast<int>(w.size());
  sb.push(w.data(), w.size(), &out.weight);
  sb.push(b.data(), b.size(), &out.bias);
}

void upload_f32_vec(const SafeTensorsReader& r, const std::string& key, const float*& dst, HostSlabBuilder& sb) {
  auto v = r.load_f32(key);
  sb.push(v.data(), v.size(), &dst);
}

}  // namespace

struct AudioVAE::Impl {
  DeviceBuffer weight_slab;

  // Decoder (BigVGAN 32 kHz)
  Conv1dW dec_in_proj;
  Conv1dW conv_pre;
  ConvTranspose1dW ups[kNumUpsamples];
  AMPBlock1W resblocks[kNumUpsamples * kNumResKernels];
  AliasFreeActW activation_post;
  Conv1dW conv_post;

  // Encoder (DAC 1D + AttnProjection)
  bool has_encoder = false;
  Conv1dW enc_in;
  EncBlockW enc_blocks[kNumEncStages];
  const float* enc_final_alpha = nullptr;
  Conv1dW enc_final_conv;

  LayerNormW pre_norm1;
  LayerNormW pre_norm2;
  LayerNormW pre_norm3;
  LinearW pre_proj;
  const float* attn_qkv_w = nullptr;     // [6144, 2048]
  const float* attn_qkv_bias = nullptr;  // [6144] = cat(q_bias, zero_k_bias, v_bias)
  LinearW attn_proj;
  LayerNormW mlp_norm;
  LinearW mlp_w0;
  LinearW mlp_w1;
  LinearW mlp_w2;
  Conv1dW mean_proj;

  // Chunked Conv1d in [C, L] layout using im2col + FP32 cuBLASLt GEMM.
  void run_conv1d_cl(const Conv1dW& conv, const float* x_cl, float* out_cl, int L_in, int stride, int pad,
                     int dilation, float* col_buf, std::size_t col_cap_floats, float* tmp_lc_buf,
                     std::size_t tmp_lc_cap_floats, BlasEngine& blas, cudaStream_t stream) {
    const int eff_k = (conv.K - 1) * dilation + 1;
    const int L_out = (L_in + 2 * pad - eff_k) / stride + 1;
    const int col_w = conv.in_c * conv.K;

    std::size_t max_t_col = std::max<std::size_t>(1, col_cap_floats / std::max(1, col_w));
    std::size_t max_t_out = std::max<std::size_t>(1, tmp_lc_cap_floats / std::max(1, conv.out_c));
    int chunk_t = static_cast<int>(std::min<std::size_t>({static_cast<std::size_t>(L_out), max_t_col, max_t_out}));

    const float* bias_ptr = conv.has_bias ? conv.bias : nullptr;
    for (int t0 = 0; t0 < L_out; t0 += chunk_t) {
      int tc = std::min(chunk_t, L_out - t0);
      audio_vae_kernels::im2col_1d_cl_f32(x_cl, col_buf, conv.in_c, L_in, t0, tc, conv.K, stride, pad, dilation,
                                          stream);
      blas.gemm_f32_tn(tc, conv.out_c, col_w, col_buf, conv.weight, tmp_lc_buf, bias_ptr, stream);
      audio_vae_kernels::transpose_lc_to_cl_slice_f32(tmp_lc_buf, out_cl, t0, tc, L_out, conv.out_c, stream);
    }
  }

  // Chunked ConvTranspose1d in [C, L] layout using FP32 cuBLASLt GEMM + gather col2im (zero atomics).
  void run_conv_transpose1d_cl(const ConvTranspose1dW& up, const float* x_cl, float* out_cl, int L_in, int stride,
                               int pad, float* x_lc_buf, float* col_buf, std::size_t col_cap_floats, BlasEngine& blas,
                               cudaStream_t stream) {
    const int L_out = (L_in - 1) * stride - 2 * pad + up.K;
    const int col_w = up.out_c * up.K;

    // Transpose input [in_c, L_in] -> [L_in, in_c]
    audio_vae_kernels::transpose_cl_to_lc_f32(x_cl, x_lc_buf, up.in_c, L_in, stream);

    // Choose output chunk so required input chunk fits comfortably inside col_buf.
    int max_t_in = static_cast<int>(std::max<std::size_t>(4, col_cap_floats / std::max(1, col_w)));
    int chunk_t_out = std::max(stride, (max_t_in - 2) * stride);
    chunk_t_out = std::min(chunk_t_out, L_out);

    for (int t_out0 = 0; t_out0 < L_out; t_out0 += chunk_t_out) {
      int t_out_cnt = std::min(chunk_t_out, L_out - t_out0);
      int min_num = t_out0 + pad - (up.K - 1);
      int t_in_min = (min_num <= 0) ? 0 : (min_num / stride);
      int max_num = (t_out0 + t_out_cnt - 1) + pad;
      int t_in_max = std::min(L_in - 1, max_num / stride);
      int t_in_cnt = t_in_max - t_in_min + 1;

      const float* x_slice = x_lc_buf + static_cast<std::size_t>(t_in_min) * up.in_c;
      blas.gemm_f32_tn(t_in_cnt, col_w, up.in_c, x_slice, up.weight_t, col_buf, nullptr, stream);
      audio_vae_kernels::col2im_1d_cl_slice_f32(col_buf, up.bias, out_cl, up.out_c, t_in_min, t_in_cnt, L_in, t_out0,
                                                t_out_cnt, L_out, up.K, stride, pad, stream);
    }
  }

  void run_alias_free_act(const AliasFreeActW& act, const float* x_cl, float* up_buf, float* out_cl, int L,
                          cudaStream_t stream) {
    audio_vae_kernels::upsample1d_snakebeta_f32(x_cl, act.up_filter, act.alpha_exp, act.inv_beta_exp_eps, up_buf, act.C,
                                                L, stream);
    audio_vae_kernels::downsample1d_2x_f32(up_buf, act.down_filter, out_cl, act.C, L, stream);
  }
};

AudioVAE::AudioVAE() = default;
AudioVAE::~AudioVAE() = default;

void AudioVAE::free_vram() noexcept {
  impl_.reset();
  loaded_ = false;
}

void AudioVAE::load(const std::filesystem::path& safetensors_path, cudaStream_t stream) {
  free_vram();
  SafeTensorsReader reader;
  reader.open(safetensors_path);

  std::string pfx;
  if (reader.has("dec_in_proj.weight")) {
    pfx = "";
  } else if (reader.has("model.dec_in_proj.weight")) {
    pfx = "model.";
  } else {
    throw std::runtime_error("AudioVAE::load: cannot find dec_in_proj.weight in " + safetensors_path.string());
  }

  auto impl = std::make_unique<Impl>();
  HostSlabBuilder sb;

  // Decoder weights
  load_conv1d(reader, pfx + "dec_in_proj", impl->dec_in_proj, sb, true);
  load_conv1d(reader, pfx + "decoder.conv_pre", impl->conv_pre, sb, true);

  for (int i = 0; i < kNumUpsamples; ++i) {
    load_conv_transpose1d(reader, pfx + "decoder.ups." + std::to_string(i) + ".0", impl->ups[i], sb);
  }

  for (int i = 0; i < kNumUpsamples; ++i) {
    int ch = 512 >> i;
    for (int j = 0; j < kNumResKernels; ++j) {
      int r = i * kNumResKernels + j;
      const std::string rp = pfx + "decoder.resblocks." + std::to_string(r) + ".";
      auto& rb = impl->resblocks[r];
      rb.C = ch;
      rb.K = kResKernels[j];
      for (int a = 0; a < 6; ++a) {
        load_alias_free_act(reader, rp + "activations." + std::to_string(a), rb.acts[a], sb);
      }
      for (int m = 0; m < 3; ++m) {
        load_conv1d(reader, rp + "convs1." + std::to_string(m), rb.convs1[m], sb, true);
        load_conv1d(reader, rp + "convs2." + std::to_string(m), rb.convs2[m], sb, true);
      }
    }
  }

  load_alias_free_act(reader, pfx + "decoder.activation_post", impl->activation_post, sb);
  load_conv1d(reader, pfx + "decoder.conv_post", impl->conv_post, sb, /*expect_bias=*/false);

  // Encoder weights
  if (reader.has(pfx + "encoder.block.0.weight_v") || reader.has(pfx + "encoder.block.0.weight") ||
      reader.has(pfx + "encoder.block.0.parametrizations.weight.original1")) {
    impl->has_encoder = true;
    load_conv1d(reader, pfx + "encoder.block.0", impl->enc_in, sb, true);
    for (int s = 0; s < kNumEncStages; ++s) {
      const std::string sp = pfx + "encoder.block." + std::to_string(s + 1) + ".block.";
      auto& eb = impl->enc_blocks[s];
      for (int r = 0; r < 3; ++r) {
        const std::string rp = sp + std::to_string(r) + ".block.";
        upload_f32_vec(reader, rp + "0.alpha", eb.units[r].alpha0, sb);
        load_conv1d(reader, rp + "1", eb.units[r].conv1, sb, true);
        upload_f32_vec(reader, rp + "2.alpha", eb.units[r].alpha2, sb);
        load_conv1d(reader, rp + "3", eb.units[r].conv3, sb, true);
      }
      upload_f32_vec(reader, sp + "3.alpha", eb.alpha3, sb);
      load_conv1d(reader, sp + "4", eb.down_conv, sb, true);
    }
    upload_f32_vec(reader, pfx + "encoder.block.6.alpha", impl->enc_final_alpha, sb);
    load_conv1d(reader, pfx + "encoder.block.7", impl->enc_final_conv, sb, true);

    // pre_block (AttnProjection)
    const std::string pp = pfx + "pre_block.";
    load_layernorm(reader, pp + "norm1", impl->pre_norm1, sb);
    load_layernorm(reader, pp + "norm2", impl->pre_norm2, sb);
    load_layernorm(reader, pp + "norm3", impl->pre_norm3, sb);
    load_linear(reader, pp + "proj", impl->pre_proj, sb);

    upload_f32_vec(reader, pp + "attn.qkv.weight", impl->attn_qkv_w, sb);
    auto q_bias = reader.load_f32(pp + "attn.q_bias");
    auto v_bias = reader.load_f32(pp + "attn.v_bias");
    std::vector<float> k_bias(q_bias.size(), 0.0f);
    if (reader.has(pp + "attn.zero_k_bias")) {
      k_bias = reader.load_f32(pp + "attn.zero_k_bias");
    }
    std::vector<float> qkv_bias;
    qkv_bias.reserve(q_bias.size() * 3);
    qkv_bias.insert(qkv_bias.end(), q_bias.begin(), q_bias.end());
    qkv_bias.insert(qkv_bias.end(), k_bias.begin(), k_bias.end());
    qkv_bias.insert(qkv_bias.end(), v_bias.begin(), v_bias.end());
    sb.push(qkv_bias.data(), qkv_bias.size(), &impl->attn_qkv_bias);

    load_linear(reader, pp + "attn.proj", impl->attn_proj, sb);
    load_layernorm(reader, pp + "mlp.norm", impl->mlp_norm, sb);
    load_linear(reader, pp + "mlp.w0", impl->mlp_w0, sb);
    load_linear(reader, pp + "mlp.w1", impl->mlp_w1, sb);
    load_linear(reader, pp + "mlp.w2", impl->mlp_w2, sb);

    load_conv1d(reader, pfx + "mean_proj", impl->mean_proj, sb, true);
  }

  sb.commit(impl->weight_slab, stream);
  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  impl_ = std::move(impl);
  loaded_ = true;
}

std::vector<float> AudioVAE::decode_stereo(const std::vector<float>& latents_2t_32, int audio_t, BlasEngine& blas,
                                           Arena& arena, cudaStream_t stream) {
  if (!loaded_ || !impl_) throw std::runtime_error("AudioVAE::decode_stereo called before load()");
  if (audio_t <= 0) return {};
  const std::size_t expected_in = static_cast<std::size_t>(kChannels) * audio_t * kLatentChannels;
  if (latents_2t_32.size() < expected_in) {
    throw std::runtime_error("AudioVAE::decode_stereo: input latent buffer too small");
  }

  const int out_samples = audio_t * kHopLength;
  std::vector<float> pcm_out(static_cast<std::size_t>(kChannels) * out_samples, 0.0f);

  // Maximum activation element count across all BigVGAN stages for 1 channel:
  // Stage 1..6 all have C * L = 6400 * audio_t (e.g. 2.56M floats = 10.24 MiB for 10s audio).
  const std::size_t max_act_elems = std::max<std::size_t>(static_cast<std::size_t>(audio_t) * 2048,
                                                          static_cast<std::size_t>(out_samples) * 8);
  const std::size_t col_cap_floats = 16ULL << 20;     // 64 MiB chunked im2col / col2im buffer
  const std::size_t tmp_lc_cap_floats = 8ULL << 20;   // 32 MiB chunked GEMM output buffer

  const std::size_t need_bytes =
      (8ULL * max_act_elems + col_cap_floats + tmp_lc_cap_floats) * sizeof(float) + 16ULL * 256ULL;
  Arena fallback_arena;
  Arena* use_arena = &arena;
  if (arena.capacity() < arena.used() + need_bytes) {
    fallback_arena.reserve(need_bytes);
    use_arena = &fallback_arena;
  }
  Arena::Scope sc(*use_arena);
  float* d_x = use_arena->alloc<float>(max_act_elems);
  float* d_y = use_arena->alloc<float>(max_act_elems);
  float* d_xr = use_arena->alloc<float>(max_act_elems);
  float* d_xt = use_arena->alloc<float>(max_act_elems);
  float* d_xt2 = use_arena->alloc<float>(max_act_elems);
  float* d_xsum = use_arena->alloc<float>(max_act_elems);
  float* d_up2x = use_arena->alloc<float>(max_act_elems * 2);
  float* d_col = use_arena->alloc<float>(col_cap_floats);
  float* d_tmp_lc = use_arena->alloc<float>(tmp_lc_cap_floats);

  std::vector<float> h_z_cl(static_cast<std::size_t>(kLatentChannels) * audio_t);

  for (int ch = 0; ch < kChannels; ++ch) {
    // 1. Denormalize channel-major [2 * audio_t, 32] -> [32, audio_t] on host and upload.
    const float* ch_src = latents_2t_32.data() + static_cast<std::size_t>(ch) * audio_t * kLatentChannels;
    for (int t = 0; t < audio_t; ++t) {
      for (int c = 0; c < kLatentChannels; ++c) {
        h_z_cl[static_cast<std::size_t>(c) * audio_t + t] =
            ch_src[static_cast<std::size_t>(t) * kLatentChannels + c] * kAudioLatentsStd[c] + kAudioLatentsMean[c];
      }
    }
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(d_y, h_z_cl.data(), h_z_cl.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));

    // 2. dec_in_proj (32 -> 2048, k=1)
    impl_->run_conv1d_cl(impl_->dec_in_proj, d_y, d_x, audio_t, 1, 0, 1, d_col, col_cap_floats, d_tmp_lc,
                         tmp_lc_cap_floats, blas, stream);

    // 3. conv_pre (2048 -> 1024, k=7, pad=3)
    impl_->run_conv1d_cl(impl_->conv_pre, d_x, d_y, audio_t, 1, 3, 1, d_col, col_cap_floats, d_tmp_lc,
                         tmp_lc_cap_floats, blas, stream);
    std::swap(d_x, d_y);

    int cur_L = audio_t;

    // 4. 7 Upsample + 3 parallel AMPBlock1 stages
    for (int i = 0; i < kNumUpsamples; ++i) {
      const int u = kUpRates[i];
      const int up_pad = kUpPads[i];
      const int next_L = cur_L * u;
      const int out_c = impl_->ups[i].out_c;

      impl_->run_conv_transpose1d_cl(impl_->ups[i], d_x, d_y, cur_L, u, up_pad, d_tmp_lc, d_col, col_cap_floats, blas,
                                     stream);
      std::swap(d_x, d_y);
      cur_L = next_L;

      const int64_t stage_elems = static_cast<int64_t>(out_c) * cur_L;

      for (int j = 0; j < kNumResKernels; ++j) {
        const auto& rb = impl_->resblocks[i * kNumResKernels + j];
        H3CUDA_CUDA_CHECK(cudaMemcpyAsync(d_xr, d_x, stage_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));

        for (int m = 0; m < 3; ++m) {
          const int dil = kResDilations[m];
          const int pad1 = ((rb.K - 1) * dil) / 2;
          const int pad2 = (rb.K - 1) / 2;

          impl_->run_alias_free_act(rb.acts[2 * m], d_xr, d_up2x, d_xt, cur_L, stream);
          impl_->run_conv1d_cl(rb.convs1[m], d_xt, d_xt2, cur_L, 1, pad1, dil, d_col, col_cap_floats, d_tmp_lc,
                               tmp_lc_cap_floats, blas, stream);

          impl_->run_alias_free_act(rb.acts[2 * m + 1], d_xt2, d_up2x, d_xt, cur_L, stream);
          impl_->run_conv1d_cl(rb.convs2[m], d_xt, d_xt2, cur_L, 1, pad2, 1, d_col, col_cap_floats, d_tmp_lc,
                               tmp_lc_cap_floats, blas, stream);

          audio_vae_kernels::add_inplace_f32(d_xr, d_xt2, stage_elems, stream);
        }

        if (j == 0) {
          H3CUDA_CUDA_CHECK(cudaMemcpyAsync(d_xsum, d_xr, stage_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                          stream));
        } else {
          audio_vae_kernels::add_inplace_f32(d_xsum, d_xr, stage_elems, stream);
        }
      }

      audio_vae_kernels::scale_f32(d_xsum, 1.0f / static_cast<float>(kNumResKernels), stage_elems, stream);
      std::swap(d_x, d_xsum);
    }

    // 5. activation_post -> conv_post (8 -> 1, k=7, pad=3, no bias) -> clamp [-1, 1]
    impl_->run_alias_free_act(impl_->activation_post, d_x, d_up2x, d_y, cur_L, stream);
    impl_->run_conv1d_cl(impl_->conv_post, d_y, d_x, cur_L, 1, 3, 1, d_col, col_cap_floats, d_tmp_lc,
                         tmp_lc_cap_floats, blas, stream);
    audio_vae_kernels::clamp_f32(d_x, -1.0f, 1.0f, out_samples, stream);

    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(pcm_out.data() + static_cast<std::size_t>(ch) * out_samples, d_x,
                                    static_cast<std::size_t>(out_samples) * sizeof(float), cudaMemcpyDeviceToHost,
                                    stream));
  }

  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  return pcm_out;
}

std::vector<float> AudioVAE::encode_stereo(const std::vector<float>& pcm_stereo_32k, int num_samples, int& out_t_enc,
                                           BlasEngine& blas, Arena& arena, cudaStream_t stream) {
  if (!loaded_ || !impl_) throw std::runtime_error("AudioVAE::encode_stereo called before load()");
  if (!impl_->has_encoder) throw std::runtime_error("AudioVAE::encode_stereo: checkpoint has no encoder weights");

  if (num_samples <= 0) {
    out_t_enc = 0;
    return {};
  }
  if (pcm_stereo_32k.size() < static_cast<std::size_t>(kChannels) * num_samples) {
    throw std::runtime_error("AudioVAE::encode_stereo: input PCM buffer too small");
  }

  const int T_enc = (num_samples + kHopLength - 1) / kHopLength;
  const int L_pad = T_enc * kHopLength;
  out_t_enc = T_enc;

  std::vector<float> out_latents(static_cast<std::size_t>(kChannels) * T_enc * kLatentChannels, 0.0f);

  // Max encoder activation: after block.0 -> [64, L_pad] (for 10s = 20.48M floats = 80 MiB).
  const std::size_t max_act_elems = std::max<std::size_t>(static_cast<std::size_t>(L_pad) * 64,
                                                          static_cast<std::size_t>(T_enc) * 6144);
  const std::size_t col_cap_floats = 16ULL << 20;     // 64 MiB
  const std::size_t tmp_lc_cap_floats = 8ULL << 20;   // 32 MiB

  const std::size_t need_bytes =
      (3ULL * max_act_elems + col_cap_floats + tmp_lc_cap_floats + static_cast<std::size_t>(T_enc) * 12544ULL) *
          sizeof(float) +
      32ULL * 256ULL;
  Arena fallback_arena;
  Arena* use_arena = &arena;
  if (arena.capacity() < arena.used() + need_bytes) {
    fallback_arena.reserve(need_bytes);
    use_arena = &fallback_arena;
  }
  Arena::Scope sc(*use_arena);

  float* d_x = use_arena->alloc<float>(max_act_elems);
  float* d_y = use_arena->alloc<float>(max_act_elems);
  float* d_tmp = use_arena->alloc<float>(max_act_elems);
  float* d_col = use_arena->alloc<float>(col_cap_floats);
  float* d_tmp_lc = use_arena->alloc<float>(tmp_lc_cap_floats);

  // AttnProjection buffers (tiny: T_enc ~ 400 for 10s audio)
  float* d_enc_lc = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 2048);
  float* d_norm = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 2048);
  float* d_qkv = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 6144);
  float* d_attn_out = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 2048);
  float* d_pooled = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 32);
  float* d_skip = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 32);
  float* d_proj_out = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 32);
  float* d_mlp_n = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 32);
  float* d_mlp_g = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 64);
  float* d_mlp_u = use_arena->alloc<float>(static_cast<std::size_t>(T_enc) * 64);

  std::vector<float> h_padded(L_pad, 0.0f);
  std::vector<float> h_ch_lat(static_cast<std::size_t>(T_enc) * kLatentChannels);

  for (int ch = 0; ch < kChannels; ++ch) {
    std::fill(h_padded.begin(), h_padded.end(), 0.0f);
    std::memcpy(h_padded.data(), pcm_stereo_32k.data() + static_cast<std::size_t>(ch) * num_samples,
                static_cast<std::size_t>(num_samples) * sizeof(float));
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(d_y, h_padded.data(), static_cast<std::size_t>(L_pad) * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));

    // encoder.block.0: 1 -> 64, k=7, pad=3
    impl_->run_conv1d_cl(impl_->enc_in, d_y, d_x, L_pad, 1, 3, 1, d_col, col_cap_floats, d_tmp_lc, tmp_lc_cap_floats,
                         blas, stream);

    int cur_L = L_pad;
    int cur_C = 64;

    // encoder.block.1..5
    for (int s = 0; s < kNumEncStages; ++s) {
      const auto& eb = impl_->enc_blocks[s];
      const int rate = kEncRates[s];
      const int64_t stage_elems = static_cast<int64_t>(cur_C) * cur_L;

      for (int r = 0; r < 3; ++r) {
        const auto& ru = eb.units[r];
        const int dil = kEncResDils[r];
        const int pad = 3 * dil;

        audio_vae_kernels::snake1d_f32(d_x, ru.alpha0, d_y, cur_C, cur_L, stream);
        impl_->run_conv1d_cl(ru.conv1, d_y, d_tmp, cur_L, 1, pad, dil, d_col, col_cap_floats, d_tmp_lc,
                             tmp_lc_cap_floats, blas, stream);
        audio_vae_kernels::snake1d_f32(d_tmp, ru.alpha2, d_y, cur_C, cur_L, stream);
        impl_->run_conv1d_cl(ru.conv3, d_y, d_tmp, cur_L, 1, 0, 1, d_col, col_cap_floats, d_tmp_lc, tmp_lc_cap_floats,
                             blas, stream);
        audio_vae_kernels::add_inplace_f32(d_x, d_tmp, stage_elems, stream);
      }

      audio_vae_kernels::snake1d_f32(d_x, eb.alpha3, d_y, cur_C, cur_L, stream);
      const int down_pad = (rate + 1) / 2;  // math.ceil(rate / 2)
      impl_->run_conv1d_cl(eb.down_conv, d_y, d_x, cur_L, rate, down_pad, 1, d_col, col_cap_floats, d_tmp_lc,
                           tmp_lc_cap_floats, blas, stream);
      cur_L /= rate;
      cur_C *= 2;
    }

    // encoder.block.6 (Snake1d(2048)) + encoder.block.7 (2048 -> 2048, k=3, pad=1)
    audio_vae_kernels::snake1d_f32(d_x, impl_->enc_final_alpha, d_y, cur_C, cur_L, stream);
    impl_->run_conv1d_cl(impl_->enc_final_conv, d_y, d_x, cur_L, 1, 1, 1, d_col, col_cap_floats, d_tmp_lc,
                         tmp_lc_cap_floats, blas, stream);

    // Transpose [2048, T_enc] -> [T_enc, 2048] for AttnProjection
    audio_vae_kernels::transpose_cl_to_lc_f32(d_x, d_enc_lc, 2048, T_enc, stream);

    // Branch 1: proj(norm3(x))
    layernorm_f32(d_enc_lc, impl_->pre_norm3.weight, impl_->pre_norm3.bias, d_norm, T_enc, 2048, kLayerNormEps, stream);
    blas.gemm_f32_tn(T_enc, 32, 2048, d_norm, impl_->pre_proj.weight, d_skip, impl_->pre_proj.bias, stream);

    // Branch 2: attn(norm1(x))
    layernorm_f32(d_enc_lc, impl_->pre_norm1.weight, impl_->pre_norm1.bias, d_norm, T_enc, 2048, kLayerNormEps, stream);
    blas.gemm_f32_tn(T_enc, 6144, 2048, d_norm, impl_->attn_qkv_w, d_qkv, impl_->attn_qkv_bias, stream);
    audio_vae_kernels::causal_sdpa_f32(d_qkv, d_attn_out, T_enc, /*num_heads=*/8, /*head_dim=*/256, stream);
    audio_vae_kernels::mean_heads_adaptive_pool_f32(d_attn_out, d_pooled, T_enc, /*num_heads=*/8, /*head_dim=*/256,
                                                    /*out_dim=*/32, stream);
    blas.gemm_f32_tn(T_enc, 32, 32, d_pooled, impl_->attn_proj.weight, d_proj_out, impl_->attn_proj.bias, stream);

    // x = proj(norm3(x)) + attn(norm1(x))
    audio_vae_kernels::add_inplace_f32(d_skip, d_proj_out, static_cast<int64_t>(T_enc) * 32, stream);

    // x = x + mlp(norm2(x)), where mlp applies mlp.norm -> GELU(tanh)(w0) * w1 -> w2
    layernorm_f32(d_skip, impl_->pre_norm2.weight, impl_->pre_norm2.bias, d_mlp_n, T_enc, 32, kLayerNormEps, stream);
    layernorm_f32(d_mlp_n, impl_->mlp_norm.weight, impl_->mlp_norm.bias, d_pooled, T_enc, 32, kLayerNormEps, stream);
    blas.gemm_f32_tn(T_enc, 64, 32, d_pooled, impl_->mlp_w0.weight, d_mlp_g, impl_->mlp_w0.bias, stream);
    blas.gemm_f32_tn(T_enc, 64, 32, d_pooled, impl_->mlp_w1.weight, d_mlp_u, impl_->mlp_w1.bias, stream);
    audio_vae_kernels::geglu_tanh_f32(d_mlp_g, d_mlp_u, d_mlp_g, static_cast<int64_t>(T_enc) * 64, stream);
    blas.gemm_f32_tn(T_enc, 32, 64, d_mlp_g, impl_->mlp_w2.weight, d_proj_out, impl_->mlp_w2.bias, stream);
    audio_vae_kernels::add_inplace_f32(d_skip, d_proj_out, static_cast<int64_t>(T_enc) * 32, stream);

    // mean_proj (1x1 Conv1d 32 -> 32)
    blas.gemm_f32_tn(T_enc, 32, 32, d_skip, impl_->mean_proj.weight, d_proj_out, impl_->mean_proj.bias, stream);

    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(h_ch_lat.data(), d_proj_out, h_ch_lat.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
    H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Normalize (z - mean) / std and store channel-major [2 * T_enc, 32]
    float* dst_ch = out_latents.data() + static_cast<std::size_t>(ch) * T_enc * kLatentChannels;
    for (int t = 0; t < T_enc; ++t) {
      for (int c = 0; c < kLatentChannels; ++c) {
        std::size_t idx = static_cast<std::size_t>(t) * kLatentChannels + c;
        dst_ch[idx] = (h_ch_lat[idx] - kAudioLatentsMean[c]) / kAudioLatentsStd[c];
      }
    }
  }

  return out_latents;
}

}  // namespace h3cuda
