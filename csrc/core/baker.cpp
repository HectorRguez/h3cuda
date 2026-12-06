#include "core/baker.h"

#include "core/cuda_utils.h"
#include "core/fp8_gemm.h"
#include "core/ops.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3cuda {
namespace {

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
  return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

uint16_t f32_to_bf16_bits(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  // Preserve NaN payload while rounding normal/subnormal values to nearest-even.
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

std::string strip_weight_suffix(const std::string& name) {
  if (ends_with(name, ".weight")) {
    return name.substr(0, name.size() - 7);
  }
  return name;
}

std::string make_scale_key(const std::string& weight_name) {
  return strip_weight_suffix(weight_name) + ".scale";
}

// Parse "<prefix><int>.<rest>" where prefix ends right before the digits.
bool parse_indexed_block(std::string_view key, std::string_view prefix, int& out_idx, std::string_view& out_rest) {
  if (!starts_with(key, prefix)) return false;
  std::size_t pos = prefix.size();
  if (pos >= key.size() || key[pos] < '0' || key[pos] > '9') return false;
  int idx = 0;
  while (pos < key.size() && key[pos] >= '0' && key[pos] <= '9') {
    idx = idx * 10 + (key[pos] - '0');
    ++pos;
  }
  if (pos >= key.size() || key[pos] != '.') return false;
  out_idx = idx;
  out_rest = key.substr(pos + 1);
  return true;
}

// Extract integer layer index after "layers." anywhere in key (e.g. "model.language_model.layers.42.self_attn...").
bool parse_qwen_layer_index(std::string_view key, int& out_idx) {
  std::size_t p = key.find("layers.");
  if (p == std::string_view::npos) return false;
  p += 7;
  if (p >= key.size() || key[p] < '0' || key[p] > '9') return false;
  int idx = 0;
  while (p < key.size() && key[p] >= '0' && key[p] <= '9') {
    idx = idx * 10 + (key[p] - '0');
    ++p;
  }
  if (p >= key.size() || key[p] != '.') return false;
  out_idx = idx;
  return true;
}

struct GpuBakerCtx {
  CudaStream stream;
  BlasEngine blas;
  DeviceBuffer d_w_f32;
  DeviceBuffer d_lora_b;
  DeviceBuffer d_lora_at;
  DeviceBuffer d_fp8;
  DeviceBuffer d_bf16;
  DeviceBuffer d_scale;

  GpuBakerCtx() { d_scale.alloc(sizeof(float)); }

  void upload_w_f32(const float* host_w, int64_t numel) {
    d_w_f32.copy_from_host(host_w, static_cast<std::size_t>(numel) * sizeof(float), stream);
  }

  void upload_reader_as_f32(const SafeTensorsReader& reader, const std::string& name) {
    const TensorMeta& m = reader.meta(name);
    const int64_t numel = m.numel();
    d_w_f32.alloc(static_cast<std::size_t>(numel) * sizeof(float));
    if (m.dtype == DType::FP32) {
      d_w_f32.copy_from_host(reader.raw_ptr(name), m.nbytes, stream);
    } else if (m.dtype == DType::BF16) {
      d_bf16.copy_from_host(reader.raw_ptr(name), m.nbytes, stream);
      cast_bf16_to_f32(d_bf16.data<__nv_bfloat16>(), d_w_f32.data<float>(), numel, stream);
    } else {
      auto f32 = reader.load_f32(name);
      d_w_f32.copy_from_host(f32.data(), f32.size() * sizeof(float), stream);
    }
  }

  // Computes W_slice[slice_rows, K] += scaling * (B_maybe_swapped[slice_rows, rank] @ A[rank, K]) on GPU.
  void fold_lora_into_device_w(int row_offset, int slice_rows, int K, const float* lora_a, const float* lora_b,
                               int rank, float scaling, bool swap_b_halves) {
    if (swap_b_halves && (slice_rows & 1) != 0) {
      throw std::runtime_error("Cannot half-swap lora_B with odd row count: " + std::to_string(slice_rows));
    }

    std::vector<float> b_scaled(static_cast<std::size_t>(slice_rows) * static_cast<std::size_t>(rank));
    if (swap_b_halves) {
      const int half = slice_rows / 2;
      for (int r = 0; r < half; ++r) {
        const float* src_hi = lora_b + static_cast<std::size_t>(r + half) * rank;
        const float* src_lo = lora_b + static_cast<std::size_t>(r) * rank;
        float* dst_lo = b_scaled.data() + static_cast<std::size_t>(r) * rank;
        float* dst_hi = b_scaled.data() + static_cast<std::size_t>(r + half) * rank;
        for (int c = 0; c < rank; ++c) {
          dst_lo[c] = src_hi[c] * scaling;
          dst_hi[c] = src_lo[c] * scaling;
        }
      }
    } else {
      const std::size_t nb = b_scaled.size();
      for (std::size_t i = 0; i < nb; ++i) {
        b_scaled[i] = lora_b[i] * scaling;
      }
    }

    // Transpose A[rank, K] -> A_T[K, rank] so gemm_f32_tn computes B_scaled @ A_T^T = B_scaled @ A.
    std::vector<float> a_t(static_cast<std::size_t>(K) * static_cast<std::size_t>(rank));
    for (int r = 0; r < rank; ++r) {
      const float* a_row = lora_a + static_cast<std::size_t>(r) * K;
      for (int k = 0; k < K; ++k) {
        a_t[static_cast<std::size_t>(k) * rank + r] = a_row[k];
      }
    }

    d_lora_b.copy_from_host(b_scaled.data(), b_scaled.size() * sizeof(float), stream);
    d_lora_at.copy_from_host(a_t.data(), a_t.size() * sizeof(float), stream);

    float* dst_slice = d_w_f32.data<float>() + static_cast<std::size_t>(row_offset) * static_cast<std::size_t>(K);
    blas.gemm_f32_tn(slice_rows, K, rank, d_lora_b.data<float>(), d_lora_at.data<float>(), dst_slice, nullptr, stream,
                     /*beta=*/1.0f);
  }

  void quantize_device_f32_to_fp8_host(int64_t numel, std::vector<uint8_t>& out_fp8, float& out_scale) {
    const std::size_t n = static_cast<std::size_t>(numel);
    d_fp8.alloc(n);
    quantize_f32_to_fp8_tensor(d_w_f32.data<float>(), d_fp8.data<__nv_fp8_e4m3>(), d_scale.data<float>(), numel,
                               stream);
    out_fp8.resize(n);
    d_fp8.copy_to_host(out_fp8.data(), n, stream);
    d_scale.copy_to_host(&out_scale, sizeof(float), stream);
    stream.sync();
  }

  void quantize_reader_tensor_to_fp8_host(const SafeTensorsReader& reader, const std::string& name,
                                          std::vector<uint8_t>& out_fp8, float& out_scale) {
    const TensorMeta& m = reader.meta(name);
    const int64_t numel = m.numel();
    const std::size_t n = static_cast<std::size_t>(numel);
    d_fp8.alloc(n);

    if (m.dtype == DType::BF16) {
      d_bf16.copy_from_host(reader.raw_ptr(name), m.nbytes, stream);
      quantize_bf16_to_fp8_tensor(d_bf16.data<__nv_bfloat16>(), d_fp8.data<__nv_fp8_e4m3>(), d_scale.data<float>(),
                                  numel, stream);
    } else if (m.dtype == DType::FP32) {
      d_w_f32.copy_from_host(reader.raw_ptr(name), m.nbytes, stream);
      quantize_f32_to_fp8_tensor(d_w_f32.data<float>(), d_fp8.data<__nv_fp8_e4m3>(), d_scale.data<float>(), numel,
                                 stream);
    } else {
      auto f32 = reader.load_f32(name);
      d_w_f32.copy_from_host(f32.data(), f32.size() * sizeof(float), stream);
      quantize_f32_to_fp8_tensor(d_w_f32.data<float>(), d_fp8.data<__nv_fp8_e4m3>(), d_scale.data<float>(), numel,
                                 stream);
    }

    out_fp8.resize(n);
    d_fp8.copy_to_host(out_fp8.data(), n, stream);
    d_scale.copy_to_host(&out_scale, sizeof(float), stream);
    stream.sync();
  }

  void download_device_f32_as_bf16_host(int64_t numel, std::vector<uint8_t>& out_bf16) {
    const std::size_t bytes = static_cast<std::size_t>(numel) * sizeof(__nv_bfloat16);
    d_bf16.alloc(bytes);
    cast_f32_to_bf16(d_w_f32.data<float>(), d_bf16.data<__nv_bfloat16>(), numel, stream);
    out_bf16.resize(bytes);
    d_bf16.copy_to_host(out_bf16.data(), bytes, stream);
    stream.sync();
  }

  void download_device_f32_host(int64_t numel, std::vector<uint8_t>& out_f32) {
    const std::size_t bytes = static_cast<std::size_t>(numel) * sizeof(float);
    out_f32.resize(bytes);
    d_w_f32.copy_to_host(out_f32.data(), bytes, stream);
    stream.sync();
  }
};

// Helper to keep owned byte buffers alive without pointer invalidation until write_safetensors finishes.
struct TensorBag {
  std::deque<std::vector<uint8_t>> owned_buffers;
  std::vector<WriteTensorSpec> specs;

  void add_view(const std::string& name, DType dtype, std::vector<int64_t> shape, const void* ptr, std::size_t nbytes) {
    specs.push_back(WriteTensorSpec{name, dtype, std::move(shape), ptr, nbytes});
  }

  void add_owned(const std::string& name, DType dtype, std::vector<int64_t> shape, std::vector<uint8_t>&& bytes) {
    const std::size_t nbytes = bytes.size();
    owned_buffers.push_back(std::move(bytes));
    specs.push_back(WriteTensorSpec{name, dtype, std::move(shape), owned_buffers.back().data(), nbytes});
  }

  void add_f32_scalar(const std::string& name, float val) {
    std::vector<uint8_t> buf(sizeof(float));
    std::memcpy(buf.data(), &val, sizeof(float));
    add_owned(name, DType::FP32, {1}, std::move(buf));
  }

  void add_reader_as_f32(const SafeTensorsReader& r, const std::string& name) {
    const TensorMeta& m = r.meta(name);
    if (m.dtype == DType::FP32) {
      add_view(name, DType::FP32, m.shape, r.raw_ptr(name), m.nbytes);
      return;
    }
    auto f32 = r.load_f32(name);
    std::vector<uint8_t> buf(f32.size() * sizeof(float));
    if (!buf.empty()) std::memcpy(buf.data(), f32.data(), buf.size());
    add_owned(name, DType::FP32, m.shape, std::move(buf));
  }

  void add_reader_as_bf16(const SafeTensorsReader& r, const std::string& name) {
    const TensorMeta& m = r.meta(name);
    if (m.dtype == DType::BF16) {
      add_view(name, DType::BF16, m.shape, r.raw_ptr(name), m.nbytes);
      return;
    }
    auto f32 = r.load_f32(name);
    std::vector<uint8_t> buf(f32.size() * sizeof(uint16_t));
    uint16_t* dst = reinterpret_cast<uint16_t*>(buf.data());
    for (std::size_t i = 0; i < f32.size(); ++i) {
      dst[i] = f32_to_bf16_bits(f32[i]);
    }
    add_owned(name, DType::BF16, m.shape, std::move(buf));
  }
};

// ---------------------------------------------------------------------------
// Stage 1/2: MiniMax-H3 DiT (FL2VA / Ref2VA) + LightX2V LoRA Folding -> FP8
// ---------------------------------------------------------------------------
struct RawLoraEntry {
  std::string a_key;
  std::string b_key;
  std::string alpha_key;
};

struct MappedLoraOp {
  std::string a_key;
  std::string b_key;
  std::string alpha_key;
  int target_slice = -1;  // -1 = full, 0 = Q, 1 = K, 2 = V
  bool swap_b_halves = false;
};

std::string strip_lora_prefixes(std::string_view key) {
  static constexpr std::string_view kPrefixes[] = {
      "model.diffusion_model.",
      "diffusion_model.",
      "transformer.",
      "model.",
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto p : kPrefixes) {
      if (starts_with(key, p)) {
        key.remove_prefix(p.size());
        changed = true;
        break;
      }
    }
  }
  return std::string(key);
}

std::string first_existing_key(const SafeTensorsReader& r, std::initializer_list<std::string> candidates) {
  for (const auto& c : candidates) {
    if (r.has(c)) return c;
  }
  return {};
}

bool is_dit_fp8_block_weight(const std::string& name, const TensorMeta& m) {
  if (m.shape.size() != 2) return false;
  int blk_idx = -1;
  std::string_view rest;
  if (!parse_indexed_block(name, "blocks.", blk_idx, rest)) return false;
  if (blk_idx < 0 || blk_idx >= 50) return false;
  return rest == "attn.qkv_proj.weight" || rest == "attn.out_proj.weight" || rest == "mlp.fc1.weight" ||
         rest == "mlp.fc2.weight" || rest == "adaln_proj.linear.weight";
}

bool is_dit_fp32_invariant(const std::string& name) {
  if (starts_with(name, "video_patch_proj.")) return true;
  if (starts_with(name, "audio_patch_proj.")) return true;
  if (starts_with(name, "time_embedder.")) return true;
  if (starts_with(name, "final_layer.video_out.")) return true;
  if (starts_with(name, "final_layer.audio_out.")) return true;
  if (name.find("inv_freq") != std::string::npos) return true;
  return false;
}

bool is_dit_block_qkv_proj(const std::string& name, bool& is_bias) {
  int blk_idx = -1;
  std::string_view rest;
  if (parse_indexed_block(name, "blocks.", blk_idx, rest)) {
    if (blk_idx < 0 || blk_idx >= 50) return false;
  } else if (parse_indexed_block(name, "token_refiner.blocks.", blk_idx, rest)) {
    if (blk_idx < 0 || blk_idx >= 2) return false;
  } else {
    return false;
  }
  if (rest == "attn.qkv_proj.weight") {
    is_bias = false;
    return true;
  }
  if (rest == "attn.qkv_proj.bias") {
    is_bias = true;
    return true;
  }
  return false;
}

// Reorder native head-grouped [H, 3, D, K] (D=128) -> clean [3, H, D, K] ([Q; K; V]).
std::vector<float> reorder_head_grouped_qkv_f32(const std::vector<float>& src, int N, int K, int head_dim = 128) {
  if (N % (3 * head_dim) != 0) {
    throw std::runtime_error("Unexpected qkv_proj row count " + std::to_string(N) + " (not divisible by 3*" +
                             std::to_string(head_dim) + ")");
  }
  const int H = N / (3 * head_dim);
  std::vector<float> dst(src.size());
  for (int h = 0; h < H; ++h) {
    for (int c = 0; c < 3; ++c) {
      const int src_row0 = (h * 3 + c) * head_dim;
      const int dst_row0 = (c * H + h) * head_dim;
      std::memcpy(dst.data() + static_cast<std::size_t>(dst_row0) * K,
                  src.data() + static_cast<std::size_t>(src_row0) * K,
                  static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(K) * sizeof(float));
    }
  }
  return dst;
}

std::unordered_map<std::string, std::vector<MappedLoraOp>> build_dit_lora_map(const SafeTensorsReader& base_reader,
                                                                              const SafeTensorsReader& lora_reader) {
  std::unordered_map<std::string, RawLoraEntry> raw_map;
  for (const auto& full_key : lora_reader.keys()) {
    std::string_view sv(full_key);
    std::string base;
    enum class Part { None, A, B, Alpha } part = Part::None;

    if (ends_with(sv, ".lora_A.default.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 22));
      part = Part::A;
    } else if (ends_with(sv, ".lora_B.default.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 22));
      part = Part::B;
    } else if (ends_with(sv, ".lora_A.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 14));
      part = Part::A;
    } else if (ends_with(sv, ".lora_B.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 14));
      part = Part::B;
    } else if (ends_with(sv, ".lora_down.default.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 25));
      part = Part::A;
    } else if (ends_with(sv, ".lora_up.default.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 23));
      part = Part::B;
    } else if (ends_with(sv, ".lora_down.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 17));
      part = Part::A;
    } else if (ends_with(sv, ".lora_up.weight")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 15));
      part = Part::B;
    } else if (ends_with(sv, ".lora_alpha")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 11));
      part = Part::Alpha;
    } else if (ends_with(sv, ".alpha")) {
      base = strip_lora_prefixes(sv.substr(0, sv.size() - 6));
      part = Part::Alpha;
    }

    if (part == Part::None) continue;
    auto& entry = raw_map[base];
    if (part == Part::A) entry.a_key = full_key;
    if (part == Part::B) entry.b_key = full_key;
    if (part == Part::Alpha) entry.alpha_key = full_key;
  }

  std::unordered_map<std::string, std::vector<MappedLoraOp>> out;
  int matched = 0;
  int unmatched = 0;

  for (const auto& [base, entry] : raw_map) {
    if (entry.a_key.empty() || entry.b_key.empty()) continue;

    std::string target;
    int slice = -1;
    bool swap_b_halves = false;

    int idx = -1;
    std::string_view rest;

    // 1. Main DiT transformer blocks: Diffusers `transformer_blocks.{i}.*` or native `blocks.{i}.*`
    if (parse_indexed_block(base, "transformer_blocks.", idx, rest) ||
        parse_indexed_block(base, "blocks.", idx, rest)) {
      const std::string pfx = "blocks." + std::to_string(idx) + ".";
      if (rest == "attn.to_q") {
        target = pfx + "attn.qkv_proj.weight";
        slice = 0;
      } else if (rest == "attn.to_k") {
        target = pfx + "attn.qkv_proj.weight";
        slice = 1;
      } else if (rest == "attn.to_v") {
        target = pfx + "attn.qkv_proj.weight";
        slice = 2;
      } else if (rest == "attn.to_qkv" || rest == "attn.qkv_proj") {
        target = pfx + "attn.qkv_proj.weight";
      } else if (rest == "attn.to_out.0" || rest == "attn.out_proj") {
        target = pfx + "attn.out_proj.weight";
      } else if (rest == "ff.net.0.proj") {
        target = pfx + "mlp.fc1.weight";
        swap_b_halves = true;  // Diffusers [up; gate] -> native [gate; up]
      } else if (rest == "mlp.fc1") {
        target = pfx + "mlp.fc1.weight";
      } else if (rest == "ff.net.2" || rest == "mlp.fc2") {
        target = pfx + "mlp.fc2.weight";
      } else if (rest == "adaln_proj.linear") {
        target = pfx + "adaln_proj.linear.weight";
      }
    }
    // 2. Token refiner blocks: Diffusers `token_refiner.refiner_blocks.{0..1}.*` -> native `token_refiner.blocks.{0..1}.*`
    else if (parse_indexed_block(base, "token_refiner.refiner_blocks.", idx, rest) ||
             parse_indexed_block(base, "token_refiner.blocks.", idx, rest)) {
      const std::string pfx = "token_refiner.blocks." + std::to_string(idx) + ".";
      if (base_reader.has(base + ".weight")) {
        target = base + ".weight";
      } else if (rest == "attn.to_q" || rest == "attn.to_k" || rest == "attn.to_v") {
        int s = (rest == "attn.to_q") ? 0 : ((rest == "attn.to_k") ? 1 : 2);
        target = first_existing_key(base_reader, {pfx + "attn.qkv_proj.weight", pfx + "self_attn_qkv.weight"});
        if (!target.empty()) {
          slice = s;
        } else {
          target = first_existing_key(base_reader, {pfx + std::string(rest) + ".weight"});
        }
      } else if (rest == "attn.to_out.0" || rest == "attn.out_proj" || rest == "self_attn_proj") {
        target = first_existing_key(
            base_reader, {pfx + "attn.out_proj.weight", pfx + "self_attn_proj.weight", pfx + "attn.to_out.0.weight"});
      } else if (rest == "ff.net.0.proj" || rest == "ff.net.0" || rest == "mlp.fc1") {
        target = first_existing_key(base_reader, {pfx + "mlp.fc1.weight", pfx + "ff.net.0.proj.weight"});
        if (rest == "ff.net.0.proj" && target == pfx + "mlp.fc1.weight" && base_reader.has(pfx + "mlp.fc2.weight")) {
          // Only swap halves if fc1 is gated (2x fc2 input dim).
          const auto& fc1_m = base_reader.meta(target);
          const auto& fc2_m = base_reader.meta(pfx + "mlp.fc2.weight");
          if (fc1_m.shape.size() == 2 && fc2_m.shape.size() == 2 && fc1_m.shape[0] == 2 * fc2_m.shape[1]) {
            swap_b_halves = true;
          }
        }
      } else if (rest == "ff.net.2" || rest == "mlp.fc2") {
        target = first_existing_key(base_reader, {pfx + "mlp.fc2.weight", pfx + "ff.net.2.weight"});
      } else if (rest == "adaln_proj.linear" || rest == "adaLN_modulation.1") {
        target = first_existing_key(base_reader,
                                    {pfx + "adaln_proj.linear.weight", pfx + "adaLN_modulation.1.weight"});
      }
    }
    // 3. Final layer norm_out.linear
    else if (base == "norm_out.linear") {
      target = first_existing_key(base_reader, {"final_layer.adaln_proj.linear.weight",
                                                "final_layer.adaLN_modulation.1.weight",
                                                "final_layer.norm_out.linear.weight", "norm_out.linear.weight"});
    }
    // 4. Direct match fallback
    else if (base_reader.has(base + ".weight")) {
      target = base + ".weight";
    }

    if (!target.empty() && base_reader.has(target)) {
      out[target].push_back(MappedLoraOp{entry.a_key, entry.b_key, entry.alpha_key, slice, swap_b_halves});
      ++matched;
    } else {
      std::fprintf(stderr, "[baker] Warning: unmatched LoRA key '%s' (target '%s')\n", base.c_str(), target.c_str());
      ++unmatched;
    }
  }

  std::fprintf(stderr, "[baker] LoRA mapping: %d adapters matched across %zu base weights (%d unmatched)\n", matched,
               out.size(), unmatched);
  return out;
}

bool parse_dit_adaln_key(const std::string& name, int& out_layer, bool& out_is_bias) {
  int blk_idx = -1;
  std::string_view rest;
  if (parse_indexed_block(name, "blocks.", blk_idx, rest) && blk_idx >= 0 && blk_idx < 50) {
    if (rest == "adaln_proj.linear.weight") {
      out_layer = blk_idx;
      out_is_bias = false;
      return true;
    }
    if (rest == "adaln_proj.linear.bias") {
      out_layer = blk_idx;
      out_is_bias = true;
      return true;
    }
    return false;
  }
  if (name == "final_layer.adaln_proj.linear.weight") {
    out_layer = -1;
    out_is_bias = false;
    return true;
  }
  if (name == "final_layer.adaln_proj.linear.bias") {
    out_layer = -1;
    out_is_bias = true;
    return true;
  }
  return false;
}

std::vector<float> build_adaln_t_values() {
  auto apply_flow_shift = [](double u, double shift) noexcept -> double {
    if (u <= 0.0) return 0.0;
    if (u >= 1.0) return 1.0;
    return (shift * u) / (1.0 + (shift - 1.0) * u);
  };
  auto invert_flow_shift = [](double sigma, double shift) noexcept -> double {
    if (sigma <= 0.0) return 0.0;
    if (sigma >= 1.0) return 1.0;
    const double denom = shift - (shift - 1.0) * sigma;
    if (denom <= 1e-12) return 1.0;
    return std::clamp(sigma / denom, 0.0, 1.0);
  };

  std::vector<float> raw;
  raw.reserve(40);
  // Clean / conditioning / locked-audio timesteps used by packing.cpp (0.0, 0.999, 1.0) + 0.001.
  raw.push_back(0.0f);
  raw.push_back(0.001f);
  raw.push_back(0.999f);
  raw.push_back(1.0f);

  // Exact KNOTS_8STEP_SHIFT6 (first 8 knots) + derived shift=6->3 audio sigmas.
  static constexpr float kKnots8StepShift6[8] = {
      1.0f, 0.976744f, 0.947368f, 0.909091f, 0.857143f, 0.782609f, 0.666667f, 0.461538f,
  };
  for (float sv : kKnots8StepShift6) {
    raw.push_back(std::clamp(1.0f - sv, 0.0f, 1.0f));
    const double u = invert_flow_shift(static_cast<double>(sv), 6.0);
    const float sa = static_cast<float>(apply_flow_shift(u, 3.0));
    raw.push_back(std::clamp(1.0f - sa, 0.0f, 1.0f));
  }

  // Standard uniform 8-step shift=6/3 schedule (when --knots is not passed).
  for (int k = 0; k < 8; ++k) {
    const double u = 1.0 - static_cast<double>(k) / 8.0;
    const float sv = (k == 0) ? 1.0f : static_cast<float>(apply_flow_shift(u, 6.0));
    const float sa = (k == 0) ? 1.0f : static_cast<float>(apply_flow_shift(u, 3.0));
    raw.push_back(std::clamp(1.0f - sv, 0.0f, 1.0f));
    raw.push_back(std::clamp(1.0f - sa, 0.0f, 1.0f));
  }

  std::sort(raw.begin(), raw.end());
  std::vector<float> uniq;
  for (float t : raw) {
    if (uniq.empty() || std::fabs(t - uniq.back()) > 1e-7f) {
      uniq.push_back(t);
    }
  }
  return uniq;
}

void apply_lora_ops_to_device_w(const std::string& name, const TensorMeta& m, const SafeTensorsReader& lora_reader,
                                const std::vector<MappedLoraOp>& ops, GpuBakerCtx& gpu) {
  if (m.shape.size() != 2) {
    throw std::runtime_error("LoRA target is not 2D: " + name);
  }
  const int N = static_cast<int>(m.shape[0]);
  const int K = static_cast<int>(m.shape[1]);
  for (const auto& op : ops) {
    const TensorMeta& am = lora_reader.meta(op.a_key);
    const TensorMeta& bm = lora_reader.meta(op.b_key);
    if (am.shape.size() != 2 || bm.shape.size() != 2) {
      throw std::runtime_error("Expected 2D LoRA tensors for " + op.a_key + " / " + op.b_key);
    }
    const int rank = static_cast<int>(am.shape[0]);
    const int k_a = static_cast<int>(am.shape[1]);
    const int n_b = static_cast<int>(bm.shape[0]);
    if (bm.shape[1] != rank) {
      throw std::runtime_error("LoRA rank mismatch for " + op.a_key + " / " + op.b_key);
    }
    int slice_rows = N;
    int row_offset = 0;
    if (op.target_slice >= 0) {
      if (N % 3 != 0) {
        throw std::runtime_error("Sliced LoRA target not divisible by 3: " + name);
      }
      slice_rows = N / 3;
      row_offset = op.target_slice * slice_rows;
    }
    if (n_b != slice_rows || k_a != K) {
      throw std::runtime_error("LoRA shape mismatch for " + name + ": base slice=[" + std::to_string(slice_rows) +
                               "," + std::to_string(K) + "], lora_B=[" + std::to_string(n_b) + "," +
                               std::to_string(rank) + "], lora_A=[" + std::to_string(rank) + "," +
                               std::to_string(k_a) + "]");
    }

    float alpha = 8.0f;
    if (!op.alpha_key.empty()) {
      auto av = lora_reader.load_f32(op.alpha_key);
      if (!av.empty()) alpha = av[0];
    }
    const float scaling = alpha / static_cast<float>(rank);

    auto a_f32 = lora_reader.load_f32(op.a_key);
    auto b_f32 = lora_reader.load_f32(op.b_key);
    gpu.fold_lora_into_device_w(row_offset, slice_rows, K, a_f32.data(), b_f32.data(), rank, scaling,
                                op.swap_b_halves);
  }
}

void bake_dit_variant(const std::filesystem::path& src_dir, const std::filesystem::path& lora_path,
                      const std::filesystem::path& out_path, const char* variant_tag, bool precompute_adaln,
                      GpuBakerCtx& gpu) {
  auto t0 = std::chrono::steady_clock::now();
  std::fprintf(stderr, "[baker] Baking DiT (%s) from %s -> %s\n", variant_tag, src_dir.c_str(), out_path.c_str());

  SafeTensorsReader base_reader;
  base_reader.open(src_dir);

  SafeTensorsReader lora_reader;
  std::unordered_map<std::string, std::vector<MappedLoraOp>> lora_map;
  bool has_lora = false;
  if (!lora_path.empty()) {
    if (!std::filesystem::exists(lora_path)) {
      throw std::runtime_error("LoRA file does not exist: " + lora_path.string());
    }
    lora_reader.open(lora_path);
    lora_map = build_dit_lora_map(base_reader, lora_reader);
    has_lora = true;
  }

  constexpr int kAdalnNumLayers = 50;
  constexpr int kFreqDim = 256;
  constexpr int kTimeHiddenDim = 5376;
  constexpr int kTimeEmbDim = 2688;
  constexpr int kAdalnBlockOut = 96768;
  constexpr int kAdalnFinalOut = 10752;

  const bool do_precompute_adaln =
      precompute_adaln && base_reader.has("time_embedder.proj_in.weight") &&
      base_reader.has("time_embedder.proj_out.weight") && base_reader.has("blocks.0.adaln_proj.linear.weight") &&
      base_reader.has("final_layer.adaln_proj.linear.weight");

  std::vector<float> adaln_t_vals;
  DeviceBuffer d_t_emb_silu;
  DeviceBuffer d_adaln_bias_f32;
  DeviceBuffer d_adaln_out_f32;
  std::vector<uint8_t> adaln_blocks_cache;
  std::vector<uint8_t> adaln_final_cache;
  std::array<bool, kAdalnNumLayers> adaln_block_done{};
  bool adaln_final_done = false;

  if (do_precompute_adaln) {
    adaln_t_vals = build_adaln_t_values();
    const int n_t = static_cast<int>(adaln_t_vals.size());

    // Exact FP32 sinusoidal embeddings [n_t, 256] matching packing.cpp (cos BEFORE sin, t in [0, 1]).
    constexpr int kHalf = kFreqDim / 2;
    std::array<float, kHalf> freqs{};
    const double neg_log_max = -std::log(10000.0);
    for (int j = 0; j < kHalf; ++j) {
      freqs[static_cast<std::size_t>(j)] =
          static_cast<float>(std::exp(neg_log_max * static_cast<double>(j) / static_cast<double>(kHalf)));
    }
    std::vector<float> t_freq(static_cast<std::size_t>(n_t) * kFreqDim);
    for (int r = 0; r < n_t; ++r) {
      const float t = adaln_t_vals[static_cast<std::size_t>(r)];
      float* dst = t_freq.data() + static_cast<std::size_t>(r) * kFreqDim;
      for (int j = 0; j < kHalf; ++j) {
        const float arg = t * freqs[static_cast<std::size_t>(j)];
        dst[j] = std::cos(arg);
        dst[kHalf + j] = std::sin(arg);
      }
    }

    DeviceBuffer d_t_freq;
    DeviceBuffer d_t_hidden;
    d_t_freq.copy_from_host(t_freq.data(), t_freq.size() * sizeof(float), gpu.stream);
    d_t_hidden.alloc(static_cast<std::size_t>(n_t) * kTimeHiddenDim * sizeof(float));
    d_t_emb_silu.alloc(static_cast<std::size_t>(n_t) * kTimeEmbDim * sizeof(float));

    // time_embedder.proj_in: [n_t, 256] -> [n_t, 5376] -> SiLU
    gpu.upload_reader_as_f32(base_reader, "time_embedder.proj_in.weight");
    if (auto it = lora_map.find("time_embedder.proj_in.weight"); it != lora_map.end() && !it->second.empty()) {
      apply_lora_ops_to_device_w("time_embedder.proj_in.weight", base_reader.meta("time_embedder.proj_in.weight"),
                                 lora_reader, it->second, gpu);
    }
    std::vector<float> in_bias_host;
    const float* in_bias_ptr = nullptr;
    if (base_reader.has("time_embedder.proj_in.bias")) {
      in_bias_host = base_reader.load_f32("time_embedder.proj_in.bias");
      d_adaln_bias_f32.copy_from_host(in_bias_host.data(), in_bias_host.size() * sizeof(float), gpu.stream);
      in_bias_ptr = d_adaln_bias_f32.data<float>();
    }
    gpu.blas.gemm_f32_tn(n_t, kTimeHiddenDim, kFreqDim, d_t_freq.data<float>(), gpu.d_w_f32.data<float>(),
                         d_t_hidden.data<float>(), in_bias_ptr, gpu.stream);
    silu_f32(d_t_hidden.data<float>(), d_t_hidden.data<float>(), static_cast<int64_t>(n_t) * kTimeHiddenDim,
             gpu.stream);
    gpu.stream.sync();

    // time_embedder.proj_out: [n_t, 5376] -> [n_t, 2688] -> SiLU
    gpu.upload_reader_as_f32(base_reader, "time_embedder.proj_out.weight");
    if (auto it = lora_map.find("time_embedder.proj_out.weight"); it != lora_map.end() && !it->second.empty()) {
      apply_lora_ops_to_device_w("time_embedder.proj_out.weight", base_reader.meta("time_embedder.proj_out.weight"),
                                 lora_reader, it->second, gpu);
    }
    std::vector<float> out_bias_host;
    const float* out_bias_ptr = nullptr;
    if (base_reader.has("time_embedder.proj_out.bias")) {
      out_bias_host = base_reader.load_f32("time_embedder.proj_out.bias");
      d_adaln_bias_f32.copy_from_host(out_bias_host.data(), out_bias_host.size() * sizeof(float), gpu.stream);
      out_bias_ptr = d_adaln_bias_f32.data<float>();
    }
    gpu.blas.gemm_f32_tn(n_t, kTimeEmbDim, kTimeHiddenDim, d_t_hidden.data<float>(), gpu.d_w_f32.data<float>(),
                         d_t_emb_silu.data<float>(), out_bias_ptr, gpu.stream);
    silu_f32(d_t_emb_silu.data<float>(), d_t_emb_silu.data<float>(), static_cast<int64_t>(n_t) * kTimeEmbDim,
             gpu.stream);
    gpu.stream.sync();

    d_adaln_out_f32.alloc(static_cast<std::size_t>(n_t) * kAdalnBlockOut * sizeof(float));
    adaln_blocks_cache.resize(static_cast<std::size_t>(kAdalnNumLayers) * n_t * kAdalnBlockOut * sizeof(uint16_t));
    adaln_final_cache.resize(static_cast<std::size_t>(n_t) * kAdalnFinalOut * sizeof(uint16_t));
  }

  TensorBag bag;
  int fp8_count = 0;
  int lora_folded_tensors = 0;

  for (const auto& name : base_reader.keys()) {
    const TensorMeta& m = base_reader.meta(name);
    const bool quant_fp8 = is_dit_fp8_block_weight(name, m);
    const bool fp32_inv = is_dit_fp32_invariant(name);
    bool qkv_is_bias = false;
    const bool is_qkv_proj = is_dit_block_qkv_proj(name, qkv_is_bias);
    auto lora_it = lora_map.find(name);
    const bool has_tensor_lora = (lora_it != lora_map.end() && !lora_it->second.empty());

    // Exact AdaLN Precomputation: fold W @ t_emb_silu^T + bias into compact BF16 cache and skip raw weights/biases.
    if (do_precompute_adaln) {
      int adaln_layer = -1;
      bool adaln_is_bias = false;
      if (parse_dit_adaln_key(name, adaln_layer, adaln_is_bias)) {
        if (adaln_is_bias) continue;
        const int n_t = static_cast<int>(adaln_t_vals.size());
        const int n_out = (adaln_layer >= 0) ? kAdalnBlockOut : kAdalnFinalOut;
        if (m.shape.size() != 2 || m.shape[0] != n_out || m.shape[1] != kTimeEmbDim) {
          throw std::runtime_error("Unexpected AdaLN weight shape for " + name);
        }
        gpu.upload_reader_as_f32(base_reader, name);
        if (has_tensor_lora) {
          apply_lora_ops_to_device_w(name, m, lora_reader, lora_it->second, gpu);
          ++lora_folded_tensors;
        }
        const std::string bias_key = strip_weight_suffix(name) + ".bias";
        std::vector<float> bias_host;
        const float* bias_ptr = nullptr;
        if (base_reader.has(bias_key)) {
          bias_host = base_reader.load_f32(bias_key);
          d_adaln_bias_f32.copy_from_host(bias_host.data(), bias_host.size() * sizeof(float), gpu.stream);
          bias_ptr = d_adaln_bias_f32.data<float>();
        }
        gpu.blas.gemm_f32_tn(n_t, n_out, kTimeEmbDim, d_t_emb_silu.data<float>(), gpu.d_w_f32.data<float>(),
                             d_adaln_out_f32.data<float>(), bias_ptr, gpu.stream);
        const int64_t out_numel = static_cast<int64_t>(n_t) * n_out;
        const std::size_t out_bytes = static_cast<std::size_t>(out_numel) * sizeof(uint16_t);
        gpu.d_bf16.alloc(out_bytes);
        cast_f32_to_bf16(d_adaln_out_f32.data<float>(), gpu.d_bf16.data<__nv_bfloat16>(), out_numel, gpu.stream);
        uint8_t* dst = (adaln_layer >= 0)
                           ? (adaln_blocks_cache.data() + static_cast<std::size_t>(adaln_layer) * out_bytes)
                           : adaln_final_cache.data();
        gpu.d_bf16.copy_to_host(dst, out_bytes, gpu.stream);
        gpu.stream.sync();
        if (adaln_layer >= 0) {
          adaln_block_done[static_cast<std::size_t>(adaln_layer)] = true;
        } else {
          adaln_final_done = true;
        }
        continue;
      }
    }

    // Fast path: untouched FP8 block weight with no LoRA and not head-grouped qkv_proj
    if (quant_fp8 && !is_qkv_proj && !has_tensor_lora) {
      std::vector<uint8_t> fp8_bytes;
      float scale = 1.0f;
      gpu.quantize_reader_tensor_to_fp8_host(base_reader, name, fp8_bytes, scale);
      bag.add_owned(name, DType::FP8_E4M3, m.shape, std::move(fp8_bytes));
      bag.add_f32_scalar(make_scale_key(name), scale);
      ++fp8_count;
      continue;
    }

    // Need FP32 working copy on host/GPU if reordering qkv_proj or folding LoRA
    if (is_qkv_proj || has_tensor_lora) {
      std::vector<float> w_f32 = base_reader.load_f32(name);

      if (is_qkv_proj) {
        if (!qkv_is_bias) {
          if (m.shape.size() != 2) {
            throw std::runtime_error("Expected 2D weight for " + name);
          }
          w_f32 = reorder_head_grouped_qkv_f32(w_f32, static_cast<int>(m.shape[0]), static_cast<int>(m.shape[1]), 128);
        } else {
          w_f32 = reorder_head_grouped_qkv_f32(w_f32, static_cast<int>(m.shape[0]), 1, 128);
        }
      }

      if (has_tensor_lora) {
        gpu.upload_w_f32(w_f32.data(), m.numel());
        apply_lora_ops_to_device_w(name, m, lora_reader, lora_it->second, gpu);
        ++lora_folded_tensors;

        if (quant_fp8) {
          std::vector<uint8_t> fp8_bytes;
          float scale = 1.0f;
          gpu.quantize_device_f32_to_fp8_host(m.numel(), fp8_bytes, scale);
          bag.add_owned(name, DType::FP8_E4M3, m.shape, std::move(fp8_bytes));
          bag.add_f32_scalar(make_scale_key(name), scale);
          ++fp8_count;
        } else if (fp32_inv) {
          std::vector<uint8_t> f32_bytes;
          gpu.download_device_f32_host(m.numel(), f32_bytes);
          bag.add_owned(name, DType::FP32, m.shape, std::move(f32_bytes));
        } else {
          std::vector<uint8_t> bf16_bytes;
          gpu.download_device_f32_as_bf16_host(m.numel(), bf16_bytes);
          bag.add_owned(name, DType::BF16, m.shape, std::move(bf16_bytes));
        }
      } else {
        // Reordered qkv_proj with no LoRA
        if (quant_fp8) {
          gpu.upload_w_f32(w_f32.data(), m.numel());
          std::vector<uint8_t> fp8_bytes;
          float scale = 1.0f;
          gpu.quantize_device_f32_to_fp8_host(m.numel(), fp8_bytes, scale);
          bag.add_owned(name, DType::FP8_E4M3, m.shape, std::move(fp8_bytes));
          bag.add_f32_scalar(make_scale_key(name), scale);
          ++fp8_count;
        } else {
          std::vector<uint8_t> bf16_bytes(w_f32.size() * sizeof(uint16_t));
          uint16_t* dst = reinterpret_cast<uint16_t*>(bf16_bytes.data());
          for (std::size_t i = 0; i < w_f32.size(); ++i) dst[i] = f32_to_bf16_bits(w_f32[i]);
          bag.add_owned(name, DType::BF16, m.shape, std::move(bf16_bytes));
        }
      }
      continue;
    }

    // Standard non-FP8, non-LoRA tensor
    if (fp32_inv) {
      bag.add_reader_as_f32(base_reader, name);
    } else {
      bag.add_reader_as_bf16(base_reader, name);
    }
  }

  std::unordered_map<std::string, std::string> meta = {
      {"format", "h3cuda_fp8_v1"},
      {"model", std::string("minimax_h3_dit_") + variant_tag},
      {"qkv_layout", "split_qkv"},
      {"refiner_qkv_layout", "split_qkv"},
      {"lora_folded", has_lora ? lora_path.filename().string() : "none"},
  };

  if (do_precompute_adaln) {
    for (int l = 0; l < kAdalnNumLayers; ++l) {
      if (!adaln_block_done[static_cast<std::size_t>(l)]) {
        throw std::runtime_error("Missing blocks." + std::to_string(l) + ".adaln_proj.linear.weight during precompute");
      }
    }
    if (!adaln_final_done) {
      throw std::runtime_error("Missing final_layer.adaln_proj.linear.weight during precompute");
    }
    const int64_t n_t = static_cast<int64_t>(adaln_t_vals.size());
    std::vector<uint8_t> t_bytes(adaln_t_vals.size() * sizeof(float));
    std::memcpy(t_bytes.data(), adaln_t_vals.data(), t_bytes.size());
    bag.add_owned("adaln_cache.t_values", DType::FP32, {n_t}, std::move(t_bytes));
    bag.add_owned("adaln_cache.blocks", DType::BF16, {kAdalnNumLayers, n_t, kAdalnBlockOut},
                  std::move(adaln_blocks_cache));
    bag.add_owned("adaln_cache.final", DType::BF16, {n_t, kAdalnFinalOut}, std::move(adaln_final_cache));
    meta["adaln_mode"] = "precomputed";
  }

  write_safetensors(out_path, bag.specs, meta);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const std::string adaln_tag =
      do_precompute_adaln ? ("precomputed(" + std::to_string(adaln_t_vals.size()) + "t)") : "fp8";
  std::fprintf(stderr, "[baker] Wrote %s (%zu tensors, %d FP8, %d LoRA-folded, adaln=%s) in %.1fs\n", out_path.c_str(),
               bag.specs.size(), fp8_count, lora_folded_tensors, adaln_tag.c_str(), sec);
}

// ---------------------------------------------------------------------------
// Stage 3: Qwen3-VL 32B -> 50-Layer FP8 + BF16 Vision Tower
// ---------------------------------------------------------------------------
bool is_qwen3vl_fp8_linear(const std::string& name, const TensorMeta& m) {
  if (m.shape.size() != 2) return false;
  return ends_with(name, ".q_proj.weight") || ends_with(name, ".k_proj.weight") || ends_with(name, ".v_proj.weight") ||
         ends_with(name, ".o_proj.weight") || ends_with(name, ".gate_proj.weight") ||
         ends_with(name, ".up_proj.weight") || ends_with(name, ".down_proj.weight");
}

void bake_qwen3vl(const std::filesystem::path& hf_dir, const std::filesystem::path& out_models_dir, GpuBakerCtx& gpu) {
  auto t0 = std::chrono::steady_clock::now();
  const auto src_dir = hf_dir / "FL2VA" / "text_encoder";
  const auto out_path = out_models_dir / "qwen3vl_50l_fp8.safetensors";
  std::fprintf(stderr, "[baker] Baking Qwen3-VL 50L FP8 from %s -> %s\n", src_dir.c_str(), out_path.c_str());

  SafeTensorsReader reader;
  reader.open(src_dir);

  TensorBag bag;
  int fp8_count = 0;
  int discarded = 0;

  for (const auto& name : reader.keys()) {
    const TensorMeta& m = reader.meta(name);

    // 1. Discard lm_head
    if (name.find("lm_head") != std::string::npos) {
      ++discarded;
      continue;
    }

    // 2. Vision tower: keep all model.visual.* / visual.* in BF16
    if (starts_with(name, "model.visual.") || starts_with(name, "visual.")) {
      bag.add_reader_as_bf16(reader, name);
      continue;
    }

    // 3. Token embeddings: keep in BF16
    if (name.find("embed_tokens") != std::string::npos) {
      bag.add_reader_as_bf16(reader, name);
      continue;
    }

    // 4. LM layers 0..49 (discard >= 50)
    int layer_idx = -1;
    if (parse_qwen_layer_index(name, layer_idx)) {
      if (layer_idx < 0 || layer_idx >= 50) {
        ++discarded;
        continue;
      }
      if (is_qwen3vl_fp8_linear(name, m)) {
        std::vector<uint8_t> fp8_bytes;
        float scale = 1.0f;
        gpu.quantize_reader_tensor_to_fp8_host(reader, name, fp8_bytes, scale);
        bag.add_owned(name, DType::FP8_E4M3, m.shape, std::move(fp8_bytes));
        bag.add_f32_scalar(make_scale_key(name), scale);
        ++fp8_count;
      } else {
        bag.add_reader_as_bf16(reader, name);
      }
      continue;
    }

    // Discard unused final norm / auxiliary heads
    ++discarded;
  }

  std::unordered_map<std::string, std::string> meta = {
      {"format", "h3cuda_fp8_v1"},
      {"model", "qwen3vl_32b_50l"},
  };
  write_safetensors(out_path, bag.specs, meta);

  // Copy tokenizer.json
  std::filesystem::path tok_src = src_dir / "tokenizer.json";
  if (!std::filesystem::exists(tok_src)) {
    tok_src = hf_dir / "FL2VA" / "tokenizer" / "tokenizer.json";
  }
  if (std::filesystem::exists(tok_src)) {
    std::filesystem::copy_file(tok_src, out_models_dir / "tokenizer.json",
                               std::filesystem::copy_options::overwrite_existing);
    std::fprintf(stderr, "[baker] Copied tokenizer.json -> %s\n", (out_models_dir / "tokenizer.json").c_str());
  } else {
    std::fprintf(stderr, "[baker] Warning: tokenizer.json not found under %s\n", src_dir.c_str());
  }

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[baker] Wrote %s (%zu tensors, %d FP8, %d discarded) in %.1fs\n", out_path.c_str(),
               bag.specs.size(), fp8_count, discarded, sec);
}

// ---------------------------------------------------------------------------
// Stage 4: Video VAE (FP32 Encoder/IO + FP8 36L ViT3D Decoder)
// ---------------------------------------------------------------------------
bool is_video_vae_fp8_weight(const std::string& name, const TensorMeta& m) {
  if (m.shape.size() != 2) return false;
  int blk_idx = -1;
  std::string_view rest;
  if (!parse_indexed_block(name, "decoder.transformer_blocks.", blk_idx, rest)) return false;
  if (blk_idx < 0 || blk_idx >= 36) return false;
  return rest == "attn.to_qkv.weight" || rest == "attn.to_out.weight" || rest == "attn.to_out.0.weight" ||
         rest == "ff.w1.weight" || rest == "ff.w2.weight";
}

bool is_video_vae_fp32_required(const std::string& name) {
  return starts_with(name, "encoder.") || starts_with(name, "quant_conv.") || starts_with(name, "post_quant_conv.") ||
         starts_with(name, "decoder.x_embedder.") || starts_with(name, "decoder.norm_out.") ||
         starts_with(name, "decoder.proj_out.") || name == "decoder.register_tokens";
}

void bake_video_vae(const std::filesystem::path& hf_dir, const std::filesystem::path& out_models_dir,
                    GpuBakerCtx& gpu) {
  auto t0 = std::chrono::steady_clock::now();
  std::filesystem::path src_path = hf_dir / "FL2VA" / "video_vae" / "source" / "model.safetensors";
  if (!std::filesystem::exists(src_path)) {
    std::filesystem::path alt1 = hf_dir / "FL2VA" / "video_vae" / "model.safetensors";
    std::filesystem::path alt2 = hf_dir / "FL2VA" / "video_vae" / "diffusion_pytorch_model.safetensors";
    if (std::filesystem::exists(alt1)) {
      src_path = alt1;
    } else if (std::filesystem::exists(alt2)) {
      src_path = alt2;
    }
  }
  const auto out_path = out_models_dir / "video_vae_fp8.safetensors";
  std::fprintf(stderr, "[baker] Baking Video VAE FP8 from %s -> %s\n", src_path.c_str(), out_path.c_str());

  SafeTensorsReader reader;
  reader.open(src_path);

  TensorBag bag;
  int fp8_count = 0;

  for (const auto& name : reader.keys()) {
    const TensorMeta& m = reader.meta(name);
    if (is_video_vae_fp8_weight(name, m)) {
      std::vector<uint8_t> fp8_bytes;
      float scale = 1.0f;
      gpu.quantize_reader_tensor_to_fp8_host(reader, name, fp8_bytes, scale);
      bag.add_owned(name, DType::FP8_E4M3, m.shape, std::move(fp8_bytes));
      bag.add_f32_scalar(make_scale_key(name), scale);
      ++fp8_count;
    } else if (is_video_vae_fp32_required(name)) {
      bag.add_reader_as_f32(reader, name);
    } else if (m.dtype == DType::FP32 || m.dtype == DType::BF16) {
      // Keep transformer block biases, norms, scale1, scale2 verbatim (FP32/BF16).
      bag.add_view(name, m.dtype, m.shape, reader.raw_ptr(name), m.nbytes);
    } else {
      bag.add_reader_as_f32(reader, name);
    }
  }

  std::unordered_map<std::string, std::string> meta = {
      {"format", "h3cuda_fp8_v1"},
      {"model", "minimax_h3_video_vae"},
  };
  write_safetensors(out_path, bag.specs, meta);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[baker] Wrote %s (%zu tensors, %d FP8) in %.1fs\n", out_path.c_str(), bag.specs.size(),
               fp8_count, sec);
}

// ---------------------------------------------------------------------------
// Stage 5: Audio VAE (verbatim FP32 copy)
// ---------------------------------------------------------------------------
void copy_audio_vae(const std::filesystem::path& hf_dir, const std::filesystem::path& out_models_dir) {
  std::filesystem::path src_path = hf_dir / "FL2VA" / "audio_vae" / "model.safetensors";
  if (!std::filesystem::exists(src_path)) {
    std::filesystem::path alt = hf_dir / "FL2VA" / "audio_vae" / "diffusion_pytorch_model.safetensors";
    if (std::filesystem::exists(alt)) src_path = alt;
  }
  if (!std::filesystem::exists(src_path)) {
    throw std::runtime_error("Audio VAE weights not found: " + src_path.string());
  }
  const auto out_path = out_models_dir / "audio_vae_fp32.safetensors";
  std::filesystem::copy_file(src_path, out_path, std::filesystem::copy_options::overwrite_existing);
  std::fprintf(stderr, "[baker] Copied Audio VAE FP32 -> %s\n", out_path.c_str());
}

}  // namespace

void bake_official_weights(const BakeConfig& cfg) {
  if (cfg.hf_snapshot_dir.empty() || !std::filesystem::exists(cfg.hf_snapshot_dir)) {
    throw std::runtime_error("hf_snapshot_dir does not exist: " + cfg.hf_snapshot_dir.string());
  }
  if (cfg.out_models_dir.empty()) {
    throw std::runtime_error("out_models_dir must not be empty");
  }
  std::filesystem::create_directories(cfg.out_models_dir);

  GpuBakerCtx gpu;

  if (cfg.bake_fl2va) {
    bake_dit_variant(cfg.hf_snapshot_dir / "FL2VA" / "transformer", cfg.fl2va_lora_path,
                     cfg.out_models_dir / "dit_fl2va_fp8.safetensors", "fl2va", cfg.precompute_adaln, gpu);
  }

  if (cfg.bake_ref2va) {
    bake_dit_variant(cfg.hf_snapshot_dir / "Ref2VA" / "transformer", cfg.ref2va_lora_path,
                     cfg.out_models_dir / "dit_ref2va_fp8.safetensors", "ref2va", cfg.precompute_adaln, gpu);
  }

  if (cfg.bake_text_encoder) {
    bake_qwen3vl(cfg.hf_snapshot_dir, cfg.out_models_dir, gpu);
  }

  if (cfg.bake_video_vae) {
    bake_video_vae(cfg.hf_snapshot_dir, cfg.out_models_dir, gpu);
  }

  if (cfg.copy_audio_vae) {
    copy_audio_vae(cfg.hf_snapshot_dir, cfg.out_models_dir);
  }
}

}  // namespace h3cuda
