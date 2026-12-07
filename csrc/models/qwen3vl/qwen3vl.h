#pragma once

#include "core/cuda_utils.h"
#include "core/fp8_gemm.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3cuda {

struct RefImageRGB {
  std::vector<uint8_t> rgb;  // [H, W, 3]
  int width = 0;
  int height = 0;
};

struct TextEncodeResult {
  std::vector<__nv_bfloat16> hidden_states;  // [seq_len, 5120] unnormalized layer-50 hidden states (host)
  std::vector<int32_t> token_tags;           // [seq_len]: 1 = TEXT, 0 = VISION (image/video pads)
  int seq_len = 0;
};

// Native Blackwell FP8 Qwen3-VL 32B Prompt + Vision Encoder (first 50 LM layers + 27-layer ViT + DeepStack).
class Qwen3VLEncoder {
 public:
  static constexpr int kHiddenSize = 5120;
  static constexpr int kSelectedLayer = 50;

  Qwen3VLEncoder();
  ~Qwen3VLEncoder();

  void load(const std::filesystem::path& weights_path, const std::filesystem::path& tokenizer_json,
            cudaStream_t stream);
  bool is_loaded() const noexcept { return loaded_; }

  // Encodes verbatim prompt + optional reference images (for fl2va / ref2va).
  // mode: "t2va", "fl2va", or "ref2va".
  TextEncodeResult encode(const std::string& prompt, const std::string& mode,
                          const std::vector<RefImageRGB>& ref_images, int num_ref_audios, BlasEngine& blas,
                          Arena& arena, cudaStream_t stream);

  // Enables/disables the 50-layer vision-prefix KV cache (enabled by default; toggleable for parity tests).
  void set_prefix_kv_cache_enabled(bool enabled) noexcept;
  void clear_prefix_kv_cache() noexcept;
  bool last_encode_used_prefix_kv_cache() const noexcept;

  void free_vram() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool loaded_ = false;
};

}  // namespace h3cuda
