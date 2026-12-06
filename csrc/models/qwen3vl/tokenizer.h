#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3cuda {

// Clean-room Qwen2 / Qwen3 byte-level BPE tokenizer parsing HuggingFace `tokenizer.json` directly.
// Supports verbatim encoding (`add_special_tokens=False` — NO chat template, NO system prompt) and
// exposes Qwen3-VL vision special token IDs.
class QwenTokenizer {
 public:
  static constexpr int32_t kDefaultVisionStartId = 151652;
  static constexpr int32_t kDefaultVisionEndId = 151653;
  static constexpr int32_t kDefaultImagePadId = 151655;
  static constexpr int32_t kDefaultVideoPadId = 151656;

  QwenTokenizer() = default;

  // Parses HuggingFace `tokenizer.json` (`model.vocab`, `model.merges`, `added_tokens`).
  void load(const std::filesystem::path& tokenizer_json_path);
  bool is_loaded() const noexcept { return loaded_; }

  // Encodes text verbatim (`add_special_tokens=False`). Recognizes literal added tokens if present,
  // otherwise runs exact Qwen2/Qwen3 UTF-8 pre-tokenization + byte-level BPE merges.
  std::vector<int32_t> encode_verbatim(const std::string& text) const;

  // Decodes token IDs back to UTF-8 text (useful for diagnostics and tests).
  std::string decode(const std::vector<int32_t>& ids) const;

  // Special vision token IDs (populated from `added_tokens` with Qwen3-VL defaults).
  int32_t vision_start_id() const noexcept { return vision_start_id_; }
  int32_t vision_end_id() const noexcept { return vision_end_id_; }
  int32_t image_pad_id() const noexcept { return image_pad_id_; }
  int32_t video_pad_id() const noexcept { return video_pad_id_; }

  // Look up an added/vocab token string; returns -1 if missing.
  int32_t token_to_id(const std::string& token) const;
  std::size_t vocab_size() const noexcept { return id_to_token_.size(); }

 private:
  struct PairHash {
    std::size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
      std::size_t h1 = std::hash<std::string>{}(p.first);
      std::size_t h2 = std::hash<std::string>{}(p.second);
      return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
  };

  void init_byte_tables();
  void encode_chunk(const std::string& piece, std::vector<int32_t>& out) const;
  std::vector<std::string> bpe(const std::string& byte_unicode_token) const;

  std::string byte_to_unicode_[256];
  std::unordered_map<std::string, uint8_t> unicode_to_byte_;

  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<int32_t, std::string> id_to_token_;
  std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> merge_ranks_;

  // Added tokens sorted longest-first for greedy literal matching.
  std::vector<std::pair<std::string, int32_t>> added_tokens_;
  std::unordered_map<int32_t, std::string> added_id_to_str_;
  bool added_first_byte_[256] = {};

  int32_t vision_start_id_ = kDefaultVisionStartId;
  int32_t vision_end_id_ = kDefaultVisionEndId;
  int32_t image_pad_id_ = kDefaultImagePadId;
  int32_t video_pad_id_ = kDefaultVideoPadId;
  bool loaded_ = false;
};

}  // namespace h3cuda
