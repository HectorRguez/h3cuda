#pragma once

#include <filesystem>
#include <string>

namespace h3cuda {

struct BakeConfig {
  // Path to official HuggingFace MiniMaxAI/MiniMax-H3 snapshot directory (containing FL2VA/, Ref2VA/).
  std::filesystem::path hf_snapshot_dir;
  // Optional LightX2V v1.1 8-step Turbo LoRA safetensors for FL2VA and Ref2VA.
  std::filesystem::path fl2va_lora_path;
  std::filesystem::path ref2va_lora_path;
  // Output directory for baked native Blackwell FP8 safetensors + tokenizer/config files.
  std::filesystem::path out_models_dir;
  bool bake_fl2va = true;
  bool bake_ref2va = true;
  bool bake_text_encoder = true;
  bool bake_video_vae = true;
  bool copy_audio_vae = true;
  bool precompute_adaln = true;
};

// Offline bakery: converts official HuggingFace MiniMaxAI/MiniMax-H3 BF16/FP32 weights + optional 8-step
// LightX2V Turbo LoRAs into compact, native Blackwell FP8 E4M3 single-file safetensors for ~6-8s cold boot.
void bake_official_weights(const BakeConfig& cfg);

}  // namespace h3cuda
