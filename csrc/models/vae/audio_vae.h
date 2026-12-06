#pragma once

#include "core/cuda_utils.h"
#include "core/fp8_gemm.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace h3cuda {

// Full-FP32 MiniMax-H3 Audio VAE (DAC 1D Encoder + AttnProjection + BigVGAN 32 kHz Stereo Decoder).
class AudioVAE {
 public:
  static constexpr int kSampleRate = 32000;
  static constexpr int kHopLength = 800;       // 40 Hz latent rate
  static constexpr int kLatentChannels = 32;
  static constexpr int kChannels = 2;          // Stereo

  AudioVAE();
  ~AudioVAE();

  void load(const std::filesystem::path& safetensors_path, cudaStream_t stream);
  bool is_loaded() const noexcept { return loaded_; }

  // Encodes stereo 32 kHz FP32 waveform [2, num_samples] (channel-major) -> normalized channel-major
  // latents [2 * T_enc, 32] FP32 on CPU.
  std::vector<float> encode_stereo(const std::vector<float>& pcm_stereo_32k, int num_samples, int& out_t_enc,
                                   BlasEngine& blas, Arena& arena, cudaStream_t stream);

  // Decodes normalized channel-major latents [2 * T_audio, 32] FP32 -> stereo 32 kHz FP32 waveform
  // clamped to [-1, 1], channel-major [2, 800 * T_audio].
  std::vector<float> decode_stereo(const std::vector<float>& latents_2t_32, int audio_t, BlasEngine& blas,
                                   Arena& arena, cudaStream_t stream);

  void free_vram() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool loaded_ = false;
};

}  // namespace h3cuda
