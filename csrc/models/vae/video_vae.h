#pragma once

#include "core/cuda_utils.h"
#include "core/fp8_gemm.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace h3cuda {

// Streaming frame callback: invoked with contiguous RGB uint8 or planar BT.601 YUV420p frames as each
// 17-frame temporal chunk finishes decoding, overlapping GPU decode with host FFmpeg encoding.
using FrameChunkCallback = std::function<void(const uint8_t* rgb, int num_frames, int H, int W)>;

class VideoVAE {
 public:
  VideoVAE();
  ~VideoVAE();

  // Loads baked BF16 ViT3D decoder + FP32 Causal 3D CNN encoder from video_vae_bf16.safetensors.
  void load(const std::filesystem::path& path, cudaStream_t stream);
  bool is_loaded() const noexcept { return loaded_; }

  // Encodes a single RGB uint8 image [H, W, 3] -> normalized patchified latent [(H/32)*(W/32), 96] FP32.
  std::vector<float> encode_image(const uint8_t* rgb, int H, int W, int seed, BlasEngine& blas, Arena& arena,
                                  cudaStream_t stream);

  // Decodes device latents `d_patch_latents` [latent_t * (H/32) * (W/32), 96] FP32 -> streamed frames.
  // Calls `on_frames` chunk-by-chunk (17 frames/chunk, 5-frame final overlap, 17n+5 temporal blend).
  // When `yuv420p_output` is true, `on_frames` receives planar BT.601 YUV420p (H*W*3/2 B/frame) instead of RGB24.
  void decode_video_device(const float* d_patch_latents, int latent_t, int H, int W, int target_frames,
                           BlasEngine& blas, Arena& arena, cudaStream_t stream, const FrameChunkCallback& on_frames,
                           bool yuv420p_output = false);

  void free_vram() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool loaded_ = false;
};

}  // namespace h3cuda
