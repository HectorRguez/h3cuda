#pragma once

#include "attn/attn.h"
#include "core/cuda_utils.h"
#include "core/fp8_gemm.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3cuda {

enum class TaskMode : uint8_t {
  T2VA = 0,
  FL2VA = 1,
  Ref2VA = 2,
};

enum class AudioMode : uint8_t {
  None = 0,        // Ignore output audio (still runs joint audio tokens as model expects)
  Generate = 1,    // Decode generated stereo audio via BigVGAN
  LockSource = 2,  // Forced driving audio pinned on every Euler step (Ref2VA lip-sync)
};

struct RenderRequest {
  std::string prompt;
  TaskMode mode = TaskMode::T2VA;
  AudioMode audio_mode = AudioMode::None;
  int width = 1344;
  int height = 768;
  int frames = 243;  // 17k + 5
  int seed = 42;
  int steps = 8;
  int step_skips = 2;  // Default 2 = 6/8 non-consecutive Taylor skips (Steps 3 & 5)
  float video_shift = 6.0f;
  float audio_shift = 3.0f;
  std::vector<float> custom_knots;  // Optional 9-knot schedule (1.0 -> 0.0)
  AttnMode attn_mode = AttnMode::Spark;
  float spark_warmup = 0.25f;       // 2 dense steps out of 8
  float skip_softmax_tau = 0.0f;    // Dense attention skip-softmax threshold (0 = exact)
  int attn_cache_skips = 1;         // Default 1 = VRAM FP8 interior-layer attention cache (Step 4 -> 6)
  SparkConfig spark_cfg{};
  bool use_cuda_graph = true;
  bool copy_video_latents_to_host = true;  // Set false to keep target video latents GPU-resident into VideoVAE

  // Pre-encoded conditioning (filled by server before calling sampler):
  std::vector<__nv_bfloat16> text_hidden;  // [text_len, 5120]
  std::vector<int32_t> text_tags;          // [text_len]
  int text_len = 0;

  // Keyframe (FL2VA) or reference image (Ref2VA) latents: each [rh*rw/4, 96] FP32
  struct VisualCond {
    std::vector<float> latents;
    int latent_t = 1;
    int latent_h = 0;  // H / 16
    int latent_w = 0;  // W / 16
    int pixel_frame_index = 0;  // 0 for first frame, -1 for last frame (FL2VA)
  };
  std::vector<VisualCond> visual_conds;

  // Standalone reference audio latents for voice cloning (Ref2VA when audio_mode != LockSource):
  // each [2 * audio_t, 32] FP32 (channel-major).
  struct AudioCond {
    std::vector<float> latents;
    int audio_t = 0;
  };
  std::vector<AudioCond> audio_conds;

  // Driving/forced audio latents (LockSource): [2 * drive_t, 32] FP32
  std::vector<float> locked_audio_latents;
  int locked_audio_t = 0;
};

struct SampleResult {
  std::vector<float> video_latents;  // [latent_t * (H/32) * (W/32), 96] FP32 (populated if copy_video_latents_to_host)
  std::vector<float> audio_latents;  // [2 * audio_t, 32] FP32
  const float* d_video_latents = nullptr;  // Non-owning GPU pointer to target video latents (valid until next sample())
  int latent_t = 0;
  int audio_t = 0;
  double dit_ms = 0.0;
  std::vector<double> step_ms;
  int cuda_graph_replays = 0;
};

// 33B MiniMax-H3 Omni-Modal DiT with Blackwell FP8 GEMM, TMA Attention, CUDA Graphs & Dual-Partition Swap.
class MiniMaxH3DiT {
 public:
  MiniMaxH3DiT();
  ~MiniMaxH3DiT();

  // Loads a baked native Blackwell FP8 checkpoint (e.g. minimax-h3-fl2va-v11-8step-fp8.safetensors).
  // Supports Dual-Partition VRAM residency on >= 80 GB GPUs when switching between FL2VA and Ref2VA.
  void load(const std::filesystem::path& fp8_ckpt_path, cudaStream_t stream);
  bool is_loaded() const noexcept;
  const std::filesystem::path& active_checkpoint() const noexcept;

  // Runs full 8-step (or custom) Euler flow-matching denoising loop.
  SampleResult sample(const RenderRequest& req, BlasEngine& blas, Arena& arena, cudaStream_t stream);

  void free_vram() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Thread-local cross-step attention-cache mode passed from sampler to DiT forward step:
// 0 = normal, 1 = store interior MSA outputs into VRAM cache, 2 = reuse cached MSA outputs.
inline int& current_step_attn_cache_mode_slot() noexcept {
  thread_local int mode = 0;
  return mode;
}

}  // namespace h3cuda
