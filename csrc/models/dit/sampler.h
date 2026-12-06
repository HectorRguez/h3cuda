#pragma once

#include "core/cuda_utils.h"
#include "models/dit/dit.h"
#include "models/dit/packing.h"

#include <functional>
#include <vector>

namespace h3cuda {

struct SigmaSchedule {
  std::vector<float> video_sigmas;  // [steps + 1], descending 1.0 -> 0.0
  std::vector<float> audio_sigmas;  // [steps + 1], descending 1.0 -> 0.0
  int steps = 0;
};

// Build coupled video/audio rectified-flow sigma schedules from custom_knots or shift formula:
//   sigma = shift * u / (1 + (shift - 1) * u),  u = linspace(1, 0, steps + 1).
SigmaSchedule build_sigma_schedule(const RenderRequest& req);

// Build boolean step-skip mask of length `steps`.
// Default step_skips == 0 returns all false (evaluates all 8/8 steps with zero skips).
std::vector<bool> build_skip_mask(int steps, int step_skips);

// Non-owning device pointers into MiniMaxH3DiT's persistent render workspace.
struct SamplerStepBuffers {
  float* d_video_latents = nullptr;           // [(cond_rows + video_rows), 96] FP32
  float* d_audio_latents = nullptr;           // [audio_rows, 32] FP32
  float* d_video_vel = nullptr;               // [(cond_rows + video_rows), 96] FP32
  float* d_audio_vel = nullptr;               // [audio_rows, 32] FP32
  const uint8_t* d_update_mask = nullptr;     // [cond_rows + video_rows]
  const uint8_t* d_audio_update_mask = nullptr;  // [audio_rows]
};

// Callback executing one DiT forward pass into bufs.d_video_vel & bufs.d_audio_vel.
// Returns true if a previously captured CUDA Graph was replayed.
using DitForwardStepFn =
    std::function<bool(int step_idx, float t_video, float t_audio, bool use_spark, bool compute_spark_mask)>;

// Execute the coupled video/audio Euler flow-matching loop and extract final target latents.
SampleResult run_euler_flow_sampler(const RenderRequest& req, const PackedSequence& packed,
                                    const SamplerStepBuffers& bufs, const DitForwardStepFn& forward_step,
                                    cudaStream_t stream);

}  // namespace h3cuda
