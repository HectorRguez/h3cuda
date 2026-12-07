#include "models/dit/sampler.h"

#include "core/ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3cuda {

namespace {

inline double apply_flow_shift(double u, double shift) noexcept {
  if (u <= 0.0) return 0.0;
  if (u >= 1.0) return 1.0;
  return (shift * u) / (1.0 + (shift - 1.0) * u);
}

inline double invert_flow_shift(double sigma, double shift) noexcept {
  if (sigma <= 0.0) return 0.0;
  if (sigma >= 1.0) return 1.0;
  const double denom = shift - (shift - 1.0) * sigma;
  if (denom <= 1e-12) return 1.0;
  return std::clamp(sigma / denom, 0.0, 1.0);
}

class ScopedCudaEvent {
 public:
  ScopedCudaEvent() { H3CUDA_CUDA_CHECK(cudaEventCreate(&ev_)); }
  ~ScopedCudaEvent() {
    if (ev_) cudaEventDestroy(ev_);
  }
  ScopedCudaEvent(const ScopedCudaEvent&) = delete;
  ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
  ScopedCudaEvent(ScopedCudaEvent&& o) noexcept : ev_(o.ev_) { o.ev_ = nullptr; }
  ScopedCudaEvent& operator=(ScopedCudaEvent&& o) noexcept {
    if (this != &o) {
      if (ev_) cudaEventDestroy(ev_);
      ev_ = o.ev_;
      o.ev_ = nullptr;
    }
    return *this;
  }
  operator cudaEvent_t() const noexcept { return ev_; }

 private:
  cudaEvent_t ev_ = nullptr;
};

struct ScopedAttnCacheMode {
  explicit ScopedAttnCacheMode(int mode) noexcept { current_step_attn_cache_mode_slot() = mode; }
  ~ScopedAttnCacheMode() { current_step_attn_cache_mode_slot() = 0; }
  ScopedAttnCacheMode(const ScopedAttnCacheMode&) = delete;
  ScopedAttnCacheMode& operator=(const ScopedAttnCacheMode&) = delete;
};

// Build per-step attention-cache mode (0 = normal, 1 = store, 2 = reuse).
// Pairs active non-skipped Spark steps while always keeping Dense warmup and the final step fresh.
std::vector<int> build_attn_cache_modes(int steps, int num_dense_warmup, const std::vector<bool>& skip_mask,
                                        int attn_cache_skips) {
  std::vector<int> modes(static_cast<std::size_t>(std::max(0, steps)), 0);
  if (attn_cache_skips <= 0 || steps < 5) return modes;

  const bool has_step_skips =
      std::any_of(skip_mask.begin(), skip_mask.end(), [](bool v) { return v; });
  // When no full steps are skipped, keep final 2 steps (6 & 7) fresh; when step-skips are active,
  // allow pairing up to step (steps - 2) (step 6) while always keeping the final step (step 7) fresh.
  const int last_reuse = has_step_skips ? (steps - 2) : (steps - 3);

  std::vector<int> active;
  for (int s = std::max(1, num_dense_warmup); s <= last_reuse; ++s) {
    if (!skip_mask[static_cast<std::size_t>(s)]) {
      active.push_back(s);
    }
  }
  if (active.size() < 2) return modes;

  // Greedily build non-overlapping (store, reuse) pairs from the back so later Spark steps benefit first.
  std::vector<std::pair<int, int>> pairs;
  for (int i = static_cast<int>(active.size()) - 1; i >= 1 && static_cast<int>(pairs.size()) < attn_cache_skips;) {
    const int reuse_s = active[static_cast<std::size_t>(i)];
    const int store_s = active[static_cast<std::size_t>(i - 1)];
    // Adjacent step (gap 1) or across a single skipped step (gap 2) keeps attention cache accurate.
    if (reuse_s - store_s <= 2) {
      pairs.emplace_back(store_s, reuse_s);
      i -= 2;
    } else {
      --i;
    }
  }
  for (const auto& [store_s, reuse_s] : pairs) {
    modes[static_cast<std::size_t>(store_s)] = 1;  // store
    modes[static_cast<std::size_t>(reuse_s)] = 2;  // reuse
  }
  return modes;
}

}  // namespace

SigmaSchedule build_sigma_schedule(const RenderRequest& req) {
  SigmaSchedule sched{};
  const double v_shift = req.video_shift > 0.0f ? static_cast<double>(req.video_shift) : 1.0;
  const double a_shift = req.audio_shift > 0.0f ? static_cast<double>(req.audio_shift) : 1.0;

  if (!req.custom_knots.empty()) {
    if (req.custom_knots.size() < 2) {
      throw std::invalid_argument("custom_knots must contain at least 2 sigma values (start -> end)");
    }
    sched.steps = static_cast<int>(req.custom_knots.size()) - 1;
    sched.video_sigmas = req.custom_knots;
    sched.audio_sigmas.resize(req.custom_knots.size());
    for (std::size_t k = 0; k < req.custom_knots.size(); ++k) {
      const double sv = static_cast<double>(sched.video_sigmas[k]);
      const double u = invert_flow_shift(sv, v_shift);
      sched.audio_sigmas[k] = static_cast<float>(apply_flow_shift(u, a_shift));
    }
    return sched;
  }

  if (req.steps <= 0) {
    throw std::invalid_argument("RenderRequest.steps must be positive, got " + std::to_string(req.steps));
  }
  sched.steps = req.steps;
  sched.video_sigmas.resize(static_cast<std::size_t>(sched.steps) + 1);
  sched.audio_sigmas.resize(static_cast<std::size_t>(sched.steps) + 1);
  for (int k = 0; k <= sched.steps; ++k) {
    const double u = 1.0 - static_cast<double>(k) / static_cast<double>(sched.steps);
    sched.video_sigmas[static_cast<std::size_t>(k)] = static_cast<float>(apply_flow_shift(u, v_shift));
    sched.audio_sigmas[static_cast<std::size_t>(k)] = static_cast<float>(apply_flow_shift(u, a_shift));
  }
  sched.video_sigmas.front() = 1.0f;
  sched.video_sigmas.back() = 0.0f;
  sched.audio_sigmas.front() = 1.0f;
  sched.audio_sigmas.back() = 0.0f;
  return sched;
}

std::vector<bool> build_skip_mask(int steps, int step_skips) {
  std::vector<bool> mask(static_cast<std::size_t>(std::max(0, steps)), false);
  if (step_skips <= 0 || steps < 5) {
    // Default (step_skips == 0): evaluate ALL steps (8/8 zero-skip).
    return mask;
  }

  // Keep step 0, step 1 (dense warmup), step 2 (first Spark step), and step (steps - 1) (final step).
  const int first_cand = 3;
  const int last_cand = steps - 2;
  const int avail = last_cand - first_cand + 1;
  if (avail <= 0) return mask;

  const int skips = std::min(step_skips, avail);
  if (steps == 8) {
    if (skips == 1) {
      mask[4] = true;
    } else if (skips == 2) {
      mask[3] = true;
      mask[5] = true;
    } else if (skips >= 3) {
      mask[3] = true;
      mask[4] = true;
      mask[6] = true;
    }
    return mask;
  }

  // Generic evenly spaced interior skips for arbitrary step counts.
  int placed = 0;
  for (int k = 0; k < skips; ++k) {
    int idx = first_cand + (k * avail) / skips;
    while (idx <= last_cand && mask[static_cast<std::size_t>(idx)]) ++idx;
    if (idx <= last_cand) {
      mask[static_cast<std::size_t>(idx)] = true;
      ++placed;
    }
  }
  (void)placed;
  return mask;
}

SampleResult run_euler_flow_sampler(const RenderRequest& req, const PackedSequence& packed,
                                    const SamplerStepBuffers& bufs, const DitForwardStepFn& forward_step,
                                    cudaStream_t stream) {
  const SigmaSchedule sched = build_sigma_schedule(req);
  const std::vector<bool> skip_mask = build_skip_mask(sched.steps, req.step_skips);

  const int num_video_rows = packed.grid.cond_rows + packed.grid.video_rows;
  const int num_audio_rows = packed.grid.cond_audio_rows + packed.grid.audio_rows;
  const bool lock_audio = (req.audio_mode == AudioMode::LockSource);

  int num_dense_warmup = sched.steps;
  if (req.attn_mode == AttnMode::Spark) {
    num_dense_warmup = std::clamp(static_cast<int>(std::lround(static_cast<double>(req.spark_warmup) * sched.steps)), 0,
                                  sched.steps);
  }
  const std::vector<int> attn_cache_modes =
      build_attn_cache_modes(sched.steps, num_dense_warmup, skip_mask, req.attn_cache_skips);

  SampleResult result{};
  result.latent_t = packed.grid.latent_t;
  result.audio_t = packed.grid.audio_t;
  result.step_ms.reserve(static_cast<std::size_t>(sched.steps));

  std::vector<ScopedCudaEvent> ev_steps(static_cast<std::size_t>(sched.steps) + 1);
  H3CUDA_CUDA_CHECK(cudaEventRecord(ev_steps[0], stream));

  bool first_spark_seen = false;

  for (int step = 0; step < sched.steps; ++step) {
    const float sigma_v_curr = sched.video_sigmas[static_cast<std::size_t>(step)];
    const float sigma_v_next = sched.video_sigmas[static_cast<std::size_t>(step + 1)];
    const float sigma_a_curr = sched.audio_sigmas[static_cast<std::size_t>(step)];
    const float sigma_a_next = sched.audio_sigmas[static_cast<std::size_t>(step + 1)];

    const float t_video = std::clamp(1.0f - sigma_v_curr, 0.0f, 1.0f);
    const float t_audio = std::clamp(1.0f - sigma_a_curr, 0.0f, 1.0f);

    const bool skip_this_step = (step > 0) && skip_mask[static_cast<std::size_t>(step)];

    if (!skip_this_step) {
      const bool use_spark = (req.attn_mode == AttnMode::Spark) && (step >= num_dense_warmup);
      const bool compute_spark_mask = use_spark && (!req.spark_cfg.reuse_mask || !first_spark_seen);
      if (use_spark) first_spark_seen = true;
      const int attn_cache_mode = use_spark ? attn_cache_modes[static_cast<std::size_t>(step)] : 0;

      ScopedAttnCacheMode cache_mode_guard(attn_cache_mode);
      const bool replayed = forward_step(step, t_video, t_audio, use_spark, compute_spark_mask);
      if (replayed) {
        ++result.cuda_graph_replays;
      }
    }

    // Exact Euler rectified-flow step: x_next = x + (sigma_curr - sigma_next) * v.
    // Condition rows have update_mask[row] == 0 and remain pinned to their 0.999 anchors.
    const float dt_v = sigma_v_curr - sigma_v_next;
    if (num_video_rows > 0) {
      euler_flow_step_f32(bufs.d_video_latents, bufs.d_video_vel, bufs.d_update_mask, dt_v, num_video_rows,
                          dit_cfg::kVideoPatchDim, stream);
    }

    // In LockSource mode, target audio stays pinned to locked_audio_latents on every step.
    if (num_audio_rows > 0 && !lock_audio) {
      const float dt_a = sigma_a_curr - sigma_a_next;
      euler_flow_step_f32(bufs.d_audio_latents, bufs.d_audio_vel, bufs.d_audio_update_mask, dt_a, num_audio_rows,
                          dit_cfg::kAudioPatchDim, stream);
    }

    // Record step boundary without synchronizing; all steps pipeline back-to-back on GPU.
    H3CUDA_CUDA_CHECK(cudaEventRecord(ev_steps[static_cast<std::size_t>(step) + 1], stream));
  }

  // Expose GPU-resident target video latents (slicing off leading cond_rows); copy D2H only if requested.
  const std::size_t target_video_floats = static_cast<std::size_t>(packed.grid.video_rows) * dit_cfg::kVideoPatchDim;
  if (target_video_floats > 0) {
    const float* d_target_video =
        bufs.d_video_latents + static_cast<std::size_t>(packed.grid.cond_rows) * dit_cfg::kVideoPatchDim;
    result.d_video_latents = d_target_video;
    if (req.copy_video_latents_to_host) {
      result.video_latents.resize(target_video_floats);
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(result.video_latents.data(), d_target_video,
                                      target_video_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
  }

  // Extract final target audio latents (slicing off leading cond_audio_rows).
  const std::size_t target_audio_floats = static_cast<std::size_t>(packed.grid.audio_rows) * dit_cfg::kAudioPatchDim;
  if (target_audio_floats > 0) {
    if (lock_audio && packed.locked_audio_latents.size() == target_audio_floats) {
      result.audio_latents = packed.locked_audio_latents;
    } else if (req.copy_video_latents_to_host || req.audio_mode == AudioMode::Generate) {
      result.audio_latents.resize(target_audio_floats);
      const float* d_target_audio =
          bufs.d_audio_latents + static_cast<std::size_t>(packed.grid.cond_audio_rows) * dit_cfg::kAudioPatchDim;
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(result.audio_latents.data(), d_target_audio,
                                      target_audio_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
  }

  // Single synchronization after the entire denoising loop + optional D2H extraction.
  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));

  double total_dit_ms = 0.0;
  for (int step = 0; step < sched.steps; ++step) {
    float elapsed_ms = 0.0f;
    H3CUDA_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_steps[static_cast<std::size_t>(step)],
                                           ev_steps[static_cast<std::size_t>(step) + 1]));
    result.step_ms.push_back(static_cast<double>(elapsed_ms));
    total_dit_ms += static_cast<double>(elapsed_ms);
  }
  result.dit_ms = total_dit_ms;
  return result;
}

}  // namespace h3cuda
