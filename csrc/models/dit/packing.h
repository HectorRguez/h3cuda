#pragma once

#include "core/cuda_utils.h"
#include "models/dit/dit.h"

#include <array>
#include <cstdint>
#include <vector>

namespace h3cuda {

// Architectural constants for 33B MiniMax-H3 Omni-Modal DiT.
namespace dit_cfg {
inline constexpr int kDim = 5376;
inline constexpr int kNumLayers = 50;
inline constexpr int kNumRefinerLayers = 2;
inline constexpr int kNumHeads = 56;
inline constexpr int kHeadDim = 128;
inline constexpr int kInnerDim = kNumHeads * kHeadDim;  // 7168
inline constexpr int kQkvOutDim = 3 * kInnerDim;        // 21504
inline constexpr int kFfnDim = 14336;
inline constexpr int kFfnGateUpDim = 2 * kFfnDim;       // 28672
inline constexpr int kTextDim = 5120;
inline constexpr int kFreqDim = 256;
inline constexpr int kTimeHiddenDim = 5376;
inline constexpr int kTimeEmbDim = 2688;
inline constexpr int kVideoPatchDim = 96;               // 24 * 1 * 2 * 2
inline constexpr int kAudioPatchDim = 32;
inline constexpr int kAdalnModalityNum = 3;
inline constexpr int kAdalnBlockOut = 3 * 6 * kDim;     // 96768
inline constexpr int kAdalnFinalOut = 2 * kDim;         // 10752
inline constexpr int kRotDim = 96;                      // 6 * 16
inline constexpr int kRopeFreqLen = 16;
inline constexpr float kNormEps = 1e-5f;
inline constexpr int kSeqAlign = 128;
inline constexpr int kFixedTimeBatch = 16;              // 16-aligned M for FP8 AdaLN GEMM & CUDA Graphs

inline constexpr int32_t kTagPad = -1;
inline constexpr int32_t kTagVideo = 0;
inline constexpr int32_t kTagText = 1;
inline constexpr int32_t kTagAudio = 2;
}  // namespace dit_cfg

// Exact IEEE-754 round-to-nearest-even host FP32 -> BF16 conversion (portable across g++/nvcc).
inline __nv_bfloat16 f32_to_bf16_host(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  uint16_t h = 0;
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
    // Quiet NaN
    h = static_cast<uint16_t>((bits >> 16) | 0x0040u);
  } else {
    uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    h = static_cast<uint16_t>((bits + rounding_bias) >> 16);
  }
  __nv_bfloat16 out{};
  std::memcpy(static_cast<void*>(&out), &h, sizeof(out));
  return out;
}

// Snap pixel frame count to MiniMax-H3 latent-aligned grid: 17n + 5 (n >= 0).
int snap_frames(int frames) noexcept;

struct PackedGrid {
  int frames = 0;
  int latent_t = 0;
  int latent_h = 0;
  int latent_w = 0;
  int ph = 0;
  int pw = 0;
  int frame_rows = 0;
  int video_rows = 0;
  int audio_t = 0;
  int audio_channels = 2;
  int audio_rows = 0;

  int text_len = 0;
  int cond_rows = 0;
  int cond_audio_rows = 0;
  int used_len = 0;
  int seq_len = 0;

  int cond_start = 0;
  int cond_audio_start = 0;
  int audio_start = 0;
  int video_start = 0;
};

struct PackedSequence {
  PackedGrid grid{};

  // FP64 3D MM-RoPE coordinates [seq_len, 3] = (t, h, w).
  std::vector<double> position_ids;
  // Precomputed BF16 RoPE table [seq_len, 96] = [cos(48), sin(48)].
  std::vector<__nv_bfloat16> rope_table;

  // Token modality tags [seq_len]: 0=VIDEO, 1=TEXT, 2=AUDIO, -1=PAD.
  std::vector<int32_t> token_tags;

  // Row scatter/gather indices and update masks.
  std::vector<int32_t> img_pos;          // [cond_rows + video_rows]
  std::vector<uint8_t> update_mask;      // [cond_rows + video_rows] (0=cond, 1=target)
  std::vector<int32_t> audio_pos;        // [audio_rows]
  std::vector<uint8_t> audio_update_mask;  // [audio_rows] (1=target, 0=locked/cond)

  // Per-row timestep group ID [seq_len]:
  //   0 = non-media (text + pad -> t_video)
  //   1 = target video (-> t_video)
  //   2 = visual cond (-> max(t_video, 0.999f))
  //   3 = target audio (-> lock_audio ? 1.0f : t_audio)
  std::vector<int8_t> timestep_group;

  // Initial FP32 latents (deterministic Gaussian noise + 0.999 visual cond aug + lock_source audio).
  std::vector<float> init_video_latents;    // [(cond_rows + video_rows) * 96]
  std::vector<float> init_audio_latents;    // [audio_rows * 32]
  std::vector<float> locked_audio_latents;  // [audio_rows * 32] if LockSource, else empty
};

// Build exact MiniMax-H3 packed layout, FP64 3D MM-RoPE table, masks, and initial latents.
// inv_freq_override: optional pointer to 16 FP32 inverse frequencies loaded from checkpoint `rope.inv_freq`.
PackedSequence build_packed_sequence(const RenderRequest& req, const float* inv_freq_override = nullptr);

struct StepTimestepPack {
  int active_m = 0;
  std::array<float, dit_cfg::kFixedTimeBatch> unique_timesteps{};
  // Sinusoidal timestep embedding [kFixedTimeBatch, 256] FP32 (cos BEFORE sin).
  std::vector<float> t_freq;
  // Per-token index into [0 .. active_m - 1] for final_layer AdaLN.
  std::vector<int32_t> inverse_indices;
  // Per-token combined index: inverse_indices[i] * 3 + max(token_tags[i], 0) for DiT block AdaLN.
  std::vector<int32_t> combined_indices;
};

// Populate sorted unique timesteps (padded to kFixedTimeBatch by repeating slot 0 so FP8 amax is exact),
// FP32 sinusoidal embeddings (cos before sin), inverse_indices, and combined_indices for one denoising step.
void build_step_timesteps(const PackedSequence& packed, float t_video, float t_audio, bool lock_audio,
                          StepTimestepPack& out);

}  // namespace h3cuda
