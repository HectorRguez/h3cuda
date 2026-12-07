#include "models/dit/packing.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

namespace h3cuda {

namespace {

constexpr double kInterp = 32.0;
constexpr double kFrameRescale = 5.0 / 3.0;
constexpr int kTGroup = 5;
constexpr int kFramePerToken[kTGroup] = {1, 4, 4, 4, 4};
constexpr double kTwoPi = 6.283185307179586476925286766559;

std::vector<double> axis_from_sqrt_area(int latent_dim, double sqrt_area) {
  const int n = latent_dim / 2;
  std::vector<double> grid(static_cast<std::size_t>(n));
  const double ratio = static_cast<double>(latent_dim) / sqrt_area;
  const double left = (1.0 - ratio) * 0.5;
  const double right = left + ratio;
  const double step = (right - left) / static_cast<double>(n);
  for (int i = 0; i < n; ++i) {
    grid[static_cast<std::size_t>(i)] = (left + step * static_cast<double>(i)) * kInterp;
  }
  return grid;
}

double temporal_position_span(int n) {
  double sum = 0.0;
  for (int k = 0; k < n; ++k) {
    sum += kFrameRescale * static_cast<double>(kFramePerToken[k % kTGroup]);
  }
  return sum;
}

std::vector<double> video_t_grid(int n, double origin) {
  std::vector<double> out(static_cast<std::size_t>(n));
  double acc = 0.0;
  for (int k = 0; k < n; ++k) {
    out[static_cast<std::size_t>(k)] = origin + acc;
    acc += kFrameRescale * static_cast<double>(kFramePerToken[k % kTGroup]);
  }
  return out;
}

// Deterministic Box-Muller Gaussian generator seeded with uint64_t.
class DeterministicGaussianRng {
 public:
  explicit DeterministicGaussianRng(uint64_t seed) : rng_(seed) {}

  void fill_normal(float* dst, std::size_t count) {
    std::size_t i = 0;
    while (i < count) {
      const double u1 = next_u01();
      const double u2 = next_u01();
      const double r = std::sqrt(-2.0 * std::log(u1));
      const double theta = kTwoPi * u2;
      dst[i++] = static_cast<float>(r * std::cos(theta));
      if (i < count) {
        dst[i++] = static_cast<float>(r * std::sin(theta));
      }
    }
  }

  float next_normal() {
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }
    const double u1 = next_u01();
    const double u2 = next_u01();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = kTwoPi * u2;
    spare_ = static_cast<float>(r * std::sin(theta));
    has_spare_ = true;
    return static_cast<float>(r * std::cos(theta));
  }

 private:
  // Strict (0, 1) 53-bit uniform so log(u1) is always finite.
  double next_u01() {
    const uint64_t r = rng_() >> 11;
    return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
  }

  std::mt19937_64 rng_;
  bool has_spare_ = false;
  float spare_ = 0.0f;
};

}  // namespace

int snap_frames(int frames) noexcept {
  if (frames <= 5) return 5;
  const int n = (frames - 5 + 16) / 17;
  return 17 * n + 5;
}

PackedSequence build_packed_sequence(const RenderRequest& req, const float* inv_freq_override) {
  if (req.width <= 0 || req.height <= 0 || (req.width % 32) != 0 || (req.height % 32) != 0) {
    throw std::invalid_argument("MiniMax-H3 width and height must be positive multiples of 32, got " +
                                std::to_string(req.width) + "x" + std::to_string(req.height));
  }
  if (req.text_len < 0) {
    throw std::invalid_argument("MiniMax-H3 text_len must be non-negative");
  }
  if (req.text_len > 0 &&
      req.text_hidden.size() != static_cast<std::size_t>(req.text_len) * dit_cfg::kTextDim) {
    throw std::invalid_argument("MiniMax-H3 text_hidden size mismatch: expected " +
                                std::to_string(static_cast<std::size_t>(req.text_len) * dit_cfg::kTextDim) + ", got " +
                                std::to_string(req.text_hidden.size()));
  }

  PackedSequence pack{};
  PackedGrid& g = pack.grid;
  g.frames = snap_frames(req.frames);
  g.latent_t = ((g.frames - 5) / 17) * 5 + 2;
  g.latent_h = req.height / 16;
  g.latent_w = req.width / 16;
  g.ph = req.height / 32;
  g.pw = req.width / 32;
  g.frame_rows = g.ph * g.pw;
  g.video_rows = g.latent_t * g.frame_rows;
  g.audio_t = static_cast<int>(std::lround((static_cast<double>(g.frames) / 24.0) * 40.0));
  g.audio_channels = 2;
  g.audio_rows = g.audio_channels * g.audio_t;
  g.text_len = req.text_len;

  // Resolve visual condition blocks (ignored in T2VA mode).
  struct ResolvedCond {
    const RenderRequest::VisualCond* src = nullptr;
    int rt = 1;
    int rh = 0;
    int rw = 0;
    int rows = 0;
    int pixel_frame_index = 0;
  };
  std::vector<ResolvedCond> conds;
  int cond_rows = 0;
  if (req.mode == TaskMode::FL2VA || req.mode == TaskMode::Ref2VA) {
    conds.reserve(req.visual_conds.size());
    for (std::size_t idx = 0; idx < req.visual_conds.size(); ++idx) {
      const auto& vc = req.visual_conds[idx];
      ResolvedCond rc{};
      rc.src = &vc;
      rc.rt = vc.latent_t > 0 ? vc.latent_t : 1;
      rc.rh = vc.latent_h > 0 ? vc.latent_h : g.latent_h;
      rc.rw = vc.latent_w > 0 ? vc.latent_w : g.latent_w;
      if ((rc.rh % 2) != 0 || (rc.rw % 2) != 0 || rc.rh <= 0 || rc.rw <= 0) {
        throw std::invalid_argument("VisualCond[" + std::to_string(idx) + "] latent_h/latent_w must be positive even");
      }
      rc.rows = rc.rt * (rc.rh / 2) * (rc.rw / 2);
      rc.pixel_frame_index = vc.pixel_frame_index;
      const std::size_t expected_floats = static_cast<std::size_t>(rc.rows) * dit_cfg::kVideoPatchDim;
      if (vc.latents.size() != expected_floats) {
        throw std::invalid_argument("VisualCond[" + std::to_string(idx) + "] latent float count mismatch: expected " +
                                    std::to_string(expected_floats) + ", got " + std::to_string(vc.latents.size()));
      }
      cond_rows += rc.rows;
      conds.push_back(rc);
    }
  }

  // Resolve standalone reference audio conditioning (Ref2VA voice cloning when audio is NOT locked).
  // Kept strictly empty in LockSource (lip-sync) mode so target video stays +1 step from <Picture 1>.
  struct ResolvedAudioCond {
    const RenderRequest::AudioCond* src = nullptr;
    int audio_t = 0;
    int rows = 0;
  };
  std::vector<ResolvedAudioCond> audio_conds;
  int cond_audio_rows = 0;
  const bool lock_audio = (req.audio_mode == AudioMode::LockSource);
  if (req.mode == TaskMode::Ref2VA && !lock_audio) {
    audio_conds.reserve(req.audio_conds.size());
    for (std::size_t idx = 0; idx < req.audio_conds.size(); ++idx) {
      const auto& ac = req.audio_conds[idx];
      if (ac.audio_t <= 0) continue;
      ResolvedAudioCond rac{};
      rac.src = &ac;
      rac.audio_t = ac.audio_t;
      rac.rows = g.audio_channels * ac.audio_t;
      const std::size_t expected_floats = static_cast<std::size_t>(rac.rows) * dit_cfg::kAudioPatchDim;
      if (ac.latents.size() != expected_floats) {
        throw std::invalid_argument("AudioCond[" + std::to_string(idx) + "] latent float count mismatch: expected " +
                                    std::to_string(expected_floats) + ", got " + std::to_string(ac.latents.size()));
      }
      cond_audio_rows += rac.rows;
      audio_conds.push_back(rac);
    }
  }

  g.cond_rows = cond_rows;
  g.cond_audio_rows = cond_audio_rows;
  g.cond_start = g.text_len;
  g.cond_audio_start = g.cond_start + g.cond_rows;
  g.audio_start = g.cond_audio_start + g.cond_audio_rows;
  g.video_start = g.audio_start + g.audio_rows;
  g.used_len = g.video_start + g.video_rows;
  g.seq_len = static_cast<int>(align_up(static_cast<std::size_t>(g.used_len), dit_cfg::kSeqAlign));

  // Allocate structural arrays.
  pack.position_ids.assign(static_cast<std::size_t>(g.seq_len) * 3, 0.0);
  pack.token_tags.assign(static_cast<std::size_t>(g.seq_len), dit_cfg::kTagPad);
  pack.timestep_group.assign(static_cast<std::size_t>(g.seq_len), 0);

  const int total_img_rows = g.cond_rows + g.video_rows;
  pack.img_pos.resize(static_cast<std::size_t>(total_img_rows));
  pack.update_mask.assign(static_cast<std::size_t>(total_img_rows), 0);
  const int total_audio_rows = g.cond_audio_rows + g.audio_rows;
  pack.audio_pos.resize(static_cast<std::size_t>(total_audio_rows));
  pack.audio_update_mask.assign(static_cast<std::size_t>(total_audio_rows), 0);
  if (!lock_audio) {
    for (int i = g.cond_audio_rows; i < total_audio_rows; ++i) {
      pack.audio_update_mask[static_cast<std::size_t>(i)] = 1;
    }
  }

  // 1. Text slice [0 .. L)
  for (int i = 0; i < g.text_len; ++i) {
    pack.position_ids[static_cast<std::size_t>(i) * 3 + 0] = static_cast<double>(i);
    pack.position_ids[static_cast<std::size_t>(i) * 3 + 1] = 0.0;
    pack.position_ids[static_cast<std::size_t>(i) * 3 + 2] = 0.0;
    if (req.text_tags.size() == static_cast<std::size_t>(g.text_len)) {
      pack.token_tags[static_cast<std::size_t>(i)] = req.text_tags[static_cast<std::size_t>(i)];
    } else {
      pack.token_tags[static_cast<std::size_t>(i)] = dit_cfg::kTagText;
    }
    pack.timestep_group[static_cast<std::size_t>(i)] = 0;
  }

  // Target spatial grid (h_grid, w_grid).
  const double target_sqrt_area = std::sqrt(static_cast<double>(g.latent_h) * static_cast<double>(g.latent_w));
  const std::vector<double> target_h_grid = axis_from_sqrt_area(g.latent_h, target_sqrt_area);
  const std::vector<double> target_w_grid = axis_from_sqrt_area(g.latent_w, target_sqrt_area);

  // 2. Visual condition slice [cond_start .. cond_start + cond_rows)
  double origin = static_cast<double>(g.text_len);
  const double target_t_span = temporal_position_span(g.latent_t);

  int img_cursor = 0;
  int seq_cursor = g.cond_start;
  for (const auto& rc : conds) {
    const int c_ph = rc.rh / 2;
    const int c_pw = rc.rw / 2;
    const double c_sqrt = std::sqrt(static_cast<double>(rc.rh) * static_cast<double>(rc.rw));
    const std::vector<double> c_h_grid =
        (rc.rh == g.latent_h && rc.rw == g.latent_w) ? target_h_grid : axis_from_sqrt_area(rc.rh, c_sqrt);
    const std::vector<double> c_w_grid =
        (rc.rh == g.latent_h && rc.rw == g.latent_w) ? target_w_grid : axis_from_sqrt_area(rc.rw, c_sqrt);

    std::vector<double> c_t_grid;
    if (req.mode == TaskMode::FL2VA) {
      double cond_t = static_cast<double>(g.text_len);
      if (rc.pixel_frame_index == 0) {
        cond_t = static_cast<double>(g.text_len);
      } else if (rc.pixel_frame_index == -1 || rc.pixel_frame_index == g.frames - 1) {
        cond_t = static_cast<double>(g.text_len) + target_t_span - kFrameRescale;
      } else {
        cond_t = static_cast<double>(g.text_len) + kFrameRescale * static_cast<double>(rc.pixel_frame_index);
      }
      c_t_grid.assign(static_cast<std::size_t>(rc.rt), cond_t);
    } else {
      // Ref2VA: image refs sit at current `origin` and advance `origin += 1.0`;
      // multi-frame video refs use video_t_grid and advance by temporal span.
      if (rc.rt == 1) {
        c_t_grid = {origin};
        origin += 1.0;
      } else {
        c_t_grid = video_t_grid(rc.rt, origin);
        origin += temporal_position_span(rc.rt);
      }
    }

    for (int it = 0; it < rc.rt; ++it) {
      const double t_val = c_t_grid[static_cast<std::size_t>(it)];
      for (int ih = 0; ih < c_ph; ++ih) {
        const double h_val = c_h_grid[static_cast<std::size_t>(ih)];
        for (int iw = 0; iw < c_pw; ++iw) {
          const double w_val = c_w_grid[static_cast<std::size_t>(iw)];
          const std::size_t row = static_cast<std::size_t>(seq_cursor);
          pack.position_ids[row * 3 + 0] = t_val;
          pack.position_ids[row * 3 + 1] = h_val;
          pack.position_ids[row * 3 + 2] = w_val;
          pack.token_tags[row] = dit_cfg::kTagVideo;
          pack.timestep_group[row] = 2;  // visual cond -> max(t_video, 0.999)
          pack.img_pos[static_cast<std::size_t>(img_cursor)] = seq_cursor;
          pack.update_mask[static_cast<std::size_t>(img_cursor)] = 0;
          ++img_cursor;
          ++seq_cursor;
        }
      }
    }
  }

  // 2b. Standalone Reference Audio slice [cond_audio_start .. cond_audio_start + cond_audio_rows)
  //     (Ref2VA voice cloning when audio is NOT locked).
  const double w_left = target_w_grid.front();
  const double w_right = target_w_grid.back();
  int aud_cursor = 0;
  int aud_seq_cursor = g.cond_audio_start;
  for (const auto& rac : audio_conds) {
    for (int ch = 0; ch < g.audio_channels; ++ch) {
      const double w_ch = (ch == 0) ? w_left : w_right;
      for (int k = 0; k < rac.audio_t; ++k) {
        const std::size_t row = static_cast<std::size_t>(aud_seq_cursor);
        pack.position_ids[row * 3 + 0] = origin + static_cast<double>(k);
        pack.position_ids[row * 3 + 1] = 0.0;
        pack.position_ids[row * 3 + 2] = w_ch;
        pack.token_tags[row] = dit_cfg::kTagAudio;
        pack.timestep_group[row] = 2;  // 0.999 conditioning anchor (matches precomputed AdaLN table)
        pack.audio_pos[static_cast<std::size_t>(aud_cursor)] = aud_seq_cursor;
        ++aud_cursor;
        ++aud_seq_cursor;
      }
    }
    origin += static_cast<double>(rac.audio_t);
  }

  // 3. Target Audio slice [audio_start .. audio_start + audio_rows) (channel-major)
  for (int ch = 0; ch < g.audio_channels; ++ch) {
    const double w_ch = (ch == 0) ? w_left : w_right;
    for (int k = 0; k < g.audio_t; ++k) {
      const int aud_idx = g.cond_audio_rows + ch * g.audio_t + k;
      const int row_i = g.audio_start + ch * g.audio_t + k;
      const std::size_t row = static_cast<std::size_t>(row_i);
      pack.position_ids[row * 3 + 0] = origin + static_cast<double>(k);
      pack.position_ids[row * 3 + 1] = 0.0;
      pack.position_ids[row * 3 + 2] = w_ch;
      pack.token_tags[row] = dit_cfg::kTagAudio;
      pack.timestep_group[row] = 3;  // target audio
      pack.audio_pos[static_cast<std::size_t>(aud_idx)] = row_i;
    }
  }

  // 4. Target Video slice [video_start .. video_start + video_rows)
  const std::vector<double> target_t_grid = video_t_grid(g.latent_t, origin);
  int vid_seq = g.video_start;
  for (int it = 0; it < g.latent_t; ++it) {
    const double t_val = target_t_grid[static_cast<std::size_t>(it)];
    for (int ih = 0; ih < g.ph; ++ih) {
      const double h_val = target_h_grid[static_cast<std::size_t>(ih)];
      for (int iw = 0; iw < g.pw; ++iw) {
        const double w_val = target_w_grid[static_cast<std::size_t>(iw)];
        const std::size_t row = static_cast<std::size_t>(vid_seq);
        pack.position_ids[row * 3 + 0] = t_val;
        pack.position_ids[row * 3 + 1] = h_val;
        pack.position_ids[row * 3 + 2] = w_val;
        pack.token_tags[row] = dit_cfg::kTagVideo;
        pack.timestep_group[row] = 1;  // target video
        pack.img_pos[static_cast<std::size_t>(img_cursor)] = vid_seq;
        pack.update_mask[static_cast<std::size_t>(img_cursor)] = 1;
        ++img_cursor;
        ++vid_seq;
      }
    }
  }

  // 5. Precompute BF16 rope_table [seq_len, 96]: [cos(48), sin(48)] with [t_f(16), h_f(16), w_f(16)].
  std::array<float, dit_cfg::kRopeFreqLen> inv_freq{};
  if (inv_freq_override != nullptr) {
    std::memcpy(inv_freq.data(), inv_freq_override, sizeof(inv_freq));
  } else {
    for (int j = 0; j < dit_cfg::kRopeFreqLen; ++j) {
      inv_freq[static_cast<std::size_t>(j)] =
          static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(2 * j) / 32.0));
    }
  }

  pack.rope_table.resize(static_cast<std::size_t>(g.seq_len) * dit_cfg::kRotDim);
  for (int row = 0; row < g.seq_len; ++row) {
    const float t_f = static_cast<float>(pack.position_ids[static_cast<std::size_t>(row) * 3 + 0]);
    const float h_f = static_cast<float>(pack.position_ids[static_cast<std::size_t>(row) * 3 + 1]);
    const float w_f = static_cast<float>(pack.position_ids[static_cast<std::size_t>(row) * 3 + 2]);
    __nv_bfloat16* dst = pack.rope_table.data() + static_cast<std::size_t>(row) * dit_cfg::kRotDim;
    for (int j = 0; j < dit_cfg::kRopeFreqLen; ++j) {
      const float f = inv_freq[static_cast<std::size_t>(j)];
      const float at = t_f * f;
      const float ah = h_f * f;
      const float aw = w_f * f;
      dst[0 + j] = f32_to_bf16_host(std::cos(at));
      dst[16 + j] = f32_to_bf16_host(std::cos(ah));
      dst[32 + j] = f32_to_bf16_host(std::cos(aw));
      dst[48 + j] = f32_to_bf16_host(std::sin(at));
      dst[64 + j] = f32_to_bf16_host(std::sin(ah));
      dst[80 + j] = f32_to_bf16_host(std::sin(aw));
    }
  }

  // 6. Deterministic initial latents (target video noise, 0.999 visual cond noise aug, target/locked audio).
  DeterministicGaussianRng rng(static_cast<uint64_t>(req.seed));

  pack.init_video_latents.resize(static_cast<std::size_t>(total_img_rows) * dit_cfg::kVideoPatchDim);
  // Target video Gaussian noise first (so seed produces identical target video regardless of cond count,
  // or deterministic per-seed draw).
  rng.fill_normal(pack.init_video_latents.data() + static_cast<std::size_t>(g.cond_rows) * dit_cfg::kVideoPatchDim,
                  static_cast<std::size_t>(g.video_rows) * dit_cfg::kVideoPatchDim);

  // Visual condition rows with 0.999 noise augmentation: 0.999 * clean + 0.001 * noise.
  if (g.cond_rows > 0) {
    std::size_t cond_offset = 0;
    for (const auto& rc : conds) {
      const std::size_t n_floats = static_cast<std::size_t>(rc.rows) * dit_cfg::kVideoPatchDim;
      const float* clean = rc.src->latents.data();
      float* dst = pack.init_video_latents.data() + cond_offset;
      for (std::size_t k = 0; k < n_floats; ++k) {
        dst[k] = 0.999f * clean[k] + 0.001f * rng.next_normal();
      }
      cond_offset += n_floats;
    }
  }

  // Initial audio latents [(cond_audio_rows + audio_rows), 32] FP32.
  pack.init_audio_latents.assign(static_cast<std::size_t>(total_audio_rows) * dit_cfg::kAudioPatchDim, 0.0f);
  const std::size_t cond_audio_floats = static_cast<std::size_t>(g.cond_audio_rows) * dit_cfg::kAudioPatchDim;
  const std::size_t target_audio_floats = static_cast<std::size_t>(g.audio_rows) * dit_cfg::kAudioPatchDim;
  if (lock_audio) {
    const int drive_t = req.locked_audio_t;
    const std::size_t expected_drive =
        static_cast<std::size_t>(std::max(0, drive_t)) * 2 * dit_cfg::kAudioPatchDim;
    if (drive_t > 0 && req.locked_audio_latents.size() >= expected_drive) {
      const int copy_t = std::min(drive_t, g.audio_t);
      const std::size_t copy_floats = static_cast<std::size_t>(copy_t) * dit_cfg::kAudioPatchDim;
      for (int ch = 0; ch < 2; ++ch) {
        const float* src_ch =
            req.locked_audio_latents.data() + static_cast<std::size_t>(ch) * drive_t * dit_cfg::kAudioPatchDim;
        float* dst_ch = pack.init_audio_latents.data() + cond_audio_floats +
                        static_cast<std::size_t>(ch) * g.audio_t * dit_cfg::kAudioPatchDim;
        std::memcpy(dst_ch, src_ch, copy_floats * sizeof(float));
      }
    }
    pack.locked_audio_latents.assign(pack.init_audio_latents.begin() + static_cast<std::ptrdiff_t>(cond_audio_floats),
                                     pack.init_audio_latents.end());
  } else {
    // Target audio Gaussian noise first (bit-identical to cond_audio_rows==0 when no standalone ref audio).
    rng.fill_normal(pack.init_audio_latents.data() + cond_audio_floats, target_audio_floats);
    if (g.cond_audio_rows > 0) {
      std::size_t aud_cond_offset = 0;
      for (const auto& rac : audio_conds) {
        const std::size_t n_floats = static_cast<std::size_t>(rac.rows) * dit_cfg::kAudioPatchDim;
        const float* clean = rac.src->latents.data();
        float* dst = pack.init_audio_latents.data() + aud_cond_offset;
        for (std::size_t k = 0; k < n_floats; ++k) {
          dst[k] = 0.999f * clean[k] + 0.001f * rng.next_normal();
        }
        aud_cond_offset += n_floats;
      }
    }
  }

  return pack;
}

void build_step_timesteps(const PackedSequence& packed, float t_video, float t_audio, bool lock_audio,
                          StepTimestepPack& out) {
  const int seq_len = packed.grid.seq_len;
  const float cond_t = std::max(t_video, 0.999f);
  const float aud_t = lock_audio ? 1.0f : t_audio;

  // Group timestep values:
  //   0: non-media (text + pad) -> t_video
  //   1: target video -> t_video
  //   2: visual cond -> max(t_video, 0.999f)
  //   3: target audio -> lock_audio ? 1.0f : t_audio
  const float group_val[4] = {t_video, t_video, cond_t, aud_t};

  // Determine which groups are present in the packed sequence.
  bool present[4] = {false, false, false, false};
  for (int i = 0; i < seq_len; ++i) {
    const int grp = static_cast<int>(packed.timestep_group[static_cast<std::size_t>(i)]);
    if (grp >= 0 && grp < 4) present[grp] = true;
  }

  // Collect sorted unique active timesteps.
  std::array<float, 4> uniq{};
  int m = 0;
  for (int grp = 0; grp < 4; ++grp) {
    if (!present[grp]) continue;
    const float v = group_val[grp];
    bool dup = false;
    for (int k = 0; k < m; ++k) {
      if (uniq[static_cast<std::size_t>(k)] == v) {
        dup = true;
        break;
      }
    }
    if (!dup) uniq[static_cast<std::size_t>(m++)] = v;
  }
  if (m == 0) {
    uniq[0] = t_video;
    m = 1;
  }
  for (int i = 1; i < m; ++i) {
    const float key = uniq[static_cast<std::size_t>(i)];
    int j = i - 1;
    while (j >= 0 && uniq[static_cast<std::size_t>(j)] > key) {
      uniq[static_cast<std::size_t>(j + 1)] = uniq[static_cast<std::size_t>(j)];
      --j;
    }
    uniq[static_cast<std::size_t>(j + 1)] = key;
  }

  // Map each group -> unique index.
  int group_to_idx[4] = {0, 0, 0, 0};
  for (int grp = 0; grp < 4; ++grp) {
    if (!present[grp]) continue;
    for (int k = 0; k < m; ++k) {
      if (uniq[static_cast<std::size_t>(k)] == group_val[grp]) {
        group_to_idx[grp] = k;
        break;
      }
    }
  }

  // Pad to kFixedTimeBatch (16) by repeating uniq[0] so per-tensor FP8 amax is identical and
  // AdaLN cuBLASLt GEMM always runs with a fixed 16-aligned M (zero CUDA Graph invalidation!).
  out.active_m = m;
  for (int k = 0; k < dit_cfg::kFixedTimeBatch; ++k) {
    out.unique_timesteps[static_cast<std::size_t>(k)] = (k < m) ? uniq[static_cast<std::size_t>(k)] : uniq[0];
  }

  // FP32 sinusoidal embeddings [kFixedTimeBatch, 256]: cos BEFORE sin!
  constexpr int kHalf = dit_cfg::kFreqDim / 2;  // 128
  static const std::array<float, kHalf> kSinFreqs = []() {
    std::array<float, kHalf> arr{};
    const double neg_log_max = -std::log(10000.0);
    for (int j = 0; j < kHalf; ++j) {
      arr[static_cast<std::size_t>(j)] =
          static_cast<float>(std::exp(neg_log_max * static_cast<double>(j) / static_cast<double>(kHalf)));
    }
    return arr;
  }();

  out.t_freq.resize(static_cast<std::size_t>(dit_cfg::kFixedTimeBatch) * dit_cfg::kFreqDim);
  for (int r = 0; r < dit_cfg::kFixedTimeBatch; ++r) {
    const float t = out.unique_timesteps[static_cast<std::size_t>(r)];
    float* dst = out.t_freq.data() + static_cast<std::size_t>(r) * dit_cfg::kFreqDim;
    for (int j = 0; j < kHalf; ++j) {
      const float arg = t * kSinFreqs[static_cast<std::size_t>(j)];
      dst[j] = std::cos(arg);
      dst[kHalf + j] = std::sin(arg);
    }
  }

  // Build inverse_indices and combined_indices [seq_len].
  out.inverse_indices.resize(static_cast<std::size_t>(seq_len));
  out.combined_indices.resize(static_cast<std::size_t>(seq_len));
  for (int i = 0; i < seq_len; ++i) {
    const int grp = static_cast<int>(packed.timestep_group[static_cast<std::size_t>(i)]);
    const int inv = group_to_idx[grp];
    const int32_t tag = std::max<int32_t>(packed.token_tags[static_cast<std::size_t>(i)], 0);
    out.inverse_indices[static_cast<std::size_t>(i)] = inv;
    out.combined_indices[static_cast<std::size_t>(i)] = inv * dit_cfg::kAdalnModalityNum + tag;
  }
}

}  // namespace h3cuda
