#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace h3cuda {

struct ImageRGB {
  std::vector<uint8_t> rgb;  // [H, W, 3] tightly packed RGB24
  int width = 0;
  int height = 0;
};

struct AudioStereo32k {
  std::vector<float> pcm;  // [2, num_samples] channel-major FP32 (Left then Right)
  int num_samples = 0;
};

// Loads an image (PNG/JPG/WebP/BMP/etc.) into tightly packed RGB24 [H, W, 3] via ffmpeg.
ImageRGB load_image_rgb(const std::filesystem::path& path);

// Pillow-identical 22-bit fixed-point LANCZOS-3 resizer (support=3.0, PRECISION_BITS=22).
std::vector<uint8_t> resize_lanczos_rgb(const uint8_t* rgb, int in_w, int in_h, int out_w, int out_h);

// Decodes audio file into stereo 32 kHz FP32 channel-major [2, L] via ffmpeg.
// If max_seconds > 0, truncates decoding to max_seconds.
AudioStereo32k load_audio_stereo_32k(const std::filesystem::path& path, double max_seconds = 0.0);

// Writes channel-major [2, num_samples] stereo 32 kHz FP32 audio to an IEEE-float WAV file.
void write_wav_stereo_32k_f32(const std::filesystem::path& path, const float* pcm_ch_major, int num_samples);

// Asynchronous FFmpeg MP4 writer: accepts raw RGB24 frame chunks from GPU decode callbacks while
// encoding libx264 (and optional AAC audio muxing from a WAV file) concurrently on a background thread.
class AsyncMp4Writer {
 public:
  AsyncMp4Writer() = default;
  ~AsyncMp4Writer();

  AsyncMp4Writer(const AsyncMp4Writer&) = delete;
  AsyncMp4Writer& operator=(const AsyncMp4Writer&) = delete;

  void start(const std::filesystem::path& out_mp4, int width, int height, int fps = 24, int crf = 18,
             const std::string& pix_fmt = "yuv420p", const std::filesystem::path& audio_wav_path = {},
             bool delete_audio_wav_on_finish = false, const std::string& input_pix_fmt = "rgb24");

  // Enqueues `num_frames` contiguous raw frames (RGB24 or planar YUV420p matching `input_pix_fmt`) for encoding.
  void push_frames(const uint8_t* frame_bytes, int num_frames);

  // Flushes remaining frames, closes FFmpeg stdin, joins writer thread, verifies exit status.
  void finish();

 private:
  void writer_loop();
  void cleanup_wav() noexcept;

  int width_ = 0;
  int height_ = 0;
  std::size_t bytes_per_frame_ = 0;
  int pipe_fd_ = -1;
  int child_pid_ = -1;
  bool started_ = false;
  bool finished_ = false;

  std::filesystem::path audio_wav_path_;
  bool delete_audio_wav_ = false;

  std::mutex mu_;
  std::condition_variable cv_not_empty_;
  std::condition_variable cv_not_full_;
  std::deque<std::vector<uint8_t>> queue_;
  bool eof_ = false;
  std::exception_ptr worker_err_;
  std::thread worker_;
  static constexpr std::size_t kMaxQueuedChunks = 4;
};

}  // namespace h3cuda
