#include "server/media.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace h3cuda {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct SubprocessOutput {
  int exit_code = -1;
  std::vector<uint8_t> stdout_bytes;
};

SubprocessOutput run_capture_stdout(const std::vector<std::string>& args) {
  int pipefd[2];
  if (::pipe(pipefd) != 0) {
    throw std::runtime_error("pipe() failed: " + std::string(std::strerror(errno)));
  }

  pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    throw std::runtime_error("fork() failed: " + std::string(std::strerror(errno)));
  }

  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    ::close(pipefd[1]);
    int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDERR_FILENO);
      ::close(devnull);
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    ::execvp(argv[0], argv.data());
    ::_exit(127);
  }

  ::close(pipefd[1]);
  SubprocessOutput out;
  uint8_t buf[65536];
  while (true) {
    ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
    if (n > 0) {
      out.stdout_bytes.insert(out.stdout_bytes.end(), buf, buf + n);
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      break;
    }
  }
  ::close(pipefd[0]);

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  if (WIFEXITED(status)) {
    out.exit_code = WEXITSTATUS(status);
  } else {
    out.exit_code = -1;
  }
  return out;
}

bool write_all(int fd, const uint8_t* data, std::size_t bytes) {
  std::size_t written = 0;
  while (written < bytes) {
    ssize_t n = ::write(fd, data + written, bytes - written);
    if (n > 0) {
      written += static_cast<std::size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

inline double sinc_filter(double x) noexcept {
  x *= kPi;
  if (x < 0.01 && x > -0.01) {
    return 1.0 + x * x * (-1.0 / 6.0 + x * x / 120.0);
  }
  return std::sin(x) / x;
}

inline double lanczos3_filter(double x) noexcept {
  if (x < 0.0) x = -x;
  if (x >= 3.0) return 0.0;
  return sinc_filter(x) * sinc_filter(x / 3.0);
}

struct ResampleCoeffs {
  int ksize = 0;
  std::vector<int> bounds;      // [2 * out_size]: (xmin, count)
  std::vector<int32_t> coeffs;  // [out_size * ksize] 22-bit fixed point
};

// Exact Pillow `Resample.LANCZOS` (support=3.0, PRECISION_BITS=22) coefficient builder.
ResampleCoeffs precompute_lanczos_coeffs(int in_size, int out_size) {
  constexpr int kPrecisionBits = 22;
  const double scale = double(in_size) / double(out_size);
  const double filterscale = (scale < 1.0) ? 1.0 : scale;
  const double support = 3.0 * filterscale;
  const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;

  ResampleCoeffs rc;
  rc.ksize = ksize;
  rc.bounds.resize(static_cast<std::size_t>(out_size) * 2);
  rc.coeffs.assign(static_cast<std::size_t>(out_size) * ksize, 0);

  std::vector<double> kk(ksize);
  const double inv_filterscale = 1.0 / filterscale;
  const double fp_scale = static_cast<double>(1 << kPrecisionBits);

  for (int xx = 0; xx < out_size; ++xx) {
    double center = (xx + 0.5) * scale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    int count = xmax - xmin;

    double ww = 0.0;
    for (int x = 0; x < count; ++x) {
      double w = lanczos3_filter((x + xmin + 0.5 - center) * inv_filterscale);
      kk[x] = w;
      ww += w;
    }
    if (ww != 0.0) {
      for (int x = 0; x < count; ++x) kk[x] /= ww;
    }

    int32_t* dst_c = rc.coeffs.data() + static_cast<std::size_t>(xx) * ksize;
    for (int x = 0; x < count; ++x) {
      double w = kk[x];
      if (w < 0.0) {
        dst_c[x] = static_cast<int32_t>(-0.5 + w * fp_scale);
      } else {
        dst_c[x] = static_cast<int32_t>(0.5 + w * fp_scale);
      }
    }
    rc.bounds[xx * 2 + 0] = xmin;
    rc.bounds[xx * 2 + 1] = count;
  }
  return rc;
}

}  // namespace

ImageRGB load_image_rgb(const std::filesystem::path& path) {
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("Image file not found: " + path.string());
  }

  // Probe exact image dimensions with ffprobe.
  auto probe = run_capture_stdout({"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height", "-of", "csv=p=0:s=x", path.string()});
  if (probe.exit_code != 0 || probe.stdout_bytes.empty()) {
    throw std::runtime_error("ffprobe failed to inspect image: " + path.string());
  }
  std::string dim_str(probe.stdout_bytes.begin(), probe.stdout_bytes.end());
  int width = 0;
  int height = 0;
  std::size_t x_pos = dim_str.find('x');
  if (x_pos == std::string::npos) {
    throw std::runtime_error("Unexpected ffprobe dimension output '" + dim_str + "' for " + path.string());
  }
  width = std::stoi(dim_str.substr(0, x_pos));
  height = std::stoi(dim_str.substr(x_pos + 1));
  if (width <= 0 || height <= 0) {
    throw std::runtime_error("Invalid image dimensions for " + path.string());
  }

  // Decode 1 frame to raw RGB24 via ffmpeg.
  auto dec = run_capture_stdout(
      {"ffmpeg", "-v", "error", "-i", path.string(), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"});
  const std::size_t expected = static_cast<std::size_t>(width) * height * 3;
  if (dec.exit_code != 0 || dec.stdout_bytes.size() < expected) {
    throw std::runtime_error("ffmpeg failed to decode image " + path.string() + " (got " +
                             std::to_string(dec.stdout_bytes.size()) + " bytes, expected " + std::to_string(expected) +
                             ")");
  }
  dec.stdout_bytes.resize(expected);
  return ImageRGB{std::move(dec.stdout_bytes), width, height};
}

std::vector<uint8_t> resize_lanczos_rgb(const uint8_t* rgb, int in_w, int in_h, int out_w, int out_h) {
  if (in_w <= 0 || in_h <= 0 || out_w <= 0 || out_h <= 0) {
    throw std::runtime_error("resize_lanczos_rgb: invalid dimensions");
  }
  if (in_w == out_w && in_h == out_h) {
    return std::vector<uint8_t>(rgb, rgb + static_cast<std::size_t>(in_w) * in_h * 3);
  }

  constexpr int kPrecisionBits = 22;
  constexpr int64_t kRoundOffset = 1LL << (kPrecisionBits - 1);

  auto clamp_u8 = [](int64_t v) noexcept -> uint8_t {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return static_cast<uint8_t>(v);
  };

  // Horizontal pass: [in_h, in_w, 3] -> [in_h, out_w, 3]
  std::vector<uint8_t> horiz;
  const uint8_t* mid_ptr = rgb;
  if (in_w != out_w) {
    auto rc = precompute_lanczos_coeffs(in_w, out_w);
    horiz.resize(static_cast<std::size_t>(in_h) * out_w * 3);
    for (int y = 0; y < in_h; ++y) {
      const uint8_t* src_row = rgb + static_cast<std::size_t>(y) * in_w * 3;
      uint8_t* dst_row = horiz.data() + static_cast<std::size_t>(y) * out_w * 3;
      for (int ox = 0; ox < out_w; ++ox) {
        const int xmin = rc.bounds[ox * 2 + 0];
        const int count = rc.bounds[ox * 2 + 1];
        const int32_t* k = rc.coeffs.data() + static_cast<std::size_t>(ox) * rc.ksize;
        int64_t s0 = kRoundOffset;
        int64_t s1 = kRoundOffset;
        int64_t s2 = kRoundOffset;
        for (int i = 0; i < count; ++i) {
          const int32_t w = k[i];
          const uint8_t* px = src_row + static_cast<std::size_t>(xmin + i) * 3;
          s0 += static_cast<int64_t>(px[0]) * w;
          s1 += static_cast<int64_t>(px[1]) * w;
          s2 += static_cast<int64_t>(px[2]) * w;
        }
        dst_row[ox * 3 + 0] = clamp_u8(s0 >> kPrecisionBits);
        dst_row[ox * 3 + 1] = clamp_u8(s1 >> kPrecisionBits);
        dst_row[ox * 3 + 2] = clamp_u8(s2 >> kPrecisionBits);
      }
    }
    mid_ptr = horiz.data();
  }

  if (in_h == out_h) {
    return horiz;
  }

  // Vertical pass: [in_h, out_w, 3] -> [out_h, out_w, 3]
  auto rc = precompute_lanczos_coeffs(in_h, out_h);
  std::vector<uint8_t> out(static_cast<std::size_t>(out_h) * out_w * 3);
  const std::size_t row_stride = static_cast<std::size_t>(out_w) * 3;
  for (int oy = 0; oy < out_h; ++oy) {
    const int ymin = rc.bounds[oy * 2 + 0];
    const int count = rc.bounds[oy * 2 + 1];
    const int32_t* k = rc.coeffs.data() + static_cast<std::size_t>(oy) * rc.ksize;
    uint8_t* dst_row = out.data() + static_cast<std::size_t>(oy) * row_stride;
    for (int x = 0; x < out_w; ++x) {
      int64_t s0 = kRoundOffset;
      int64_t s1 = kRoundOffset;
      int64_t s2 = kRoundOffset;
      const std::size_t x_off = static_cast<std::size_t>(x) * 3;
      for (int i = 0; i < count; ++i) {
        const int32_t w = k[i];
        const uint8_t* px = mid_ptr + static_cast<std::size_t>(ymin + i) * row_stride + x_off;
        s0 += static_cast<int64_t>(px[0]) * w;
        s1 += static_cast<int64_t>(px[1]) * w;
        s2 += static_cast<int64_t>(px[2]) * w;
      }
      dst_row[x_off + 0] = clamp_u8(s0 >> kPrecisionBits);
      dst_row[x_off + 1] = clamp_u8(s1 >> kPrecisionBits);
      dst_row[x_off + 2] = clamp_u8(s2 >> kPrecisionBits);
    }
  }
  return out;
}

AudioStereo32k load_audio_stereo_32k(const std::filesystem::path& path, double max_seconds) {
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("Audio file not found: " + path.string());
  }
  std::vector<std::string> args = {"ffmpeg", "-v", "error", "-i", path.string()};
  if (max_seconds > 0.0) {
    std::ostringstream oss;
    oss << max_seconds;
    args.push_back("-t");
    args.push_back(oss.str());
  }
  args.insert(args.end(), {"-ac", "2", "-ar", "32000", "-f", "f32le", "-"});

  auto dec = run_capture_stdout(args);
  if (dec.exit_code != 0) {
    throw std::runtime_error("ffmpeg failed to decode audio: " + path.string());
  }

  const std::size_t num_frames = dec.stdout_bytes.size() / (2 * sizeof(float));
  AudioStereo32k res;
  res.num_samples = static_cast<int>(num_frames);
  res.pcm.resize(num_frames * 2);

  const float* interleaved = reinterpret_cast<const float*>(dec.stdout_bytes.data());
  float* left = res.pcm.data();
  float* right = res.pcm.data() + num_frames;
  for (std::size_t i = 0; i < num_frames; ++i) {
    left[i] = interleaved[i * 2 + 0];
    right[i] = interleaved[i * 2 + 1];
  }
  return res;
}

void write_wav_stereo_32k_f32(const std::filesystem::path& path, const float* pcm_ch_major, int num_samples) {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    throw std::runtime_error("Failed to open WAV file for writing: " + path.string());
  }

  const uint16_t audio_format = 3;  // IEEE float
  const uint16_t num_channels = 2;
  const uint32_t sample_rate = 32000;
  const uint16_t bits_per_sample = 32;
  const uint16_t block_align = num_channels * (bits_per_sample / 8);
  const uint32_t byte_rate = sample_rate * block_align;
  const uint32_t data_bytes = static_cast<uint32_t>(num_samples) * block_align;
  const uint32_t riff_size = 36 + data_bytes;
  const uint32_t fmt_size = 16;

  auto write_u16 = [&](uint16_t v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
  auto write_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };

  ofs.write("RIFF", 4);
  write_u32(riff_size);
  ofs.write("WAVE", 4);

  ofs.write("fmt ", 4);
  write_u32(fmt_size);
  write_u16(audio_format);
  write_u16(num_channels);
  write_u32(sample_rate);
  write_u32(byte_rate);
  write_u16(block_align);
  write_u16(bits_per_sample);

  ofs.write("data", 4);
  write_u32(data_bytes);

  const float* left = pcm_ch_major;
  const float* right = pcm_ch_major + num_samples;
  std::vector<float> interleaved(static_cast<std::size_t>(num_samples) * 2);
  for (int i = 0; i < num_samples; ++i) {
    interleaved[static_cast<std::size_t>(i) * 2 + 0] = std::clamp(left[i], -1.0f, 1.0f);
    interleaved[static_cast<std::size_t>(i) * 2 + 1] = std::clamp(right[i], -1.0f, 1.0f);
  }
  ofs.write(reinterpret_cast<const char*>(interleaved.data()), static_cast<std::streamsize>(data_bytes));
  if (!ofs) {
    throw std::runtime_error("Failed writing WAV payload to " + path.string());
  }
}

AsyncMp4Writer::~AsyncMp4Writer() {
  if (started_ && !finished_) {
    try {
      finish();
    } catch (...) {
      cleanup_wav();
    }
  } else {
    cleanup_wav();
  }
}

void AsyncMp4Writer::cleanup_wav() noexcept {
  if (delete_audio_wav_ && !audio_wav_path_.empty()) {
    std::error_code ec;
    std::filesystem::remove(audio_wav_path_, ec);
    delete_audio_wav_ = false;
  }
}

void AsyncMp4Writer::start(const std::filesystem::path& out_mp4, int width, int height, int fps, int crf,
                           const std::string& pix_fmt, const std::filesystem::path& audio_wav_path,
                           bool delete_audio_wav_on_finish, const std::string& input_pix_fmt) {
  if (started_) throw std::runtime_error("AsyncMp4Writer already started");
  if (out_mp4.has_parent_path()) {
    std::filesystem::create_directories(out_mp4.parent_path());
  }

  width_ = width;
  height_ = height;
  if (input_pix_fmt == "yuv420p") {
    bytes_per_frame_ = static_cast<std::size_t>(width) * height * 3 / 2;
  } else if (input_pix_fmt == "rgb24") {
    bytes_per_frame_ = static_cast<std::size_t>(width) * height * 3;
  } else {
    throw std::runtime_error("AsyncMp4Writer: unsupported input_pix_fmt '" + input_pix_fmt + "'");
  }
  audio_wav_path_ = audio_wav_path;
  delete_audio_wav_ = delete_audio_wav_on_finish;
  eof_ = false;
  finished_ = false;
  worker_err_ = nullptr;

  int pipefd[2];
  if (::pipe(pipefd) != 0) {
    throw std::runtime_error("AsyncMp4Writer: pipe() failed: " + std::string(std::strerror(errno)));
  }

  std::vector<std::string> args = {
      "ffmpeg",    "-y",         "-v",
      "error",     "-f",         "rawvideo",
      "-pix_fmt",  input_pix_fmt, "-s",
      std::to_string(width) + "x" + std::to_string(height),
      "-r",        std::to_string(fps),
      "-i",        "pipe:0",
  };
  if (!audio_wav_path.empty()) {
    args.insert(args.end(), {"-i", audio_wav_path.string(), "-c:a", "aac", "-b:a", "192k"});
  }
  args.insert(args.end(), {"-c:v", "libx264", "-crf", std::to_string(crf), "-pix_fmt", pix_fmt, "-movflags",
                           "+faststart", out_mp4.string()});

  pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    throw std::runtime_error("AsyncMp4Writer: fork() failed: " + std::string(std::strerror(errno)));
  }

  if (pid == 0) {
    ::close(pipefd[1]);
    ::dup2(pipefd[0], STDIN_FILENO);
    ::close(pipefd[0]);
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    ::execvp(argv[0], argv.data());
    ::_exit(127);
  }

  ::close(pipefd[0]);
  pipe_fd_ = pipefd[1];
  child_pid_ = static_cast<int>(pid);
  started_ = true;

  worker_ = std::thread(&AsyncMp4Writer::writer_loop, this);
}

void AsyncMp4Writer::push_frames(const uint8_t* frame_bytes, int num_frames) {
  if (!started_ || finished_) {
    throw std::runtime_error("AsyncMp4Writer::push_frames called on inactive writer");
  }
  if (num_frames <= 0) return;

  const std::size_t nbytes = static_cast<std::size_t>(num_frames) * bytes_per_frame_;
  std::vector<uint8_t> chunk(frame_bytes, frame_bytes + nbytes);

  std::unique_lock<std::mutex> lk(mu_);
  cv_not_full_.wait(lk, [&] { return queue_.size() < kMaxQueuedChunks || worker_err_ != nullptr; });
  if (worker_err_) std::rethrow_exception(worker_err_);
  queue_.push_back(std::move(chunk));
  lk.unlock();
  cv_not_empty_.notify_one();
}

void AsyncMp4Writer::writer_loop() {
  try {
    while (true) {
      std::vector<uint8_t> chunk;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_not_empty_.wait(lk, [&] { return !queue_.empty() || eof_; });
        if (queue_.empty() && eof_) break;
        chunk = std::move(queue_.front());
        queue_.pop_front();
      }
      cv_not_full_.notify_one();

      if (!write_all(pipe_fd_, chunk.data(), chunk.size())) {
        throw std::runtime_error("AsyncMp4Writer: failed writing RGB24 frames to ffmpeg pipe: " +
                                 std::string(std::strerror(errno)));
      }
    }
  } catch (...) {
    std::lock_guard<std::mutex> lk(mu_);
    worker_err_ = std::current_exception();
    cv_not_full_.notify_all();
  }
}

void AsyncMp4Writer::finish() {
  if (!started_ || finished_) return;
  finished_ = true;

  {
    std::lock_guard<std::mutex> lk(mu_);
    eof_ = true;
  }
  cv_not_empty_.notify_all();

  if (worker_.joinable()) worker_.join();

  if (pipe_fd_ >= 0) {
    ::close(pipe_fd_);
    pipe_fd_ = -1;
  }

  int status = 0;
  if (child_pid_ > 0) {
    while (::waitpid(static_cast<pid_t>(child_pid_), &status, 0) < 0 && errno == EINTR) {}
    child_pid_ = -1;
  }

  cleanup_wav();

  if (worker_err_) {
    std::rethrow_exception(worker_err_);
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    throw std::runtime_error("AsyncMp4Writer: ffmpeg exited with non-zero status (" +
                             std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) + ")");
  }
}

}  // namespace h3cuda
