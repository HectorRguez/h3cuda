#include "server/http_server.h"

#include "server/media.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>

namespace h3cuda {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string to_lower_copy(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool is_audio_extension(const std::filesystem::path& p) {
  std::string ext = to_lower_copy(p.extension().string());
  return ext == ".wav" || ext == ".mp3" || ext == ".flac" || ext == ".m4a" || ext == ".aac" || ext == ".ogg" ||
         ext == ".opus" || ext == ".wma" || ext == ".aiff" || ext == ".aif";
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

// Lightweight RFC 8259 JSON DOM for HTTP request payloads.
struct JsonValue {
  using Object = std::unordered_map<std::string, JsonValue>;
  using Array = std::vector<JsonValue>;
  std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v = nullptr;

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
  bool is_bool() const { return std::holds_alternative<bool>(v); }
  bool is_number() const { return std::holds_alternative<double>(v); }
  bool is_string() const { return std::holds_alternative<std::string>(v); }
  bool is_array() const { return std::holds_alternative<Array>(v); }
  bool is_object() const { return std::holds_alternative<Object>(v); }

  const std::string& as_string() const { return std::get<std::string>(v); }
  double as_number() const { return std::get<double>(v); }
  int as_int() const { return static_cast<int>(std::llround(std::get<double>(v))); }
  bool as_bool() const { return std::get<bool>(v); }
  const Array& as_array() const { return std::get<Array>(v); }
  const Object& as_object() const { return std::get<Object>(v); }
};

class JsonParser {
 public:
  explicit JsonParser(std::string_view src) : s_(src) {}

  JsonValue parse() {
    JsonValue val = parse_value();
    skip_ws();
    if (p_ != s_.size()) throw std::runtime_error("Trailing characters in JSON body");
    return val;
  }

 private:
  void skip_ws() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) ++p_;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  uint32_t parse_hex4() {
    if (p_ + 4 > s_.size()) throw std::runtime_error("Truncated \\u escape in JSON");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[p_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
      else throw std::runtime_error("Invalid hex escape in JSON");
    }
    return v;
  }

  std::string parse_string() {
    skip_ws();
    if (p_ >= s_.size() || s_[p_] != '"') throw std::runtime_error("Expected JSON string");
    ++p_;
    std::string out;
    while (p_ < s_.size()) {
      char c = s_[p_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (p_ >= s_.size()) throw std::runtime_error("Truncated escape in JSON string");
        char e = s_[p_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 2 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
              p_ += 2;
              uint32_t lo = parse_hex4();
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonValue parse_value() {
    skip_ws();
    if (p_ >= s_.size()) throw std::runtime_error("Unexpected EOF in JSON");
    char c = s_[p_];
    if (c == '"') return JsonValue{parse_string()};
    if (c == '{') {
      ++p_;
      JsonValue::Object obj;
      skip_ws();
      if (p_ < s_.size() && s_[p_] == '}') {
        ++p_;
        return JsonValue{std::move(obj)};
      }
      while (true) {
        std::string key = parse_string();
        skip_ws();
        if (p_ >= s_.size() || s_[p_] != ':') throw std::runtime_error("Expected ':' in JSON object");
        ++p_;
        obj[std::move(key)] = parse_value();
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ',') {
          ++p_;
          continue;
        }
        if (p_ < s_.size() && s_[p_] == '}') {
          ++p_;
          break;
        }
        throw std::runtime_error("Expected ',' or '}' in JSON object");
      }
      return JsonValue{std::move(obj)};
    }
    if (c == '[') {
      ++p_;
      JsonValue::Array arr;
      skip_ws();
      if (p_ < s_.size() && s_[p_] == ']') {
        ++p_;
        return JsonValue{std::move(arr)};
      }
      while (true) {
        arr.push_back(parse_value());
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ',') {
          ++p_;
          continue;
        }
        if (p_ < s_.size() && s_[p_] == ']') {
          ++p_;
          break;
        }
        throw std::runtime_error("Expected ',' or ']' in JSON array");
      }
      return JsonValue{std::move(arr)};
    }
    if (s_.substr(p_, 4) == "true") {
      p_ += 4;
      return JsonValue{true};
    }
    if (s_.substr(p_, 5) == "false") {
      p_ += 5;
      return JsonValue{false};
    }
    if (s_.substr(p_, 4) == "null") {
      p_ += 4;
      return JsonValue{nullptr};
    }
    // Number
    std::size_t st = p_;
    if (s_[p_] == '-') ++p_;
    while (p_ < s_.size() &&
           ((s_[p_] >= '0' && s_[p_] <= '9') || s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' ||
            s_[p_] == '-')) {
      ++p_;
    }
    std::string num_str(s_.substr(st, p_ - st));
    return JsonValue{std::stod(num_str)};
  }

  std::string_view s_;
  std::size_t p_ = 0;
};

std::filesystem::path find_first_existing(const std::filesystem::path& root,
                                          const std::vector<std::filesystem::path>& rel_candidates) {
  for (const auto& rel : rel_candidates) {
    auto p = rel.is_absolute() ? rel : (root / rel);
    if (std::filesystem::exists(p)) return p;
  }
  return {};
}

std::string file_fingerprint(const std::filesystem::path& p) {
  std::error_code ec;
  auto sz = std::filesystem::file_size(p, ec);
  auto mt = std::filesystem::last_write_time(p, ec);
  auto ticks = mt.time_since_epoch().count();
  return p.string() + "#" + std::to_string(sz) + "#" + std::to_string(ticks);
}

std::pair<int, int> fit_ref_dimensions_32(int in_w, int in_h, int target_w, int target_h) {
  if (in_w == target_w && in_h == target_h) return {target_w, target_h};
  const double target_area = double(target_w) * double(target_h);
  const double aspect = double(in_w) / std::max(1.0, double(in_h));
  int rw = std::max(32, static_cast<int>(std::llround(std::sqrt(target_area * aspect) / 32.0)) * 32);
  int rh = std::max(32, static_cast<int>(std::llround(std::sqrt(target_area / aspect) / 32.0)) * 32);
  return {rw, rh};
}

std::atomic<bool>* g_signal_stop_flag = nullptr;
thread_local std::vector<double> tl_last_step_ms;

void handle_shutdown_signal(int) {
  if (g_signal_stop_flag) {
    g_signal_stop_flag->store(true, std::memory_order_relaxed);
  }
}

bool send_all_fd(int fd, const char* data, std::size_t len) {
  std::size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

void send_http_json(int fd, int status_code, const std::string& json_body) {
  const char* reason = "OK";
  if (status_code == 400) reason = "Bad Request";
  else if (status_code == 404) reason = "Not Found";
  else if (status_code == 405) reason = "Method Not Allowed";
  else if (status_code == 500) reason = "Internal Server Error";

  std::ostringstream oss;
  oss << "HTTP/1.1 " << status_code << " " << reason << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json_body.size() << "\r\n"
      << "Connection: close\r\n"
      << "\r\n"
      << json_body;
  std::string resp = oss.str();
  (void)send_all_fd(fd, resp.data(), resp.size());
}

std::string decode_chunked_body(const std::string& raw) {
  std::string out;
  std::size_t pos = 0;
  while (pos < raw.size()) {
    std::size_t crlf = raw.find("\r\n", pos);
    if (crlf == std::string::npos) break;
    std::string hex_len = raw.substr(pos, crlf - pos);
    std::size_t semi = hex_len.find(';');
    if (semi != std::string::npos) hex_len.resize(semi);
    std::size_t chunk_len = std::stoull(hex_len, nullptr, 16);
    pos = crlf + 2;
    if (chunk_len == 0) break;
    if (pos + chunk_len > raw.size()) break;
    out.append(raw, pos, chunk_len);
    pos += chunk_len + 2;
  }
  return out;
}

}  // namespace

std::vector<float> parse_csv_floats(const std::string& csv) {
  std::vector<float> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stof(item));
  }
  return out;
}

bool parse_size_wh(const std::string& size_str, int& w, int& h) {
  auto pos = size_str.find_first_of("xX");
  if (pos == std::string::npos) return false;
  try {
    w = std::stoi(size_str.substr(0, pos));
    h = std::stoi(size_str.substr(pos + 1));
    return w > 0 && h > 0;
  } catch (...) {
    return false;
  }
}

std::string render_metrics_to_json(const RenderMetrics& m) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2);
  oss << "{"
      << "\"ok\":" << (m.ok ? "true" : "false") << ","
      << "\"out\":\"" << json_escape(m.out) << "\","
      << "\"width\":" << m.width << ","
      << "\"height\":" << m.height << ","
      << "\"frames\":" << m.frames << ","
      << "\"partition\":\"" << json_escape(m.partition) << "\","
      << "\"encode_ms\":" << m.encode_ms << ","
      << "\"dit_ms\":" << m.dit_ms << ","
      << "\"step_ms\":[";
  for (std::size_t i = 0; i < tl_last_step_ms.size(); ++i) {
    if (i > 0) oss << ",";
    oss << tl_last_step_ms[i];
  }
  oss << "],"
      << "\"decode_ms\":" << m.decode_ms << ","
      << "\"wall_ms\":" << m.wall_ms << ","
      << "\"cuda_graph_replays\":" << m.cuda_graph_replays << ","
      << "\"cache_hit\":" << (m.cache_hit ? "true" : "false") << "}";
  return oss.str();
}

RenderEngine::RenderEngine() = default;
RenderEngine::~RenderEngine() {
  join_bg_video_vae(/*rethrow=*/false);
  join_bg_audio_vae(/*rethrow=*/false);
}

std::filesystem::path RenderEngine::resolve_dit_checkpoint(const std::string& partition,
                                                           const std::string& explicit_override) const {
  if (!explicit_override.empty()) {
    std::filesystem::path p(explicit_override);
    if (!p.is_absolute()) p = opts_.models_dir / p;
    if (std::filesystem::exists(p)) return p;
    // Allow automatic fallback from legacy `-int8` filename to baked `-fp8` filename if present.
    std::string s = p.string();
    auto pos = s.find("-int8.safetensors");
    if (pos != std::string::npos) {
      std::filesystem::path fp8_alt(s.substr(0, pos) + "-fp8.safetensors");
      if (std::filesystem::exists(fp8_alt)) return fp8_alt;
    }
    throw std::runtime_error("DiT checkpoint not found: " + p.string());
  }

  std::vector<std::filesystem::path> cands;
  if (partition == "ref2va") {
    cands = {
        "dit_ref2va_fp8.safetensors",
        "diffusion_models/dit_ref2va_fp8.safetensors",
        "diffusion_models/minimax-h3-ref2va-v11-8step-fp8.safetensors",
        "minimax-h3-ref2va-v11-8step-fp8.safetensors",
        "diffusion_models/ref2va_fp8.safetensors",
        "ref2va_fp8.safetensors",
    };
  } else {
    cands = {
        "dit_fl2va_fp8.safetensors",
        "diffusion_models/dit_fl2va_fp8.safetensors",
        "diffusion_models/minimax-h3-fl2va-v11-8step-fp8.safetensors",
        "minimax-h3-fl2va-v11-8step-fp8.safetensors",
        "diffusion_models/fl2va_fp8.safetensors",
        "fl2va_fp8.safetensors",
    };
  }
  auto found = find_first_existing(opts_.models_dir, cands);
  if (found.empty()) {
    throw std::runtime_error("Could not locate DiT checkpoint for partition '" + partition + "' inside " +
                             opts_.models_dir.string());
  }
  return found;
}

std::filesystem::path RenderEngine::resolve_text_encoder_path() const {
  auto found = find_first_existing(opts_.models_dir, {
                                                         "text_encoders/qwen3vl_50l_fp8.safetensors",
                                                         "qwen3vl_50l_fp8.safetensors",
                                                         "text_encoders/qwen3vl_32b_50l_fp8.safetensors",
                                                         "text_encoder",
                                                         "text_encoders/qwen3vl",
                                                     });
  if (found.empty()) {
    throw std::runtime_error("Could not locate Qwen3-VL 50L weights inside " + opts_.models_dir.string());
  }
  return found;
}

std::filesystem::path RenderEngine::resolve_tokenizer_path() const {
  auto found = find_first_existing(opts_.models_dir, {
                                                         "text_encoders/tokenizer.json",
                                                         "tokenizer.json",
                                                         "text_encoder/tokenizer.json",
                                                         "tokenizer/tokenizer.json",
                                                     });
  if (found.empty()) {
    throw std::runtime_error("Could not locate Qwen3-VL tokenizer.json inside " + opts_.models_dir.string());
  }
  return found;
}

std::filesystem::path RenderEngine::resolve_video_vae_path() const {
  auto found = find_first_existing(opts_.models_dir, {
                                                         "vae/video_vae_fp8.safetensors",
                                                         "video_vae_fp8.safetensors",
                                                         "vae/minimax_h3_video_vae_fp8.safetensors",
                                                         "video_vae",
                                                     });
  if (found.empty()) {
    throw std::runtime_error("Could not locate Video VAE weights inside " + opts_.models_dir.string());
  }
  return found;
}

std::filesystem::path RenderEngine::resolve_audio_vae_path() const {
  auto found = find_first_existing(opts_.models_dir, {
                                                         "vae/minimax_h3_audio_vae_fp32.safetensors",
                                                         "vae/audio_vae_fp32.safetensors",
                                                         "audio_vae_fp32.safetensors",
                                                         "audio_vae.safetensors",
                                                         "audio_vae",
                                                     });
  if (found.empty()) {
    throw std::runtime_error("Could not locate Audio VAE weights inside " + opts_.models_dir.string());
  }
  return found;
}

void RenderEngine::join_bg_video_vae(bool rethrow) {
  if (bg_video_vae_thread_.joinable()) {
    bg_video_vae_thread_.join();
  }
  if (bg_video_vae_err_) {
    std::exception_ptr err = std::exchange(bg_video_vae_err_, nullptr);
    if (rethrow) std::rethrow_exception(err);
  }
}

void RenderEngine::join_bg_audio_vae(bool rethrow) {
  if (bg_audio_vae_thread_.joinable()) {
    bg_audio_vae_thread_.join();
  }
  if (bg_audio_vae_err_) {
    std::exception_ptr err = std::exchange(bg_audio_vae_err_, nullptr);
    if (rethrow) std::rethrow_exception(err);
  }
}

void RenderEngine::ensure_arena() {
  constexpr std::size_t kArenaBytes = 3ULL << 30;  // 3 GiB CUDA-graph-safe bump arena (covers VideoVAE without resize)
  if (arena_.capacity() < kArenaBytes) {
    arena_.reserve(kArenaBytes);
  }
}

void RenderEngine::ensure_text_encoder() {
  if (!text_encoder_.is_loaded()) {
    text_encoder_.load(resolve_text_encoder_path(), resolve_tokenizer_path(), stream_);
  }
}

void RenderEngine::ensure_video_vae() {
  join_bg_video_vae(/*rethrow=*/true);
  if (!video_vae_.is_loaded()) {
    video_vae_.load(resolve_video_vae_path(), stream_);
  }
}

void RenderEngine::ensure_audio_vae() {
  join_bg_audio_vae(/*rethrow=*/true);
  if (!audio_vae_.is_loaded()) {
    audio_vae_.load(resolve_audio_vae_path(), stream_);
  }
}

const ImageRGB& RenderEngine::get_image_rgb_cached(const std::string& path) {
  const std::string key = file_fingerprint(path);
  auto it = image_map_.find(key);
  if (it != image_map_.end()) {
    image_lru_.splice(image_lru_.begin(), image_lru_, it->second);
    return it->second->image;
  }
  ImageRGB img = load_image_rgb(path);
  if (image_lru_.size() >= kImageCacheCapacity) {
    image_map_.erase(image_lru_.back().key);
    image_lru_.pop_back();
  }
  image_lru_.push_front(ImageCacheEntry{key, std::move(img)});
  image_map_[key] = image_lru_.begin();
  return image_lru_.front().image;
}

void RenderEngine::init(const ServerOptions& opts) {
  std::lock_guard<std::mutex> lk(mu_);
  join_bg_video_vae(/*rethrow=*/false);
  join_bg_audio_vae(/*rethrow=*/false);
  const auto t_init0 = Clock::now();
  opts_ = opts;
  {
    std::lock_guard<std::mutex> slk(status_mu_);
    active_partition_ = opts.partition;
  }

  int dev = 0;
  H3CUDA_CUDA_CHECK(cudaGetDevice(&dev));
  device_id_ = dev;
  cudaDeviceProp prop{};
  H3CUDA_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  {
    std::lock_guard<std::mutex> slk(status_mu_);
    gpu_name_ = prop.name;
  }

  ensure_arena();

  // Resolve all checkpoint paths up front before launching parallel loader threads.
  const auto dit_ckpt = resolve_dit_checkpoint(opts_.partition, opts_.checkpoint_override);
  const auto text_weights_path = resolve_text_encoder_path();
  const auto tokenizer_path = resolve_tokenizer_path();
  const auto video_vae_path = resolve_video_vae_path();
  const auto audio_path = find_first_existing(opts_.models_dir, {
                                                                    "vae/minimax_h3_audio_vae_fp32.safetensors",
                                                                    "vae/audio_vae_fp32.safetensors",
                                                                    "audio_vae_fp32.safetensors",
                                                                    "audio_vae.safetensors",
                                                                    "audio_vae",
                                                                });

  std::cerr << "[h3cuda] Parallel priority-staged cold-boot loading (DiT=" << dit_ckpt.filename().string()
            << ", Qwen3-VL=" << text_weights_path.filename().string()
            << ", VideoVAE=" << video_vae_path.filename().string()
            << (audio_path.empty() ? "" : (", AudioVAE=" + audio_path.filename().string())) << ")...\n";

  // Critical-path loaders (DiT + Qwen3-VL): joined before /health reports ready.
  std::array<std::exception_ptr, 2> crit_errs{};
  std::array<double, 2> crit_ms{0.0, 0.0};
  std::thread t_dit([&]() {
    try {
      const auto t0 = Clock::now();
      H3CUDA_CUDA_CHECK(cudaSetDevice(dev));
      CudaStream local_stream;
      dit_.load(dit_ckpt, local_stream);
      local_stream.sync();
      crit_ms[0] = elapsed_ms(t0, Clock::now());
    } catch (...) {
      crit_errs[0] = std::current_exception();
    }
  });
  std::thread t_qwen([&]() {
    try {
      const auto t0 = Clock::now();
      H3CUDA_CUDA_CHECK(cudaSetDevice(dev));
      CudaStream local_stream;
      if (!text_encoder_.is_loaded()) {
        text_encoder_.load(text_weights_path, tokenizer_path, local_stream);
      }
      local_stream.sync();
      crit_ms[1] = elapsed_ms(t0, Clock::now());
    } catch (...) {
      crit_errs[1] = std::current_exception();
    }
  });

  // Background loaders (VideoVAE + AudioVAE): stream concurrently and join transparently in ensure_*_vae().
  bg_video_vae_err_ = nullptr;
  bg_video_vae_ms_ = 0.0;
  if (!video_vae_.is_loaded()) {
    bg_video_vae_thread_ = std::thread([this, dev, video_vae_path]() {
      try {
        const auto t0 = Clock::now();
        H3CUDA_CUDA_CHECK(cudaSetDevice(dev));
        CudaStream local_stream;
        video_vae_.load(video_vae_path, local_stream);
        local_stream.sync();
        bg_video_vae_ms_ = elapsed_ms(t0, Clock::now());
      } catch (...) {
        bg_video_vae_err_ = std::current_exception();
      }
    });
  }

  bg_audio_vae_err_ = nullptr;
  bg_audio_vae_ms_ = 0.0;
  if (!audio_path.empty() && !audio_vae_.is_loaded()) {
    bg_audio_vae_thread_ = std::thread([this, dev, audio_path]() {
      try {
        const auto t0 = Clock::now();
        H3CUDA_CUDA_CHECK(cudaSetDevice(dev));
        CudaStream local_stream;
        audio_vae_.load(audio_path, local_stream);
        local_stream.sync();
        bg_audio_vae_ms_ = elapsed_ms(t0, Clock::now());
      } catch (...) {
        bg_audio_vae_err_ = std::current_exception();
      }
    });
  }

  t_dit.join();
  t_qwen.join();
  if (crit_errs[0] || crit_errs[1]) {
    join_bg_video_vae(/*rethrow=*/false);
    join_bg_audio_vae(/*rethrow=*/false);
    if (crit_errs[0]) std::rethrow_exception(crit_errs[0]);
    std::rethrow_exception(crit_errs[1]);
  }

  stream_.sync();
  const double total_ms = elapsed_ms(t_init0, Clock::now());
  std::ostringstream ready_ss;
  ready_ss << std::fixed << std::setprecision(2) << "[h3cuda] Engine ready on " << gpu_name_
           << " (partition=" << active_partition_ << ") in " << (total_ms / 1000.0) << " s"
           << std::setprecision(1) << " [dit=" << crit_ms[0] << "ms, qwen3vl=" << crit_ms[1]
           << "ms; video_vae=" << (video_vae_.is_loaded() ? "ready" : "async")
           << ", audio_vae=" << (audio_vae_.is_loaded() ? "ready" : (audio_path.empty() ? "none" : "async")) << "]\n";
  std::cerr << ready_ss.str();
}

void RenderEngine::free_standby_vram() {
  std::lock_guard<std::mutex> lk(mu_);
  join_bg_video_vae(/*rethrow=*/false);
  join_bg_audio_vae(/*rethrow=*/false);
  stream_.sync();
  if (audio_stream_) audio_stream_->sync();
  prompt_lru_.clear();
  prompt_map_.clear();
  image_lru_.clear();
  image_map_.clear();
  text_encoder_.free_vram();
  video_vae_.free_vram();
  audio_vae_.free_vram();
  audio_arena_.reserve(0);
  audio_blas_.reset();
  audio_stream_.reset();
  arena_.reserve(0);
}

std::string RenderEngine::active_partition() const {
  std::lock_guard<std::mutex> slk(status_mu_);
  return active_partition_;
}

std::string RenderEngine::health_json() const {
  std::size_t free_b = 0, total_b = 0;
  (void)cudaMemGetInfo(&free_b, &total_b);
  std::string part, gpu;
  {
    std::lock_guard<std::mutex> slk(status_mu_);
    part = active_partition_;
    gpu = gpu_name_;
  }
  std::ostringstream oss;
  oss << "{"
      << "\"ok\":true,"
      << "\"engine\":\"h3cuda\","
      << "\"partition\":\"" << json_escape(part) << "\","
      << "\"gpu\":\"" << json_escape(gpu) << "\","
      << "\"vram_free_mb\":" << (free_b >> 20) << ","
      << "\"vram_total_mb\":" << (total_b >> 20) << "}";
  return oss.str();
}

RenderMetrics RenderEngine::render(const RenderJob& job) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto t_wall0 = Clock::now();
  tl_last_step_ms.clear();

  if (job.out.empty()) {
    throw std::runtime_error("Render request missing required 'out' path");
  }

  // 1. Parse per-request option overrides ("key=value").
  RenderRequest req;
  req.prompt = job.prompt;
  req.width = job.width;
  req.height = job.height;
  req.frames = job.frames;
  req.seed = job.seed;
  req.step_skips = opts_.step_skips;
  req.video_shift = opts_.video_shift;
  req.audio_shift = opts_.audio_shift;
  req.custom_knots = opts_.custom_knots;
  req.attn_mode = opts_.attn_mode;
  req.spark_warmup = opts_.spark_warmup;
  req.skip_softmax_tau = opts_.skip_softmax_tau;
  req.attn_cache_skips = opts_.attn_cache_skips;
  req.spark_cfg.topk_ratio = opts_.spark_topk;
  req.spark_cfg.reuse_mask = opts_.spark_reuse_mask;
  req.use_cuda_graph = opts_.use_cuda_graph;

  std::string ckpt_override;
  for (const std::string& opt : job.options) {
    auto eq = opt.find('=');
    if (eq == std::string::npos) continue;
    std::string k = to_lower_copy(opt.substr(0, eq));
    std::string v = opt.substr(eq + 1);
    std::string vl = to_lower_copy(v);

    if (k == "checkpoint") {
      ckpt_override = v;
    } else if (k == "attention") {
      req.attn_mode = (vl == "dense") ? AttnMode::Dense : AttnMode::Spark;
    } else if (k == "spark") {
      req.attn_mode = (vl == "off" || vl == "false" || vl == "0") ? AttnMode::Dense : AttnMode::Spark;
    } else if (k == "spark-topk") {
      req.spark_cfg.topk_ratio = std::stof(v);
    } else if (k == "spark-warmup") {
      req.spark_warmup = std::stof(v);
    } else if (k == "reblock-reuse-all" || k == "spark-reuse-mask") {
      req.spark_cfg.reuse_mask = (vl == "on" || vl == "true" || vl == "1");
    } else if (k == "skip-softmax") {
      req.skip_softmax_tau = std::max(0.0f, std::stof(v));
    } else if (k == "attn-cache-skips") {
      req.attn_cache_skips = std::clamp(std::stoi(v), 0, 2);
    } else if (k == "step-cache") {
      if (vl == "off" || vl == "none") req.step_skips = 0;
    } else if (k == "step-skips" || k == "taylor-skips") {
      req.step_skips = std::clamp(std::stoi(v), 0, 3);
    } else if (k == "steps") {
      req.steps = std::max(1, std::stoi(v));
    } else if (k == "knots") {
      req.custom_knots = parse_csv_floats(v);
    } else if (k == "shift") {
      auto slash = v.find('/');
      if (slash != std::string::npos) {
        req.video_shift = std::stof(v.substr(0, slash));
        req.audio_shift = std::stof(v.substr(slash + 1));
      } else {
        req.video_shift = std::stof(v);
      }
    } else if (k == "cuda-graph") {
      req.use_cuda_graph = !(vl == "off" || vl == "false" || vl == "0");
    }
  }

  // 2. Partition refs into images vs audio and resolve TaskMode + AudioMode.
  std::vector<std::string> ref_image_paths;
  std::vector<std::string> ref_audio_paths;
  for (const auto& r : job.refs) {
    if (r.empty()) continue;
    if (is_audio_extension(r)) {
      ref_audio_paths.push_back(r);
    } else {
      ref_image_paths.push_back(r);
    }
  }

  std::string audio_str = to_lower_copy(job.audio);
  std::string driving_audio_path;
  if (audio_str == "none" || audio_str.empty()) {
    req.audio_mode = AudioMode::None;
  } else if (audio_str == "generate" || audio_str == "gen" || audio_str == "on" || audio_str == "true") {
    req.audio_mode = AudioMode::Generate;
  } else if (audio_str == "forced" || audio_str == "lock" || audio_str == "lock_source" || audio_str == "driving") {
    req.audio_mode = AudioMode::LockSource;
    if (!ref_audio_paths.empty()) {
      driving_audio_path = ref_audio_paths.front();
    }
  } else if (std::filesystem::exists(job.audio)) {
    req.audio_mode = AudioMode::LockSource;
    driving_audio_path = job.audio;
  } else {
    req.audio_mode = AudioMode::None;
  }

  std::string mode_hint = to_lower_copy(job.mode_hint);
  std::string target_partition = "fl2va";
  if (mode_hint == "presenter" || mode_hint == "ref2va" || !ref_image_paths.empty() || !ref_audio_paths.empty() ||
      req.audio_mode == AudioMode::LockSource || to_lower_copy(ckpt_override).find("ref2va") != std::string::npos) {
    req.mode = TaskMode::Ref2VA;
    target_partition = "ref2va";
  } else if (mode_hint == "fl2va" || !job.first_frame.empty() || !job.last_frame.empty()) {
    req.mode = TaskMode::FL2VA;
    target_partition = "fl2va";
  } else {
    req.mode = TaskMode::T2VA;
    target_partition = "fl2va";
  }

  // 3. Auto hot-swap DiT partition (`fl2va <-> ref2va` in <1ms on >=80 GB GPUs).
  ensure_arena();
  auto target_ckpt = resolve_dit_checkpoint(target_partition, ckpt_override);
  if (!dit_.is_loaded() || dit_.active_checkpoint() != target_ckpt) {
    dit_.load(target_ckpt, stream_);
  }
  {
    std::lock_guard<std::mutex> slk(status_mu_);
    active_partition_ = target_partition;
  }

  // 4. Conditioning encode phase (Qwen3-VL prompt cache + Video/Audio VAE encoders).
  const auto t_enc0 = Clock::now();
  const std::string mode_str =
      (req.mode == TaskMode::Ref2VA) ? "ref2va" : (req.mode == TaskMode::FL2VA ? "fl2va" : "t2va");

  std::vector<std::string> qwen_img_paths;
  if (req.mode == TaskMode::FL2VA) {
    if (!job.first_frame.empty()) qwen_img_paths.push_back(job.first_frame);
    if (!job.last_frame.empty()) qwen_img_paths.push_back(job.last_frame);
  } else if (req.mode == TaskMode::Ref2VA) {
    qwen_img_paths = ref_image_paths;
  }

  // Standalone ref audios (not the locked driving audio).
  int num_standalone_ref_audios = 0;
  if (req.mode == TaskMode::Ref2VA) {
    for (const auto& ap : ref_audio_paths) {
      if (req.audio_mode == AudioMode::LockSource && ap == driving_audio_path) continue;
      ++num_standalone_ref_audios;
    }
  }

  // Build prompt cache key: (prompt, mode, ref images w/ fingerprint, standalone ref audios)
  std::ostringstream key_ss;
  key_ss << mode_str << "\x1f" << job.prompt << "\x1f" << num_standalone_ref_audios;
  for (const auto& p : qwen_img_paths) {
    key_ss << "\x1f" << file_fingerprint(p);
  }
  const std::string cache_key = key_ss.str();

  bool cache_hit = false;
  TextEncodeResult text_res;
  auto cache_it = prompt_map_.find(cache_key);
  if (cache_it != prompt_map_.end()) {
    cache_hit = true;
    prompt_lru_.splice(prompt_lru_.begin(), prompt_lru_, cache_it->second);
    text_res = cache_it->second->result;
  } else {
    ensure_text_encoder();
    std::vector<RefImageRGB> qwen_imgs;
    qwen_imgs.reserve(qwen_img_paths.size());
    for (const auto& p : qwen_img_paths) {
      const auto& img = get_image_rgb_cached(p);
      qwen_imgs.push_back(RefImageRGB{img.rgb, img.width, img.height});
    }
    text_res = text_encoder_.encode(job.prompt, mode_str, qwen_imgs, num_standalone_ref_audios, blas_, arena_, stream_);

    if (prompt_lru_.size() >= kPromptCacheCapacity) {
      auto& back = prompt_lru_.back();
      prompt_map_.erase(back.key);
      prompt_lru_.pop_back();
    }
    prompt_lru_.push_front(PromptCacheEntry{cache_key, text_res});
    prompt_map_[cache_key] = prompt_lru_.begin();
  }

  req.text_hidden = std::move(text_res.hidden_states);
  req.text_tags = std::move(text_res.token_tags);
  req.text_len = text_res.seq_len;

  // Encode visual conditioning via Video VAE (with Pillow-identical LANCZOS-3 resize).
  if (req.mode == TaskMode::FL2VA) {
    ensure_video_vae();
    if (!job.first_frame.empty()) {
      const auto& img = get_image_rgb_cached(job.first_frame);
      auto resized = resize_lanczos_rgb(img.rgb.data(), img.width, img.height, req.width, req.height);
      auto lat = video_vae_.encode_image(resized.data(), req.height, req.width, req.seed, blas_, arena_, stream_);
      req.visual_conds.push_back(RenderRequest::VisualCond{std::move(lat), 1, req.height / 16, req.width / 16, 0});
    }
    if (!job.last_frame.empty()) {
      const auto& img = get_image_rgb_cached(job.last_frame);
      auto resized = resize_lanczos_rgb(img.rgb.data(), img.width, img.height, req.width, req.height);
      auto lat = video_vae_.encode_image(resized.data(), req.height, req.width, req.seed + 1, blas_, arena_, stream_);
      req.visual_conds.push_back(RenderRequest::VisualCond{std::move(lat), 1, req.height / 16, req.width / 16, -1});
    }
  } else if (req.mode == TaskMode::Ref2VA && !ref_image_paths.empty()) {
    ensure_video_vae();
    int idx = 0;
    for (const auto& rp : ref_image_paths) {
      const auto& img = get_image_rgb_cached(rp);
      auto [rw, rh] = fit_ref_dimensions_32(img.width, img.height, req.width, req.height);
      auto resized = resize_lanczos_rgb(img.rgb.data(), img.width, img.height, rw, rh);
      auto lat = video_vae_.encode_image(resized.data(), rh, rw, req.seed + idx, blas_, arena_, stream_);
      req.visual_conds.push_back(RenderRequest::VisualCond{std::move(lat), 1, rh / 16, rw / 16, 0});
      ++idx;
    }
  }

  // Encode driving audio via Audio VAE when LockSource is active, or standalone reference audio(s)
  // for voice-cloning Ref2VA when audio_mode != LockSource.
  AudioStereo32k driving_audio;
  if (req.audio_mode == AudioMode::LockSource) {
    if (driving_audio_path.empty()) {
      throw std::runtime_error("Audio mode 'forced'/'lock' requires a driving audio file in refs or audio field");
    }
    ensure_audio_vae();
    const double max_sec = double(req.frames) / 24.0 + 0.5;
    driving_audio = load_audio_stereo_32k(driving_audio_path, max_sec);
    int out_t_enc = 0;
    req.locked_audio_latents =
        audio_vae_.encode_stereo(driving_audio.pcm, driving_audio.num_samples, out_t_enc, blas_, arena_, stream_);
    req.locked_audio_t = out_t_enc;
  } else if (req.mode == TaskMode::Ref2VA && num_standalone_ref_audios > 0) {
    ensure_audio_vae();
    for (const auto& ap : ref_audio_paths) {
      AudioStereo32k ref_aud = load_audio_stereo_32k(ap, /*max_sec=*/15.0);
      int out_t_enc = 0;
      auto lat = audio_vae_.encode_stereo(ref_aud.pcm, ref_aud.num_samples, out_t_enc, blas_, arena_, stream_);
      req.audio_conds.push_back(RenderRequest::AudioCond{std::move(lat), out_t_enc});
    }
  }
  const auto t_enc1 = Clock::now();

  // 5. Run 33B MiniMax-H3 DiT 8-step Euler flow-matching sampler (keep video latents GPU-resident into VideoVAE)!
  req.copy_video_latents_to_host = false;
  SampleResult sample_res = dit_.sample(req, blas_, arena_, stream_);
  tl_last_step_ms = sample_res.step_ms;

  // 6. Decode Audio (overlapped with Video VAE Chunk 0 on AudioMode::Generate) + Stream Video VAE -> AsyncMp4Writer!
  const auto t_dec0 = Clock::now();
  ensure_video_vae();

  std::filesystem::path temp_wav;
  bool delete_temp_wav = false;
  const uint64_t seq = job_seq_.fetch_add(1, std::memory_order_relaxed);
  std::thread audio_thread;
  std::exception_ptr audio_err;
  struct AudioThreadGuard {
    std::thread& t;
    ~AudioThreadGuard() {
      if (t.joinable()) t.join();
    }
  } audio_guard{audio_thread};

  if (req.audio_mode == AudioMode::Generate) {
    ensure_audio_vae();
    temp_wav = std::filesystem::temp_directory_path() /
               ("h3cuda_gen_" + std::to_string(::getpid()) + "_" + std::to_string(seq) + ".wav");
    delete_temp_wav = true;

    const std::size_t out_samples = static_cast<std::size_t>(std::max(1, sample_res.audio_t)) * AudioVAE::kHopLength;
    const std::size_t max_act_elems = std::max<std::size_t>(static_cast<std::size_t>(sample_res.audio_t) * 2048,
                                                            out_samples * 8);
    const std::size_t audio_arena_need = (8ULL * max_act_elems + (24ULL << 20)) * sizeof(float) + 16ULL * 256ULL;

    bool can_overlap = false;
    if (sample_res.audio_t > 0) {
      std::size_t free_b = 0, total_b = 0;
      const std::size_t extra_need = (audio_blas_ ? 0ULL : (24ULL << 20)) +
                                     (audio_arena_.capacity() < audio_arena_need ? audio_arena_need : 0ULL);
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > extra_need + (256ULL << 20)) {
        if (!audio_stream_) audio_stream_ = std::make_unique<CudaStream>();
        if (!audio_blas_) audio_blas_ = std::make_unique<BlasEngine>(16ULL << 20);
        if (audio_arena_.capacity() < audio_arena_need) audio_arena_.reserve(audio_arena_need);
        can_overlap = true;
      }
    }

    if (can_overlap) {
      // Launch AudioVAE decode + WAV write concurrently with VideoVAE Chunk 0 (~0.35s completely hidden in ~1.0s)!
      audio_thread = std::thread([this, &sample_res, temp_wav, &audio_err]() {
        try {
          H3CUDA_CUDA_CHECK(cudaSetDevice(device_id_));
          auto decoded_pcm = audio_vae_.decode_stereo(sample_res.audio_latents, sample_res.audio_t, *audio_blas_,
                                                      audio_arena_, *audio_stream_);
          const int num_samples = static_cast<int>(decoded_pcm.size() / 2);
          write_wav_stereo_32k_f32(temp_wav, decoded_pcm.data(), num_samples);
        } catch (...) {
          audio_err = std::current_exception();
        }
      });
    } else {
      auto decoded_pcm =
          audio_vae_.decode_stereo(sample_res.audio_latents, sample_res.audio_t, blas_, arena_, stream_);
      const int num_samples = static_cast<int>(decoded_pcm.size() / 2);
      write_wav_stereo_32k_f32(temp_wav, decoded_pcm.data(), num_samples);
    }
  } else if (req.audio_mode == AudioMode::LockSource && driving_audio.num_samples > 0) {
    const int target_samples =
        std::min(driving_audio.num_samples, static_cast<int>(std::llround(double(req.frames) / 24.0 * 32000.0)));
    temp_wav = std::filesystem::temp_directory_path() /
               ("h3cuda_drv_" + std::to_string(::getpid()) + "_" + std::to_string(seq) + ".wav");
    std::vector<float> trimmed(static_cast<std::size_t>(target_samples) * 2);
    std::memcpy(trimmed.data(), driving_audio.pcm.data(), target_samples * sizeof(float));
    std::memcpy(trimmed.data() + target_samples, driving_audio.pcm.data() + driving_audio.num_samples,
                target_samples * sizeof(float));
    write_wav_stereo_32k_f32(temp_wav, trimmed.data(), target_samples);
    delete_temp_wav = true;
  }

  const bool direct_yuv420p = (job.pix_fmt == "yuv420p") && ((req.width & 1) == 0) && ((req.height & 1) == 0);
  AsyncMp4Writer writer;
  bool writer_started = false;
  auto start_writer_once = [&]() {
    if (writer_started) return;
    if (audio_thread.joinable()) audio_thread.join();
    if (audio_err) std::rethrow_exception(audio_err);
    writer.start(job.out, req.width, req.height, /*fps=*/24, job.crf, job.pix_fmt, temp_wav, delete_temp_wav,
                 direct_yuv420p ? "yuv420p" : "rgb24");
    writer_started = true;
  };
  if (!audio_thread.joinable()) {
    start_writer_once();
  }
  try {
    video_vae_.decode_video_device(sample_res.d_video_latents, sample_res.latent_t, req.height, req.width, req.frames,
                                   blas_, arena_, stream_,
                                   [&](const uint8_t* frame_bytes, int num_frames, int /*h*/, int /*w*/) {
                                     start_writer_once();
                                     writer.push_frames(frame_bytes, num_frames);
                                   },
                                   direct_yuv420p);
    start_writer_once();
    writer.finish();
  } catch (...) {
    if (audio_thread.joinable()) audio_thread.join();
    if (!writer_started && delete_temp_wav && !temp_wav.empty()) {
      std::error_code ec;
      std::filesystem::remove(temp_wav, ec);
    }
    throw;
  }
  const auto t_dec1 = Clock::now();

  RenderMetrics m;
  m.ok = true;
  m.out = job.out;
  m.width = req.width;
  m.height = req.height;
  m.frames = req.frames;
  m.partition = active_partition_;
  m.encode_ms = elapsed_ms(t_enc0, t_enc1);
  m.dit_ms = sample_res.dit_ms;
  m.decode_ms = elapsed_ms(t_dec0, t_dec1);
  m.wall_ms = elapsed_ms(t_wall0, t_dec1);
  m.cuda_graph_replays = sample_res.cuda_graph_replays;
  m.cache_hit = cache_hit;
  return m;
}

HttpServer::HttpServer(RenderEngine& engine, std::string listen_addr)
    : engine_(engine), listen_addr_(std::move(listen_addr)) {}

HttpServer::~HttpServer() {
  stop();
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

void HttpServer::stop() noexcept {
  stop_.store(true, std::memory_order_relaxed);
}

std::string HttpServer::handle_render_json(const std::string& body, int& status_code) {
  try {
    JsonParser parser(body);
    JsonValue root = parser.parse();
    if (!root.is_object()) {
      status_code = 400;
      return "{\"ok\":false,\"error\":\"JSON body must be an object\"}";
    }
    const auto& obj = root.as_object();

    RenderJob job;
    auto get_str = [&](const char* key, std::string& dst) {
      auto it = obj.find(key);
      if (it != obj.end() && it->second.is_string()) dst = it->second.as_string();
    };
    auto get_int = [&](const char* key, int& dst) {
      auto it = obj.find(key);
      if (it != obj.end() && it->second.is_number()) dst = it->second.as_int();
    };

    get_str("prompt", job.prompt);
    get_str("out", job.out);
    get_str("mode", job.mode_hint);
    get_str("audio", job.audio);
    get_str("pix_fmt", job.pix_fmt);
    get_str("first_frame", job.first_frame);
    get_str("last_frame", job.last_frame);
    get_int("frames", job.frames);
    get_int("seed", job.seed);
    get_int("crf", job.crf);
    get_int("width", job.width);
    get_int("height", job.height);

    if (auto it = obj.find("size"); it != obj.end() && it->second.is_string()) {
      int w = 0, h = 0;
      if (!parse_size_wh(it->second.as_string(), w, h)) {
        status_code = 400;
        return "{\"ok\":false,\"error\":\"Invalid size format; expected WxH\"}";
      }
      job.width = w;
      job.height = h;
    }

    if (auto it = obj.find("refs"); it != obj.end() && it->second.is_array()) {
      for (const auto& item : it->second.as_array()) {
        if (item.is_string()) job.refs.push_back(item.as_string());
      }
    }
    if (auto it = obj.find("options"); it != obj.end() && it->second.is_array()) {
      for (const auto& item : it->second.as_array()) {
        if (item.is_string()) job.options.push_back(item.as_string());
      }
    }

    RenderMetrics m = engine_.render(job);
    status_code = 200;
    return render_metrics_to_json(m);
  } catch (const std::exception& ex) {
    status_code = 500;
    return std::string("{\"ok\":false,\"error\":\"") + json_escape(ex.what()) + "\"}";
  }
}

void HttpServer::handle_client(int client_fd) {
  // Set socket receive timeout so stalled clients never wedge the server.
  timeval tv{};
  tv.tv_sec = 30;
  tv.tv_usec = 0;
  ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  std::string raw;
  char buf[8192];
  std::size_t header_end = std::string::npos;

  while (header_end == std::string::npos) {
    ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      ::close(client_fd);
      return;
    }
    raw.append(buf, static_cast<std::size_t>(n));
    header_end = raw.find("\r\n\r\n");
    if (raw.size() > (1U << 20)) {
      send_http_json(client_fd, 400, "{\"ok\":false,\"error\":\"HTTP headers too large\"}");
      ::close(client_fd);
      return;
    }
  }

  std::string header_block = raw.substr(0, header_end);
  std::string body = raw.substr(header_end + 4);

  // Parse request line
  std::size_t line_end = header_block.find("\r\n");
  std::string req_line = (line_end == std::string::npos) ? header_block : header_block.substr(0, line_end);
  std::istringstream rl_ss(req_line);
  std::string method, target, http_ver;
  rl_ss >> method >> target >> http_ver;

  // Strip query string if any
  auto qpos = target.find('?');
  if (qpos != std::string::npos) target.resize(qpos);

  std::size_t content_length = 0;
  bool chunked = false;
  if (line_end != std::string::npos) {
    std::istringstream hss(header_block.substr(line_end + 2));
    std::string hline;
    while (std::getline(hss, hline)) {
      if (!hline.empty() && hline.back() == '\r') hline.pop_back();
      auto colon = hline.find(':');
      if (colon == std::string::npos) continue;
      std::string hk = to_lower_copy(hline.substr(0, colon));
      std::string hv = hline.substr(colon + 1);
      auto first_ns = hv.find_first_not_of(" \t");
      if (first_ns != std::string::npos) hv = hv.substr(first_ns);
      if (hk == "content-length") {
        content_length = std::stoull(hv);
      } else if (hk == "transfer-encoding" && to_lower_copy(hv).find("chunked") != std::string::npos) {
        chunked = true;
      }
    }
  }

  if (chunked) {
    while (body.find("0\r\n\r\n") == std::string::npos) {
      ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      body.append(buf, static_cast<std::size_t>(n));
    }
    body = decode_chunked_body(body);
  } else if (content_length > 0) {
    while (body.size() < content_length) {
      ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      body.append(buf, static_cast<std::size_t>(n));
    }
    if (body.size() > content_length) body.resize(content_length);
  }

  if (method == "GET" && target == "/health") {
    send_http_json(client_fd, 200, engine_.health_json());
  } else if (method == "POST" && target == "/free") {
    try {
      engine_.free_standby_vram();
      send_http_json(client_fd, 200, "{\"ok\":true}");
    } catch (const std::exception& ex) {
      send_http_json(client_fd, 500, std::string("{\"ok\":false,\"error\":\"") + json_escape(ex.what()) + "\"}");
    }
  } else if (method == "POST" && target == "/render") {
    int code = 200;
    std::string resp = handle_render_json(body, code);
    send_http_json(client_fd, code, resp);
  } else {
    send_http_json(client_fd, 404, "{\"ok\":false,\"error\":\"Not found\"}");
  }

  ::close(client_fd);
}

void HttpServer::serve_forever() {
  std::string host = "127.0.0.1";
  std::string port_str = "8765";
  auto colon = listen_addr_.rfind(':');
  if (colon != std::string::npos) {
    host = listen_addr_.substr(0, colon);
    port_str = listen_addr_.substr(colon + 1);
  } else {
    port_str = listen_addr_;
  }
  if (host == "localhost") host = "127.0.0.1";

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;

  addrinfo* res = nullptr;
  int gai = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), port_str.c_str(), &hints, &res);
  if (gai != 0 || !res) {
    throw std::runtime_error("Failed to resolve listen address " + listen_addr_ + ": " + ::gai_strerror(gai));
  }

  listen_fd_ = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (listen_fd_ < 0) {
    ::freeaddrinfo(res);
    throw std::runtime_error("socket() failed: " + std::string(std::strerror(errno)));
  }

  int opt = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  if (::bind(listen_fd_, res->ai_addr, res->ai_addrlen) != 0) {
    int err = errno;
    ::freeaddrinfo(res);
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("bind(" + listen_addr_ + ") failed: " + std::string(std::strerror(err)));
  }
  ::freeaddrinfo(res);

  if (::listen(listen_fd_, 64) != 0) {
    int err = errno;
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("listen() failed: " + std::string(std::strerror(err)));
  }

  ::signal(SIGPIPE, SIG_IGN);
  g_signal_stop_flag = &stop_;
  ::signal(SIGINT, handle_shutdown_signal);
  ::signal(SIGTERM, handle_shutdown_signal);

  std::cerr << "[h3cuda] HTTP server listening on http://" << listen_addr_ << "\n";

  while (!stop_.load(std::memory_order_relaxed)) {
    pollfd pfd{};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 200);
    if (pr <= 0) continue;
    if (!(pfd.revents & POLLIN)) continue;

    sockaddr_in cli_addr{};
    socklen_t cli_len = sizeof(cli_addr);
    int client_fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
    if (client_fd < 0) continue;

    active_clients_.fetch_add(1, std::memory_order_relaxed);
    std::thread([this, client_fd]() {
      handle_client(client_fd);
      active_clients_.fetch_sub(1, std::memory_order_relaxed);
    }).detach();
  }

  while (active_clients_.load(std::memory_order_relaxed) > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  g_signal_stop_flag = nullptr;
  std::cerr << "[h3cuda] HTTP server stopped cleanly.\n";
}

}  // namespace h3cuda
