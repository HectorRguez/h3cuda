#include "core/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace h3cuda {
namespace {

// ---------------------------------------------------------------------------
// Minimal zero-dependency recursive-descent JSON parser
// ---------------------------------------------------------------------------
struct JsonValue {
  using Object = std::vector<std::pair<std::string, JsonValue>>;
  using Array = std::vector<JsonValue>;

  std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, Array, Object> data = nullptr;

  bool is_object() const noexcept { return std::holds_alternative<Object>(data); }
  bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
  bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }

  const Object& as_object() const {
    if (!is_object()) throw std::runtime_error("JSON: expected object");
    return std::get<Object>(data);
  }
  const Array& as_array() const {
    if (!is_array()) throw std::runtime_error("JSON: expected array");
    return std::get<Array>(data);
  }
  const std::string& as_string() const {
    if (!is_string()) throw std::runtime_error("JSON: expected string");
    return std::get<std::string>(data);
  }
  int64_t as_i64() const {
    if (std::holds_alternative<int64_t>(data)) return std::get<int64_t>(data);
    if (std::holds_alternative<uint64_t>(data)) return static_cast<int64_t>(std::get<uint64_t>(data));
    throw std::runtime_error("JSON: expected integer");
  }
  uint64_t as_u64() const {
    if (std::holds_alternative<uint64_t>(data)) return std::get<uint64_t>(data);
    if (std::holds_alternative<int64_t>(data)) {
      int64_t v = std::get<int64_t>(data);
      if (v < 0) throw std::runtime_error("JSON: expected non-negative integer");
      return static_cast<uint64_t>(v);
    }
    throw std::runtime_error("JSON: expected unsigned integer");
  }

  const JsonValue* find(std::string_view key) const noexcept {
    if (!is_object()) return nullptr;
    for (const auto& [k, v] : std::get<Object>(data)) {
      if (k == key) return &v;
    }
    return nullptr;
  }
};

class JsonParser {
 public:
  explicit JsonParser(std::string_view src) : src_(src) {}

  JsonValue parse() {
    skip_ws();
    JsonValue val = parse_value();
    skip_ws();
    if (pos_ != src_.size()) {
      fail("trailing characters after JSON root");
    }
    return val;
  }

 private:
  [[noreturn]] void fail(const std::string& msg) const {
    throw std::runtime_error("JSON parse error at byte " + std::to_string(pos_) + ": " + msg);
  }

  void skip_ws() noexcept {
    while (pos_ < src_.size()) {
      unsigned char c = static_cast<unsigned char>(src_[pos_]);
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= src_.size()) fail("unexpected end of input");
    return src_[pos_];
  }

  char get() {
    if (pos_ >= src_.size()) fail("unexpected end of input");
    return src_[pos_++];
  }

  void expect(char ch) {
    char c = get();
    if (c != ch) {
      fail(std::string("expected '") + ch + "', got '" + c + "'");
    }
  }

  JsonValue parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') {
      JsonValue v;
      v.data = parse_string();
      return v;
    }
    if (c == 't') {
      consume_literal("true");
      JsonValue v;
      v.data = true;
      return v;
    }
    if (c == 'f') {
      consume_literal("false");
      JsonValue v;
      v.data = false;
      return v;
    }
    if (c == 'n') {
      consume_literal("null");
      return JsonValue{};
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number();
    }
    fail(std::string("unexpected token '") + c + "'");
  }

  void consume_literal(std::string_view lit) {
    if (src_.substr(pos_, lit.size()) != lit) {
      fail("expected literal '" + std::string(lit) + "'");
    }
    pos_ += lit.size();
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > src_.size()) fail("incomplete \\uXXXX escape");
    uint32_t code = 0;
    for (int i = 0; i < 4; ++i) {
      char c = src_[pos_++];
      code <<= 4;
      if (c >= '0' && c <= '9') {
        code |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        code |= static_cast<uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        code |= static_cast<uint32_t>(c - 'A' + 10);
      } else {
        fail("invalid hex digit in \\uXXXX escape");
      }
    }
    return code;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (true) {
      if (pos_ >= src_.size()) fail("unterminated string");
      char c = src_[pos_++];
      if (c == '"') break;
      if (c == '\\') {
        char e = get();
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
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                pos_ += 2;
                uint32_t low = parse_hex4();
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                  cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                }
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: fail("invalid escape sequence");
        }
      } else {
        out.push_back(c);
      }
    }
    return out;
  }

  JsonValue parse_number() {
    std::size_t start = pos_;
    bool neg = false;
    if (src_[pos_] == '-') {
      neg = true;
      ++pos_;
    }
    if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
      fail("invalid number");
    }
    while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
      ++pos_;
    }
    bool is_float = false;
    if (pos_ < src_.size() && src_[pos_] == '.') {
      is_float = true;
      ++pos_;
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
        ++pos_;
      }
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
        ++pos_;
      }
    }
    std::string tok(src_.substr(start, pos_ - start));
    JsonValue v;
    if (is_float) {
      v.data = std::stod(tok);
    } else if (neg) {
      v.data = static_cast<int64_t>(std::stoll(tok));
    } else {
      v.data = static_cast<uint64_t>(std::stoull(tok));
    }
    return v;
  }

  JsonValue parse_array() {
    expect('[');
    JsonValue::Array arr;
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      JsonValue v;
      v.data = std::move(arr);
      return v;
    }
    while (true) {
      arr.push_back(parse_value());
      skip_ws();
      char c = get();
      if (c == ']') break;
      if (c != ',') fail("expected ',' or ']' in array");
    }
    JsonValue v;
    v.data = std::move(arr);
    return v;
  }

  JsonValue parse_object() {
    expect('{');
    JsonValue::Object obj;
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      JsonValue v;
      v.data = std::move(obj);
      return v;
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      expect(':');
      JsonValue val = parse_value();
      obj.emplace_back(std::move(key), std::move(val));
      skip_ws();
      char c = get();
      if (c == '}') break;
      if (c != ',') fail("expected ',' or '}' in object");
    }
    JsonValue v;
    v.data = std::move(obj);
    return v;
  }

  std::string_view src_;
  std::size_t pos_ = 0;
};

void json_escape_into(std::string& out, std::string_view s) {
  out.push_back('"');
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
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
}

const char* dtype_to_safetensors_str(DType dt) {
  switch (dt) {
    case DType::FP32: return "F32";
    case DType::BF16: return "BF16";
    case DType::FP16: return "F16";
    case DType::FP8_E4M3: return "F8_E4M3";
    case DType::INT32: return "I32";
    case DType::UINT8: return "U8";
  }
  throw std::runtime_error("Unsupported DType for safetensors serialization");
}

// Returns false if dtype is a valid safetensors dtype outside h3cuda::DType (e.g. I64/BOOL),
// which can safely be skipped when scanning official HF checkpoints.
bool try_parse_dtype(std::string_view s, DType& out) {
  if (s == "F32") {
    out = DType::FP32;
    return true;
  }
  if (s == "BF16") {
    out = DType::BF16;
    return true;
  }
  if (s == "F16") {
    out = DType::FP16;
    return true;
  }
  if (s == "F8_E4M3") {
    out = DType::FP8_E4M3;
    return true;
  }
  if (s == "I32") {
    out = DType::INT32;
    return true;
  }
  if (s == "U8") {
    out = DType::UINT8;
    return true;
  }
  if (s == "I64" || s == "F64" || s == "I16" || s == "I8" || s == "U16" || s == "U32" || s == "U64" || s == "BOOL" ||
      s == "F8_E5M2") {
    return false;
  }
  throw std::runtime_error("Unknown safetensors dtype: " + std::string(s));
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
  uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign << 31;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    u = (sign << 31) | 0x7F800000u | (mant << 13);
  } else {
    u = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline float fp8_e4m3_bits_to_f32(uint8_t b) noexcept {
  uint32_t sign = (static_cast<uint32_t>(b) >> 7) & 1u;
  uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
  if (exp == 15u && mant == 7u) {
    uint32_t u = (sign << 31) | 0x7FC00000u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
  }
  if (exp == 0u) {
    if (mant == 0u) {
      uint32_t u = sign << 31;
      float f = 0.0f;
      std::memcpy(&f, &u, sizeof(float));
      return f;
    }
    float v = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  uint32_t u = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("Failed to open file: " + path.string());
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
  return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

std::vector<std::filesystem::path> parse_index_shards(const std::filesystem::path& index_path) {
  std::string text = read_text_file(index_path);
  JsonValue root = JsonParser(text).parse();
  const JsonValue* wm = root.find("weight_map");
  if (!wm || !wm->is_object()) {
    throw std::runtime_error("Invalid safetensors index.json (missing weight_map): " + index_path.string());
  }
  std::set<std::string> unique_files;
  for (const auto& [tensor_name, file_val] : wm->as_object()) {
    (void)tensor_name;
    unique_files.insert(file_val.as_string());
  }
  std::vector<std::filesystem::path> shards;
  shards.reserve(unique_files.size());
  const auto parent = index_path.parent_path();
  for (const auto& rel : unique_files) {
    shards.push_back(parent / rel);
  }
  return shards;
}

void write_all_fd(int fd, const void* data, std::size_t nbytes, const std::filesystem::path& path) {
  constexpr std::size_t kMaxChunk = 256ULL << 20;  // 256 MiB per write() to stay well below Linux 2 GiB cap
  const uint8_t* ptr = static_cast<const uint8_t*>(data);
  std::size_t remaining = nbytes;
  while (remaining > 0) {
    std::size_t chunk = std::min(remaining, kMaxChunk);
    ssize_t written = ::write(fd, ptr, chunk);
    if (written < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("write() failed on " + path.string() + ": " + std::strerror(errno));
    }
    if (written == 0) {
      throw std::runtime_error("write() returned 0 bytes on " + path.string());
    }
    ptr += static_cast<std::size_t>(written);
    remaining -= static_cast<std::size_t>(written);
  }
}

// Per-thread double-buffered 4 KiB-aligned pinned staging buffer for O_DIRECT / pread + async H2D DMA.
// Uses cudaHostAllocDefault (4 KiB page-aligned, cacheable & O_DIRECT DMA-safe on Linux).
// Thread-local storage guarantees lock-free safety across concurrent loaders and auto-frees when boot worker threads exit.
struct PinnedStageBuf {
  static constexpr std::size_t kSlotBytes = 32ULL << 20;   // 32 MiB payload per slot
  static constexpr std::size_t kDirectAlign = 4096ULL;
  static constexpr std::size_t kAllocBytes = kSlotBytes + 2ULL * kDirectAlign;
  static constexpr int kSlots = 2;

  int device = -1;
  bool init_attempted = false;
  void* buf[kSlots] = {nullptr, nullptr};
  cudaEvent_t ev[kSlots] = {nullptr, nullptr};
  bool busy[kSlots] = {false, false};
  int next_slot = 0;

  ~PinnedStageBuf() { release(); }

  void drain() noexcept {
    for (int i = 0; i < kSlots; ++i) {
      if (busy[i] && ev[i]) {
        (void)cudaEventSynchronize(ev[i]);
      }
      busy[i] = false;
    }
  }

  void release() noexcept {
    drain();
    for (int i = 0; i < kSlots; ++i) {
      if (ev[i]) {
        (void)cudaEventDestroy(ev[i]);
        ev[i] = nullptr;
      }
      if (buf[i]) {
        (void)cudaFreeHost(buf[i]);
        buf[i] = nullptr;
      }
    }
    device = -1;
    init_attempted = false;
    next_slot = 0;
  }

  bool ensure_ready() noexcept {
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    if (init_attempted && device == cur_dev) {
      return buf[0] != nullptr && buf[1] != nullptr && ev[0] != nullptr && ev[1] != nullptr;
    }
    if (init_attempted) {
      release();
    }
    init_attempted = true;
    device = cur_dev;
    for (int i = 0; i < kSlots; ++i) {
      if (cudaHostAlloc(&buf[i], kAllocBytes, cudaHostAllocDefault) != cudaSuccess) {
        release();
        init_attempted = true;
        device = cur_dev;
        return false;
      }
      if (cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
        release();
        init_attempted = true;
        device = cur_dev;
        return false;
      }
    }
    return true;
  }
};

thread_local PinnedStageBuf tl_pinned_stage;

std::size_t host_page_size() noexcept {
  static const std::size_t pg = []() noexcept -> std::size_t {
    long v = ::sysconf(_SC_PAGESIZE);
    return (v > 0) ? static_cast<std::size_t>(v) : 4096ULL;
  }();
  return pg;
}

void pread_exact(int fd, void* dst, std::size_t nbytes, std::size_t offset, const std::filesystem::path& path) {
  auto* out = static_cast<uint8_t*>(dst);
  std::size_t done = 0;
  while (done < nbytes) {
    const std::size_t want = std::min<std::size_t>(nbytes - done, 0x7ffff000ULL);
    const ssize_t got = ::pread(fd, out + done, want, static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("pread() failed on " + path.string() + ": " + std::strerror(errno));
    }
    if (got == 0) {
      throw std::runtime_error("pread() unexpected EOF on " + path.string());
    }
    done += static_cast<std::size_t>(got);
  }
}

// Lightweight scoped thread pool for parallel pread / O_DIRECT reads within a batch upload.
class ParallelIoPool {
 public:
  explicit ParallelIoPool(int num_threads) : nthreads_(std::max(1, num_threads)) {
    if (nthreads_ > 1) {
      workers_.reserve(static_cast<std::size_t>(nthreads_ - 1));
      for (int t = 1; t < nthreads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
      }
    }
  }

  ~ParallelIoPool() noexcept {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
      }
      cv_.notify_all();
      for (auto& w : workers_) {
        if (w.joinable()) w.join();
      }
    }
  }

  ParallelIoPool(const ParallelIoPool&) = delete;
  ParallelIoPool& operator=(const ParallelIoPool&) = delete;

  template <typename Fn>
  void run(Fn&& fn) {
    if (workers_.empty()) {
      fn(0, 1);
      return;
    }
    auto task_fn = [&](int tid, int nt) { fn(tid, nt); };
    {
      std::lock_guard<std::mutex> lk(mu_);
      cur_fn_ = &task_fn;
      invoke_ = [](void* p, int tid, int nt) { (*static_cast<decltype(task_fn)*>(p))(tid, nt); };
      err_ = nullptr;
      pending_ = nthreads_ - 1;
      ++gen_;
    }
    cv_.notify_all();
    std::exception_ptr main_err;
    try {
      task_fn(0, nthreads_);
    } catch (...) {
      main_err = std::current_exception();
    }
    std::exception_ptr worker_err;
    {
      std::unique_lock<std::mutex> lk(mu_);
      done_cv_.wait(lk, [&]() { return pending_ == 0; });
      cur_fn_ = nullptr;
      invoke_ = nullptr;
      worker_err = std::exchange(err_, nullptr);
    }
    if (main_err) std::rethrow_exception(main_err);
    if (worker_err) std::rethrow_exception(worker_err);
  }

 private:
  void worker_loop(int tid) {
    uint64_t seen = 0;
    for (;;) {
      void* fn_ptr = nullptr;
      void (*inv)(void*, int, int) = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        fn_ptr = cur_fn_;
        inv = invoke_;
      }
      std::exception_ptr e;
      try {
        inv(fn_ptr, tid, nthreads_);
      } catch (...) {
        e = std::current_exception();
      }
      std::lock_guard<std::mutex> lk(mu_);
      if (e && !err_) err_ = e;
      if (--pending_ == 0) done_cv_.notify_one();
    }
  }

  int nthreads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  void* cur_fn_ = nullptr;
  void (*invoke_)(void*, int, int) = nullptr;
  std::exception_ptr err_;
  uint64_t gen_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

}  // namespace

struct SafeTensorsReader::DirectState {
  std::once_flag open_once;
  int direct_fd = -1;
  std::atomic<bool> direct_ok{false};

  ~DirectState() noexcept {
    if (direct_fd >= 0) ::close(direct_fd);
  }
};

// ---------------------------------------------------------------------------
// SafeTensorsReader
// ---------------------------------------------------------------------------
SafeTensorsReader::Shard::Shard() = default;
SafeTensorsReader::Shard::~Shard() = default;
SafeTensorsReader::Shard::Shard(Shard&&) noexcept = default;
SafeTensorsReader::Shard& SafeTensorsReader::Shard::operator=(Shard&&) noexcept = default;

SafeTensorsReader::SafeTensorsReader() = default;
SafeTensorsReader::~SafeTensorsReader() { close(); }

SafeTensorsReader::SafeTensorsReader(SafeTensorsReader&& o) noexcept
    : shards_(std::move(o.shards_)), tensors_(std::move(o.tensors_)), meta_kv_(std::move(o.meta_kv_)) {
  o.shards_.clear();
  o.tensors_.clear();
  o.meta_kv_.clear();
}

SafeTensorsReader& SafeTensorsReader::operator=(SafeTensorsReader&& o) noexcept {
  if (this != &o) {
    close();
    shards_ = std::move(o.shards_);
    tensors_ = std::move(o.tensors_);
    meta_kv_ = std::move(o.meta_kv_);
    o.shards_.clear();
    o.tensors_.clear();
    o.meta_kv_.clear();
  }
  return *this;
}

void SafeTensorsReader::close() noexcept {
  for (auto& s : shards_) {
    if (s.map_ptr && s.map_ptr != MAP_FAILED) {
      ::munmap(s.map_ptr, s.map_size);
    }
    if (s.fd >= 0) {
      ::close(s.fd);
    }
  }
  shards_.clear();
  tensors_.clear();
  meta_kv_.clear();
}

void SafeTensorsReader::open(const std::filesystem::path& path) {
  close();
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("SafeTensors path does not exist: " + path.string());
  }

  if (std::filesystem::is_directory(path)) {
    std::vector<std::filesystem::path> index_files;
    std::vector<std::filesystem::path> st_files;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
      if (!entry.is_regular_file()) continue;
      std::string fname = entry.path().filename().string();
      if (ends_with(fname, ".index.json")) {
        index_files.push_back(entry.path());
      } else if (ends_with(fname, ".safetensors")) {
        st_files.push_back(entry.path());
      }
    }
    std::sort(index_files.begin(), index_files.end());
    std::sort(st_files.begin(), st_files.end());

    if (!index_files.empty()) {
      std::filesystem::path chosen = index_files.front();
      for (const auto& p : index_files) {
        auto fn = p.filename().string();
        if (fn == "model.safetensors.index.json" || fn == "diffusion_pytorch_model.safetensors.index.json") {
          chosen = p;
          break;
        }
      }
      auto shard_paths = parse_index_shards(chosen);
      if (shard_paths.empty()) {
        throw std::runtime_error("No shards listed in index: " + chosen.string());
      }
      for (const auto& sp : shard_paths) {
        open_shard(sp);
      }
    } else if (!st_files.empty()) {
      for (const auto& sp : st_files) {
        open_shard(sp);
      }
    } else {
      throw std::runtime_error("No .safetensors or .index.json files found in: " + path.string());
    }
  } else {
    if (ends_with(path.filename().string(), ".index.json")) {
      auto shard_paths = parse_index_shards(path);
      for (const auto& sp : shard_paths) {
        open_shard(sp);
      }
    } else {
      open_shard(path);
    }
  }
}

void SafeTensorsReader::open_shard(const std::filesystem::path& file_path) {
  int fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error("Failed to open safetensors shard " + file_path.string() + ": " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw std::runtime_error("fstat() failed on " + file_path.string() + ": " + std::strerror(errno));
  }
  if (st.st_size < 8) {
    ::close(fd);
    throw std::runtime_error("Safetensors file too small (< 8 bytes): " + file_path.string());
  }
  const std::size_t map_size = static_cast<std::size_t>(st.st_size);
  void* map_ptr = ::mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map_ptr == MAP_FAILED) {
    ::close(fd);
    throw std::runtime_error("mmap() failed on " + file_path.string() + ": " + std::strerror(errno));
  }
  (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
  (void)::madvise(map_ptr, map_size, MADV_SEQUENTIAL);

  uint64_t header_len = 0;
  std::memcpy(&header_len, map_ptr, sizeof(uint64_t));
  if (header_len > map_size - 8) {
    ::munmap(map_ptr, map_size);
    ::close(fd);
    throw std::runtime_error("Invalid safetensors header length in " + file_path.string());
  }
  const std::size_t header_end = 8 + static_cast<std::size_t>(header_len);

  const int shard_idx = static_cast<int>(shards_.size());
  Shard sh{};
  sh.fd = fd;
  sh.map_ptr = map_ptr;
  sh.map_size = map_size;
  sh.header_end = header_end;
  sh.path = file_path;
  sh.direct = std::make_unique<DirectState>();
  shards_.push_back(std::move(sh));

  std::string_view header_sv(reinterpret_cast<const char*>(map_ptr) + 8, static_cast<std::size_t>(header_len));
  JsonValue root = JsonParser(header_sv).parse();
  for (const auto& [key, val] : root.as_object()) {
    if (key == "__metadata__") {
      if (val.is_object()) {
        for (const auto& [mk, mv] : val.as_object()) {
          if (mv.is_string()) {
            meta_kv_[mk] = mv.as_string();
          }
        }
      }
      continue;
    }

    const JsonValue* dt_v = val.find("dtype");
    const JsonValue* sh_v = val.find("shape");
    const JsonValue* off_v = val.find("data_offsets");
    if (!dt_v || !sh_v || !off_v) {
      throw std::runtime_error("Malformed tensor entry '" + key + "' in " + file_path.string());
    }

    DType dtype = DType::BF16;
    if (!try_parse_dtype(dt_v->as_string(), dtype)) {
      continue;  // Skip unsupported auxiliary dtype (e.g., I64/BOOL) gracefully
    }

    TensorMeta tm;
    tm.name = key;
    tm.dtype = dtype;
    tm.shard_idx = shard_idx;
    for (const auto& d : sh_v->as_array()) {
      tm.shape.push_back(d.as_i64());
    }
    const auto& offs = off_v->as_array();
    if (offs.size() != 2) {
      throw std::runtime_error("Malformed data_offsets for '" + key + "' in " + file_path.string());
    }
    const uint64_t rel_start = offs[0].as_u64();
    const uint64_t rel_end = offs[1].as_u64();
    if (rel_start > rel_end || rel_end > map_size - header_end) {
      throw std::runtime_error("Out-of-bounds data_offsets for '" + key + "' in " + file_path.string());
    }
    tm.data_offset = header_end + static_cast<std::size_t>(rel_start);
    tm.nbytes = static_cast<std::size_t>(rel_end - rel_start);

    const std::size_t expected_bytes = static_cast<std::size_t>(tm.numel()) * dtype_bytes(tm.dtype);
    if (tm.nbytes != expected_bytes) {
      throw std::runtime_error("Byte size mismatch for '" + key + "' in " + file_path.string() + ": header has " +
                               std::to_string(tm.nbytes) + ", expected " + std::to_string(expected_bytes));
    }

    tensors_[key] = std::move(tm);
  }
}

bool SafeTensorsReader::has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

const TensorMeta& SafeTensorsReader::meta(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("Tensor not found in safetensors: " + name);
  }
  return it->second;
}

const void* SafeTensorsReader::raw_ptr(const std::string& name) const {
  const TensorMeta& m = meta(name);
  const Shard& s = shards_.at(static_cast<std::size_t>(m.shard_idx));
  return static_cast<const uint8_t*>(s.map_ptr) + m.data_offset;
}

std::vector<std::string> SafeTensorsReader::keys() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (const auto& [k, _] : tensors_) {
    out.push_back(k);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::string SafeTensorsReader::metadata(const std::string& key) const {
  auto it = meta_kv_.find(key);
  return (it == meta_kv_.end()) ? std::string{} : it->second;
}

namespace {

bool shard_range_is_cached(const void* map_ptr, std::size_t map_size, std::size_t offset_bytes,
                           std::size_t bytes) noexcept {
#if defined(__linux__)
  if (!map_ptr || map_size == 0 || offset_bytes >= map_size) return true;
  const std::size_t len = (bytes == 0 || bytes > map_size - offset_bytes) ? (map_size - offset_bytes) : bytes;
  const std::size_t pg = host_page_size();
  const std::size_t first_pg = offset_bytes / pg;
  const std::size_t last_pg = (offset_bytes + len - 1) / pg;
  const std::size_t total_pgs = last_pg - first_pg + 1;
  constexpr std::size_t kSamples = 16;
  const auto* base = static_cast<const uint8_t*>(map_ptr);
  if (total_pgs <= kSamples) {
    unsigned char vec[kSamples] = {};
    if (::mincore(const_cast<uint8_t*>(base) + first_pg * pg, total_pgs * pg, vec) != 0) return true;
    std::size_t resident = 0;
    for (std::size_t i = 0; i < total_pgs; ++i) resident += (vec[i] & 1u);
    return resident * 2 >= total_pgs;
  }
  std::size_t resident = 0;
  for (std::size_t i = 0; i < kSamples; ++i) {
    const std::size_t p = first_pg + (i * (total_pgs - 1)) / (kSamples - 1);
    unsigned char v = 0;
    if (::mincore(const_cast<uint8_t*>(base) + p * pg, pg, &v) != 0) return true;
    resident += (v & 1u);
  }
  return resident * 2 >= kSamples;
#else
  (void)map_ptr;
  (void)map_size;
  (void)offset_bytes;
  (void)bytes;
  return true;
#endif
}

}  // namespace

void SafeTensorsReader::read_slice_to_host(const std::string& name, std::size_t byte_offset, void* dst,
                                           std::size_t nbytes) const {
  if (nbytes == 0) return;
  const TensorMeta& m = meta(name);
  if (byte_offset > m.nbytes || nbytes > m.nbytes - byte_offset) {
    throw std::out_of_range("SafeTensorsReader::read_slice_to_host out of range for tensor '" + name + "'");
  }
  const Shard& s = shards_.at(static_cast<std::size_t>(m.shard_idx));
  pread_exact(s.fd, dst, nbytes, m.data_offset + byte_offset, s.path);
}

void SafeTensorsReader::load_batch_to_device(const std::vector<DeviceCopyItem>& items, cudaStream_t stream,
                                             int io_threads) const {
  if (items.empty()) return;

  struct ResolvedCopy {
    int shard_idx = 0;
    std::size_t offset = 0;
    std::size_t nbytes = 0;
    uint8_t* dst = nullptr;
  };
  std::vector<ResolvedCopy> copies;
  copies.reserve(items.size());
  std::size_t total_bytes = 0;
  for (const auto& it : items) {
    const TensorMeta& m = meta(it.name);
    if (m.nbytes == 0) continue;
    copies.push_back(ResolvedCopy{m.shard_idx, m.data_offset, m.nbytes, static_cast<uint8_t*>(it.dst)});
    total_bytes += m.nbytes;
  }
  if (copies.empty()) return;

  // Sort by (shard_idx, file_offset) for sequential NVMe I/O & span coalescing.
  std::stable_sort(copies.begin(), copies.end(), [](const ResolvedCopy& a, const ResolvedCopy& b) {
    if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
    return a.offset < b.offset;
  });

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) && (cap_status != cudaStreamCaptureStatusNone);

  if (capturing || !tl_pinned_stage.ensure_ready()) {
    for (const auto& c : copies) {
      const Shard& s = shards_.at(static_cast<std::size_t>(c.shard_idx));
      const uint8_t* src = static_cast<const uint8_t*>(s.map_ptr) + c.offset;
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(c.dst, src, c.nbytes, cudaMemcpyHostToDevice, stream));
    }
    return;
  }

  constexpr std::size_t kSlotBytes = PinnedStageBuf::kSlotBytes;
  constexpr std::size_t kDirectAlign = PinnedStageBuf::kDirectAlign;
  constexpr std::size_t kCoalesceGap = 256ULL << 10;      // 256 KiB gap threshold for span coalescing
  constexpr std::size_t kParallelMinBytes = 1ULL << 20;   // 1 MiB threshold to fan out pread across worker threads

  const int eff_threads = (total_bytes >= kParallelMinBytes) ? std::max(1, io_threads) : 1;
  ParallelIoPool pool(eff_threads);

  auto ensure_direct_fd = [](const Shard& s) noexcept -> int {
    if (!s.direct || s.path.empty()) return -1;
#if defined(O_DIRECT)
    std::call_once(s.direct->open_once, [&]() {
      const int dfd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
      if (dfd >= 0) {
        s.direct->direct_fd = dfd;
        s.direct->direct_ok.store(true, std::memory_order_release);
      }
    });
    return s.direct->direct_ok.load(std::memory_order_acquire) ? s.direct->direct_fd : -1;
#else
    (void)s;
    return -1;
#endif
  };

  // Fills `slot_buf` with `[span_start, span_start + span_bytes)` from `shard`.
  // Returns `base_off <= span_start` corresponding to `slot_buf[0]`.
  auto fill_span = [&](uint8_t* slot_buf, const Shard& s, std::size_t span_start, std::size_t span_bytes) -> std::size_t {
    const int dfd = ensure_direct_fd(s);
    const bool use_direct = (dfd >= 0) && ((reinterpret_cast<std::uintptr_t>(slot_buf) & (kDirectAlign - 1)) == 0) &&
                            (span_bytes >= (256ULL << 10)) &&
                            !shard_range_is_cached(s.map_ptr, s.map_size, span_start, span_bytes);
    if (use_direct) {
      const std::size_t aligned_off = span_start & ~(kDirectAlign - 1);
      const std::size_t read_len =
          ((span_start - aligned_off) + span_bytes + kDirectAlign - 1) & ~(kDirectAlign - 1);
      const std::size_t expected = std::min(read_len, s.map_size - aligned_off);

      auto read_direct_slice = [&](int tid, int nt) {
        const std::size_t units = read_len / kDirectAlign;
        const std::size_t b = ((units * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nt)) * kDirectAlign;
        const std::size_t e =
            (tid + 1 == nt) ? read_len
                            : ((units * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nt)) * kDirectAlign;
        if (b >= expected || e <= b) return;
        const std::size_t slice_exp = std::min(e, expected) - b;
        const std::size_t slice_req = e - b;
        std::size_t done = 0;
        while (done < slice_exp) {
          const std::size_t req = std::min<std::size_t>(slice_req - done, 0x7ffff000ULL & ~(kDirectAlign - 1));
          const ssize_t n = ::pread(dfd, slot_buf + b + done, req, static_cast<off_t>(aligned_off + b + done));
          if (n > 0) {
            done += static_cast<std::size_t>(n);
            if (done < slice_exp && (done & (kDirectAlign - 1)) != 0) {
              pread_exact(s.fd, slot_buf + b + done, slice_exp - done, aligned_off + b + done, s.path);
              return;
            }
            continue;
          }
          if (n == 0) {
            throw std::runtime_error("O_DIRECT pread() unexpected EOF on " + s.path.string());
          }
          if (errno == EINTR) continue;
          if (errno == EINVAL) {
            s.direct->direct_ok.store(false, std::memory_order_release);
            pread_exact(s.fd, slot_buf + b + done, slice_exp - done, aligned_off + b + done, s.path);
            return;
          }
          throw std::runtime_error("O_DIRECT pread() failed on " + s.path.string() + ": " + std::strerror(errno));
        }
      };

      if (read_len >= kParallelMinBytes && eff_threads > 1) {
        pool.run(read_direct_slice);
      } else {
        read_direct_slice(0, 1);
      }
      return aligned_off;
    }

    // Cached multi-threaded pread() avoids Linux mmap_lock page-fault contention across concurrent loaders!
    auto read_cached_slice = [&](int tid, int nt) {
      constexpr std::size_t kLine = 4096ULL;
      const std::size_t units = (span_bytes + kLine - 1) / kLine;
      const std::size_t b =
          std::min(span_bytes, ((units * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nt)) * kLine);
      const std::size_t e =
          (tid + 1 == nt)
              ? span_bytes
              : std::min(span_bytes,
                         ((units * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nt)) * kLine);
      if (e > b) {
        pread_exact(s.fd, slot_buf + b, e - b, span_start + b, s.path);
      }
    };
    if (span_bytes >= kParallelMinBytes && eff_threads > 1) {
      pool.run(read_cached_slice);
    } else {
      read_cached_slice(0, 1);
    }
    return span_start;
  };

  auto acquire_slot = [&]() -> int {
    const int slot = tl_pinned_stage.next_slot;
    if (tl_pinned_stage.busy[slot]) {
      H3CUDA_CUDA_CHECK(cudaEventSynchronize(tl_pinned_stage.ev[slot]));
      tl_pinned_stage.busy[slot] = false;
    }
    return slot;
  };

  auto submit_slot = [&](int slot) {
    H3CUDA_CUDA_CHECK(cudaEventRecord(tl_pinned_stage.ev[slot], stream));
    tl_pinned_stage.busy[slot] = true;
    tl_pinned_stage.next_slot = slot ^ 1;
  };

  for (std::size_t i = 0; i < copies.size();) {
    const ResolvedCopy& first = copies[i];
    const Shard& s = shards_.at(static_cast<std::size_t>(first.shard_idx));

    if (first.nbytes > kSlotBytes) {
      for (std::size_t off = 0; off < first.nbytes;) {
        const std::size_t chunk = std::min(kSlotBytes, first.nbytes - off);
        const int slot = acquire_slot();
        auto* slot_buf = static_cast<uint8_t*>(tl_pinned_stage.buf[slot]);
        const std::size_t file_off = first.offset + off;
        const std::size_t base_off = fill_span(slot_buf, s, file_off, chunk);
        H3CUDA_CUDA_CHECK(
            cudaMemcpyAsync(first.dst + off, slot_buf + (file_off - base_off), chunk, cudaMemcpyHostToDevice, stream));
        submit_slot(slot);
        off += chunk;
      }
      ++i;
      continue;
    }

    // Coalesce consecutive items from the same shard into one <= 32 MiB span.
    const std::size_t span_start = first.offset;
    std::size_t span_end = first.offset + first.nbytes;
    std::size_t j = i + 1;
    while (j < copies.size()) {
      const ResolvedCopy& next = copies[j];
      if (next.shard_idx != first.shard_idx) break;
      if (next.offset > span_end + kCoalesceGap) break;
      const std::size_t cand_end = std::max(span_end, next.offset + next.nbytes);
      if (cand_end - span_start > kSlotBytes) break;
      span_end = cand_end;
      ++j;
    }

    const int slot = acquire_slot();
    auto* slot_buf = static_cast<uint8_t*>(tl_pinned_stage.buf[slot]);
    const std::size_t base_off = fill_span(slot_buf, s, span_start, span_end - span_start);

    // Enqueue H2D copies, merging strictly contiguous (file_off & dst) pairs into single DMA ops.
    for (std::size_t k = i; k < j;) {
      uint8_t* run_dst = copies[k].dst;
      const std::size_t run_off = copies[k].offset;
      std::size_t run_len = copies[k].nbytes;
      ++k;
      while (k < j && copies[k].offset == run_off + run_len && copies[k].dst == run_dst + run_len) {
        run_len += copies[k].nbytes;
        ++k;
      }
      H3CUDA_CUDA_CHECK(
          cudaMemcpyAsync(run_dst, slot_buf + (run_off - base_off), run_len, cudaMemcpyHostToDevice, stream));
    }
    submit_slot(slot);
    i = j;
  }

  // Drain staging events so all H2D copies finish before returning (safe even if caller closes reader immediately).
  tl_pinned_stage.drain();
}

void SafeTensorsReader::load_to_device(const std::string& name, void* dst, cudaStream_t stream) const {
  const TensorMeta& m = meta(name);
  if (m.nbytes == 0) return;
  constexpr std::size_t kInlineCopyThreshold = 64ULL << 10;
  if (m.nbytes <= kInlineCopyThreshold) {
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(dst, raw_ptr(name), m.nbytes, cudaMemcpyHostToDevice, stream));
    return;
  }
  load_batch_to_device({DeviceCopyItem{name, dst}}, stream, /*io_threads=*/2);
}

std::vector<float> SafeTensorsReader::load_f32(const std::string& name) const {
  const TensorMeta& m = meta(name);
  const int64_t n = m.numel();
  std::vector<float> out(static_cast<std::size_t>(n));
  if (n == 0) return out;
  const void* raw = raw_ptr(name);

  switch (m.dtype) {
    case DType::FP32:
      std::memcpy(out.data(), raw, static_cast<std::size_t>(n) * sizeof(float));
      break;
    case DType::BF16: {
      const uint16_t* p = static_cast<const uint16_t*>(raw);
      for (int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = bf16_bits_to_f32(p[i]);
      break;
    }
    case DType::FP16: {
      const uint16_t* p = static_cast<const uint16_t*>(raw);
      for (int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = fp16_bits_to_f32(p[i]);
      break;
    }
    case DType::FP8_E4M3: {
      const uint8_t* p = static_cast<const uint8_t*>(raw);
      for (int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = fp8_e4m3_bits_to_f32(p[i]);
      break;
    }
    case DType::INT32: {
      const int32_t* p = static_cast<const int32_t*>(raw);
      for (int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = static_cast<float>(p[i]);
      break;
    }
    case DType::UINT8: {
      const uint8_t* p = static_cast<const uint8_t*>(raw);
      for (int64_t i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = static_cast<float>(p[i]);
      break;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// write_safetensors
// ---------------------------------------------------------------------------
void write_safetensors(const std::filesystem::path& out_path, const std::vector<WriteTensorSpec>& tensors,
                       const std::unordered_map<std::string, std::string>& metadata) {
  if (!out_path.parent_path().empty()) {
    std::filesystem::create_directories(out_path.parent_path());
  }

  // Order tensors so 8-byte-multiple tensors come first, then 4-byte-multiple, then others.
  // Keeps payload strictly contiguous (required by HuggingFace safetensors validator) while
  // ensuring all major weight matrices sit at 8-byte aligned offsets.
  std::vector<std::size_t> order(tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    auto rank = [&](std::size_t idx) -> int {
      std::size_t nb = tensors[idx].nbytes;
      if ((nb & 7u) == 0) return 0;
      if ((nb & 3u) == 0) return 1;
      return 2;
    };
    return rank(a) < rank(b);
  });

  std::string header;
  header.reserve(tensors.size() * 96 + 256);
  header.push_back('{');
  bool first_entry = true;

  if (!metadata.empty()) {
    first_entry = false;
    header += "\"__metadata__\":{";
    std::map<std::string, std::string> sorted_meta(metadata.begin(), metadata.end());
    bool first_meta = true;
    for (const auto& [k, v] : sorted_meta) {
      if (!first_meta) header.push_back(',');
      first_meta = false;
      json_escape_into(header, k);
      header.push_back(':');
      json_escape_into(header, v);
    }
    header.push_back('}');
  }

  uint64_t offset = 0;
  for (std::size_t idx : order) {
    const auto& spec = tensors[idx];
    int64_t numel = 1;
    for (int64_t d : spec.shape) numel *= d;
    const std::size_t expected = static_cast<std::size_t>(numel) * dtype_bytes(spec.dtype);
    if (spec.nbytes != expected) {
      throw std::runtime_error("write_safetensors: nbytes mismatch for '" + spec.name + "' (got " +
                               std::to_string(spec.nbytes) + ", expected " + std::to_string(expected) + ")");
    }
    if (spec.nbytes > 0 && spec.data == nullptr) {
      throw std::runtime_error("write_safetensors: null data pointer for non-empty tensor '" + spec.name + "'");
    }

    const uint64_t start_off = offset;
    const uint64_t end_off = offset + static_cast<uint64_t>(spec.nbytes);
    offset = end_off;

    if (!first_entry) header.push_back(',');
    first_entry = false;
    json_escape_into(header, spec.name);
    header += ":{\"dtype\":\"";
    header += dtype_to_safetensors_str(spec.dtype);
    header += "\",\"shape\":[";
    for (std::size_t i = 0; i < spec.shape.size(); ++i) {
      if (i > 0) header.push_back(',');
      header += std::to_string(spec.shape[i]);
    }
    header += "],\"data_offsets\":[";
    header += std::to_string(start_off);
    header.push_back(',');
    header += std::to_string(end_off);
    header += "]}";
  }
  header.push_back('}');

  // Pad JSON header with ASCII spaces so (8 + header.size()) is 8-byte aligned.
  while ((header.size() & 7u) != 0) {
    header.push_back(' ');
  }

  std::filesystem::path tmp_path = out_path;
  tmp_path += ".tmp";

  int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    throw std::runtime_error("Failed to create output safetensors file " + tmp_path.string() + ": " +
                             std::strerror(errno));
  }

  try {
    uint64_t header_len = static_cast<uint64_t>(header.size());
    write_all_fd(fd, &header_len, sizeof(uint64_t), tmp_path);
    write_all_fd(fd, header.data(), header.size(), tmp_path);
    for (std::size_t idx : order) {
      const auto& spec = tensors[idx];
      if (spec.nbytes > 0) {
        write_all_fd(fd, spec.data, spec.nbytes, tmp_path);
      }
    }
    if (::close(fd) != 0) {
      fd = -1;
      throw std::runtime_error("close() failed on " + tmp_path.string() + ": " + std::strerror(errno));
    }
    fd = -1;
    std::filesystem::rename(tmp_path, out_path);
  } catch (...) {
    if (fd >= 0) ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    throw;
  }
}

}  // namespace h3cuda
