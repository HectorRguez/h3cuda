#pragma once

#include "attn/attn.h"
#include "core/cuda_utils.h"
#include "core/fp8_gemm.h"
#include "models/dit/dit.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/vae/audio_vae.h"
#include "models/vae/video_vae.h"
#include "server/media.h"

#include <atomic>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace h3cuda {

struct ServerOptions {
  std::filesystem::path models_dir = "/models";
  std::string partition = "fl2va";  // "fl2va" or "ref2va"
  std::string checkpoint_override;  // Optional explicit DiT checkpoint path
  std::string listen = "127.0.0.1:8765";
  AttnMode attn_mode = AttnMode::Spark;
  int step_skips = 2;  // 0..3 (default 2 = 6/8 non-consecutive Taylor)
  float spark_topk = 0.20f;
  float spark_warmup = 0.25f;
  bool spark_reuse_mask = true;
  float skip_softmax_tau = 0.0f;
  int attn_cache_skips = 1;  // 0..2 (default 1 = VRAM FP8 attention cache on Step 4 -> 6)
  bool use_cuda_graph = true;
  float video_shift = 6.0f;
  float audio_shift = 3.0f;
  std::vector<float> custom_knots;
};

struct RenderJob {
  std::string prompt;
  std::string out;
  std::string mode_hint;  // Optional: "t2va", "broll", "fl2va", "ref2va", "presenter"
  int width = 1344;
  int height = 768;
  int frames = 243;
  int seed = 42;
  int crf = 18;
  std::string pix_fmt = "yuv420p";
  std::string audio = "none";  // "none", "generate", "forced", or path to audio file
  std::string first_frame;
  std::string last_frame;
  std::vector<std::string> refs;     // Ref images and/or ref/driving audio paths
  std::vector<std::string> options;  // Per-request "key=value" option overrides
};

struct RenderMetrics {
  bool ok = false;
  std::string out;
  int width = 0;
  int height = 0;
  int frames = 0;
  std::string partition;
  double encode_ms = 0.0;
  double dit_ms = 0.0;
  double decode_ms = 0.0;
  double wall_ms = 0.0;
  int cuda_graph_replays = 0;
  bool cache_hit = false;
};

// Stateful MiniMax-H3 Blackwell inference engine backing both `h3cuda serve` and `h3cuda render`.
class RenderEngine {
 public:
  RenderEngine();
  ~RenderEngine();

  void init(const ServerOptions& opts);
  RenderMetrics render(const RenderJob& job);
  void free_standby_vram();

  std::string active_partition() const;
  std::string gpu_name() const { return gpu_name_; }
  std::string health_json() const;

 private:
  struct PromptCacheEntry {
    std::string key;
    TextEncodeResult result;
  };
  struct ImageCacheEntry {
    std::string key;
    ImageRGB image;
  };

  std::filesystem::path resolve_dit_checkpoint(const std::string& partition,
                                               const std::string& explicit_override = "") const;
  std::filesystem::path resolve_text_encoder_path() const;
  std::filesystem::path resolve_tokenizer_path() const;
  std::filesystem::path resolve_video_vae_path() const;
  std::filesystem::path resolve_audio_vae_path() const;

  void join_bg_video_vae(bool rethrow = true);
  void join_bg_audio_vae(bool rethrow = true);
  void ensure_arena();
  void ensure_text_encoder();
  void ensure_video_vae();
  void ensure_audio_vae();
  const ImageRGB& get_image_rgb_cached(const std::string& path);

  ServerOptions opts_;
  std::string active_partition_ = "fl2va";
  std::string gpu_name_ = "Unknown GPU";
  int device_id_ = 0;

  BlasEngine blas_;
  Arena arena_;
  CudaStream stream_;
  MiniMaxH3DiT dit_;
  Qwen3VLEncoder text_encoder_;
  VideoVAE video_vae_;
  AudioVAE audio_vae_;

  // Priority-staged async boot threads for VAEs (overlapped with DiT + Qwen3-VL boot / first render).
  std::thread bg_video_vae_thread_;
  std::exception_ptr bg_video_vae_err_;
  double bg_video_vae_ms_ = 0.0;
  std::thread bg_audio_vae_thread_;
  std::exception_ptr bg_audio_vae_err_;
  double bg_audio_vae_ms_ = 0.0;

  // Lazily initialized secondary stream/BLAS/arena for P9 AudioVAE overlap during AudioMode::Generate.
  std::unique_ptr<CudaStream> audio_stream_;
  std::unique_ptr<BlasEngine> audio_blas_;
  Arena audio_arena_;

  // LRU cache of Qwen3-VL prompt encodings keyed by (prompt, mode, refs).
  static constexpr std::size_t kPromptCacheCapacity = 32;
  std::list<PromptCacheEntry> prompt_lru_;
  std::unordered_map<std::string, std::list<PromptCacheEntry>::iterator> prompt_map_;

  // LRU cache of decoded RGB reference images keyed by file_fingerprint(path).
  static constexpr std::size_t kImageCacheCapacity = 16;
  std::list<ImageCacheEntry> image_lru_;
  std::unordered_map<std::string, std::list<ImageCacheEntry>::iterator> image_map_;

  mutable std::mutex mu_;
  mutable std::mutex status_mu_;
  std::atomic<uint64_t> job_seq_{0};
};

// Zero-dependency POSIX TCP HTTP/1.1 server exposing GET /health, POST /free, and POST /render.
class HttpServer {
 public:
  HttpServer(RenderEngine& engine, std::string listen_addr);
  ~HttpServer();

  // Blocks until stop() is called or SIGINT/SIGTERM is received.
  void serve_forever();
  void stop() noexcept;

 private:
  void handle_client(int client_fd);
  std::string handle_render_json(const std::string& body, int& status_code);

  RenderEngine& engine_;
  std::string listen_addr_;
  int listen_fd_ = -1;
  std::atomic<bool> stop_{false};
  std::atomic<int> active_clients_{0};
};

// Helper utilities exposed for CLI formatting.
std::string render_metrics_to_json(const RenderMetrics& m);
std::vector<float> parse_csv_floats(const std::string& csv);
bool parse_size_wh(const std::string& size_str, int& w, int& h);

}  // namespace h3cuda
