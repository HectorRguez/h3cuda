#include "models/dit/dit.h"

#include "attn/attn.h"
#include "core/cuda_utils.h"
#include "core/fp8_fused_sm120.h"
#include "core/fp8_gemm.h"
#include "core/ops.h"
#include "core/safetensors.h"
#include "models/dit/packing.h"
#include "models/dit/sampler.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3cuda {
namespace {

constexpr std::size_t kDualPartitionMinTotalVram = 80ULL << 30;  // 80 GiB
constexpr std::size_t kDualPartitionHeadroom = 4ULL << 30;       // 4 GiB headroom for Arena/runtime
constexpr std::size_t kMaxCachedGraphsPerPartition = 8;
constexpr int kMaxCachedStepT = 4;                               // Max unique active timesteps per step (4 groups)
constexpr int kAttnCacheStart = 10;                              // Interior layer range [10, 45) for opt-in MSA cache
constexpr int kAttnCacheEnd = 45;
constexpr int kQkvChunkM = 2560;                                 // 20x128 tokens: W_q(38.5MB)+Q_chunk(36.7MB)+act(13.8MB) = 89MB < 128MiB L2!

int find_adaln_cache_index(const std::vector<float>& table, float t) {
  int best_idx = -1;
  float best_diff = 1e-4f;
  for (std::size_t i = 0; i < table.size(); ++i) {
    const float diff = std::fabs(table[i] - t);
    if (diff <= best_diff) {
      best_diff = diff;
      best_idx = static_cast<int>(i);
    }
  }
  if (best_idx < 0) {
    throw std::runtime_error(
        "Timestep t=" + std::to_string(t) +
        " is not present in precomputed AdaLN cache (checkpoint was baked for 8-step shift=6/3; "
        "re-bake with precompute_adaln=false for custom schedules)");
  }
  return best_idx;
}

inline uint32_t float_to_bits(float f) noexcept {
  uint32_t b = 0;
  std::memcpy(&b, &f, sizeof(b));
  return b;
}

std::filesystem::path normalize_ckpt_path(const std::filesystem::path& p) {
  std::error_code ec;
  auto canon = std::filesystem::weakly_canonical(p, ec);
  if (!ec && !canon.empty()) return canon;
  return p.lexically_normal();
}

struct LinearWeight {
  bool is_fp8 = false;
  FP8Weight fp8{};
  BF16Weight bf16{};
  __nv_bfloat16* bias = nullptr;
  int N = 0;
  int K = 0;
};

struct Fp32LinearWeight {
  float* weight = nullptr;
  float* bias = nullptr;
  int N = 0;
  int K = 0;
};

struct TokenRefinerBlockWeights {
  __nv_bfloat16* norm1_w = nullptr;
  __nv_bfloat16* norm2_w = nullptr;
  __nv_bfloat16* q_norm_w = nullptr;
  __nv_bfloat16* k_norm_w = nullptr;
  LinearWeight qkv_proj{};
  LinearWeight out_proj{};
  LinearWeight fc1{};
  LinearWeight fc2{};
};

struct DiTBlockWeights {
  __nv_bfloat16* norm1_w = nullptr;
  __nv_bfloat16* norm2_w = nullptr;
  __nv_bfloat16* q_norm_w = nullptr;
  __nv_bfloat16* k_norm_w = nullptr;
  LinearWeight adaln_proj{};
  LinearWeight qkv_proj{};
  LinearWeight out_proj{};
  LinearWeight fc1{};
  LinearWeight fc2{};
};

struct GraphKey {
  int seq_len = 0;
  int used_len = 0;
  int text_len = 0;
  int num_video_rows = 0;
  int num_audio_rows = 0;
  bool use_spark = false;
  bool compute_spark_mask = false;
  bool spark_reuse_mask = false;
  bool use_delayed_scales = false;
  int spark_block_size = 64;
  uint32_t spark_topk_bits = 0;
  uint32_t skip_softmax_tau_bits = 0;
  int attn_cache_mode = 0;
  int attn_cache_layers = 0;

  std::uintptr_t arena_base = 0;
  std::uintptr_t h_ptr = 0;
  std::uintptr_t vid_lat_ptr = 0;
  std::uintptr_t aud_lat_ptr = 0;
  std::uintptr_t vid_vel_ptr = 0;
  std::uintptr_t aud_vel_ptr = 0;
  std::uintptr_t text_ptr = 0;
  std::uintptr_t rope_ptr = 0;
  std::uintptr_t t_freq_ptr = 0;
  std::uintptr_t inv_idx_ptr = 0;
  std::uintptr_t comb_idx_ptr = 0;
  std::uintptr_t img_pos_ptr = 0;
  std::uintptr_t aud_pos_ptr = 0;
  std::uintptr_t upd_mask_ptr = 0;
  std::uintptr_t aud_upd_mask_ptr = 0;
  std::uintptr_t spark_mask_ptr = 0;
  std::uintptr_t step_adaln_blocks_ptr = 0;
  std::uintptr_t step_adaln_final_ptr = 0;
  std::uintptr_t delayed_scales_ptr = 0;
  std::uintptr_t delayed_amax_ptr = 0;
  std::uintptr_t attn_cache_fp8_ptr = 0;
  std::uintptr_t attn_cache_scales_ptr = 0;

  bool operator==(const GraphKey& o) const noexcept {
    return seq_len == o.seq_len && used_len == o.used_len && text_len == o.text_len &&
           num_video_rows == o.num_video_rows && num_audio_rows == o.num_audio_rows &&
           use_spark == o.use_spark && compute_spark_mask == o.compute_spark_mask &&
           spark_reuse_mask == o.spark_reuse_mask && use_delayed_scales == o.use_delayed_scales &&
           spark_block_size == o.spark_block_size && spark_topk_bits == o.spark_topk_bits &&
           skip_softmax_tau_bits == o.skip_softmax_tau_bits && attn_cache_mode == o.attn_cache_mode &&
           attn_cache_layers == o.attn_cache_layers && arena_base == o.arena_base && h_ptr == o.h_ptr &&
           vid_lat_ptr == o.vid_lat_ptr && aud_lat_ptr == o.aud_lat_ptr && vid_vel_ptr == o.vid_vel_ptr &&
           aud_vel_ptr == o.aud_vel_ptr && text_ptr == o.text_ptr && rope_ptr == o.rope_ptr &&
           t_freq_ptr == o.t_freq_ptr && inv_idx_ptr == o.inv_idx_ptr && comb_idx_ptr == o.comb_idx_ptr &&
           img_pos_ptr == o.img_pos_ptr && aud_pos_ptr == o.aud_pos_ptr && upd_mask_ptr == o.upd_mask_ptr &&
           aud_upd_mask_ptr == o.aud_upd_mask_ptr &&
           spark_mask_ptr == o.spark_mask_ptr && step_adaln_blocks_ptr == o.step_adaln_blocks_ptr &&
           step_adaln_final_ptr == o.step_adaln_final_ptr && delayed_scales_ptr == o.delayed_scales_ptr &&
           delayed_amax_ptr == o.delayed_amax_ptr && attn_cache_fp8_ptr == o.attn_cache_fp8_ptr &&
           attn_cache_scales_ptr == o.attn_cache_scales_ptr;
  }
};

struct CachedGraphEntry {
  GraphKey key{};
  CudaGraphExec exec;
};

struct WeightSet {
  std::filesystem::path ckpt_path;
  DeviceBuffer slab;  // Single contiguous VRAM allocation for all weights of this partition

  Fp32LinearWeight video_patch_proj{};
  Fp32LinearWeight audio_patch_proj{};
  Fp32LinearWeight time_proj_in{};
  Fp32LinearWeight time_proj_out{};

  LinearWeight condition_proj{};
  std::array<TokenRefinerBlockWeights, dit_cfg::kNumRefinerLayers> refiner_blocks{};
  __nv_bfloat16* refiner_final_norm_w = nullptr;

  std::array<DiTBlockWeights, dit_cfg::kNumLayers> blocks{};

  LinearWeight final_adaln_proj{};
  __nv_bfloat16* final_norm_w = nullptr;
  Fp32LinearWeight final_video_out{};
  Fp32LinearWeight final_audio_out{};

  std::array<float, dit_cfg::kRopeFreqLen> rope_inv_freq{};
  bool blocks_head_interleaved_qkv = false;
  bool refiner_head_interleaved_qkv = true;

  // Optional exact precomputed AdaLN tables (adaln_mode == "precomputed").
  bool has_adaln_cache = false;
  int adaln_cache_num_t = 0;
  std::vector<float> adaln_t_values;            // [N_t] host FP32 timesteps
  __nv_bfloat16* adaln_cache_blocks = nullptr;  // [50, N_t, 96768] BF16 in VRAM slab
  __nv_bfloat16* adaln_cache_final = nullptr;   // [N_t, 10752] BF16 in VRAM slab

  // Captured CUDA Graphs bound to this partition's slab addresses (preserved across dual-partition swaps!).
  std::deque<CachedGraphEntry> graphs;
};

// Two-pass contiguous VRAM slab builder (pass 1 sizes the slab, pass 2 uploads every tensor).
class SlabLoader {
 public:
  SlabLoader(const SafeTensorsReader& reader, cudaStream_t stream, uint8_t* slab_base)
      : reader_(reader), stream_(stream), base_(slab_base) {}

  const SafeTensorsReader& reader() const noexcept { return reader_; }
  std::size_t bytes_used() const noexcept { return offset_; }

  template <typename T>
  T* alloc_slice(std::size_t count) {
    const std::size_t bytes = count * sizeof(T);
    const std::size_t off = align_up(offset_, 256);
    offset_ = off + bytes;
    if (base_ == nullptr) return nullptr;
    return reinterpret_cast<T*>(base_ + off);
  }

  __nv_bfloat16* load_bf16_vec(const std::string& key, int64_t expected_numel, bool required = true) {
    if (!reader_.has(key)) {
      if (required) throw std::runtime_error("Missing required BF16 tensor in DiT checkpoint: " + key);
      return nullptr;
    }
    const TensorMeta& m = reader_.meta(key);
    if (m.numel() != expected_numel) {
      throw std::runtime_error("Shape mismatch for " + key + ": expected numel=" + std::to_string(expected_numel) +
                               ", got " + std::to_string(m.numel()));
    }
    __nv_bfloat16* dst = alloc_slice<__nv_bfloat16>(static_cast<std::size_t>(expected_numel));
    if (base_ == nullptr) return nullptr;

    if (m.dtype == DType::BF16) {
      batch_.push_back(SafeTensorsReader::DeviceCopyItem{key, dst});
    } else {
      auto f32 = reader_.load_f32(key);
      std::vector<__nv_bfloat16> tmp(f32.size());
      for (std::size_t i = 0; i < f32.size(); ++i) tmp[i] = f32_to_bf16_host(f32[i]);
      H3CUDA_CUDA_CHECK(
          cudaMemcpyAsync(dst, tmp.data(), tmp.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));
      // Sync because `tmp` is stack-local.
      H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return dst;
  }

  float* load_f32_vec(const std::string& key, int64_t expected_numel, bool required = true) {
    if (!reader_.has(key)) {
      if (required) throw std::runtime_error("Missing required FP32 tensor in DiT checkpoint: " + key);
      return nullptr;
    }
    const TensorMeta& m = reader_.meta(key);
    if (m.numel() != expected_numel) {
      throw std::runtime_error("Shape mismatch for " + key + ": expected numel=" + std::to_string(expected_numel) +
                               ", got " + std::to_string(m.numel()));
    }
    float* dst = alloc_slice<float>(static_cast<std::size_t>(expected_numel));
    if (base_ == nullptr) return nullptr;

    if (m.dtype == DType::FP32) {
      batch_.push_back(SafeTensorsReader::DeviceCopyItem{key, dst});
    } else {
      auto f32 = reader_.load_f32(key);
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(dst, f32.data(), f32.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
      H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return dst;
  }

  Fp32LinearWeight load_f32_linear(const std::string& prefix, int N, int K, bool require_bias) {
    Fp32LinearWeight w{};
    w.N = N;
    w.K = K;
    w.weight = load_f32_vec(prefix + ".weight", static_cast<int64_t>(N) * K, /*required=*/true);
    w.bias = load_f32_vec(prefix + ".bias", N, /*required=*/require_bias);
    return w;
  }

  LinearWeight load_quant_linear(const std::string& prefix, int N, int K, bool has_bias) {
    const std::string w_key = prefix + ".weight";
    if (!reader_.has(w_key)) {
      throw std::runtime_error("Missing required linear weight in DiT checkpoint: " + w_key);
    }
    const TensorMeta& wm = reader_.meta(w_key);
    const int64_t expected_numel = static_cast<int64_t>(N) * K;
    if (wm.numel() != expected_numel) {
      throw std::runtime_error("Linear weight shape mismatch for " + w_key + ": expected " + std::to_string(N) + "x" +
                               std::to_string(K) + ", got numel=" + std::to_string(wm.numel()));
    }

    LinearWeight lw{};
    lw.N = N;
    lw.K = K;

    if (wm.dtype == DType::FP8_E4M3) {
      lw.is_fp8 = true;
      lw.fp8.N = N;
      lw.fp8.K = K;
      lw.fp8.per_channel = false;

      std::string s_key = prefix + ".scale";
      if (!reader_.has(s_key)) {
        if (reader_.has(prefix + ".weight_scale")) {
          s_key = prefix + ".weight_scale";
        } else {
          throw std::runtime_error("Missing FP8 scale tensor for " + w_key + " (tried .scale and .weight_scale)");
        }
      }
      const TensorMeta& sm = reader_.meta(s_key);
      if (sm.numel() != 1) {
        throw std::runtime_error("Expected per-tensor FP8 scale [1] for " + s_key + ", got numel=" +
                                 std::to_string(sm.numel()));
      }

      lw.fp8.data = alloc_slice<__nv_fp8_e4m3>(static_cast<std::size_t>(expected_numel));
      lw.fp8.scale = alloc_slice<float>(1);
      if (base_ != nullptr) {
        batch_.push_back(SafeTensorsReader::DeviceCopyItem{w_key, lw.fp8.data});
        if (sm.dtype == DType::FP32) {
          batch_.push_back(SafeTensorsReader::DeviceCopyItem{s_key, lw.fp8.scale});
        } else {
          auto s_f32 = reader_.load_f32(s_key);
          H3CUDA_CUDA_CHECK(cudaMemcpyAsync(lw.fp8.scale, s_f32.data(), sizeof(float), cudaMemcpyHostToDevice, stream_));
          H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
      }
    } else {
      lw.is_fp8 = false;
      lw.bf16.N = N;
      lw.bf16.K = K;
      lw.bf16.data = load_bf16_vec(w_key, expected_numel, /*required=*/true);
    }

    if (has_bias || reader_.has(prefix + ".bias")) {
      lw.bias = load_bf16_vec(prefix + ".bias", N, /*required=*/has_bias);
    }
    return lw;
  }

  void flush() {
    if (base_ != nullptr && !batch_.empty()) {
      reader_.load_batch_to_device(batch_, stream_, /*io_threads=*/4);
      batch_.clear();
    }
  }

 private:
  const SafeTensorsReader& reader_;
  cudaStream_t stream_ = nullptr;
  uint8_t* base_ = nullptr;
  std::size_t offset_ = 0;
  std::vector<SafeTensorsReader::DeviceCopyItem> batch_;
};

void populate_weight_set(SlabLoader& loader, WeightSet& ws) {
  const bool has_adaln_cache =
      (loader.reader().metadata("adaln_mode") == "precomputed") || loader.reader().has("adaln_cache.t_values");
  ws.has_adaln_cache = has_adaln_cache;
  if (has_adaln_cache) {
    const TensorMeta& tm = loader.reader().meta("adaln_cache.t_values");
    if (tm.numel() <= 0) {
      throw std::runtime_error("Invalid empty adaln_cache.t_values tensor in DiT checkpoint");
    }
    ws.adaln_cache_num_t = static_cast<int>(tm.numel());
  }

  ws.video_patch_proj = loader.load_f32_linear("video_patch_proj", dit_cfg::kDim, dit_cfg::kVideoPatchDim, true);
  ws.audio_patch_proj = loader.load_f32_linear("audio_patch_proj", dit_cfg::kDim, dit_cfg::kAudioPatchDim, true);
  if (!has_adaln_cache) {
    ws.time_proj_in = loader.load_f32_linear("time_embedder.proj_in", dit_cfg::kTimeHiddenDim, dit_cfg::kFreqDim, true);
    ws.time_proj_out =
        loader.load_f32_linear("time_embedder.proj_out", dit_cfg::kTimeEmbDim, dit_cfg::kTimeHiddenDim, true);
  }

  ws.condition_proj = loader.load_quant_linear("condition_proj", dit_cfg::kDim, dit_cfg::kTextDim, true);

  for (int i = 0; i < dit_cfg::kNumRefinerLayers; ++i) {
    const std::string pfx = "token_refiner.blocks." + std::to_string(i);
    auto& rb = ws.refiner_blocks[static_cast<std::size_t>(i)];
    rb.norm1_w = loader.load_bf16_vec(pfx + ".norm1.weight", dit_cfg::kDim, true);
    rb.norm2_w = loader.load_bf16_vec(pfx + ".norm2.weight", dit_cfg::kDim, true);
    rb.q_norm_w = loader.load_bf16_vec(pfx + ".attn.q_norm.weight", dit_cfg::kHeadDim, false);
    rb.k_norm_w = loader.load_bf16_vec(pfx + ".attn.k_norm.weight", dit_cfg::kHeadDim, false);
    rb.qkv_proj = loader.load_quant_linear(pfx + ".attn.qkv_proj", dit_cfg::kQkvOutDim, dit_cfg::kDim, false);
    rb.out_proj = loader.load_quant_linear(pfx + ".attn.out_proj", dit_cfg::kDim, dit_cfg::kInnerDim, false);
    rb.fc1 = loader.load_quant_linear(pfx + ".mlp.fc1", dit_cfg::kFfnGateUpDim, dit_cfg::kDim, false);
    rb.fc2 = loader.load_quant_linear(pfx + ".mlp.fc2", dit_cfg::kDim, dit_cfg::kFfnDim, false);
  }
  ws.refiner_final_norm_w = loader.load_bf16_vec("token_refiner.final_norm.weight", dit_cfg::kDim, true);

  for (int i = 0; i < dit_cfg::kNumLayers; ++i) {
    const std::string pfx = "blocks." + std::to_string(i);
    auto& blk = ws.blocks[static_cast<std::size_t>(i)];
    blk.norm1_w = loader.load_bf16_vec(pfx + ".norm1.weight", dit_cfg::kDim, true);
    blk.norm2_w = loader.load_bf16_vec(pfx + ".norm2.weight", dit_cfg::kDim, true);
    blk.q_norm_w = loader.load_bf16_vec(pfx + ".attn.q_norm.weight", dit_cfg::kHeadDim, false);
    blk.k_norm_w = loader.load_bf16_vec(pfx + ".attn.k_norm.weight", dit_cfg::kHeadDim, false);
    if (!has_adaln_cache) {
      blk.adaln_proj =
          loader.load_quant_linear(pfx + ".adaln_proj.linear", dit_cfg::kAdalnBlockOut, dit_cfg::kTimeEmbDim, true);
    }
    blk.qkv_proj = loader.load_quant_linear(pfx + ".attn.qkv_proj", dit_cfg::kQkvOutDim, dit_cfg::kDim, false);
    blk.out_proj = loader.load_quant_linear(pfx + ".attn.out_proj", dit_cfg::kDim, dit_cfg::kInnerDim, false);
    blk.fc1 = loader.load_quant_linear(pfx + ".mlp.fc1", dit_cfg::kFfnGateUpDim, dit_cfg::kDim, false);
    blk.fc2 = loader.load_quant_linear(pfx + ".mlp.fc2", dit_cfg::kDim, dit_cfg::kFfnDim, false);
  }

  if (has_adaln_cache) {
    ws.adaln_cache_blocks = loader.load_bf16_vec(
        "adaln_cache.blocks",
        static_cast<int64_t>(dit_cfg::kNumLayers) * ws.adaln_cache_num_t * dit_cfg::kAdalnBlockOut, true);
    ws.adaln_cache_final = loader.load_bf16_vec(
        "adaln_cache.final", static_cast<int64_t>(ws.adaln_cache_num_t) * dit_cfg::kAdalnFinalOut, true);
  } else {
    ws.final_adaln_proj =
        loader.load_quant_linear("final_layer.adaln_proj.linear", dit_cfg::kAdalnFinalOut, dit_cfg::kTimeEmbDim, true);
  }
  ws.final_norm_w = loader.load_bf16_vec("final_layer.norm.weight", dit_cfg::kDim, true);
  ws.final_video_out = loader.load_f32_linear("final_layer.video_out", dit_cfg::kVideoPatchDim, dit_cfg::kDim, true);
  ws.final_audio_out = loader.load_f32_linear("final_layer.audio_out", dit_cfg::kAudioPatchDim, dit_cfg::kDim, true);
}

std::size_t measure_weight_set_bytes(const SafeTensorsReader& reader) {
  WeightSet dummy{};
  SlabLoader dry_loader(reader, nullptr, nullptr);
  populate_weight_set(dry_loader, dummy);
  return align_up(dry_loader.bytes_used(), 4096);
}

std::unique_ptr<WeightSet> load_weight_set(const SafeTensorsReader& reader, const std::filesystem::path& norm_path,
                                           std::size_t slab_bytes, cudaStream_t stream) {
  auto ws = std::make_unique<WeightSet>();
  ws->ckpt_path = norm_path;
  ws->slab.alloc(slab_bytes);

  SlabLoader loader(reader, stream, ws->slab.data<uint8_t>());
  populate_weight_set(loader, *ws);
  loader.flush();

  if (ws->has_adaln_cache) {
    ws->adaln_t_values = reader.load_f32("adaln_cache.t_values");
    if (static_cast<int>(ws->adaln_t_values.size()) != ws->adaln_cache_num_t) {
      throw std::runtime_error("adaln_cache.t_values length mismatch");
    }
  }

  // Load or synthesize RoPE inverse frequencies (16 FP32 values).
  if (reader.has("rope.inv_freq") && reader.meta("rope.inv_freq").numel() == dit_cfg::kRopeFreqLen) {
    auto inv = reader.load_f32("rope.inv_freq");
    std::memcpy(ws->rope_inv_freq.data(), inv.data(), sizeof(ws->rope_inv_freq));
  } else {
    for (int j = 0; j < dit_cfg::kRopeFreqLen; ++j) {
      ws->rope_inv_freq[static_cast<std::size_t>(j)] =
          static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(2 * j) / 32.0));
    }
  }

  // Baker reorders `blocks.{0..49}.attn.qkv_proj` to contiguous [Q; K; V] ("split_qkv"), while
  // `token_refiner.blocks.{0,1}.attn.qkv_proj` retains native Megatron head-grouped [H, 3, D] layout
  // unless metadata explicitly indicates split_qkv for the refiner too.
  const std::string qkv_layout = reader.metadata("qkv_layout");
  ws->blocks_head_interleaved_qkv = (qkv_layout != "split_qkv");
  const std::string refiner_qkv_layout = reader.metadata("refiner_qkv_layout");
  ws->refiner_head_interleaved_qkv = (refiner_qkv_layout != "split_qkv");

  // Ensure all async H2D copies from mmap finish before SafeTensorsReader unmaps the file!
  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
  return ws;
}

// Persistent per-render workspace buffers (reused across renders so device pointers stay stable for CUDA Graphs).
struct WorkspaceBufs {
  DeviceBuffer d_h;                // [seq_len, 5376] BF16
  DeviceBuffer d_video_latents;    // [num_video_rows, 96] FP32
  DeviceBuffer d_audio_latents;    // [num_audio_rows, 32] FP32
  DeviceBuffer d_video_vel;        // [num_video_rows, 96] FP32
  DeviceBuffer d_audio_vel;        // [num_audio_rows, 32] FP32
  DeviceBuffer d_refined_text;     // [text_len, 5376] BF16
  DeviceBuffer d_rope_table;       // [seq_len, 96] BF16
  DeviceBuffer d_img_pos;          // [num_video_rows] int32
  DeviceBuffer d_audio_pos;        // [num_audio_rows] int32
  DeviceBuffer d_update_mask;      // [num_video_rows] uint8
  DeviceBuffer d_audio_update_mask;  // [num_audio_rows] uint8
  DeviceBuffer d_t_freq;             // [kFixedTimeBatch, 256] FP32
  DeviceBuffer d_inverse_indices;    // [seq_len] int32
  DeviceBuffer d_combined_indices;   // [seq_len] int32
  DeviceBuffer d_spark_masks;        // Optional [50 * spark_mask_u16_count] uint16 when reuse_mask == true
  DeviceBuffer d_step_adaln_blocks;  // Optional [50, kMaxCachedStepT, 96768] BF16 for precomputed AdaLN
  DeviceBuffer d_step_adaln_final;   // Optional [kMaxCachedStepT, 10752] BF16 for precomputed AdaLN
  DeviceBuffer d_delayed_scales;     // [50 * 3] FP32 delayed scales (norm1, norm2, swiglu)
  DeviceBuffer d_delayed_amax;       // [50 * 3] FP32 live next-step amax trackers
  DeviceBuffer d_attn_cache_fp8;     // Optional [num_cached, seq_len, 5376] FP8 for cross-step MSA cache
  DeviceBuffer d_attn_cache_scales;  // Optional [num_cached] FP32 per-layer scales for cross-step MSA cache

  void free_all() noexcept {
    d_h.free();
    d_video_latents.free();
    d_audio_latents.free();
    d_video_vel.free();
    d_audio_vel.free();
    d_refined_text.free();
    d_rope_table.free();
    d_img_pos.free();
    d_audio_pos.free();
    d_update_mask.free();
    d_audio_update_mask.free();
    d_t_freq.free();
    d_inverse_indices.free();
    d_combined_indices.free();
    d_spark_masks.free();
    d_step_adaln_blocks.free();
    d_step_adaln_final.free();
    d_delayed_scales.free();
    d_delayed_amax.free();
    d_attn_cache_fp8.free();
    d_attn_cache_scales.free();
  }
};

// Dispatch BF16 input through LinearWeight (handles both FP8 and BF16 transparently).
void run_linear_from_bf16(BlasEngine& blas, Arena& arena, const LinearWeight& w, int M, const __nv_bfloat16* x_bf16,
                          __nv_bfloat16* out_bf16, cudaStream_t stream) {
  if (M <= 0) return;
  if (w.is_fp8) {
    Arena::Scope scope(arena);
    auto* x_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(M) * w.K);
    auto* x_scale = arena.alloc<float>(1);
    quantize_bf16_to_fp8_tensor(x_bf16, x_fp8, x_scale, static_cast<int64_t>(M) * w.K, stream);
    blas.gemm_fp8_tn(M, w.N, w.K, x_fp8, x_scale, w.fp8.data, w.fp8.scale, out_bf16, w.bias, stream);
  } else {
    blas.gemm_bf16_tn(M, w.N, w.K, x_bf16, w.bf16.data, out_bf16, w.bias, stream);
  }
}

}  // namespace

struct MiniMaxH3DiT::Impl {
  std::unique_ptr<WeightSet> active;
  std::unique_ptr<WeightSet> standby;
  WorkspaceBufs ws;
  StepTimestepPack step_ts;
  std::vector<int32_t> last_uploaded_inv_idx;
  std::vector<int32_t> last_uploaded_comb_idx;
  std::filesystem::path empty_path;

  void load(const std::filesystem::path& fp8_ckpt_path, cudaStream_t stream) {
    const std::filesystem::path target = normalize_ckpt_path(fp8_ckpt_path);

    if (active && active->ckpt_path == target) {
      return;
    }

    // Fast path: < 1 ms Dual-Partition VRAM hot-swap (weights + captured CUDA Graphs stay resident!).
    if (standby && standby->ckpt_path == target) {
      auto t0 = std::chrono::steady_clock::now();
      std::swap(active, standby);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "[dit] Dual-partition hot-swap -> %s in %.3f ms (cached_graphs=%zu)\n",
                   active->ckpt_path.filename().c_str(), ms, active->graphs.size());
      return;
    }

    auto t0 = std::chrono::steady_clock::now();
    SafeTensorsReader reader;
    reader.open(target);
    const std::size_t needed_bytes = measure_weight_set_bytes(reader);

    // Release any previous standby slot first (Dual-Partition = active + 1 standby).
    if (standby) {
      standby.reset();
    }

    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    H3CUDA_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));

    if (active && total_vram >= kDualPartitionMinTotalVram &&
        free_vram < needed_bytes + kDualPartitionHeadroom &&
        (ws.d_attn_cache_fp8 || ws.d_attn_cache_scales)) {
      // Reclaim transient cross-step MSA cache first so dual-partition standby parking succeeds;
      // sample() will re-allocate d_attn_cache_fp8 cleanly within the remaining free VRAM.
      H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
      ws.d_attn_cache_fp8.free();
      ws.d_attn_cache_scales.free();
      H3CUDA_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    }

    if (active) {
      const bool can_park_standby =
          (total_vram >= kDualPartitionMinTotalVram) && (free_vram >= needed_bytes + kDualPartitionHeadroom);
      if (can_park_standby) {
        std::fprintf(stderr, "[dit] Parking %s in standby VRAM (%.2f GiB free, %.2f GiB needed)\n",
                     active->ckpt_path.filename().c_str(), static_cast<double>(free_vram) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(needed_bytes) / (1024.0 * 1024.0 * 1024.0));
        standby = std::move(active);
      } else {
        active.reset();
      }
    }

    active = load_weight_set(reader, target, needed_bytes, stream);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[dit] Loaded %s (%.2f GiB slab, blocks_interleaved=%d, refiner_interleaved=%d, adaln_cache_t=%d) in "
                 "%.2fs\n",
                 active->ckpt_path.filename().c_str(),
                 static_cast<double>(active->slab.bytes()) / (1024.0 * 1024.0 * 1024.0),
                 active->blocks_head_interleaved_qkv ? 1 : 0, active->refiner_head_interleaved_qkv ? 1 : 0,
                 active->has_adaln_cache ? active->adaln_cache_num_t : 0, sec);
  }

  void run_token_refiner(const RenderRequest& req, BlasEngine& blas, Arena& arena, cudaStream_t stream) {
    const int L = req.text_len;
    if (L <= 0) return;

    const WeightSet& w = *active;
    const int S_ref = static_cast<int>(align_up(static_cast<std::size_t>(L), dit_cfg::kSeqAlign));

    ws.d_refined_text.alloc(static_cast<std::size_t>(L) * dit_cfg::kDim * sizeof(__nv_bfloat16));

    Arena::Scope scope(arena);
    auto* text_in = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kTextDim);
    auto* ref_h = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kDim);

    H3CUDA_CUDA_CHECK(cudaMemsetAsync(text_in, 0, static_cast<std::size_t>(S_ref) * dit_cfg::kTextDim * sizeof(__nv_bfloat16),
                                    stream));
    H3CUDA_CUDA_CHECK(cudaMemcpyAsync(text_in, req.text_hidden.data(),
                                    static_cast<std::size_t>(L) * dit_cfg::kTextDim * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice, stream));

    // condition_proj: [S_ref, 5120] -> [S_ref, 5376] BF16 (+ bias), then zero padding rows [L..S_ref).
    run_linear_from_bf16(blas, arena, w.condition_proj, S_ref, text_in, ref_h, stream);
    if (S_ref > L) {
      H3CUDA_CUDA_CHECK(cudaMemsetAsync(ref_h + static_cast<std::size_t>(L) * dit_cfg::kDim, 0,
                                      static_cast<std::size_t>(S_ref - L) * dit_cfg::kDim * sizeof(__nv_bfloat16),
                                      stream));
    }

    // 2-layer Token Refiner (no AdaLN, no RoPE, bidirectional varlen dense attention over [0..L)).
    for (int i = 0; i < dit_cfg::kNumRefinerLayers; ++i) {
      const auto& rb = w.refiner_blocks[static_cast<std::size_t>(i)];

      // Self-Attention sub-block
      {
        Arena::Scope attn_scope(arena);
        auto* norm_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kDim);
        auto* qkv = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kQkvOutDim);
        auto* Q = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kInnerDim);
        auto* K = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kInnerDim);
        auto* V = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kInnerDim);
        auto* attn_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kInnerDim);
        auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kDim);

        rmsnorm_bf16(ref_h, rb.norm1_w, norm_out, S_ref, dit_cfg::kDim, dit_cfg::kNormEps, stream);
        run_linear_from_bf16(blas, arena, rb.qkv_proj, S_ref, norm_out, qkv, stream);
        qkv_split_qknorm_rope_bf16(qkv, rb.q_norm_w, rb.k_norm_w, /*rope_table=*/nullptr, /*rot_dim=*/0, Q, K, V, S_ref,
                                   dit_cfg::kNumHeads, dit_cfg::kHeadDim, dit_cfg::kNormEps,
                                   w.refiner_head_interleaved_qkv, stream);
        attend_dense_sm120(Q, K, V, attn_out, /*B=*/1, /*S_q=*/S_ref, /*S_k=*/S_ref, dit_cfg::kNumHeads,
                           dit_cfg::kNumHeads, dit_cfg::kHeadDim, /*valid_len=*/L, /*causal=*/false, arena, stream);
        run_linear_from_bf16(blas, arena, rb.out_proj, S_ref, attn_out, proj_out, stream);
        residual_add_bf16(ref_h, proj_out, static_cast<int64_t>(L) * dit_cfg::kDim, stream);
      }

      // SwiGLU MLP sub-block
      {
        Arena::Scope mlp_scope(arena);
        auto* norm_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kDim);
        auto* fc1_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kFfnGateUpDim);
        auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kDim);

        rmsnorm_bf16(ref_h, rb.norm2_w, norm_out, S_ref, dit_cfg::kDim, dit_cfg::kNormEps, stream);
        run_linear_from_bf16(blas, arena, rb.fc1, S_ref, norm_out, fc1_out, stream);
        if (rb.fc2.is_fp8) {
          auto* mid_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(S_ref) * dit_cfg::kFfnDim);
          auto* mid_scale = arena.alloc<float>(1);
          swiglu_to_fp8(fc1_out, mid_fp8, mid_scale, S_ref, dit_cfg::kFfnDim, stream);
          blas.gemm_fp8_tn(S_ref, dit_cfg::kDim, dit_cfg::kFfnDim, mid_fp8, mid_scale, rb.fc2.fp8.data,
                           rb.fc2.fp8.scale, proj_out, rb.fc2.bias, stream);
        } else {
          auto* mid_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S_ref) * dit_cfg::kFfnDim);
          swiglu_bf16(fc1_out, mid_bf16, S_ref, dit_cfg::kFfnDim, stream);
          blas.gemm_bf16_tn(S_ref, dit_cfg::kDim, dit_cfg::kFfnDim, mid_bf16, rb.fc2.bf16.data, proj_out, rb.fc2.bias,
                            stream);
        }
        residual_add_bf16(ref_h, proj_out, static_cast<int64_t>(L) * dit_cfg::kDim, stream);
      }
    }

    // Final norm over the valid L text rows into persistent ws.d_refined_text [L, 5376].
    rmsnorm_bf16(ref_h, w.refiner_final_norm_w, ws.d_refined_text.data<__nv_bfloat16>(), L, dit_cfg::kDim,
                 dit_cfg::kNormEps, stream);
  }

  void run_dit_forward_eager(const PackedGrid& g, const SparkConfig& spark_cfg, bool use_spark,
                             bool compute_spark_mask, bool use_delayed_scales, float skip_softmax_tau,
                             int attn_cache_mode, int attn_cache_layers, std::size_t spark_mask_stride,
                             BlasEngine& blas, Arena& arena, cudaStream_t stream) {
    const WeightSet& w = *active;
    const int seq_len = g.seq_len;
    const int used_len = g.used_len;
    const int text_len = g.text_len;
    const int num_video_rows = g.cond_rows + g.video_rows;
    const int num_audio_rows = g.cond_audio_rows + g.audio_rows;
    constexpr int M_t = dit_cfg::kFixedTimeBatch;

    Arena::Scope step_scope(arena);

    // 1. FP32 MiniMaxH3TimeEmbedder (skipped when precomputed AdaLN cache is active).
    __nv_bfloat16* t_emb_silu = nullptr;
    __nv_fp8_e4m3* t_emb_silu_fp8 = nullptr;
    float* t_emb_silu_scale = nullptr;
    if (!w.has_adaln_cache) {
      auto* t_hidden = arena.alloc<float>(static_cast<std::size_t>(M_t) * dit_cfg::kTimeHiddenDim);
      auto* t_emb_f32 = arena.alloc<float>(static_cast<std::size_t>(M_t) * dit_cfg::kTimeEmbDim);
      t_emb_silu = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(M_t) * dit_cfg::kTimeEmbDim);
      t_emb_silu_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(M_t) * dit_cfg::kTimeEmbDim);
      t_emb_silu_scale = arena.alloc<float>(1);

      blas.gemm_f32_tn(M_t, dit_cfg::kTimeHiddenDim, dit_cfg::kFreqDim, ws.d_t_freq.data<float>(),
                       w.time_proj_in.weight, t_hidden, w.time_proj_in.bias, stream);
      silu_f32(t_hidden, t_hidden, static_cast<int64_t>(M_t) * dit_cfg::kTimeHiddenDim, stream);
      blas.gemm_f32_tn(M_t, dit_cfg::kTimeEmbDim, dit_cfg::kTimeHiddenDim, t_hidden, w.time_proj_out.weight, t_emb_f32,
                       w.time_proj_out.bias, stream);
      silu_f32_to_bf16(t_emb_f32, t_emb_silu, static_cast<int64_t>(M_t) * dit_cfg::kTimeEmbDim, stream);
      quantize_bf16_to_fp8_tensor(t_emb_silu, t_emb_silu_fp8, t_emb_silu_scale,
                                  static_cast<int64_t>(M_t) * dit_cfg::kTimeEmbDim, stream);
    }

    // 2. Patch projections (FP32) + BF16 scatter into d_h [seq_len, 5376].
    __nv_bfloat16* d_h = ws.d_h.data<__nv_bfloat16>();
    H3CUDA_CUDA_CHECK(
        cudaMemsetAsync(d_h, 0, static_cast<std::size_t>(seq_len) * dit_cfg::kDim * sizeof(__nv_bfloat16), stream));
    if (text_len > 0) {
      H3CUDA_CUDA_CHECK(cudaMemcpyAsync(d_h, ws.d_refined_text.data<__nv_bfloat16>(),
                                      static_cast<std::size_t>(text_len) * dit_cfg::kDim * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToDevice, stream));
    }
    if (num_video_rows > 0) {
      Arena::Scope emb_scope(arena);
      auto* vid_f32 = arena.alloc<float>(static_cast<std::size_t>(num_video_rows) * dit_cfg::kDim);
      blas.gemm_f32_tn(num_video_rows, dit_cfg::kDim, dit_cfg::kVideoPatchDim, ws.d_video_latents.data<float>(),
                       w.video_patch_proj.weight, vid_f32, w.video_patch_proj.bias, stream);
      cast_f32_to_bf16_scatter_rows(vid_f32, ws.d_img_pos.data<int32_t>(), d_h, num_video_rows, dit_cfg::kDim, stream);
    }
    if (num_audio_rows > 0) {
      Arena::Scope emb_scope(arena);
      auto* aud_f32 = arena.alloc<float>(static_cast<std::size_t>(num_audio_rows) * dit_cfg::kDim);
      blas.gemm_f32_tn(num_audio_rows, dit_cfg::kDim, dit_cfg::kAudioPatchDim, ws.d_audio_latents.data<float>(),
                       w.audio_patch_proj.weight, aud_f32, w.audio_patch_proj.bias, stream);
      cast_f32_to_bf16_scatter_rows(aud_f32, ws.d_audio_pos.data<int32_t>(), d_h, num_audio_rows, dit_cfg::kDim, stream);
    }

    const int32_t* d_combined_idx = ws.d_combined_indices.data<int32_t>();
    const int32_t* d_inverse_idx = ws.d_inverse_indices.data<int32_t>();
    const __nv_bfloat16* d_rope = ws.d_rope_table.data<__nv_bfloat16>();
    uint16_t* d_spark_masks =
        (use_spark && spark_cfg.reuse_mask && spark_mask_stride > 0 && ws.d_spark_masks)
            ? ws.d_spark_masks.data<uint16_t>()
            : nullptr;

    // Reusable per-block AdaLN chunk buffer [M_t * 3, 6 * 5376] BF16 (~3.1 MB, unused with precomputed cache) + scale.
    __nv_bfloat16* adaln_scratch =
        w.has_adaln_cache ? nullptr : arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(M_t) * dit_cfg::kAdalnBlockOut);
    auto* act_scale = arena.alloc<float>(1);

    float* d_del_scales = ws.d_delayed_scales.data<float>();
    float* d_del_amax = ws.d_delayed_amax.data<float>();
    constexpr float kDelayedHeadroom = 1.25f;

    // 3. 50 MiniMax-H3 DiT Blocks (tight Arena::Scope per sub-step for minimal peak VRAM).
    // On delayed-scale steps, keep one persistent FP8 activation scratch [seq_len, 5376] across blocks
    // so gated residual add fuses directly with the next sub-block/layer RMSNorm+AdaLN+FP8 quant.
    {
      Arena::Scope blocks_scope(arena);
      __nv_fp8_e4m3* shared_act_fp8 =
          use_delayed_scales ? arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim)
                             : nullptr;
      bool qkv_act_ready = false;

      for (int layer = 0; layer < dit_cfg::kNumLayers; ++layer) {
        const auto& blk = w.blocks[static_cast<std::size_t>(layer)];
        float* l_scales = d_del_scales + layer * 3;
        float* l_amax = d_del_amax + layer * 3;

        // AdaLN modulation: either direct slice from precomputed step buffer (0 GEMMs) or runtime GEMM.
        const __nv_bfloat16* adaln_chunks = nullptr;
        if (w.has_adaln_cache) {
          adaln_chunks = ws.d_step_adaln_blocks.data<__nv_bfloat16>() +
                         static_cast<std::size_t>(layer) * kMaxCachedStepT * dit_cfg::kAdalnBlockOut;
        } else {
          if (blk.adaln_proj.is_fp8) {
            blas.gemm_fp8_tn(M_t, dit_cfg::kAdalnBlockOut, dit_cfg::kTimeEmbDim, t_emb_silu_fp8, t_emb_silu_scale,
                             blk.adaln_proj.fp8.data, blk.adaln_proj.fp8.scale, adaln_scratch, blk.adaln_proj.bias,
                             stream);
          } else {
            blas.gemm_bf16_tn(M_t, dit_cfg::kAdalnBlockOut, dit_cfg::kTimeEmbDim, t_emb_silu, blk.adaln_proj.bf16.data,
                              adaln_scratch, blk.adaln_proj.bias, stream);
          }
          adaln_chunks = adaln_scratch;
        }

        const bool fuse_msa_to_mlp = use_delayed_scales && blk.fc2.is_fp8 && blk.fc1.is_fp8;
        const int attn_cache_end = kAttnCacheStart + attn_cache_layers;
        const bool layer_in_cache =
            (attn_cache_layers > 0) && (layer >= kAttnCacheStart) && (layer < attn_cache_end);
        const bool store_msa_cache = (attn_cache_mode == 1) && layer_in_cache;
        const bool reuse_msa_cache = (attn_cache_mode == 2) && layer_in_cache;

        // --- MSA sub-block ---
        {
          Arena::Scope msa_scope(arena);
          if (reuse_msa_cache) {
            qkv_act_ready = false;
            auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
            const int cache_slot = layer - kAttnCacheStart;
            const auto* cache_slot_fp8 =
                ws.d_attn_cache_fp8.data<__nv_fp8_e4m3>() +
                static_cast<std::size_t>(cache_slot) * static_cast<std::size_t>(seq_len) * dit_cfg::kDim;
            const float* cache_slot_scale = ws.d_attn_cache_scales.data<float>() + cache_slot;
            dequant_fp8_to_bf16(cache_slot_fp8, cache_slot_scale, proj_out,
                                static_cast<int64_t>(seq_len) * dit_cfg::kDim, stream);
            if (fuse_msa_to_mlp) {
              residual_gate_add_rmsnorm_adaln_fp8_delayed(
                  d_h, proj_out, adaln_chunks, /*gate_chunk_offset=*/2, blk.norm2_w, adaln_chunks,
                  /*next_chunk_offset=*/3, d_combined_idx, shared_act_fp8, l_scales + 1, l_amax + 1, seq_len,
                  dit_cfg::kDim, dit_cfg::kNormEps, stream);
            } else {
              residual_adaln_gate_add_bf16(d_h, proj_out, adaln_chunks, d_combined_idx, /*gate_chunk_offset=*/2,
                                           seq_len, dit_cfg::kDim, stream);
            }
          } else {
            uint16_t* layer_mask =
                d_spark_masks ? (d_spark_masks + static_cast<std::size_t>(layer) * spark_mask_stride) : nullptr;
            const bool need_spark_means =
                use_spark && (compute_spark_mask || (layer_mask == nullptr) || !spark_cfg.reuse_mask);
            const int q_pad_align = use_spark ? 64 : 128;

            // Allocate prepped FP8 Q/K/V (+ optional Spark block means) before qkv_scope so qkv_buf frees before attention.
            const PreppedQkvFp8 prepped = alloc_prepped_qkv_fp8(
                seq_len, dit_cfg::kNumHeads, dit_cfg::kHeadDim, used_len, q_pad_align, need_spark_means, arena);

            // Inner scope A: norm+mod -> qkv_proj -> fused split+qknorm+rope->FP8 (frees qkv buffers before attention!).
            {
              Arena::Scope qkv_scope(arena);
              const bool use_split_qkv =
                  !w.blocks_head_interleaved_qkv && blk.qkv_proj.is_fp8 && ((seq_len & 63) == 0);
              if (use_split_qkv) {
                __nv_fp8_e4m3* act_fp8 =
                    use_delayed_scales ? shared_act_fp8
                                       : arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
                const float* qkv_scale_ptr = act_scale;
                if (use_delayed_scales) {
                  if (!qkv_act_ready) {
                    rmsnorm_adaln_modulate_fp8_delayed(d_h, blk.norm1_w, adaln_chunks, d_combined_idx,
                                                       /*chunk_offset=*/0, act_fp8, l_scales + 0, l_amax + 0, seq_len,
                                                       dit_cfg::kDim, dit_cfg::kNormEps, stream);
                  }
                  qkv_act_ready = false;
                  qkv_scale_ptr = l_scales + 0;
                } else {
                  rmsnorm_adaln_modulate_fp8(d_h, blk.norm1_w, adaln_chunks, d_combined_idx, /*chunk_offset=*/0,
                                             act_fp8, act_scale, seq_len, dit_cfg::kDim, dit_cfg::kNormEps, stream);
                  seed_delayed_fp8_scale(act_scale, l_scales + 0, kDelayedHeadroom, stream);
                }

                const std::size_t slice_w_elems =
                    static_cast<std::size_t>(dit_cfg::kInnerDim) * static_cast<std::size_t>(dit_cfg::kDim);
                const __nv_fp8_e4m3* w_q = blk.qkv_proj.fp8.data;
                const __nv_fp8_e4m3* w_k = w_q + slice_w_elems;
                const __nv_fp8_e4m3* w_v = w_k + slice_w_elems;
                const __nv_bfloat16* b_q = blk.qkv_proj.bias;
                const __nv_bfloat16* b_k = b_q ? (b_q + dit_cfg::kInnerDim) : nullptr;
                const __nv_bfloat16* b_v = b_q ? (b_q + 2 * dit_cfg::kInnerDim) : nullptr;

                // 1. V projection (contiguous [seq_len, 7168] BF16 = 1.06 GB -> exact global per-channel V_fp8_T, then freed!).
                {
                  Arena::Scope v_scope(arena);
                  auto* v_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kInnerDim);
                  blas.gemm_fp8_tn(seq_len, dit_cfg::kInnerDim, dit_cfg::kDim, act_fp8, qkv_scale_ptr, w_v,
                                   blk.qkv_proj.fp8.scale, v_buf, b_v, stream);
                  v_to_fp8_transpose_d128_sm120(v_buf, prepped, arena, stream);
                }

                // 2. L2-hot chunked Q and K projections (36.7 MB chunk stays resident in Blackwell 128 MiB L2!).
                {
                  Arena::Scope qk_scope(arena);
                  const int chunk_alloc = std::min(seq_len, kQkvChunkM);
                  auto* qk_chunk =
                      arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(chunk_alloc) * dit_cfg::kInnerDim);
                  for (int m0 = 0; m0 < seq_len; m0 += kQkvChunkM) {
                    const int cm = std::min(kQkvChunkM, seq_len - m0);
                    blas.gemm_fp8_tn(cm, dit_cfg::kInnerDim, dit_cfg::kDim,
                                     act_fp8 + static_cast<std::size_t>(m0) * dit_cfg::kDim, qkv_scale_ptr, w_q,
                                     blk.qkv_proj.fp8.scale, qk_chunk, b_q, stream);
                    q_qknorm_rope_to_fp8_chunk_d128_sm120(qk_chunk, blk.q_norm_w, d_rope, dit_cfg::kRotDim,
                                                          dit_cfg::kNormEps, m0, cm, prepped, stream);
                  }
                  for (int m0 = 0; m0 < seq_len; m0 += kQkvChunkM) {
                    const int cm = std::min(kQkvChunkM, seq_len - m0);
                    blas.gemm_fp8_tn(cm, dit_cfg::kInnerDim, dit_cfg::kDim,
                                     act_fp8 + static_cast<std::size_t>(m0) * dit_cfg::kDim, qkv_scale_ptr, w_k,
                                     blk.qkv_proj.fp8.scale, qk_chunk, b_k, stream);
                    k_qknorm_rope_to_fp8_chunk_d128_sm120(qk_chunk, blk.k_norm_w, d_rope, dit_cfg::kRotDim,
                                                          dit_cfg::kNormEps, m0, cm, prepped, stream);
                  }
                }
              } else {
                auto* qkv_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kQkvOutDim);
                if (blk.qkv_proj.is_fp8) {
                  Arena::Scope act_scope(arena);
                  __nv_fp8_e4m3* act_fp8 =
                      use_delayed_scales ? shared_act_fp8
                                         : arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
                  const float* qkv_scale_ptr = act_scale;
                  if (use_delayed_scales) {
                    if (!qkv_act_ready) {
                      rmsnorm_adaln_modulate_fp8_delayed(d_h, blk.norm1_w, adaln_chunks, d_combined_idx,
                                                         /*chunk_offset=*/0, act_fp8, l_scales + 0, l_amax + 0, seq_len,
                                                         dit_cfg::kDim, dit_cfg::kNormEps, stream);
                    }
                    qkv_act_ready = false;
                    qkv_scale_ptr = l_scales + 0;
                  } else {
                    rmsnorm_adaln_modulate_fp8(d_h, blk.norm1_w, adaln_chunks, d_combined_idx, /*chunk_offset=*/0,
                                               act_fp8, act_scale, seq_len, dit_cfg::kDim, dit_cfg::kNormEps, stream);
                    seed_delayed_fp8_scale(act_scale, l_scales + 0, kDelayedHeadroom, stream);
                  }
                  blas.gemm_fp8_tn(seq_len, dit_cfg::kQkvOutDim, dit_cfg::kDim, act_fp8, qkv_scale_ptr,
                                   blk.qkv_proj.fp8.data, blk.qkv_proj.fp8.scale, qkv_buf, blk.qkv_proj.bias, stream);
                } else {
                  qkv_act_ready = false;
                  Arena::Scope act_scope(arena);
                  auto* act_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
                  rmsnorm_adaln_modulate_bf16(d_h, blk.norm1_w, adaln_chunks, d_combined_idx, /*chunk_offset=*/0,
                                              /*num_chunks_per_group=*/6, act_bf16, seq_len, dit_cfg::kDim,
                                              dit_cfg::kNormEps, stream);
                  blas.gemm_bf16_tn(seq_len, dit_cfg::kQkvOutDim, dit_cfg::kDim, act_bf16, blk.qkv_proj.bf16.data,
                                    qkv_buf, blk.qkv_proj.bias, stream);
                }
                qkv_split_qknorm_rope_to_fp8_sm120(qkv_buf, blk.q_norm_w, blk.k_norm_w, d_rope, dit_cfg::kRotDim,
                                                   dit_cfg::kNormEps, w.blocks_head_interleaved_qkv, prepped, arena,
                                                   stream);
              }
            }

            // Inner scope B: Blackwell sm_120a Dense or Spark attention directly from FP8 -> out_proj -> gated residual add.
            {
              Arena::Scope out_scope(arena);
              auto* attn_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kInnerDim);
              float* attn_out_scale = blk.out_proj.is_fp8 ? act_scale : nullptr;
              if (use_spark) {
                attend_spark_fp8_prepped_sm120(prepped, attn_out, spark_cfg, layer_mask, compute_spark_mask,
                                               attn_out_scale, arena, stream, &blas);
              } else {
                attend_dense_fp8_prepped_sm120(prepped, attn_out, attn_out_scale, stream, skip_softmax_tau);
              }

              // Prepped Q/K/V FP8 slab (3 * H * S * 128 >= 21504 * S bytes) is now dead: alias attn_fp8 + proj_out
              // (<= 17920 * S bytes) directly into the dead Q/K/V slab for ZERO extra Arena growth!
              Arena post_attn_view = Arena::make_view(prepped.Q_fp8, prepped.qkv_slab_bytes);
              Arena& out_arena = (prepped.qkv_slab_bytes >=
                                  static_cast<std::size_t>(seq_len) * (dit_cfg::kInnerDim + 2 * dit_cfg::kDim) + 512)
                                     ? post_attn_view
                                     : arena;

              if (blk.out_proj.is_fp8) {
                auto* attn_fp8 =
                    out_arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(seq_len) * dit_cfg::kInnerDim);
                quantize_bf16_to_fp8_prescaled_sm120(attn_out, attn_fp8, act_scale,
                                                     static_cast<int64_t>(seq_len) * dit_cfg::kInnerDim, stream);
                const bool use_fused_out =
                    !store_msa_cache && !fuse_msa_to_mlp &&
                    supports_fp8_gemm_fused_epilogue_sm120(seq_len, dit_cfg::kDim, dit_cfg::kInnerDim, attn_fp8,
                                                           blk.out_proj.fp8.data, d_h);
                if (use_fused_out) {
                  fp8_gemm_adaln_gate_add_sm120(seq_len, dit_cfg::kDim, dit_cfg::kInnerDim, attn_fp8, act_scale,
                                                blk.out_proj.fp8.data, blk.out_proj.fp8.scale, blk.out_proj.bias,
                                                adaln_chunks, d_combined_idx, /*gate_chunk_offset=*/2, d_h, stream);
                } else {
                  auto* proj_out = out_arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
                  blas.gemm_fp8_tn(seq_len, dit_cfg::kDim, dit_cfg::kInnerDim, attn_fp8, act_scale,
                                   blk.out_proj.fp8.data, blk.out_proj.fp8.scale, proj_out, blk.out_proj.bias, stream);
                  if (store_msa_cache) {
                    const int cache_slot = layer - kAttnCacheStart;
                    auto* cache_slot_fp8 =
                        ws.d_attn_cache_fp8.data<__nv_fp8_e4m3>() +
                        static_cast<std::size_t>(cache_slot) * static_cast<std::size_t>(seq_len) * dit_cfg::kDim;
                    float* cache_slot_scale = ws.d_attn_cache_scales.data<float>() + cache_slot;
                    quantize_bf16_to_fp8_tensor(proj_out, cache_slot_fp8, cache_slot_scale,
                                                static_cast<int64_t>(seq_len) * dit_cfg::kDim, stream);
                  }
                  if (fuse_msa_to_mlp) {
                    residual_gate_add_rmsnorm_adaln_fp8_delayed(
                        d_h, proj_out, adaln_chunks, /*gate_chunk_offset=*/2, blk.norm2_w, adaln_chunks,
                        /*next_chunk_offset=*/3, d_combined_idx, shared_act_fp8, l_scales + 1, l_amax + 1, seq_len,
                        dit_cfg::kDim, dit_cfg::kNormEps, stream);
                  } else {
                    residual_adaln_gate_add_bf16(d_h, proj_out, adaln_chunks, d_combined_idx, /*gate_chunk_offset=*/2,
                                                 seq_len, dit_cfg::kDim, stream);
                  }
                }
              } else {
                auto* proj_out = out_arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
                blas.gemm_bf16_tn(seq_len, dit_cfg::kDim, dit_cfg::kInnerDim, attn_out, blk.out_proj.bf16.data,
                                  proj_out, blk.out_proj.bias, stream);
                if (store_msa_cache) {
                  const int cache_slot = layer - kAttnCacheStart;
                  auto* cache_slot_fp8 =
                      ws.d_attn_cache_fp8.data<__nv_fp8_e4m3>() +
                      static_cast<std::size_t>(cache_slot) * static_cast<std::size_t>(seq_len) * dit_cfg::kDim;
                  float* cache_slot_scale = ws.d_attn_cache_scales.data<float>() + cache_slot;
                  quantize_bf16_to_fp8_tensor(proj_out, cache_slot_fp8, cache_slot_scale,
                                              static_cast<int64_t>(seq_len) * dit_cfg::kDim, stream);
                }
                if (fuse_msa_to_mlp) {
                  residual_gate_add_rmsnorm_adaln_fp8_delayed(
                      d_h, proj_out, adaln_chunks, /*gate_chunk_offset=*/2, blk.norm2_w, adaln_chunks,
                      /*next_chunk_offset=*/3, d_combined_idx, shared_act_fp8, l_scales + 1, l_amax + 1, seq_len,
                      dit_cfg::kDim, dit_cfg::kNormEps, stream);
                } else {
                  residual_adaln_gate_add_bf16(d_h, proj_out, adaln_chunks, d_combined_idx, /*gate_chunk_offset=*/2,
                                               seq_len, dit_cfg::kDim, stream);
                }
              }
            }
          }
        }

        // --- MLP sub-block ---
        {
          Arena::Scope mlp_scope(arena);
          if (blk.fc2.is_fp8) {
            auto* mlp_fp8 = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(seq_len) * dit_cfg::kFfnDim);
            auto* swiglu_exact_scale = arena.alloc<float>(1);
            const float* swiglu_scale_ptr = act_scale;
            {
              Arena::Scope fc1_scope(arena);
              if (blk.fc1.is_fp8) {
                __nv_fp8_e4m3* act_fp8 =
                    use_delayed_scales ? shared_act_fp8
                                       : arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
                const float* fc1_scale_ptr = act_scale;
                if (use_delayed_scales) {
                  if (!fuse_msa_to_mlp) {
                    rmsnorm_adaln_modulate_fp8_delayed(d_h, blk.norm2_w, adaln_chunks, d_combined_idx,
                                                       /*chunk_offset=*/3, act_fp8, l_scales + 1, l_amax + 1, seq_len,
                                                       dit_cfg::kDim, dit_cfg::kNormEps, stream);
                  }
                  fc1_scale_ptr = l_scales + 1;
                } else {
                  rmsnorm_adaln_modulate_fp8(d_h, blk.norm2_w, adaln_chunks, d_combined_idx, /*chunk_offset=*/3,
                                             act_fp8, act_scale, seq_len, dit_cfg::kDim, dit_cfg::kNormEps, stream);
                  seed_delayed_fp8_scale(act_scale, l_scales + 1, kDelayedHeadroom, stream);
                }

                const bool use_fused_swiglu = supports_fp8_dual_swiglu_sm120(
                    seq_len, dit_cfg::kFfnDim, dit_cfg::kDim, act_fp8, blk.fc1.fp8.data, mlp_fp8);
                if (use_fused_swiglu && use_delayed_scales) {
                  // Fused sm_120a TMA DualSwiGLU -> FP8 (delayed scale): eliminates 4.22 GB fc1_out completely!
                  fp8_dual_swiglu_delayed_sm120(seq_len, dit_cfg::kFfnDim, dit_cfg::kDim, act_fp8, fc1_scale_ptr,
                                                blk.fc1.fp8.data, blk.fc1.fp8.scale, blk.fc1.bias, mlp_fp8,
                                                l_scales + 2, l_amax + 2, 448.0f * 0.80f, stream);
                  swiglu_scale_ptr = l_scales + 2;
                } else if (use_fused_swiglu) {
                  // Step 0 calibration: fused DualSwiGLU -> BF16 [S, 14336] + exact scale (halves peak vs fc1_out!).
                  auto* mlp_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kFfnDim);
                  fp8_dual_swiglu_bf16_sm120(seq_len, dit_cfg::kFfnDim, dit_cfg::kDim, act_fp8, fc1_scale_ptr,
                                             blk.fc1.fp8.data, blk.fc1.fp8.scale, blk.fc1.bias, mlp_bf16,
                                             swiglu_exact_scale, stream);
                  quantize_bf16_to_fp8_prescaled_sm120(mlp_bf16, mlp_fp8, swiglu_exact_scale,
                                                       static_cast<int64_t>(seq_len) * dit_cfg::kFfnDim, stream);
                  seed_delayed_fp8_scale(swiglu_exact_scale, l_scales + 2, kDelayedHeadroom, stream);
                  swiglu_scale_ptr = swiglu_exact_scale;
                } else {
                  auto* fc1_out =
                      arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kFfnGateUpDim);
                  blas.gemm_fp8_tn(seq_len, dit_cfg::kFfnGateUpDim, dit_cfg::kDim, act_fp8, fc1_scale_ptr,
                                   blk.fc1.fp8.data, blk.fc1.fp8.scale, fc1_out, blk.fc1.bias, stream);
                  if (use_delayed_scales) {
                    swiglu_to_fp8_delayed(fc1_out, mlp_fp8, l_scales + 2, l_amax + 2, seq_len, dit_cfg::kFfnDim,
                                          stream);
                    swiglu_scale_ptr = l_scales + 2;
                  } else {
                    swiglu_to_fp8(fc1_out, mlp_fp8, act_scale, seq_len, dit_cfg::kFfnDim, stream);
                    seed_delayed_fp8_scale(act_scale, l_scales + 2, kDelayedHeadroom, stream);
                  }
                }
              } else {
                auto* fc1_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kFfnGateUpDim);
                auto* act_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
                rmsnorm_adaln_modulate_bf16(d_h, blk.norm2_w, adaln_chunks, d_combined_idx, /*chunk_offset=*/3,
                                            /*num_chunks_per_group=*/6, act_bf16, seq_len, dit_cfg::kDim,
                                            dit_cfg::kNormEps, stream);
                blas.gemm_bf16_tn(seq_len, dit_cfg::kFfnGateUpDim, dit_cfg::kDim, act_bf16, blk.fc1.bf16.data, fc1_out,
                                  blk.fc1.bias, stream);
                if (use_delayed_scales) {
                  swiglu_to_fp8_delayed(fc1_out, mlp_fp8, l_scales + 2, l_amax + 2, seq_len, dit_cfg::kFfnDim, stream);
                  swiglu_scale_ptr = l_scales + 2;
                } else {
                  swiglu_to_fp8(fc1_out, mlp_fp8, act_scale, seq_len, dit_cfg::kFfnDim, stream);
                  seed_delayed_fp8_scale(act_scale, l_scales + 2, kDelayedHeadroom, stream);
                }
              }
            }

            const bool next_skips_msa = (attn_cache_mode == 2) && (attn_cache_layers > 0) &&
                                        ((layer + 1) >= kAttnCacheStart) && ((layer + 1) < attn_cache_end);
            const bool fuse_mlp_to_next_msa = use_delayed_scales && w.has_adaln_cache &&
                                              (layer + 1 < dit_cfg::kNumLayers) && !next_skips_msa &&
                                              w.blocks[static_cast<std::size_t>(layer + 1)].qkv_proj.is_fp8;
            const bool use_fused_fc2 =
                !fuse_mlp_to_next_msa &&
                supports_fp8_gemm_fused_epilogue_sm120(seq_len, dit_cfg::kDim, dit_cfg::kFfnDim, mlp_fp8,
                                                       blk.fc2.fp8.data, d_h);
            if (use_fused_fc2) {
              fp8_gemm_adaln_gate_add_sm120(seq_len, dit_cfg::kDim, dit_cfg::kFfnDim, mlp_fp8, swiglu_scale_ptr,
                                            blk.fc2.fp8.data, blk.fc2.fp8.scale, blk.fc2.bias, adaln_chunks,
                                            d_combined_idx, /*gate_chunk_offset=*/5, d_h, stream);
            } else {
              auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
              blas.gemm_fp8_tn(seq_len, dit_cfg::kDim, dit_cfg::kFfnDim, mlp_fp8, swiglu_scale_ptr, blk.fc2.fp8.data,
                               blk.fc2.fp8.scale, proj_out, blk.fc2.bias, stream);
              if (fuse_mlp_to_next_msa) {
                const auto& next_blk = w.blocks[static_cast<std::size_t>(layer + 1)];
                const __nv_bfloat16* adaln_next =
                    ws.d_step_adaln_blocks.data<__nv_bfloat16>() +
                    static_cast<std::size_t>(layer + 1) * kMaxCachedStepT * dit_cfg::kAdalnBlockOut;
                float* next_l_scales = d_del_scales + (layer + 1) * 3;
                float* next_l_amax = d_del_amax + (layer + 1) * 3;
                residual_gate_add_rmsnorm_adaln_fp8_delayed(
                    d_h, proj_out, adaln_chunks, /*gate_chunk_offset=*/5, next_blk.norm1_w, adaln_next,
                    /*next_chunk_offset=*/0, d_combined_idx, shared_act_fp8, next_l_scales + 0, next_l_amax + 0,
                    seq_len, dit_cfg::kDim, dit_cfg::kNormEps, stream);
                qkv_act_ready = true;
              } else {
                residual_adaln_gate_add_bf16(d_h, proj_out, adaln_chunks, d_combined_idx, /*gate_chunk_offset=*/5,
                                             seq_len, dit_cfg::kDim, stream);
              }
            }
          } else {
            auto* mlp_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kFfnDim);
            {
              Arena::Scope fc1_scope(arena);
              auto* fc1_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kFfnGateUpDim);
              auto* act_bf16 = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
              rmsnorm_adaln_modulate_bf16(d_h, blk.norm2_w, adaln_chunks, d_combined_idx, /*chunk_offset=*/3,
                                          /*num_chunks_per_group=*/6, act_bf16, seq_len, dit_cfg::kDim,
                                          dit_cfg::kNormEps, stream);
              run_linear_from_bf16(blas, arena, blk.fc1, seq_len, act_bf16, fc1_out, stream);
              swiglu_bf16(fc1_out, mlp_bf16, seq_len, dit_cfg::kFfnDim, stream);
            }
            auto* proj_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(seq_len) * dit_cfg::kDim);
            blas.gemm_bf16_tn(seq_len, dit_cfg::kDim, dit_cfg::kFfnDim, mlp_bf16, blk.fc2.bf16.data, proj_out,
                              blk.fc2.bias, stream);
            residual_adaln_gate_add_bf16(d_h, proj_out, adaln_chunks, d_combined_idx, /*gate_chunk_offset=*/5, seq_len,
                                         dit_cfg::kDim, stream);
          }
        }
      }
    }

    // 4. Final Layer: single-modality AdaLN ([M_t, 2*5376], indexed by inverse_indices) -> FP32 video/audio heads.
    {
      Arena::Scope final_scope(arena);
      const __nv_bfloat16* final_adaln = nullptr;
      if (w.has_adaln_cache) {
        final_adaln = ws.d_step_adaln_final.data<__nv_bfloat16>();
      } else {
        auto* final_adaln_buf = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(M_t) * dit_cfg::kAdalnFinalOut);
        if (w.final_adaln_proj.is_fp8) {
          blas.gemm_fp8_tn(M_t, dit_cfg::kAdalnFinalOut, dit_cfg::kTimeEmbDim, t_emb_silu_fp8, t_emb_silu_scale,
                           w.final_adaln_proj.fp8.data, w.final_adaln_proj.fp8.scale, final_adaln_buf,
                           w.final_adaln_proj.bias, stream);
        } else {
          blas.gemm_bf16_tn(M_t, dit_cfg::kAdalnFinalOut, dit_cfg::kTimeEmbDim, t_emb_silu,
                            w.final_adaln_proj.bf16.data, final_adaln_buf, w.final_adaln_proj.bias, stream);
        }
        final_adaln = final_adaln_buf;
      }

      if (num_video_rows > 0) {
        Arena::Scope vid_scope(arena);
        auto* vid_h = arena.alloc<float>(static_cast<std::size_t>(num_video_rows) * dit_cfg::kDim);
        rmsnorm_adaln_gather_f32(d_h, w.final_norm_w, final_adaln, d_inverse_idx, ws.d_img_pos.data<int32_t>(),
                                 vid_h, num_video_rows, dit_cfg::kDim, dit_cfg::kNormEps, stream);
        blas.gemm_f32_tn(num_video_rows, dit_cfg::kVideoPatchDim, dit_cfg::kDim, vid_h, w.final_video_out.weight,
                         ws.d_video_vel.data<float>(), w.final_video_out.bias, stream);
        mask_rows_f32_inplace(ws.d_video_vel.data<float>(), ws.d_update_mask.data<uint8_t>(), num_video_rows,
                              dit_cfg::kVideoPatchDim, stream);
      }

      if (num_audio_rows > 0) {
        Arena::Scope aud_scope(arena);
        auto* aud_h = arena.alloc<float>(static_cast<std::size_t>(num_audio_rows) * dit_cfg::kDim);
        rmsnorm_adaln_gather_f32(d_h, w.final_norm_w, final_adaln, d_inverse_idx, ws.d_audio_pos.data<int32_t>(),
                                 aud_h, num_audio_rows, dit_cfg::kDim, dit_cfg::kNormEps, stream);
        blas.gemm_f32_tn(num_audio_rows, dit_cfg::kAudioPatchDim, dit_cfg::kDim, aud_h, w.final_audio_out.weight,
                         ws.d_audio_vel.data<float>(), w.final_audio_out.bias, stream);
        mask_rows_f32_inplace(ws.d_audio_vel.data<float>(), ws.d_audio_update_mask.data<uint8_t>(), num_audio_rows,
                              dit_cfg::kAudioPatchDim, stream);
      }
    }
  }

  GraphKey make_graph_key(const PackedGrid& g, const SparkConfig& spark_cfg, bool use_spark, bool compute_spark_mask,
                          bool use_delayed_scales, float skip_softmax_tau, int attn_cache_mode, int attn_cache_layers,
                          const Arena& arena) const noexcept {
    GraphKey k{};
    k.seq_len = g.seq_len;
    k.used_len = g.used_len;
    k.text_len = g.text_len;
    k.num_video_rows = g.cond_rows + g.video_rows;
    k.num_audio_rows = g.cond_audio_rows + g.audio_rows;
    k.use_spark = use_spark;
    k.compute_spark_mask = use_spark ? compute_spark_mask : false;
    k.spark_reuse_mask = use_spark ? spark_cfg.reuse_mask : false;
    k.use_delayed_scales = use_delayed_scales;
    k.spark_block_size = use_spark ? spark_cfg.block_size : 0;
    k.spark_topk_bits = use_spark ? float_to_bits(spark_cfg.topk_ratio) : 0u;
    k.skip_softmax_tau_bits = !use_spark ? float_to_bits(skip_softmax_tau) : 0u;
    k.attn_cache_mode = (attn_cache_layers > 0) ? attn_cache_mode : 0;
    k.attn_cache_layers = (k.attn_cache_mode != 0) ? attn_cache_layers : 0;

    k.arena_base = arena.base_addr();
    k.h_ptr = reinterpret_cast<std::uintptr_t>(ws.d_h.data());
    k.vid_lat_ptr = reinterpret_cast<std::uintptr_t>(ws.d_video_latents.data());
    k.aud_lat_ptr = reinterpret_cast<std::uintptr_t>(ws.d_audio_latents.data());
    k.vid_vel_ptr = reinterpret_cast<std::uintptr_t>(ws.d_video_vel.data());
    k.aud_vel_ptr = reinterpret_cast<std::uintptr_t>(ws.d_audio_vel.data());
    k.text_ptr = reinterpret_cast<std::uintptr_t>(ws.d_refined_text.data());
    k.rope_ptr = reinterpret_cast<std::uintptr_t>(ws.d_rope_table.data());
    k.t_freq_ptr = reinterpret_cast<std::uintptr_t>(ws.d_t_freq.data());
    k.inv_idx_ptr = reinterpret_cast<std::uintptr_t>(ws.d_inverse_indices.data());
    k.comb_idx_ptr = reinterpret_cast<std::uintptr_t>(ws.d_combined_indices.data());
    k.img_pos_ptr = reinterpret_cast<std::uintptr_t>(ws.d_img_pos.data());
    k.aud_pos_ptr = reinterpret_cast<std::uintptr_t>(ws.d_audio_pos.data());
    k.upd_mask_ptr = reinterpret_cast<std::uintptr_t>(ws.d_update_mask.data());
    k.aud_upd_mask_ptr = reinterpret_cast<std::uintptr_t>(ws.d_audio_update_mask.data());
    k.spark_mask_ptr =
        (use_spark && spark_cfg.reuse_mask) ? reinterpret_cast<std::uintptr_t>(ws.d_spark_masks.data()) : 0u;
    k.step_adaln_blocks_ptr =
        active->has_adaln_cache ? reinterpret_cast<std::uintptr_t>(ws.d_step_adaln_blocks.data()) : 0u;
    k.step_adaln_final_ptr =
        active->has_adaln_cache ? reinterpret_cast<std::uintptr_t>(ws.d_step_adaln_final.data()) : 0u;
    k.delayed_scales_ptr = reinterpret_cast<std::uintptr_t>(ws.d_delayed_scales.data());
    k.delayed_amax_ptr = reinterpret_cast<std::uintptr_t>(ws.d_delayed_amax.data());
    k.attn_cache_fp8_ptr =
        (k.attn_cache_mode != 0) ? reinterpret_cast<std::uintptr_t>(ws.d_attn_cache_fp8.data()) : 0u;
    k.attn_cache_scales_ptr =
        (k.attn_cache_mode != 0) ? reinterpret_cast<std::uintptr_t>(ws.d_attn_cache_scales.data()) : 0u;
    return k;
  }

  bool run_dit_forward_step(const RenderRequest& req, const PackedSequence& packed, int step_idx, float t_video,
                            float t_audio, bool use_spark, bool compute_spark_mask, int attn_cache_mode,
                            int attn_cache_layers, std::size_t spark_mask_stride, BlasEngine& blas, Arena& arena,
                            cudaStream_t stream) {
    const bool lock_audio = (req.audio_mode == AudioMode::LockSource);
    build_step_timesteps(packed, t_video, t_audio, lock_audio, step_ts);

    // Upload tiny per-step timestep tensors before graph launch/capture.
    if (active->has_adaln_cache) {
      if (step_ts.active_m > kMaxCachedStepT) {
        throw std::runtime_error("Active step timesteps (" + std::to_string(step_ts.active_m) +
                                 ") exceeds kMaxCachedStepT (" + std::to_string(kMaxCachedStepT) + ")");
      }
      const std::size_t row_bytes = static_cast<std::size_t>(dit_cfg::kAdalnBlockOut) * sizeof(__nv_bfloat16);
      const std::size_t spitch = static_cast<std::size_t>(active->adaln_cache_num_t) * row_bytes;
      const std::size_t dpitch = static_cast<std::size_t>(kMaxCachedStepT) * row_bytes;
      const std::size_t final_row_bytes = static_cast<std::size_t>(dit_cfg::kAdalnFinalOut) * sizeof(__nv_bfloat16);
      for (int r = 0; r < step_ts.active_m; ++r) {
        const int cache_idx = find_adaln_cache_index(active->adaln_t_values, step_ts.unique_timesteps[r]);
        // Single 2D D2D copy gathers row `cache_idx` across all 50 layers into step slot `r` (CUDA Graph safe!).
        H3CUDA_CUDA_CHECK(cudaMemcpy2DAsync(
            ws.d_step_adaln_blocks.data<__nv_bfloat16>() + static_cast<std::size_t>(r) * dit_cfg::kAdalnBlockOut,
            dpitch, active->adaln_cache_blocks + static_cast<std::size_t>(cache_idx) * dit_cfg::kAdalnBlockOut, spitch,
            row_bytes, static_cast<std::size_t>(dit_cfg::kNumLayers), cudaMemcpyDeviceToDevice, stream));
        H3CUDA_CUDA_CHECK(cudaMemcpyAsync(
            ws.d_step_adaln_final.data<__nv_bfloat16>() + static_cast<std::size_t>(r) * dit_cfg::kAdalnFinalOut,
            active->adaln_cache_final + static_cast<std::size_t>(cache_idx) * dit_cfg::kAdalnFinalOut, final_row_bytes,
            cudaMemcpyDeviceToDevice, stream));
      }
    } else {
      ws.d_t_freq.copy_from_host(step_ts.t_freq.data(), step_ts.t_freq.size() * sizeof(float), stream);
    }
    if (last_uploaded_inv_idx != step_ts.inverse_indices) {
      ws.d_inverse_indices.copy_from_host(step_ts.inverse_indices.data(),
                                          step_ts.inverse_indices.size() * sizeof(int32_t), stream);
      last_uploaded_inv_idx = step_ts.inverse_indices;
    }
    if (last_uploaded_comb_idx != step_ts.combined_indices) {
      ws.d_combined_indices.copy_from_host(step_ts.combined_indices.data(),
                                           step_ts.combined_indices.size() * sizeof(int32_t), stream);
      last_uploaded_comb_idx = step_ts.combined_indices;
    }

    const SparkConfig eff_spark_cfg = [&]() {
      SparkConfig c = req.spark_cfg;
      if (c.reuse_mask && spark_mask_stride == 0) c.reuse_mask = false;
      return c;
    }();

    const bool use_delayed_scales = (step_idx > 0);
    const int eff_cache_mode = (attn_cache_layers > 0) ? attn_cache_mode : 0;
    const int eff_cache_layers = (eff_cache_mode != 0) ? attn_cache_layers : 0;
    const float skip_softmax_tau = req.skip_softmax_tau;

    auto finish_delayed = [&]() {
      if (use_delayed_scales) {
        init_or_update_delayed_fp8_scales(ws.d_delayed_scales.data<float>(), ws.d_delayed_amax.data<float>(),
                                          dit_cfg::kNumLayers * 3, 1.25f, stream);
      }
    };

    if (!req.use_cuda_graph) {
      run_dit_forward_eager(packed.grid, eff_spark_cfg, use_spark, compute_spark_mask, use_delayed_scales,
                            skip_softmax_tau, eff_cache_mode, eff_cache_layers, spark_mask_stride, blas, arena, stream);
      finish_delayed();
      return false;
    }

    const GraphKey key = make_graph_key(packed.grid, eff_spark_cfg, use_spark, compute_spark_mask, use_delayed_scales,
                                        skip_softmax_tau, eff_cache_mode, eff_cache_layers, arena);
    for (auto& entry : active->graphs) {
      if (entry.key == key && entry.exec) {
        entry.exec.launch(stream);
        finish_delayed();
        return true;
      }
    }

    // Graph miss: attempt capture + launch; gracefully fall back to eager if stream capture is unsupported.
    try {
      CudaGraphExec exec;
      exec.capture(stream, [&]() {
        run_dit_forward_eager(packed.grid, eff_spark_cfg, use_spark, compute_spark_mask, use_delayed_scales,
                              skip_softmax_tau, eff_cache_mode, eff_cache_layers, spark_mask_stride, blas, arena,
                              stream);
      });
      exec.launch(stream);
      finish_delayed();
      if (active->graphs.size() >= kMaxCachedGraphsPerPartition) {
        active->graphs.pop_front();
      }
      active->graphs.push_back(CachedGraphEntry{key, std::move(exec)});
      return false;
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[dit] CUDA Graph capture failed (%s); falling back to eager step\n", ex.what());
      run_dit_forward_eager(packed.grid, eff_spark_cfg, use_spark, compute_spark_mask, use_delayed_scales,
                            skip_softmax_tau, eff_cache_mode, eff_cache_layers, spark_mask_stride, blas, arena, stream);
      finish_delayed();
      return false;
    }
  }

  SampleResult sample(const RenderRequest& req, BlasEngine& blas, Arena& arena, cudaStream_t stream) {
    if (!active) {
      throw std::runtime_error("MiniMaxH3DiT::sample called before load()");
    }

    const PackedSequence packed = build_packed_sequence(req, active->rope_inv_freq.data());
    const PackedGrid& g = packed.grid;
    const int num_video_rows = g.cond_rows + g.video_rows;
    const int num_audio_rows = g.cond_audio_rows + g.audio_rows;

    // Size scratch Arena BEFORE any capture so base_addr() stays invariant across all steps.
    const std::size_t spark_mask_u16 =
        (req.attn_mode == AttnMode::Spark)
            ? spark_mask_u16_count(g.seq_len, dit_cfg::kNumHeads, req.spark_cfg.topk_ratio, req.spark_cfg.block_size)
            : 0;
    const std::size_t single_mask_bytes = spark_mask_u16 * sizeof(uint16_t);
    const std::size_t num_k_blocks =
        static_cast<std::size_t>((g.seq_len + std::max(1, req.spark_cfg.block_size) - 1) /
                                 std::max(1, req.spark_cfg.block_size));
    const std::size_t spark_scores_bytes =
        (req.attn_mode == AttnMode::Spark)
            ? (static_cast<std::size_t>(dit_cfg::kNumHeads) * num_k_blocks * num_k_blocks * sizeof(float))
            : 0;
    const auto& blk0_check = active->blocks[0];
    const bool compact_arena_path =
        !active->blocks_head_interleaved_qkv && blk0_check.qkv_proj.is_fp8 && blk0_check.fc1.is_fp8 &&
        ((g.seq_len & 63) == 0) &&
        supports_fp8_dual_swiglu_sm120(g.seq_len, dit_cfg::kFfnDim, dit_cfg::kDim, nullptr, blk0_check.fc1.fp8.data,
                                       nullptr);
    const std::size_t bytes_per_tok = compact_arena_path ? 52000ULL : 92000ULL;
    const std::size_t min_arena_bytes = align_up(
        std::max<std::size_t>(512ULL << 20, static_cast<std::size_t>(g.seq_len) * bytes_per_tok +
                                                std::max(single_mask_bytes, spark_scores_bytes) + (128ULL << 20)),
        1ULL << 20);
    if (arena.capacity() < min_arena_bytes) {
      arena.reserve(min_arena_bytes);
    }
    arena.reset();
    last_uploaded_inv_idx.clear();
    last_uploaded_comb_idx.clear();

    // Allocate persistent workspace buffers (monotonic growth keeps addresses stable across warm renders).
    ws.d_h.alloc(static_cast<std::size_t>(g.seq_len) * dit_cfg::kDim * sizeof(__nv_bfloat16));
    ws.d_video_latents.alloc(static_cast<std::size_t>(std::max(1, num_video_rows)) * dit_cfg::kVideoPatchDim *
                             sizeof(float));
    ws.d_video_vel.alloc(static_cast<std::size_t>(std::max(1, num_video_rows)) * dit_cfg::kVideoPatchDim *
                         sizeof(float));
    ws.d_audio_latents.alloc(static_cast<std::size_t>(std::max(1, num_audio_rows)) * dit_cfg::kAudioPatchDim *
                             sizeof(float));
    ws.d_audio_vel.alloc(static_cast<std::size_t>(std::max(1, num_audio_rows)) * dit_cfg::kAudioPatchDim *
                         sizeof(float));
    ws.d_t_freq.alloc(static_cast<std::size_t>(dit_cfg::kFixedTimeBatch) * dit_cfg::kFreqDim * sizeof(float));
    ws.d_inverse_indices.alloc(static_cast<std::size_t>(g.seq_len) * sizeof(int32_t));
    ws.d_combined_indices.alloc(static_cast<std::size_t>(g.seq_len) * sizeof(int32_t));
    ws.d_delayed_scales.alloc(static_cast<std::size_t>(dit_cfg::kNumLayers) * 3 * sizeof(float));
    ws.d_delayed_amax.alloc(static_cast<std::size_t>(dit_cfg::kNumLayers) * 3 * sizeof(float));
    ws.d_delayed_scales.zero(stream);
    ws.d_delayed_amax.zero(stream);
    if (active->has_adaln_cache) {
      ws.d_step_adaln_blocks.alloc(static_cast<std::size_t>(dit_cfg::kNumLayers) * kMaxCachedStepT *
                                   dit_cfg::kAdalnBlockOut * sizeof(__nv_bfloat16));
      ws.d_step_adaln_final.alloc(static_cast<std::size_t>(kMaxCachedStepT) * dit_cfg::kAdalnFinalOut *
                                  sizeof(__nv_bfloat16));
    }

    // Optional per-layer compact uint16_t Spark routing mask cache (~1.48 GiB for 50L @ 10s 768p, 9.8x smaller!).
    std::size_t spark_mask_stride = 0;
    if (req.attn_mode == AttnMode::Spark && req.spark_cfg.reuse_mask && spark_mask_u16 > 0) {
      const std::size_t all_masks_bytes =
          static_cast<std::size_t>(dit_cfg::kNumLayers) * spark_mask_u16 * sizeof(uint16_t);
      if (ws.d_spark_masks.bytes() >= all_masks_bytes) {
        spark_mask_stride = spark_mask_u16;
      } else {
        std::size_t free_vram = 0;
        std::size_t total_vram = 0;
        H3CUDA_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        if (free_vram >= all_masks_bytes + (2ULL << 30)) {
          ws.d_spark_masks.alloc(all_masks_bytes);
          spark_mask_stride = spark_mask_u16;
        } else {
          std::fprintf(stderr,
                       "[dit] Spark reuse_mask requires %.2f GiB (only %.2f GiB free); using fresh per-step routing\n",
                       static_cast<double>(all_masks_bytes) / (1024.0 * 1024.0 * 1024.0),
                       static_cast<double>(free_vram) / (1024.0 * 1024.0 * 1024.0));
        }
      }
    }

    // Optional opt-in VRAM-backed cross-step interior MSA cache (only allocated when attn_cache_skips > 0).
    int attn_cache_layers = 0;
    if (req.attn_cache_skips > 0 && g.seq_len > 0) {
      const std::size_t slot_bytes = static_cast<std::size_t>(g.seq_len) * dit_cfg::kDim * sizeof(__nv_fp8_e4m3);
      int num_cached = std::max(0, kAttnCacheEnd - kAttnCacheStart);
      const std::size_t full_fp8_bytes = static_cast<std::size_t>(num_cached) * slot_bytes;
      const std::size_t full_scale_bytes = static_cast<std::size_t>(num_cached) * sizeof(float);
      if (ws.d_attn_cache_fp8.bytes() >= full_fp8_bytes && ws.d_attn_cache_scales.bytes() >= full_scale_bytes) {
        attn_cache_layers = num_cached;
      } else {
        std::size_t free_vram = 0;
        std::size_t total_vram = 0;
        H3CUDA_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const std::size_t avail_vram = free_vram + ws.d_attn_cache_fp8.bytes() + ws.d_attn_cache_scales.bytes();
        constexpr std::size_t kHeadroom = 2ULL << 30;
        if (avail_vram > kHeadroom) {
          const std::size_t per_layer = slot_bytes + 16;
          const int max_layers = static_cast<int>((avail_vram - kHeadroom) / per_layer);
          num_cached = std::min(num_cached, max_layers);
        } else {
          num_cached = 0;
        }
        if (num_cached > 0) {
          ws.d_attn_cache_fp8.alloc(static_cast<std::size_t>(num_cached) * slot_bytes);
          ws.d_attn_cache_scales.alloc(static_cast<std::size_t>(num_cached) * sizeof(float));
          attn_cache_layers = num_cached;
        } else {
          std::fprintf(stderr,
                       "[dit] Opt-in attn_cache_skips=%d disabled: insufficient free VRAM (%.2f GiB free)\n",
                       req.attn_cache_skips, static_cast<double>(free_vram) / (1024.0 * 1024.0 * 1024.0));
        }
      }
    }

    // Upload static per-render arrays and initial latents asynchronously (packed stays live across sample()).
    ws.d_rope_table.copy_from_host(packed.rope_table.data(), packed.rope_table.size() * sizeof(__nv_bfloat16), stream);
    if (num_video_rows > 0) {
      ws.d_img_pos.copy_from_host(packed.img_pos.data(), packed.img_pos.size() * sizeof(int32_t), stream);
      ws.d_update_mask.copy_from_host(packed.update_mask.data(), packed.update_mask.size() * sizeof(uint8_t), stream);
      ws.d_video_latents.copy_from_host(packed.init_video_latents.data(),
                                        packed.init_video_latents.size() * sizeof(float), stream);
    }
    if (num_audio_rows > 0) {
      ws.d_audio_pos.copy_from_host(packed.audio_pos.data(), packed.audio_pos.size() * sizeof(int32_t), stream);
      ws.d_audio_update_mask.copy_from_host(packed.audio_update_mask.data(),
                                            packed.audio_update_mask.size() * sizeof(uint8_t), stream);
      ws.d_audio_latents.copy_from_host(packed.init_audio_latents.data(),
                                        packed.init_audio_latents.size() * sizeof(float), stream);
    }

    // Run condition_proj + 2-layer token_refiner ONCE per render before the denoising loop!
    run_token_refiner(req, blas, arena, stream);

    // Pre-autotune unique DiT FP8 GEMM shapes outside CUDA Graph capture so cuBLASLt benchmarks
    // heuristics and caches the fastest tactic before Step 0 captures a CUDA Graph.
    // Note: when sm_120a fused DualSwiGLU handles fc1, skip fc1 so we neither waste tune time nor
    // allocate a 4.22 GB temporary [seq_len, 28672] output buffer in the scratch arena!
    if (req.use_cuda_graph && g.seq_len > 0) {
      const auto& blk0 = active->blocks[0];
      const bool fused_fc1 =
          blk0.fc1.is_fp8 &&
          supports_fp8_dual_swiglu_sm120(g.seq_len, dit_cfg::kFfnDim, dit_cfg::kDim, nullptr, blk0.fc1.fp8.data,
                                         nullptr);
      const bool split_qkv = !active->blocks_head_interleaved_qkv && blk0.qkv_proj.is_fp8 && ((g.seq_len & 63) == 0);
      static constexpr float kOne = 1.0f;
      bool ran_warmup = false;
      auto tune_shape = [&](int M, int N, int K, const __nv_fp8_e4m3* W, const float* W_scale,
                            const __nv_bfloat16* bias) {
        if (M <= 0 || blas.has_cached_fp8_tn(M, N, K, bias != nullptr)) return;
        Arena::Scope tune_scope(arena);
        auto* a_tmp = arena.alloc<__nv_fp8_e4m3>(static_cast<std::size_t>(M) * K);
        auto* c_tmp = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(M) * N);
        auto* s_tmp = arena.alloc<float>(1);
        H3CUDA_CUDA_CHECK(cudaMemsetAsync(a_tmp, 0, static_cast<std::size_t>(M) * K, stream));
        H3CUDA_CUDA_CHECK(cudaMemcpyAsync(s_tmp, &kOne, sizeof(float), cudaMemcpyHostToDevice, stream));
        blas.gemm_fp8_tn(M, N, K, a_tmp, s_tmp, W, W_scale, c_tmp, bias, stream);
        ran_warmup = true;
      };
      if (split_qkv) {
        // Split V [seq_len, 7168] + L2-hot Q/K chunks [min(seq_len, kQkvChunkM), 7168] (+ tail chunk if any).
        tune_shape(g.seq_len, dit_cfg::kInnerDim, dit_cfg::kDim, blk0.qkv_proj.fp8.data, blk0.qkv_proj.fp8.scale,
                   blk0.qkv_proj.bias);
        const int main_cm = std::min(g.seq_len, kQkvChunkM);
        tune_shape(main_cm, dit_cfg::kInnerDim, dit_cfg::kDim, blk0.qkv_proj.fp8.data, blk0.qkv_proj.fp8.scale,
                   blk0.qkv_proj.bias);
        const int tail_cm = g.seq_len % kQkvChunkM;
        if (tail_cm > 0 && tail_cm != main_cm) {
          tune_shape(tail_cm, dit_cfg::kInnerDim, dit_cfg::kDim, blk0.qkv_proj.fp8.data, blk0.qkv_proj.fp8.scale,
                     blk0.qkv_proj.bias);
        }
      } else if (blk0.qkv_proj.is_fp8) {
        tune_shape(g.seq_len, blk0.qkv_proj.N, blk0.qkv_proj.K, blk0.qkv_proj.fp8.data, blk0.qkv_proj.fp8.scale,
                   blk0.qkv_proj.bias);
      }
      if (blk0.out_proj.is_fp8) {
        tune_shape(g.seq_len, blk0.out_proj.N, blk0.out_proj.K, blk0.out_proj.fp8.data, blk0.out_proj.fp8.scale,
                   blk0.out_proj.bias);
      }
      if (!fused_fc1 && blk0.fc1.is_fp8) {
        tune_shape(g.seq_len, blk0.fc1.N, blk0.fc1.K, blk0.fc1.fp8.data, blk0.fc1.fp8.scale, blk0.fc1.bias);
      }
      if (blk0.fc2.is_fp8) {
        tune_shape(g.seq_len, blk0.fc2.N, blk0.fc2.K, blk0.fc2.fp8.data, blk0.fc2.fp8.scale, blk0.fc2.bias);
      }
      if (ran_warmup) {
        H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));
      }
    }

    SamplerStepBuffers step_bufs{};
    step_bufs.d_video_latents = ws.d_video_latents.data<float>();
    step_bufs.d_audio_latents = ws.d_audio_latents.data<float>();
    step_bufs.d_video_vel = ws.d_video_vel.data<float>();
    step_bufs.d_audio_vel = ws.d_audio_vel.data<float>();
    step_bufs.d_update_mask = ws.d_update_mask.data<uint8_t>();
    step_bufs.d_audio_update_mask = ws.d_audio_update_mask.data<uint8_t>();

    auto forward_cb = [&](int step_idx, float t_video, float t_audio, bool use_spark,
                          bool compute_spark_mask) -> bool {
      const int attn_cache_mode = current_step_attn_cache_mode_slot();
      return run_dit_forward_step(req, packed, step_idx, t_video, t_audio, use_spark, compute_spark_mask,
                                  attn_cache_mode, attn_cache_layers, spark_mask_stride, blas, arena, stream);
    };

    return run_euler_flow_sampler(req, packed, step_bufs, forward_cb, stream);
  }

  void free_vram() noexcept {
    active.reset();
    standby.reset();
    ws.free_all();
  }
};

MiniMaxH3DiT::MiniMaxH3DiT() : impl_(std::make_unique<Impl>()) {}
MiniMaxH3DiT::~MiniMaxH3DiT() = default;

void MiniMaxH3DiT::load(const std::filesystem::path& fp8_ckpt_path, cudaStream_t stream) {
  impl_->load(fp8_ckpt_path, stream);
}

bool MiniMaxH3DiT::is_loaded() const noexcept { return impl_ && impl_->active != nullptr; }

const std::filesystem::path& MiniMaxH3DiT::active_checkpoint() const noexcept {
  if (impl_ && impl_->active) return impl_->active->ckpt_path;
  return impl_->empty_path;
}

SampleResult MiniMaxH3DiT::sample(const RenderRequest& req, BlasEngine& blas, Arena& arena, cudaStream_t stream) {
  return impl_->sample(req, blas, arena, stream);
}

void MiniMaxH3DiT::free_vram() noexcept {
  if (impl_) impl_->free_vram();
}

}  // namespace h3cuda
