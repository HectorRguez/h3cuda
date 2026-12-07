#include "core/fp8_gemm.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3cuda {
namespace {

enum class GemmKind : uint8_t {
  FP8_BF16 = 0,
  BF16 = 1,
  FP16 = 2,
  FP32 = 3,
  FP32_TF32 = 4,
};

struct GemmKey {
  cublasLtHandle_t handle = nullptr;
  int M = 0;
  int N = 0;
  int K = 0;
  uint8_t kind = 0;
  uint8_t want_bias = 0;
  uint8_t aligned16 = 0;

  bool operator==(const GemmKey& o) const noexcept {
    return handle == o.handle && M == o.M && N == o.N && K == o.K && kind == o.kind && want_bias == o.want_bias &&
           aligned16 == o.aligned16;
  }
};

struct GemmKeyHash {
  std::size_t operator()(const GemmKey& k) const noexcept {
    std::size_t h = reinterpret_cast<std::uintptr_t>(k.handle);
    auto mix = [&](uint64_t v) {
      h ^= static_cast<std::size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<uint64_t>(static_cast<uint32_t>(k.M)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(k.N)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(k.K)));
    mix((static_cast<uint64_t>(k.kind) << 16) | (static_cast<uint64_t>(k.want_bias) << 8) | k.aligned16);
    return h;
  }
};

struct CachedAlgo {
  cublasLtMatmulAlgo_t algo{};
  bool fused_bias = false;
  bool from_disk = false;
  cublasLtMatrixLayout_t a_layout = nullptr;
  cublasLtMatrixLayout_t b_layout = nullptr;
  cublasLtMatrixLayout_t c_layout = nullptr;
};

std::mutex g_cache_mu;
std::unordered_map<GemmKey, CachedAlgo, GemmKeyHash> g_algo_cache;

// ---------------------------------------------------------------------------
// Persistent Disk Cache for Autotuned cuBLASLt Algorithms
// ---------------------------------------------------------------------------
struct DiskCacheHeader {
  char magic[8];
  uint32_t sm_arch;
  uint32_t cuda_rt_ver;
  uint32_t cublaslt_ver;
  uint32_t algo_bytes;
  uint32_t entry_count;
  uint32_t reserved;
};

struct DiskCacheEntry {
  int32_t M;
  int32_t N;
  int32_t K;
  uint8_t kind;
  uint8_t want_bias;
  uint8_t aligned16;
  uint8_t fused_bias;
  cublasLtMatmulAlgo_t algo;
};

constexpr char kDiskCacheMagic[8] = {'H', '3', 'L', 'T', '0', '0', '0', '1'};

void get_env_versions(uint32_t& sm_arch, uint32_t& rt_ver, uint32_t& lt_ver) noexcept {
  sm_arch = 0;
  rt_ver = 0;
  lt_ver = 0;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    sm_arch = static_cast<uint32_t>(maj * 10 + min);
  }
  int rtv = 0;
  if (cudaRuntimeGetVersion(&rtv) == cudaSuccess && rtv > 0) {
    rt_ver = static_cast<uint32_t>(rtv);
  }
  lt_ver = static_cast<uint32_t>(cublasLtGetVersion());
}

std::filesystem::path resolve_autotune_cache_path() {
  uint32_t sm_arch = 0, rt_ver = 0, lt_ver = 0;
  get_env_versions(sm_arch, rt_ver, lt_ver);

  std::filesystem::path dir;
  if (const char* env_dir = std::getenv("H3CUDA_CACHE_DIR"); env_dir && env_dir[0] != '\0') {
    dir = env_dir;
  } else if (const char* h3_cache = std::getenv("H3CUDA_CACHE"); h3_cache && h3_cache[0] != '\0') {
    dir = h3_cache;
  } else if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
    dir = std::filesystem::path(xdg) / "h3cuda";
  } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
    dir = std::filesystem::path(home) / ".cache" / "h3cuda";
  } else {
    dir = "/tmp/h3cuda_cache";
  }

  std::string fname = "cublaslt_autotune_sm" + std::to_string(sm_arch) + "_cu" + std::to_string(rt_ver) + "_lt" +
                      std::to_string(lt_ver) + ".bin";
  return dir / fname;
}

void destroy_cached_layouts(CachedAlgo& c) noexcept {
  if (c.a_layout) {
    cublasLtMatrixLayoutDestroy(c.a_layout);
    c.a_layout = nullptr;
  }
  if (c.b_layout) {
    cublasLtMatrixLayoutDestroy(c.b_layout);
    c.b_layout = nullptr;
  }
  if (c.c_layout) {
    cublasLtMatrixLayoutDestroy(c.c_layout);
    c.c_layout = nullptr;
  }
}

void populate_cached_layouts(GemmKind kind, int M, int N, int K, CachedAlgo& c) {
  destroy_cached_layouts(c);
  cudaDataType_t ab_dt = CUDA_R_32F;
  cudaDataType_t c_dt = CUDA_R_32F;
  switch (kind) {
    case GemmKind::FP8_BF16:
      ab_dt = CUDA_R_8F_E4M3;
      c_dt = CUDA_R_16BF;
      break;
    case GemmKind::BF16:
      ab_dt = CUDA_R_16BF;
      c_dt = CUDA_R_16BF;
      break;
    case GemmKind::FP16:
      ab_dt = CUDA_R_16F;
      c_dt = CUDA_R_16F;
      break;
    case GemmKind::FP32:
    case GemmKind::FP32_TF32:
      ab_dt = CUDA_R_32F;
      c_dt = CUDA_R_32F;
      break;
  }
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutCreate(&c.a_layout, ab_dt, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutCreate(&c.b_layout, ab_dt, static_cast<uint64_t>(K), static_cast<uint64_t>(M), K));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutCreate(&c.c_layout, c_dt, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N));
}

void load_disk_autotune_cache(cublasLtHandle_t lt) {
  const auto path = resolve_autotune_cache_path();
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) return;

  std::ifstream in(path, std::ios::binary);
  if (!in) return;

  DiskCacheHeader hdr{};
  if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return;
  uint32_t sm_arch = 0, rt_ver = 0, lt_ver = 0;
  get_env_versions(sm_arch, rt_ver, lt_ver);

  if (std::memcmp(hdr.magic, kDiskCacheMagic, 8) != 0 || hdr.sm_arch != sm_arch || hdr.cuda_rt_ver != rt_ver ||
      hdr.cublaslt_ver != lt_ver || hdr.algo_bytes != sizeof(cublasLtMatmulAlgo_t) || hdr.entry_count > 65536) {
    return;
  }

  std::vector<DiskCacheEntry> entries(hdr.entry_count);
  if (hdr.entry_count > 0 &&
      !in.read(reinterpret_cast<char*>(entries.data()),
               static_cast<std::streamsize>(entries.size() * sizeof(DiskCacheEntry)))) {
    return;
  }

  std::lock_guard<std::mutex> lock(g_cache_mu);
  int loaded = 0;
  for (const auto& e : entries) {
    GemmKey key{lt, e.M, e.N, e.K, e.kind, e.want_bias, e.aligned16};
    if (g_algo_cache.find(key) != g_algo_cache.end()) continue;
    CachedAlgo c{};
    c.algo = e.algo;
    c.fused_bias = (e.fused_bias != 0);
    c.from_disk = true;
    try {
      populate_cached_layouts(static_cast<GemmKind>(e.kind), e.M, e.N, e.K, c);
      g_algo_cache.emplace(key, c);
      ++loaded;
    } catch (...) {
      destroy_cached_layouts(c);
    }
  }
  if (loaded > 0) {
    std::fprintf(stderr, "[blas] Loaded %d cached cuBLASLt autotune tactics from %s\n", loaded, path.c_str());
  }
}

void save_disk_autotune_cache_locked(cublasLtHandle_t lt) {
  try {
    const auto path = resolve_autotune_cache_path();
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return;

    std::vector<DiskCacheEntry> entries;
    entries.reserve(g_algo_cache.size());
    for (const auto& [k, v] : g_algo_cache) {
      if (k.handle != lt) continue;
      // Persist autotuned-sized shapes (flops >= 1e10) so cache stays compact & clean.
      const double flops = 2.0 * static_cast<double>(k.M) * static_cast<double>(k.N) * static_cast<double>(k.K);
      if (flops < 1e10) continue;
      DiskCacheEntry e{};
      e.M = k.M;
      e.N = k.N;
      e.K = k.K;
      e.kind = k.kind;
      e.want_bias = k.want_bias;
      e.aligned16 = k.aligned16;
      e.fused_bias = v.fused_bias ? 1 : 0;
      e.algo = v.algo;
      entries.push_back(e);
    }
    if (entries.empty()) return;

    DiskCacheHeader hdr{};
    std::memcpy(hdr.magic, kDiskCacheMagic, 8);
    get_env_versions(hdr.sm_arch, hdr.cuda_rt_ver, hdr.cublaslt_ver);
    hdr.algo_bytes = static_cast<uint32_t>(sizeof(cublasLtMatmulAlgo_t));
    hdr.entry_count = static_cast<uint32_t>(entries.size());
    hdr.reserved = 0;

    auto tmp_path = path;
    tmp_path += ".tmp." + std::to_string(reinterpret_cast<std::uintptr_t>(lt));
    {
      std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
      if (!out) return;
      out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
      out.write(reinterpret_cast<const char*>(entries.data()),
                static_cast<std::streamsize>(entries.size() * sizeof(DiskCacheEntry)));
      out.flush();
      if (!out) {
        std::filesystem::remove(tmp_path, ec);
        return;
      }
    }
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
      std::filesystem::remove(tmp_path, ec);
    }
  } catch (...) {
    // Disk cache persistence is best-effort and must never fail inference.
  }
}

struct MatmulDescGuard {
  cublasLtMatmulDesc_t desc = nullptr;
  MatmulDescGuard(cublasComputeType_t compute_type, cudaDataType_t scale_type) {
    H3CUDA_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, compute_type, scale_type));
  }
  ~MatmulDescGuard() {
    if (desc) cublasLtMatmulDescDestroy(desc);
  }
  MatmulDescGuard(const MatmulDescGuard&) = delete;
  MatmulDescGuard& operator=(const MatmulDescGuard&) = delete;
};

struct MatrixLayoutGuard {
  cublasLtMatrixLayout_t layout = nullptr;
  MatrixLayoutGuard(cudaDataType_t dtype, uint64_t rows, uint64_t cols, int64_t ld) {
    H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout, dtype, rows, cols, ld));
  }
  ~MatrixLayoutGuard() {
    if (layout) cublasLtMatrixLayoutDestroy(layout);
  }
  MatrixLayoutGuard(const MatrixLayoutGuard&) = delete;
  MatrixLayoutGuard& operator=(const MatrixLayoutGuard&) = delete;
};

struct PrefGuard {
  cublasLtMatmulPreference_t pref = nullptr;
  explicit PrefGuard(std::size_t max_ws) {
    H3CUDA_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    H3CUDA_CUBLAS_CHECK(
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));
  }
  ~PrefGuard() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
  }
  PrefGuard(const PrefGuard&) = delete;
  PrefGuard& operator=(const PrefGuard&) = delete;
};

struct CudaEventGuard {
  cudaEvent_t ev = nullptr;
  CudaEventGuard() { H3CUDA_CUDA_CHECK(cudaEventCreate(&ev)); }
  ~CudaEventGuard() {
    if (ev) cudaEventDestroy(ev);
  }
  CudaEventGuard(const CudaEventGuard&) = delete;
  CudaEventGuard& operator=(const CudaEventGuard&) = delete;
};

inline bool can_autotune_gemm(int M, int N, int K, float beta, cudaStream_t stream) noexcept {
  if (beta != 0.0f) return false;
  const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
  if (flops < 1e10) return false;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess) return false;
  return cap_st == cudaStreamCaptureStatusNone;
}

// Benchmark returned cuBLASLt heuristics with GPU clock ramp warmup + deduplication + median-of-3 timing.
// Must NOT be called while holding g_cache_mu or during CUDA Graph capture.
bool select_best_heuristic_algo(cublasLtHandle_t lt, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a_layout,
                                cublasLtMatrixLayout_t b_layout, cublasLtMatrixLayout_t c_layout, const void* A_lt,
                                const void* B_lt, void* C_lt, const float* alpha, const float* beta, void* workspace,
                                std::size_t ws_bytes, const cublasLtMatmulHeuristicResult_t* heurs, int returned,
                                bool do_autotune, cudaStream_t stream, cublasLtMatmulAlgo_t& out_algo) {
  int first_valid = -1;
  int valid_count = 0;
  for (int i = 0; i < returned; ++i) {
    if (heurs[i].state == CUBLAS_STATUS_SUCCESS && heurs[i].workspaceSize <= ws_bytes) {
      if (first_valid < 0) first_valid = i;
      ++valid_count;
    }
  }
  if (first_valid < 0) return false;

  if (!do_autotune || valid_count <= 1) {
    out_algo = heurs[first_valid].algo;
    return true;
  }

  // Ramp GPU boost clocks before comparing heuristics so heurs[0] isn't penalized by idle clocks.
  for (int w = 0; w < 2; ++w) {
    (void)cublasLtMatmul(lt, desc, alpha, A_lt, a_layout, B_lt, b_layout, beta, C_lt, c_layout, C_lt, c_layout,
                         &heurs[first_valid].algo, workspace, ws_bytes, stream);
  }
  H3CUDA_CUDA_CHECK(cudaStreamSynchronize(stream));

  CudaEventGuard start_ev;
  CudaEventGuard stop_ev;
  int best_idx = first_valid;
  float best_ms = 1e30f;

  for (int i = 0; i < returned; ++i) {
    if (heurs[i].state != CUBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > ws_bytes) continue;

    // Deduplicate identical algo payloads returned by cuBLASLt heuristic search.
    bool dup = false;
    for (int prev = 0; prev < i; ++prev) {
      if (heurs[prev].state == CUBLAS_STATUS_SUCCESS && heurs[prev].workspaceSize <= ws_bytes &&
          std::memcmp(&heurs[prev].algo, &heurs[i].algo, sizeof(cublasLtMatmulAlgo_t)) == 0) {
        dup = true;
        break;
      }
    }
    if (dup) continue;

    // 1 warmup rep
    cublasStatus_t st = cublasLtMatmul(lt, desc, alpha, A_lt, a_layout, B_lt, b_layout, beta, C_lt, c_layout, C_lt,
                                       c_layout, &heurs[i].algo, workspace, ws_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS) continue;

    // 3 timed reps (median eliminates single-rep jitter while keeping autotune fast)
    float rep_ms[3] = {1e30f, 1e30f, 1e30f};
    for (int rep = 0; rep < 3; ++rep) {
      H3CUDA_CUDA_CHECK(cudaEventRecord(start_ev.ev, stream));
      st = cublasLtMatmul(lt, desc, alpha, A_lt, a_layout, B_lt, b_layout, beta, C_lt, c_layout, C_lt, c_layout,
                          &heurs[i].algo, workspace, ws_bytes, stream);
      if (st != CUBLAS_STATUS_SUCCESS) break;
      H3CUDA_CUDA_CHECK(cudaEventRecord(stop_ev.ev, stream));
      H3CUDA_CUDA_CHECK(cudaEventSynchronize(stop_ev.ev));
      H3CUDA_CUDA_CHECK(cudaEventElapsedTime(&rep_ms[rep], start_ev.ev, stop_ev.ev));
    }
    if (st != CUBLAS_STATUS_SUCCESS) continue;
    std::sort(rep_ms, rep_ms + 3);
    const float med_ms = rep_ms[1];
    if (med_ms < best_ms) {
      best_ms = med_ms;
      best_idx = i;
    }
  }

  out_algo = heurs[best_idx].algo;
  return true;
}

__device__ __forceinline__ float load_as_f32(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float load_as_f32(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float load_as_f32(const float* p) { return *p; }

__device__ __forceinline__ void store_from_f32(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
__device__ __forceinline__ void store_from_f32(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void store_from_f32(float* p, float v) { *p = v; }

template <typename T>
__global__ void add_bias_2d_kernel(T* __restrict__ C, const T* __restrict__ bias, int M, int N) {
  const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(N);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int n = static_cast<int>(idx % N);
    const float v = load_as_f32(C + idx) + load_as_f32(bias + n);
    store_from_f32(C + idx, v);
  }
}

template <typename T>
void launch_add_bias(T* C, const T* bias, int M, int N, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(N);
  if (total <= 0) return;
  constexpr int kThreads = 256;
  int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  if (blocks > 65535) blocks = 65535;
  add_bias_2d_kernel<T><<<blocks, kThreads, 0, stream>>>(C, bias, M, N);
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

inline uint8_t check_aligned16(const void* a, const void* b, const void* c) noexcept {
  std::uintptr_t u =
      reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b) | reinterpret_cast<std::uintptr_t>(c);
  return (u & 15u) == 0 ? 1 : 0;
}

bool lookup_cached_algo(const GemmKey& key, CachedAlgo& out) {
  std::lock_guard<std::mutex> lock(g_cache_mu);
  auto it = g_algo_cache.find(key);
  if (it == g_algo_cache.end()) return false;
  out = it->second;
  return true;
}

void store_cached_algo(const GemmKey& key, CachedAlgo val, bool persist_if_large) {
  populate_cached_layouts(static_cast<GemmKind>(key.kind), key.M, key.N, key.K, val);
  std::lock_guard<std::mutex> lock(g_cache_mu);
  auto it = g_algo_cache.find(key);
  if (it != g_algo_cache.end()) {
    destroy_cached_layouts(it->second);
    it->second = val;
  } else {
    g_algo_cache.emplace(key, val);
  }
  if (persist_if_large) {
    save_disk_autotune_cache_locked(key.handle);
  }
}

void invalidate_cached_algo(const GemmKey& key) {
  std::lock_guard<std::mutex> lock(g_cache_mu);
  auto it = g_algo_cache.find(key);
  if (it != g_algo_cache.end()) {
    destroy_cached_layouts(it->second);
    g_algo_cache.erase(it);
  }
}

void configure_common_tn_desc(cublasLtMatmulDesc_t desc, cublasLtEpilogue_t epilogue, const void* bias,
                              cudaDataType_t bias_dtype) {
  cublasOperation_t op_a = CUBLAS_OP_T;
  cublasOperation_t op_b = CUBLAS_OP_N;
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
  if (epilogue == CUBLASLT_EPILOGUE_BIAS && bias != nullptr) {
    H3CUDA_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    H3CUDA_CUBLAS_CHECK(
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dtype, sizeof(bias_dtype)));
  }
}

void run_standard_tn(cublasLtHandle_t lt, void* workspace, std::size_t ws_bytes, GemmKind kind, cudaDataType_t dtype,
                     int M, int N, int K, const void* A_row, const void* B_row, void* C_row, const void* bias,
                     float beta, cudaStream_t stream, bool& did_fused_bias) {
  const bool try_fused_bias = (bias != nullptr && beta == 0.0f);
  const bool use_tf32 = (kind == GemmKind::FP32 && M >= 4096 && N >= 1024 && K >= 1024);
  const cublasComputeType_t compute_type = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  const GemmKind cache_kind = use_tf32 ? GemmKind::FP32_TF32 : kind;
  GemmKey key{lt, M, N, K, static_cast<uint8_t>(cache_kind), static_cast<uint8_t>(try_fused_bias ? 1 : 0),
              check_aligned16(A_row, B_row, C_row)};

  CachedAlgo cached{};
  if (lookup_cached_algo(key, cached)) {
    MatmulDescGuard desc(compute_type, CUDA_R_32F);
    configure_common_tn_desc(desc.desc, cached.fused_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT,
                             cached.fused_bias ? bias : nullptr, dtype);
    const float alpha = 1.0f;
    cublasStatus_t st = cublasLtMatmul(lt, desc.desc, &alpha, B_row, cached.a_layout, A_row, cached.b_layout, &beta,
                                       C_row, cached.c_layout, C_row, cached.c_layout, &cached.algo, workspace,
                                       ws_bytes, stream);
    if (st == CUBLAS_STATUS_SUCCESS) {
      did_fused_bias = cached.fused_bias;
      return;
    }
    if (!cached.from_disk) {
      H3CUDA_CUBLAS_CHECK(st);
    }
    invalidate_cached_algo(key);
  }

  MatrixLayoutGuard a_layout(dtype, static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<int64_t>(K));
  MatrixLayoutGuard b_layout(dtype, static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<int64_t>(K));
  MatrixLayoutGuard c_layout(dtype, static_cast<uint64_t>(N), static_cast<uint64_t>(M), static_cast<int64_t>(N));

  PrefGuard pref(ws_bytes);
  const bool do_autotune = can_autotune_gemm(M, N, K, beta, stream);
  constexpr int kMaxHeurs = 32;
  const int req_heurs = do_autotune ? kMaxHeurs : 1;
  cublasLtMatmulHeuristicResult_t heurs[kMaxHeurs]{};
  int returned = 0;
  const float alpha = 1.0f;

  if (try_fused_bias) {
    MatmulDescGuard bias_desc(compute_type, CUDA_R_32F);
    configure_common_tn_desc(bias_desc.desc, CUBLASLT_EPILOGUE_BIAS, bias, dtype);
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, bias_desc.desc, a_layout.layout, b_layout.layout,
                                                       c_layout.layout, c_layout.layout, pref.pref, req_heurs, heurs,
                                                       &returned);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0 &&
        select_best_heuristic_algo(lt, bias_desc.desc, a_layout.layout, b_layout.layout, c_layout.layout, B_row, A_row,
                                   C_row, &alpha, &beta, workspace, ws_bytes, heurs, returned, do_autotune, stream,
                                   cached.algo)) {
      cached.fused_bias = true;
      cached.from_disk = false;
      store_cached_algo(key, cached, do_autotune);
      H3CUDA_CUBLAS_CHECK(cublasLtMatmul(lt, bias_desc.desc, &alpha, B_row, a_layout.layout, A_row, b_layout.layout,
                                       &beta, C_row, c_layout.layout, C_row, c_layout.layout, &cached.algo, workspace,
                                       ws_bytes, stream));
      did_fused_bias = true;
      return;
    }
  }

  MatmulDescGuard def_desc(compute_type, CUDA_R_32F);
  configure_common_tn_desc(def_desc.desc, CUBLASLT_EPILOGUE_DEFAULT, nullptr, dtype);
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, def_desc.desc, a_layout.layout, b_layout.layout, c_layout.layout,
                                                   c_layout.layout, pref.pref, req_heurs, heurs, &returned));
  if (returned <= 0 ||
      !select_best_heuristic_algo(lt, def_desc.desc, a_layout.layout, b_layout.layout, c_layout.layout, B_row, A_row,
                                   C_row, &alpha, &beta, workspace, ws_bytes, heurs, returned, do_autotune, stream,
                                   cached.algo)) {
    throw std::runtime_error("cuBLASLt heuristic failed for TN GEMM (M=" + std::to_string(M) +
                             ", N=" + std::to_string(N) + ", K=" + std::to_string(K) + ")");
  }
  cached.fused_bias = false;
  cached.from_disk = false;
  store_cached_algo(key, cached, do_autotune);

  H3CUDA_CUBLAS_CHECK(cublasLtMatmul(lt, def_desc.desc, &alpha, B_row, a_layout.layout, A_row, b_layout.layout, &beta,
                                   C_row, c_layout.layout, C_row, c_layout.layout, &cached.algo, workspace, ws_bytes,
                                   stream));
  did_fused_bias = false;
}

}  // namespace

BlasEngine::BlasEngine(std::size_t workspace_bytes)
    : workspace_bytes_(workspace_bytes > 0 ? workspace_bytes : kWorkspaceBytes) {
  H3CUDA_CUBLAS_CHECK(cublasLtCreate(&lt_));
  workspace_.alloc(workspace_bytes_);
  load_disk_autotune_cache(lt_);
}

BlasEngine::~BlasEngine() {
  if (lt_) {
    {
      std::lock_guard<std::mutex> lock(g_cache_mu);
      for (auto it = g_algo_cache.begin(); it != g_algo_cache.end();) {
        if (it->first.handle == lt_) {
          destroy_cached_layouts(it->second);
          it = g_algo_cache.erase(it);
        } else {
          ++it;
        }
      }
    }
    cublasLtDestroy(lt_);
    lt_ = nullptr;
  }
}

bool BlasEngine::has_cached_fp8_tn(int M, int N, int K, bool want_bias, bool aligned16) const {
  GemmKey key{lt_, M, N, K, static_cast<uint8_t>(GemmKind::FP8_BF16),
              static_cast<uint8_t>(want_bias ? 1 : 0), static_cast<uint8_t>(aligned16 ? 1 : 0)};
  std::lock_guard<std::mutex> lock(g_cache_mu);
  return g_algo_cache.find(key) != g_algo_cache.end();
}

void BlasEngine::gemm_fp8_tn(int M, int N, int K, const __nv_fp8_e4m3* A, const float* a_scale,
                             const __nv_fp8_e4m3* B, const float* b_scale, __nv_bfloat16* C,
                             const __nv_bfloat16* bias, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;

  const bool want_bias = (bias != nullptr);
  GemmKey key{lt_, M, N, K, static_cast<uint8_t>(GemmKind::FP8_BF16), static_cast<uint8_t>(want_bias ? 1 : 0),
              check_aligned16(A, B, C)};

  auto init_fp8_desc = [&](cublasLtMatmulDesc_t d, cublasLtEpilogue_t ep, const __nv_bfloat16* b_ptr) {
    // Full FP32 accumulation on Blackwell sm_120 (FAST_ACCUM = 0: 1:1 throughput on RTX PRO 6000 + full FP32 precision).
    const int8_t fast_accum = 0;
    H3CUDA_CUBLAS_CHECK(
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
    const void* a_scale_lt = static_cast<const void*>(b_scale);
    const void* b_scale_lt = static_cast<const void*>(a_scale);
    H3CUDA_CUBLAS_CHECK(
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_lt, sizeof(a_scale_lt)));
    H3CUDA_CUBLAS_CHECK(
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_lt, sizeof(b_scale_lt)));
    configure_common_tn_desc(d, ep, b_ptr, CUDA_R_16BF);
  };

  const float alpha = 1.0f;
  const float beta = 0.0f;

  CachedAlgo cached{};
  if (lookup_cached_algo(key, cached)) {
    MatmulDescGuard desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    init_fp8_desc(desc.desc, cached.fused_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT,
                  cached.fused_bias ? bias : nullptr);
    cublasStatus_t st = cublasLtMatmul(lt_, desc.desc, &alpha, B, cached.a_layout, A, cached.b_layout, &beta, C,
                                       cached.c_layout, C, cached.c_layout, &cached.algo, workspace_.data(),
                                       workspace_bytes_, stream);
    if (st == CUBLAS_STATUS_SUCCESS) {
      if (bias != nullptr && !cached.fused_bias) {
        launch_add_bias<__nv_bfloat16>(C, bias, M, N, stream);
      }
      return;
    }
    if (!cached.from_disk) {
      H3CUDA_CUBLAS_CHECK(st);
    }
    invalidate_cached_algo(key);
  }

  MatrixLayoutGuard a_layout(CUDA_R_8F_E4M3, static_cast<uint64_t>(K), static_cast<uint64_t>(N),
                             static_cast<int64_t>(K));
  MatrixLayoutGuard b_layout(CUDA_R_8F_E4M3, static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                             static_cast<int64_t>(K));
  MatrixLayoutGuard c_layout(CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), static_cast<int64_t>(N));

  PrefGuard pref(workspace_bytes_);
  const bool do_autotune = can_autotune_gemm(M, N, K, beta, stream);
  constexpr int kMaxHeurs = 64;
  const int req_heurs = do_autotune ? kMaxHeurs : 1;
  cublasLtMatmulHeuristicResult_t heurs[kMaxHeurs]{};
  int returned = 0;

  if (want_bias) {
    MatmulDescGuard bias_desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
    init_fp8_desc(bias_desc.desc, CUBLASLT_EPILOGUE_BIAS, bias);
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt_, bias_desc.desc, a_layout.layout, b_layout.layout,
                                                       c_layout.layout, c_layout.layout, pref.pref, req_heurs, heurs,
                                                       &returned);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0 &&
        select_best_heuristic_algo(lt_, bias_desc.desc, a_layout.layout, b_layout.layout, c_layout.layout, B, A, C,
                                   &alpha, &beta, workspace_.data(), workspace_bytes_, heurs, returned, do_autotune,
                                   stream, cached.algo)) {
      cached.fused_bias = true;
      cached.from_disk = false;
      store_cached_algo(key, cached, do_autotune);
      H3CUDA_CUBLAS_CHECK(cublasLtMatmul(lt_, bias_desc.desc, &alpha, B, a_layout.layout, A, b_layout.layout, &beta, C,
                                       c_layout.layout, C, c_layout.layout, &cached.algo, workspace_.data(),
                                       workspace_bytes_, stream));
      return;
    }
  }

  MatmulDescGuard def_desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
  init_fp8_desc(def_desc.desc, CUBLASLT_EPILOGUE_DEFAULT, nullptr);
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_, def_desc.desc, a_layout.layout, b_layout.layout,
                                                   c_layout.layout, c_layout.layout, pref.pref, req_heurs, heurs,
                                                   &returned));
  if (returned <= 0 ||
      !select_best_heuristic_algo(lt_, def_desc.desc, a_layout.layout, b_layout.layout, c_layout.layout, B, A, C,
                                  &alpha, &beta, workspace_.data(), workspace_bytes_, heurs, returned, do_autotune,
                                  stream, cached.algo)) {
    throw std::runtime_error("cuBLASLt heuristic failed for FP8 TN GEMM (M=" + std::to_string(M) +
                             ", N=" + std::to_string(N) + ", K=" + std::to_string(K) + ")");
  }
  cached.fused_bias = false;
  cached.from_disk = false;
  store_cached_algo(key, cached, do_autotune);

  H3CUDA_CUBLAS_CHECK(cublasLtMatmul(lt_, def_desc.desc, &alpha, B, a_layout.layout, A, b_layout.layout, &beta, C,
                                   c_layout.layout, C, c_layout.layout, &cached.algo, workspace_.data(),
                                   workspace_bytes_, stream));

  if (bias != nullptr) {
    launch_add_bias<__nv_bfloat16>(C, bias, M, N, stream);
  }
}

void BlasEngine::gemm_bf16_tn(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                              const __nv_bfloat16* bias, cudaStream_t stream, float beta) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  bool fused_bias = false;
  run_standard_tn(lt_, workspace_.data(), workspace_bytes_, GemmKind::BF16, CUDA_R_16BF, M, N, K, A, B, C, bias, beta,
                  stream, fused_bias);
  if (bias != nullptr && !fused_bias) {
    launch_add_bias<__nv_bfloat16>(C, bias, M, N, stream);
  }
}

void BlasEngine::gemm_fp16_tn(int M, int N, int K, const __half* A, const __half* B, __half* C, const __half* bias,
                              cudaStream_t stream, float beta) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  bool fused_bias = false;
  run_standard_tn(lt_, workspace_.data(), workspace_bytes_, GemmKind::FP16, CUDA_R_16F, M, N, K, A, B, C, bias, beta,
                  stream, fused_bias);
  if (bias != nullptr && !fused_bias) {
    launch_add_bias<__half>(C, bias, M, N, stream);
  }
}

void BlasEngine::gemm_f32_tn(int M, int N, int K, const float* A, const float* B, float* C, const float* bias,
                             cudaStream_t stream, float beta) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  bool fused_bias = false;
  run_standard_tn(lt_, workspace_.data(), workspace_bytes_, GemmKind::FP32, CUDA_R_32F, M, N, K, A, B, C, bias, beta,
                  stream, fused_bias);
  if (bias != nullptr && !fused_bias) {
    launch_add_bias<float>(C, bias, M, N, stream);
  }
}

void BlasEngine::gemm_f32_tn_batched(int batch, int M, int N, int K, const float* A, int64_t strideA, const float* B,
                                     int64_t strideB, float* C, int64_t strideC, float alpha, cudaStream_t stream) {
  if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return;
  // Row-major C[b, M, N] = alpha * A[b, M, K] @ B[b, N, K]^T
  // Col-major C^T[b, N, M] = alpha * (B^T[b, K, N])^T @ A^T[b, K, M]
  MatrixLayoutGuard a_layout(CUDA_R_32F, static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<int64_t>(K));
  MatrixLayoutGuard b_layout(CUDA_R_32F, static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<int64_t>(K));
  MatrixLayoutGuard c_layout(CUDA_R_32F, static_cast<uint64_t>(N), static_cast<uint64_t>(M), static_cast<int64_t>(N));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(a_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(b_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(c_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(a_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideB, sizeof(strideB)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(b_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideA, sizeof(strideA)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(c_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideC, sizeof(strideC)));

  MatmulDescGuard desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
  configure_common_tn_desc(desc.desc, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F);
  PrefGuard pref(workspace_bytes_);
  cublasLtMatmulHeuristicResult_t heur{};
  int returned = 0;
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_, desc.desc, a_layout.layout, b_layout.layout, c_layout.layout,
                                                   c_layout.layout, pref.pref, 1, &heur, &returned));
  if (returned <= 0 || heur.state != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLASLt batched FP32 TN heuristic failed");
  }
  const float beta = 0.0f;
  H3CUDA_CUBLAS_CHECK(cublasLtMatmul(lt_, desc.desc, &alpha, B, a_layout.layout, A, b_layout.layout, &beta, C,
                                   c_layout.layout, C, c_layout.layout, &heur.algo, workspace_.data(), workspace_bytes_,
                                   stream));
}

void BlasEngine::gemm_bf16_f32_tn_batched(int batch, int M, int N, int K, const __nv_bfloat16* A, int64_t strideA,
                                          const __nv_bfloat16* B, int64_t strideB, float* C, int64_t strideC,
                                          float alpha, cudaStream_t stream) {
  if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return;
  MatrixLayoutGuard a_layout(CUDA_R_16BF, static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<int64_t>(K));
  MatrixLayoutGuard b_layout(CUDA_R_16BF, static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<int64_t>(K));
  MatrixLayoutGuard c_layout(CUDA_R_32F, static_cast<uint64_t>(N), static_cast<uint64_t>(M), static_cast<int64_t>(N));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(a_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(b_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(c_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(a_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideB, sizeof(strideB)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(b_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideA, sizeof(strideA)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(c_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideC, sizeof(strideC)));

  MatmulDescGuard desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
  configure_common_tn_desc(desc.desc, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F);
  PrefGuard pref(workspace_bytes_);
  cublasLtMatmulHeuristicResult_t heur{};
  int returned = 0;
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_, desc.desc, a_layout.layout, b_layout.layout, c_layout.layout,
                                                   c_layout.layout, pref.pref, 1, &heur, &returned));
  if (returned <= 0 || heur.state != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLASLt batched BF16->FP32 TN heuristic failed");
  }
  const float beta = 0.0f;
  H3CUDA_CUBLAS_CHECK(cublasLtMatmul(lt_, desc.desc, &alpha, B, a_layout.layout, A, b_layout.layout, &beta, C,
                                   c_layout.layout, C, c_layout.layout, &heur.algo, workspace_.data(), workspace_bytes_,
                                   stream));
}

void BlasEngine::gemm_bf16_tn_batched(int batch, int M, int N, int K, const __nv_bfloat16* A, int64_t strideA,
                                      const __nv_bfloat16* B, int64_t strideB, __nv_bfloat16* C, int64_t strideC,
                                      float alpha, cudaStream_t stream) {
  if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return;
  MatrixLayoutGuard a_layout(CUDA_R_16BF, static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<int64_t>(K));
  MatrixLayoutGuard b_layout(CUDA_R_16BF, static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<int64_t>(K));
  MatrixLayoutGuard c_layout(CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), static_cast<int64_t>(N));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(a_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(b_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(
      cublasLtMatrixLayoutSetAttribute(c_layout.layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(a_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideB, sizeof(strideB)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(b_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideA, sizeof(strideA)));
  H3CUDA_CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(c_layout.layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &strideC, sizeof(strideC)));

  MatmulDescGuard desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
  configure_common_tn_desc(desc.desc, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_16BF);
  PrefGuard pref(workspace_bytes_);
  cublasLtMatmulHeuristicResult_t heur{};
  int returned = 0;
  H3CUDA_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt_, desc.desc, a_layout.layout, b_layout.layout, c_layout.layout,
                                                   c_layout.layout, pref.pref, 1, &heur, &returned));
  if (returned <= 0 || heur.state != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLASLt batched BF16->BF16 TN heuristic failed");
  }
  const float beta = 0.0f;
  H3CUDA_CUBLAS_CHECK(cublasLtMatmul(lt_, desc.desc, &alpha, B, a_layout.layout, A, b_layout.layout, &beta, C,
                                   c_layout.layout, C, c_layout.layout, &heur.algo, workspace_.data(), workspace_bytes_,
                                   stream));
}

namespace {

__global__ void dequant_fp8_to_bf16_vec4_kernel(const __nv_fp8_e4m3* __restrict__ x,
                                                const float* __restrict__ scale_ptr,
                                                __nv_bfloat16* __restrict__ out, int64_t numel4) {
  const float scale = *scale_ptr;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const auto* x4 = reinterpret_cast<const uchar4*>(x);
  auto* out2 = reinterpret_cast<__nv_bfloat162*>(out);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel4; i += stride) {
    const uchar4 v = x4[i];
    __nv_fp8_e4m3 f0, f1, f2, f3;
    f0.__x = v.x;
    f1.__x = v.y;
    f2.__x = v.z;
    f3.__x = v.w;
    out2[2 * i] = __floats2bfloat162_rn(static_cast<float>(f0) * scale, static_cast<float>(f1) * scale);
    out2[2 * i + 1] = __floats2bfloat162_rn(static_cast<float>(f2) * scale, static_cast<float>(f3) * scale);
  }
}

__global__ void dequant_fp8_to_bf16_scalar_kernel(const __nv_fp8_e4m3* __restrict__ x,
                                                  const float* __restrict__ scale_ptr,
                                                  __nv_bfloat16* __restrict__ out, int64_t numel) {
  const float scale = *scale_ptr;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
    out[i] = __float2bfloat16(static_cast<float>(x[i]) * scale);
  }
}

}  // namespace

void dequant_fp8_to_bf16(const __nv_fp8_e4m3* x, const float* scale_ptr, __nv_bfloat16* out, int64_t numel,
                         cudaStream_t stream) {
  if (numel <= 0) return;
  constexpr int kThreads = 256;
  const bool aligned4 = ((numel & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 3u) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0);
  if (aligned4) {
    const int64_t numel4 = numel >> 2;
    int blocks = static_cast<int>((numel4 + kThreads - 1) / kThreads);
    if (blocks > 65535) blocks = 65535;
    dequant_fp8_to_bf16_vec4_kernel<<<blocks, kThreads, 0, stream>>>(x, scale_ptr, out, numel4);
  } else {
    int blocks = static_cast<int>((numel + kThreads - 1) / kThreads);
    if (blocks > 65535) blocks = 65535;
    dequant_fp8_to_bf16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(x, scale_ptr, out, numel);
  }
  H3CUDA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3cuda
