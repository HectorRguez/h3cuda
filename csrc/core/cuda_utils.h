#pragma once

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3cuda {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": CUDA error on " + expr + ": " +
                             cudaGetErrorString(err));
  }
}

inline void cu_check(CUresult err, const char* expr, const char* file, int line) {
  if (err != CUDA_SUCCESS) {
    const char* msg = nullptr;
    cuGetErrorString(err, &msg);
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": CUDA Driver error on " + expr + ": " +
                             (msg ? msg : "unknown"));
  }
}

inline void cublas_check(cublasStatus_t st, const char* expr, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": cuBLASLt error on " + expr +
                             " (status=" + std::to_string(int(st)) + ")");
  }
}

#define H3CUDA_CUDA_CHECK(expr) ::h3cuda::cuda_check((expr), #expr, __FILE__, __LINE__)
#define H3CUDA_CU_CHECK(expr) ::h3cuda::cu_check((expr), #expr, __FILE__, __LINE__)
#define H3CUDA_CUBLAS_CHECK(expr) ::h3cuda::cublas_check((expr), #expr, __FILE__, __LINE__)

inline std::size_t align_up(std::size_t n, std::size_t a = 256) noexcept {
  return (n + a - 1) & ~(a - 1);
}

enum class DType : uint8_t {
  FP32 = 0,
  BF16 = 1,
  FP16 = 2,
  FP8_E4M3 = 3,
  INT32 = 4,
  UINT8 = 5,
};

inline std::size_t dtype_bytes(DType dt) noexcept {
  switch (dt) {
    case DType::FP32:
    case DType::INT32: return 4;
    case DType::BF16:
    case DType::FP16: return 2;
    case DType::FP8_E4M3:
    case DType::UINT8: return 1;
  }
  return 0;
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t bytes) { alloc(bytes); }
  ~DeviceBuffer() { free(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_) {
    o.ptr_ = nullptr;
    o.bytes_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      free();
      ptr_ = o.ptr_;
      bytes_ = o.bytes_;
      o.ptr_ = nullptr;
      o.bytes_ = 0;
    }
    return *this;
  }

  void alloc(std::size_t bytes) {
    if (bytes == 0) {
      free();
      return;
    }
    if (bytes <= bytes_ && ptr_) return;
    free();
    H3CUDA_CUDA_CHECK(cudaMalloc(&ptr_, bytes));
    bytes_ = bytes;
  }

  void free() noexcept {
    if (ptr_) {
      cudaFree(ptr_);
      ptr_ = nullptr;
      bytes_ = 0;
    }
  }

  void zero(cudaStream_t stream = nullptr) {
    if (ptr_ && bytes_) H3CUDA_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes_, stream));
  }

  void copy_from_host(const void* src, std::size_t bytes, cudaStream_t stream = nullptr) {
    alloc(bytes);
    if (bytes) H3CUDA_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, bytes, cudaMemcpyHostToDevice, stream));
  }

  void copy_to_host(void* dst, std::size_t bytes, cudaStream_t stream = nullptr) const {
    if (bytes) H3CUDA_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, bytes, cudaMemcpyDeviceToHost, stream));
  }

  template <typename T = void>
  T* data() noexcept {
    return reinterpret_cast<T*>(ptr_);
  }
  template <typename T = void>
  const T* data() const noexcept {
    return reinterpret_cast<const T*>(ptr_);
  }
  std::size_t bytes() const noexcept { return bytes_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

// Bump allocator over a single pre-allocated VRAM buffer (or non-owning sub-range view)
// for zero-overhead CUDA Graph safe scratch.
class Arena {
 public:
  static Arena make_view(void* ptr, std::size_t bytes) noexcept {
    Arena a;
    a.view_ptr_ = static_cast<uint8_t*>(ptr);
    a.view_bytes_ = bytes;
    return a;
  }

  void reserve(std::size_t bytes) {
    view_ptr_ = nullptr;
    view_bytes_ = 0;
    buf_.alloc(align_up(bytes, 4096));
    offset_ = 0;
  }
  void reset() noexcept { offset_ = 0; }
  std::size_t used() const noexcept { return offset_; }
  std::size_t capacity() const noexcept { return view_ptr_ ? view_bytes_ : buf_.bytes(); }
  std::uintptr_t base_addr() const noexcept {
    return reinterpret_cast<std::uintptr_t>(view_ptr_ ? view_ptr_ : buf_.data<uint8_t>());
  }

  template <typename T = void>
  T* alloc(std::size_t count, std::size_t align = 256) {
    uint8_t* base = view_ptr_ ? view_ptr_ : buf_.data<uint8_t>();
    const std::size_t cap = view_ptr_ ? view_bytes_ : buf_.bytes();
    std::size_t bytes = count * sizeof(std::conditional_t<std::is_void_v<T>, uint8_t, T>);
    std::size_t off = align_up(offset_, align);
    if (off + bytes > cap) {
      throw std::runtime_error("Arena OOM: requested " + std::to_string(off + bytes) + " > capacity " +
                               std::to_string(cap));
    }
    offset_ = off + bytes;
    return reinterpret_cast<T*>(base + off);
  }

  struct Scope {
    Arena& arena;
    std::size_t saved;
    explicit Scope(Arena& a) : arena(a), saved(a.offset_) {}
    ~Scope() { arena.offset_ = saved; }
  };

 private:
  DeviceBuffer buf_;
  uint8_t* view_ptr_ = nullptr;
  std::size_t view_bytes_ = 0;
  std::size_t offset_ = 0;
};

class CudaStream {
 public:
  CudaStream() { H3CUDA_CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking)); }
  ~CudaStream() {
    if (s_) cudaStreamDestroy(s_);
  }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  cudaStream_t get() const noexcept { return s_; }
  operator cudaStream_t() const noexcept { return s_; }
  void sync() const { H3CUDA_CUDA_CHECK(cudaStreamSynchronize(s_)); }

 private:
  cudaStream_t s_ = nullptr;
};

class CudaGraphExec {
 public:
  CudaGraphExec() = default;
  ~CudaGraphExec() { reset(); }
  CudaGraphExec(const CudaGraphExec&) = delete;
  CudaGraphExec& operator=(const CudaGraphExec&) = delete;
  CudaGraphExec(CudaGraphExec&& o) noexcept : exec_(o.exec_) { o.exec_ = nullptr; }
  CudaGraphExec& operator=(CudaGraphExec&& o) noexcept {
    if (this != &o) {
      reset();
      exec_ = o.exec_;
      o.exec_ = nullptr;
    }
    return *this;
  }

  void reset() noexcept {
    if (exec_) {
      cudaGraphExecDestroy(exec_);
      exec_ = nullptr;
    }
  }

  template <typename Fn>
  void capture(cudaStream_t stream, Fn&& fn) {
    reset();
    cudaGraph_t graph = nullptr;
    H3CUDA_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    try {
      fn();
    } catch (...) {
      cudaStreamEndCapture(stream, &graph);
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
    H3CUDA_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    H3CUDA_CUDA_CHECK(cudaGraphInstantiate(&exec_, graph, nullptr, nullptr, 0));
    cudaGraphDestroy(graph);
  }

  void launch(cudaStream_t stream) const { H3CUDA_CUDA_CHECK(cudaGraphLaunch(exec_, stream)); }
  explicit operator bool() const noexcept { return exec_ != nullptr; }

 private:
  cudaGraphExec_t exec_ = nullptr;
};

struct FP8Weight {
  __nv_fp8_e4m3* data = nullptr;  // [N, K] row-major (col-major KxN for cuBLASLt TN)
  float* scale = nullptr;          // [1] device float (per-tensor scale) OR [N] per-channel scale
  bool per_channel = false;
  int N = 0;
  int K = 0;
};

struct BF16Weight {
  __nv_bfloat16* data = nullptr;
  int N = 0;
  int K = 0;
};

}  // namespace h3cuda
