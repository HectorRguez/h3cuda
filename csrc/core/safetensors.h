#pragma once

#include "core/cuda_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3cuda {

struct TensorMeta {
  std::string name;
  DType dtype = DType::BF16;
  std::vector<int64_t> shape;
  std::size_t data_offset = 0;  // relative to start of file
  std::size_t nbytes = 0;
  int shard_idx = 0;

  int64_t numel() const noexcept {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

// High-throughput SafeTensors reader supporting single files or sharded directories (`*.index.json`).
// Uses O_DIRECT (when cold in page cache) + multi-threaded pread + double-buffered 4 KiB-aligned pinned DMA.
class SafeTensorsReader {
 public:
  struct DeviceCopyItem {
    std::string name;
    void* dst = nullptr;
  };

  SafeTensorsReader();
  ~SafeTensorsReader();

  SafeTensorsReader(const SafeTensorsReader&) = delete;
  SafeTensorsReader& operator=(const SafeTensorsReader&) = delete;
  SafeTensorsReader(SafeTensorsReader&& o) noexcept;
  SafeTensorsReader& operator=(SafeTensorsReader&& o) noexcept;

  // Opens either a single .safetensors file or a directory containing .safetensors / .index.json.
  void open(const std::filesystem::path& path);
  void close() noexcept;

  bool has(const std::string& name) const;
  const TensorMeta& meta(const std::string& name) const;
  const void* raw_ptr(const std::string& name) const;
  std::vector<std::string> keys() const;
  std::string metadata(const std::string& key) const;

  // Copy tensor directly to device buffer (exact bytes, no conversion).
  void load_to_device(const std::string& name, void* dst, cudaStream_t stream = nullptr) const;
  // Offset-sorted, coalesced, multi-threaded O_DIRECT/pread + double-buffered pinned H2D batch upload.
  void load_batch_to_device(const std::vector<DeviceCopyItem>& items, cudaStream_t stream = nullptr,
                            int io_threads = 4) const;
  // Read an arbitrary byte slice [byte_offset, byte_offset + nbytes) of tensor `name` into host memory via pread.
  void read_slice_to_host(const std::string& name, std::size_t byte_offset, void* dst, std::size_t nbytes) const;
  // Load tensor to host float32 vector (auto-converts FP32/BF16/FP16/FP8_E4M3).
  std::vector<float> load_f32(const std::string& name) const;

 private:
  struct DirectState;
  struct Shard {
    int fd = -1;
    void* map_ptr = nullptr;
    std::size_t map_size = 0;
    std::size_t header_end = 0;
    std::filesystem::path path;
    std::unique_ptr<DirectState> direct;

    Shard();
    ~Shard();
    Shard(Shard&&) noexcept;
    Shard& operator=(Shard&&) noexcept;
  };

  void open_shard(const std::filesystem::path& file_path);

  std::vector<Shard> shards_;
  std::unordered_map<std::string, TensorMeta> tensors_;
  std::unordered_map<std::string, std::string> meta_kv_;
};

struct WriteTensorSpec {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  const void* data;
  std::size_t nbytes;
};

// Writes a single clean .safetensors file (8-byte aligned payload, optional string metadata).
void write_safetensors(const std::filesystem::path& out_path, const std::vector<WriteTensorSpec>& tensors,
                       const std::unordered_map<std::string, std::string>& metadata = {});

}  // namespace h3cuda
