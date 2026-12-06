cmake_minimum_required(VERSION 3.24)
project(h3bw LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "120a-real")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(h3bw_core STATIC
  core/safetensors.cpp
  core/fp8_gemm.cu
  core/ops.cu
  core/baker.cpp
)
target_include_directories(h3bw_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3bw_core PUBLIC CUDA::cudart CUDA::cublasLt CUDA::cuda_driver Threads::Threads)

add_library(h3bw_attn STATIC
  attn/dense_fp8_sm120.cu
  attn/spark_fp8_sm120.cu
)
target_include_directories(h3bw_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3bw_attn PUBLIC h3bw_core)

add_library(h3bw_models STATIC
  models/dit/packing.cpp
  models/dit/dit.cpp
  models/dit/sampler.cpp
  models/vae/video_vae_kernels.cu
  models/vae/video_vae.cpp
  models/vae/audio_vae_kernels.cu
  models/vae/audio_vae.cpp
  models/qwen3vl/tokenizer.cpp
  models/qwen3vl/qwen3vl_kernels.cu
  models/qwen3vl/qwen3vl.cpp
)
target_include_directories(h3bw_models PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3bw_models PUBLIC h3bw_attn h3bw_core)

add_executable(h3bw
  server/media.cpp
  server/http_server.cpp
  server/main.cpp
)
target_include_directories(h3bw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3bw PRIVATE h3bw_models h3bw_attn h3bw_core)

foreach(tgt h3bw_core h3bw_attn h3bw_models h3bw)
  target_compile_options(${tgt} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -lineinfo>
  )
endforeach()

install(TARGETS h3bw RUNTIME DESTINATION bin)
