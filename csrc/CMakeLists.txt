cmake_minimum_required(VERSION 3.24)
project(h3cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "120a-real")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(h3cuda_core STATIC
  core/safetensors.cpp
  core/fp8_gemm.cu
  core/fp8_fused_sm120.cu
  core/ops.cu
  core/baker.cpp
)
target_include_directories(h3cuda_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3cuda_core PUBLIC CUDA::cudart CUDA::cublasLt CUDA::cuda_driver Threads::Threads)

add_library(h3cuda_attn STATIC
  attn/dense_fp8_sm120.cu
  attn/spark_fp8_sm120.cu
)
target_include_directories(h3cuda_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3cuda_attn PUBLIC h3cuda_core)

add_library(h3cuda_models STATIC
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
target_include_directories(h3cuda_models PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3cuda_models PUBLIC h3cuda_attn h3cuda_core)

add_executable(h3cuda
  server/media.cpp
  server/http_server.cpp
  server/main.cpp
)
target_include_directories(h3cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(h3cuda PRIVATE h3cuda_models h3cuda_attn h3cuda_core)

foreach(tgt h3cuda_core h3cuda_attn h3cuda_models h3cuda)
  target_compile_options(${tgt} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -lineinfo>
  )
endforeach()

install(TARGETS h3cuda RUNTIME DESTINATION bin)
