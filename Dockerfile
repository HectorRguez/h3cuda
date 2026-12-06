# Multi-stage CUDA 12.9 standalone PyTorch-less runtime image for MiniMax-H3 on NVIDIA RTX Blackwell (sm_120a)
# Compiles the MIT-licensed C++20/CUDA `h3cuda` engine natively to 120a-real cubins (RTX PRO 6000 Blackwell).
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS builder

ARG CUDA_ARCH=120a-real

ENV DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    cmake ninja-build g++-13 pkg-config ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Build standalone C++20/CUDA Blackwell engine (`h3cuda`) directly from csrc/ (zero PyTorch, zero external runtime)
WORKDIR /src
COPY csrc /src/csrc

RUN cmake -S /src/csrc -B /src/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=g++-13 \
      -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    && cmake --build /src/build --target h3cuda --parallel "$(nproc)" \
    && strip /src/build/h3cuda

# Collect ONLY the minimal CUDA shared libraries linked by `h3cuda` (libcuda.so.1 comes from host driver)
RUN mkdir -p /cuda-libs \
    && ldd /src/build/h3cuda \
    && cp -a /usr/local/cuda/lib64/libcudart.so.12* \
             /usr/local/cuda/lib64/libcublas.so.12* \
             /usr/local/cuda/lib64/libcublasLt.so.12* \
             /cuda-libs/ \
    && ls -lh /src/build/h3cuda /cuda-libs/

# Ultra-slim PyTorch-less Ubuntu 24.04 runtime image (~1.1 GB unpacked; weights mount at /models)
FROM ubuntu:24.04 AS runtime

LABEL org.opencontainers.image.source="https://github.com/HectorRguez/minimax-h3-blackwell" \
      org.opencontainers.image.description="Standalone MIT-licensed RTX Blackwell (sm_120a) C++/CUDA inference engine for MiniMax-H3 (T2V, I2V, Ref2VA audio+video)" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/lib/cuda \
    H3CUDA_BIN=/opt/h3cuda/bin/h3cuda \
    H3CUDA_MODELS=/models \
    H3CUDA_CACHE=/cache \
    CUDA_CACHE_PATH=/cache/nv_compute_cache_sm120 \
    CUDA_CACHE_MAXSIZE=2147483648 \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE /app/
COPY minimax_h3_blackwell /app/minimax_h3_blackwell

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip ffmpeg ca-certificates libgomp1 \
    && pip3 install --no-cache-dir --break-system-packages "/app[weights]" \
    && apt-get purge -y --auto-remove python3-pip \
    && rm -rf /var/lib/apt/lists/* /root/.cache

COPY --from=builder /cuda-libs/ /usr/local/lib/cuda/
RUN echo "/usr/local/lib/cuda" > /etc/ld.so.conf.d/cuda.conf && ldconfig

RUN mkdir -p /opt/h3cuda/bin /models /cache
COPY --from=builder /src/build/h3cuda /opt/h3cuda/bin/h3cuda
RUN chmod 0755 /opt/h3cuda/bin/h3cuda && ln -sf /opt/h3cuda/bin/h3cuda /usr/local/bin/h3cuda

EXPOSE 8765

ENTRYPOINT ["minimax-h3-blackwell"]
CMD ["serve", "--listen", "0.0.0.0:8765"]
