# Multi-stage CUDA 12.9 lean PyTorch-less runtime image for MiniMax-H3 on Blackwell (sm_120) & Ada (sm_89)
# Override CUDA_ARCH for your target GPU generation:
#   Blackwell sm_120 (RTX PRO 6000 / RTX 5090 / 5080, default, 0-PTX): --build-arg CUDA_ARCH=120a-real
#   Ada sm_89 (NVIDIA L40S / L4 / RTX 4090, 0-PTX):                    --build-arg CUDA_ARCH=89-real
#   Hopper sm_90 (NVIDIA H100):                                        --build-arg CUDA_ARCH=90-real
#   Multi-arch (L40S + H100 + Blackwell sm_120):                       --build-arg CUDA_ARCH="89-real;90-real;120a-real"
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS builder

ARG CUDA_ARCH=120a-real
ARG TELA_COMMIT=3742e8015518069ebd9aeb69124507eaac7ec9d6

ENV DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    git cmake ninja-build g++-13 pkg-config ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Clone upstream C++20/CUDA MiniMax-H3 runtime at pinned commit
WORKDIR /src
RUN git init tela \
    && cd tela \
    && git remote add origin https://github.com/sfumato-ai/tela.git \
    && git fetch --depth 1 origin "${TELA_COMMIT}" \
    && git checkout FETCH_HEAD

# Apply Blackwell sm_120a / Ada sm_89 optimization patch (Radial Step-0, Tile-INT8 SwiGLU, Spark CUDA Graphs, 4-phase TileShare, LightVAE-12L, 0-PTX)
COPY cpp/optimize.patch /src/optimize.patch
RUN cd /src/tela && git apply /src/optimize.patch

# Build pure C++20/CUDA binary (zero PyTorch, zero Python ML runtime)
RUN cmake -S /src/tela/native -B /src/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=g++-13 \
      -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
      -DH3_TESTS=OFF \
    && cmake --build /src/build --target h3-cli --parallel "$(nproc)" \
    && strip /src/build/tela

# Collect ONLY the minimal CUDA shared libraries linked by the binary (libcuda.so.1 comes from host driver)
RUN mkdir -p /cuda-libs \
    && ldd /src/build/tela \
    && cp -a /usr/local/cuda/lib64/libcudart.so.12* \
             /usr/local/cuda/lib64/libcublas.so.12* \
             /usr/local/cuda/lib64/libcublasLt.so.12* \
             /cuda-libs/ \
    && ls -lh /src/build/tela /cuda-libs/

# Ultra-slim PyTorch-less Ubuntu 24.04 runtime image (~1.1 GB unpacked; weights mount at /models)
FROM ubuntu:24.04 AS runtime

LABEL org.opencontainers.image.source="https://github.com/HectorRguez/minimax-h3-blackwell" \
      org.opencontainers.image.description="PyTorch-less Blackwell (sm_120) CUDA inference engine for MiniMax-H3 (T2V, I2V, Ref2VA audio+video)" \
      org.opencontainers.image.licenses="LicenseRef-Sfumato-Community-1.0 AND MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/lib/cuda \
    TELA_BIN=/opt/tela/bin/tela \
    TELA_MODELS=/models \
    TELA_CACHE=/cache \
    CUDA_CACHE_PATH=/cache/nv_compute_cache_sm120 \
    CUDA_CACHE_MAXSIZE=2147483648 \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE LICENSE-TELA /app/
COPY minimax_h3_blackwell /app/minimax_h3_blackwell

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip ffmpeg ca-certificates libgomp1 \
    && pip3 install --no-cache-dir --break-system-packages "/app[weights]" \
    && apt-get purge -y --auto-remove python3-pip \
    && rm -rf /var/lib/apt/lists/* /root/.cache

COPY --from=builder /cuda-libs/ /usr/local/lib/cuda/
RUN echo "/usr/local/lib/cuda" > /etc/ld.so.conf.d/cuda.conf && ldconfig

RUN mkdir -p /opt/tela/bin /models /cache
COPY --from=builder /src/build/tela /opt/tela/bin/tela
COPY --from=builder /src/tela/native/assets /opt/tela/assets
COPY --from=builder /src/tela/native/presets /opt/tela/presets
COPY --from=builder /src/tela/LICENSE /opt/tela/LICENSE
RUN chmod 0755 /opt/tela/bin/tela && ln -sf /opt/tela/bin/tela /usr/local/bin/tela

EXPOSE 8765

ENTRYPOINT ["minimax-h3-blackwell"]
CMD ["serve", "--listen", "0.0.0.0:8765"]
