# minimax-h3-blackwell

Serving MiniMax-H3 on `vLLM-Omni` needs an NVIDIA B200 (`150 GiB` VRAM, `20+ GB` PyTorch image) and takes **140 s** to cold-boot.

Bare-metal C++20/CUDA inference via [sfumato-ai/tela](https://github.com/sfumato-ai/tela) eliminates the Python ML stack and boots in seconds, enabling aggressive scale-down serving. Because upstream `tela` is designed to fit MiniMax-H3 onto memory-constrained consumer GPUs, its defaults stay memory-conservative even on a **`96 GB` RTX PRO 6000 Blackwell** — where we are not memory-limited at all — leaving warm throughput behind B200.

The goal of this project is B200-class warm throughput with fast cold boots at less than half the cost, targeting an **RTX PRO 6000 Blackwell** across **every MiniMax-H3 task** without compromising visual fidelity.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=11" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=11" />
    <img alt="Figure 1: 10s 1344x768 MiniMax-H3 warm and cold time-to-clip comparing B200 vLLM-Omni, L40S stock tela, RTX PRO 6000 stock tela, and RTX PRO 6000 minimax-h3-blackwell." src="assets/gpu-benchmarks-light.svg?v=11" width="100%" />
  </picture>
</p>

<sub>Figure 1: Warm steady-state and cold-start wall time for a 10 s `1344×768` 24 fps clip (identical 8-bit weights, 8-step LightX2V v1.1 schedule, and full 36-layer Video VAE on every engine).</sub>

## Contents

- [1. Architecture](#1-architecture)
- [2. Why Stock `tela` Trails B200](#2-why-stock-tela-trails-b200)
- [3. Schedule and Attention](#3-schedule-and-attention)
- [4. Blackwell Kernel Optimizations](#4-blackwell-kernel-optimizations)
- [5. Cost Comparison](#5-cost-comparison)
- [Quickstart](#quickstart) · [Samples](#samples)

## 1. Architecture

MiniMax-H3 models joint video and audio generation through a single unified pipeline across Text-to-Video (`T2V`), First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`). As illustrated in Figure 2, prompts are encoded once by a 32B Qwen3-VL backbone at layer 50 and projected by a Token Refiner, while reference frames and audio guides pass through the video and audio VAE encoders. A 50-block, 33B joint Omni DiT then denoises concatenated video and audio latents over an 8-step schedule before decoding through the full 36-layer Video VAE and an Audio VAE with BigVGAN.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=8" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=8" />
    <img alt="Figure 2: MiniMax-H3 Omni pipeline mapped to CPU and RTX Blackwell GPU." src="assets/architecture-light.svg?v=8" width="100%" />
  </picture>
</p>

<sub>Figure 2: End-to-end execution across host CPU and RTX Blackwell (`sm_120a`) GPU.</sub>

## 2. Why Stock `tela` Trails B200

We benchmarked unmodified [sfumato-ai/tela](https://github.com/sfumato-ai/tela) on both an L40S (`48 GB`) and an RTX PRO 6000 (`96 GB`) using its recommended fast configuration (default Spark attention at 20% top-k with 2 dense warmup steps, 8-step LightX2V v1.1 LoRA, full 36-layer Video VAE, standard build). Running stock `tela` on a cheaper L40S takes `157.2 s` warm (`174.8 s` on `Ref2VA`) — slower and more expensive per clip than an RTX PRO 6000. Moving to an RTX PRO 6000 cuts warm latency to `88.0 s` (`98.9 s` on `Ref2VA`) and cold boot to `16.6 s` (vs. `140.2 s` on B200 `vLLM-Omni`), but still trails B200's `65.7 s` (`68.8 s`) for two reasons:

- **Memory-conservative staging and redundant work:** Engineered for smaller GPUs, stock `tela` stages sparse attention routing tables through host memory over PCIe, disables CUDA Graphs at 10 s token counts, and evaluates all 8 DiT steps (2 dense warmup steps + 6 sparse steps at 20% top-k) — even though `96 GB` of VRAM easily holds the entire 8-bit DiT (`21 GB`), 32B Qwen3-VL encoder, full 36-layer Video VAE, and attention caches resident simultaneously with zero offloading.
- **Unfused kernels and cold-start JIT:** Runtime LoRA math, unfused intermediate memory writes, and virtual PTX compilation add extra GPU overhead on every step plus a `+10 s` JIT stall on the first cold job.

## 3. Schedule and Attention

Two minimal schedule changes address the first bottleneck while keeping **stock `tela`'s exact 2 full dense warmup steps (`spark-warmup=0.25`)**, **stock 20% Spark top-k (`spark-topk=0.20`)**, **8-bit (`INT8`) weights**, **8-step LightX2V v1.1 schedule**, and **full untiled 36-layer Video VAE** completely untouched across every task:

- **Offline LoRA folding and VRAM-resident Spark reuse:** Because `96 GB` VRAM removes memory pressure, we keep all weights, codecs, and sparse routing tables permanently resident on GPU with zero PCIe staging or eviction. We merge the 8-step LoRA into the weights ahead of time (eliminating runtime adapter math and speeding up cold boot), keep Steps 0 and 1 100% dense to lock scene composition and sharp detail, compute the 20% sparse routing table once on Step 2, and reuse it directly from VRAM across Steps 4 and 7 inside CUDA Graphs.
- **Skipping redundant denoising steps:** Once global layout is locked after the two dense steps, we estimate 3 middle steps (Steps 3, 5, and 6) from prior velocities instead of running the full DiT — reducing full evaluations from 8 to 5 while staying at `31.3–33.3 dB` PSNR against full 8-step inference.

## 4. Blackwell Kernel Optimizations

Hardware CUPTI traces on RTX PRO 6000 (`sm_120a`) showed that the remaining bottlenecks were `cp.async` global-to-shared memory loads and softmax/MMA stalls in dense and Spark attention, intermediate activation writes, partial CUDA Graph capture on Step 2, per-clip Video VAE weight uploads, and sequential post-decode H.264 encoding. Figure 3 compares the GPU kernel breakdown for a 10 s `T2V` clip before and after our kernel patch (`cpp/optimize.patch`) on the identical 36-layer Video VAE.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=6" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=6" />
    <img alt="Figure 3: Proportional CUPTI hardware GPU flame graph on RTX PRO 6000 Blackwell for 10s T2V with the full 36-layer Video VAE." src="assets/flamegraph-compare-light.svg?v=6" width="100%" />
  </picture>
</p>

<sub>Figure 3: Hardware CUPTI GPU kernel breakdown on RTX PRO 6000 for a 10 s `1344×768` `T2V` clip (identical 36-layer Video VAE). Interactive trace archived in [rtx6000_flamegraph_evolution.html](assets/flamegraphs/rtx6000_flamegraph_evolution.html).</sub>

To remove these bottlenecks without changing output quality, we replace `cp.async` with hardware-swizzled **2D TMA (`mbarrier`)** loads plus double-buffered QK `ldmatrix` and interleaved `ex2`/FP8-PV pipelines across both dense and Spark attention (`−5.24 s` on attention alone), fuse SwiGLU activation with INT8 tile quantization in registers (using `DualSwiGLU128` on the Video VAE and L2-resident `DualSwiGLU256` on the DiT), move quantization rotations into warp shuffles, keep sparse routing tables and the 36-layer Video VAE weights resident in VRAM so **every sparse DiT step (including Step 2 `spark_reblock`) and the 36-layer ViT decoder replay inside CUDA Graphs**, overlap H.264 encoding with frame decode via a concurrent streaming FFmpeg pipe (`io_out ≈ 0 ms`), and compile native `120a-real` binaries without virtual PTX while persisting the CUDA cache. Together, these changes shave **`5.67 s`** of pure GPU kernel time plus **`~1.8 s`** of post-decode encoding latency off every 10 s clip and eliminate the `+10–11 s` first-job JIT stall, bringing cold boot to `6.9 s` and outperforming NVIDIA B200 (`vLLM-Omni`) across all three tasks.

## 5. Cost Comparison

| Setup (`1344×768`, 10 s clip) | 10 s Time | $/sec of video | $/10 s clip |
|---|---:|---:|---:|
| **RTX PRO 6000 · `minimax-h3-blackwell`** | 64.8 s | **$0.0063** | **$0.063** |
| RTX PRO 6000 · stock `tela` | 98.9 s | $0.0100 | $0.100 |
| L40S · stock `tela` | 174.8 s | $0.0108 | $0.108 |
| B200 · `vLLM-Omni` | 68.8 s | $0.0160 | $0.160 |
| Hosted MiniMax H3 Turbo (`fal.ai`) | — | $0.0400 | $0.400 |
| Hosted MiniMax H3 (`fal.ai`) | — | $0.0600 | $0.600 |
| Hosted MiniMax H3 (`OpenRouter` / MiniMax API) | — | $0.0800 | $0.800 |

<sub>Table 1: Worst-case (`Ref2VA`) self-hosted cost using on-demand Modal all-in hourly rates (`$3.52/hr` RTX PRO 6000 `2c/4G`, `$3.64/hr` RTX PRO 6000 stock `tela` `4c/8G`, `$2.23/hr` L40S `4c/8G`, `$8.38/hr` B200 `8c/64G`; all four self-hosted setups run the identical full 36-layer Video VAE) versus published pay-as-you-go `768p` hosted API output rates, excluding extra reference-input surcharges.</sub>

## Quickstart

Pull the prebuilt Blackwell `sm_120a` image from GHCR and mount a persistent `/models` volume:

```bash
# 1. Download base INT8 + Qwen3-VL + VAEs and pre-fold 8-step v1.1 LoRAs onto /models
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  prepare-weights --models-dir /models --bake-int8

# 2. Launch the HTTP server (serves T2V, I2V/FL2VA, and Ref2VA with the full 36-layer Video VAE)
docker run --rm --gpus all -p 8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  serve --listen 0.0.0.0:8765 --partition fl2va
```

### Python API

Embed `H3Server` in any container worker (`4 CPU / 8 GiB RAM` for `6.9 s` scale-to-zero cold starts, or `2 CPU / 4 GiB RAM` for warm pools):

```python
from pathlib import Path
from minimax_h3_blackwell import H3Server, ServerConfig

with H3Server(ServerConfig(
    models_dir=Path("/models"),
    cache_dir=Path("/cache"),
    partition="fl2va",
)) as server:
    result = server.render(
        prompt="Slow cinematic push-in across a sunlit brass watchmaker workbench",
        out=Path("/outputs/clip.mp4"),
        seconds=10.0,
        seed=42,
    )
```

## Samples

Side-by-side outputs (`1344×768`, 24 fps, identical prompts, reference inputs, and full 36-layer Video VAE) comparing **B200 `vLLM-Omni`** against **RTX PRO 6000 `minimax-h3-blackwell`**:

### 10 s Text-to-Video (Cinematic Tracking Shot)

| B200 · `vLLM-Omni` (`65.7 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`59.1 s`) |
|---|---|
| ![B200 10s Kyoto rain alley preview](assets/samples/kyoto_b200_preview.webp?v=4) | ![RTX PRO 6000 10s Kyoto rain alley preview](assets/samples/kyoto_rtx6000_preview.webp?v=5) |
| [Full 1344×768 MP4 (18.9 MB)](assets/samples/kyoto_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (5.5 MB)](assets/samples/kyoto_10s_rtx6000_int8.mp4) |

### 5 s Image-to-Video (Animated Diagram · Text Preservation)

| B200 · `vLLM-Omni` (`26.5 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`25.1 s`) |
|---|---|
| ![B200 5s diagram preview](assets/samples/diagram_b200_preview.webp?v=4) | ![RTX PRO 6000 5s diagram preview](assets/samples/diagram_rtx6000_preview.webp?v=5) |
| [Full 1344×768 MP4 (4.7 MB)](assets/samples/diagram_5s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (0.7 MB)](assets/samples/diagram_5s_rtx6000_int8.mp4) |

### 10 s Reference-to-Video (English Forced-Audio Lip-Sync)

| B200 · `vLLM-Omni` (`68.8 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`64.8 s`) |
|---|---|
| ![B200 10s English Ref2VA preview](assets/samples/presenter_en_b200_preview.webp?v=4) | ![RTX PRO 6000 10s English Ref2VA preview](assets/samples/presenter_en_rtx6000_preview.webp?v=5) |
| [Full 1344×768 MP4 + English audio (7.4 MB)](assets/samples/presenter_en_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 + 48 kHz English audio (2.5 MB)](assets/samples/presenter_en_10s_rtx6000_int8.mp4) |

Figure 4 shows native 100%-zoom `280×280` pixel crops taken directly from the three sample outputs above comparing B200 `vLLM-Omni` against RTX PRO 6000 `minimax-h3-blackwell` on the identical full 36-layer Video VAE.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/visual-parity-dark.svg?v=4" />
    <source media="(prefers-color-scheme: light)" srcset="assets/visual-parity-light.svg?v=4" />
    <img alt="Figure 4: 100%-zoom native pixel crops comparing B200 vLLM-Omni against RTX PRO 6000 minimax-h3-blackwell across T2V, I2V diagram, and Ref2VA English lip-sync on the identical full 36-layer Video VAE." src="assets/visual-parity-light.svg?v=4" width="100%" />
  </picture>
</p>
