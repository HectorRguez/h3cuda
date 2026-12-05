# minimax-h3-blackwell

Serving MiniMax-H3 on `vLLM-Omni` needs an NVIDIA B200 (`150 GiB` VRAM, `20+ GB` PyTorch image) and takes **155 s** to cold-boot.

Bare-metal C++20/CUDA inference via [sfumato-ai/tela](https://github.com/sfumato-ai/tela) eliminates the Python ML stack and boots in seconds, enabling aggressive scale-down serving. Out of the box on an RTX PRO 6000, however, its warm throughput still trails B200.

The goal of this project is faster-than-B200 throughput with fast cold boots, targeting an **RTX PRO 6000 Blackwell** across **every MiniMax-H3 task**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=6" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=6" />
    <img alt="Figure 1: 10s 1344x768 MiniMax-H3 warm and cold time-to-clip comparing B200 vLLM-Omni, RTX PRO 6000 stock tela, and RTX PRO 6000 minimax-h3-blackwell." src="assets/gpu-benchmarks-light.svg?v=6" width="100%" />
  </picture>
</p>

<sub>Figure 1: Warm steady-state and cold-start wall time for a 10 s `1344×768` 24 fps clip (full 36-layer Video VAE on RTX PRO 6000; 12-layer LightVAE on B200 `vLLM-Omni`).</sub>

## Contents

- [1. Architecture](#1-architecture)
- [2. Why Stock `tela` Trails B200](#2-why-stock-tela-trails-b200)
- [3. Schedule and Decoder](#3-schedule-and-decoder)
- [4. Blackwell Kernel Optimizations](#4-blackwell-kernel-optimizations)
- [5. Cost Comparison](#5-cost-comparison)
- [Quickstart](#quickstart) · [Samples](#samples)

## 1. Architecture

MiniMax-H3 models joint video and audio generation through a single unified pipeline across Text-to-Video (`T2V`), First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`). As illustrated in Figure 2, prompts are encoded once by a 32B Qwen3-VL backbone at layer 50 and projected by a Token Refiner, while reference frames and audio guides pass through the video and audio VAE encoders. A 50-block, 33B joint Omni DiT then denoises concatenated video and audio latents over an 8-step schedule before decoding through the full 36-layer Video VAE and an Audio VAE with BigVGAN.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=6" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=6" />
    <img alt="Figure 2: MiniMax-H3 Omni pipeline mapped to CPU and RTX Blackwell GPU." src="assets/architecture-light.svg?v=6" width="100%" />
  </picture>
</p>

<sub>Figure 2: End-to-end execution across host CPU and RTX Blackwell (`sm_120a`) GPU.</sub>

## 2. Why Stock `tela` Trails B200

We benchmarked unmodified [sfumato-ai/tela](https://github.com/sfumato-ai/tela) on an RTX PRO 6000 using its recommended fast configuration (default Spark attention at 20% top-k, 8-step LightX2V v1.1 LoRA, full 36-layer Video VAE, standard build). Although cold boot drops from `154.6 s` on B200 `vLLM-Omni` to `16.6 s`, a 10 s clip still takes `88.0 s` warm (`98.9 s` on `Ref2VA`) versus `61.9 s` (`65.5 s`) on B200 for three reasons:

- **Redundant denoising and attention work:** Stock `tela` evaluates all 8 DiT steps (2 full dense warmup steps + 6 sparse steps), recomputing sparse attention maps and copying them over PCIe on every step without CUDA Graphs.
- **Un-tiled video VAE decode:** Stock `tela` decodes every frame across all 36 Video VAE layers without seam-free tile sharing (`5.9 s` per 10 s clip).
- **Unfused kernels and cold-start JIT:** Runtime LoRA math, unfused intermediate memory writes, and virtual PTX compilation add extra GPU overhead on every step plus a `+10 s` JIT stall on the first cold job.

## 3. Schedule and Decoder

Three schedule and decoder changes address the first two bottlenecks while keeping the **exact same 8-bit (`INT8`) DiT weights, 8-step LightX2V v1.1 schedule, and full 36-layer Video VAE** as stock `tela`:

- **Offline LoRA folding and attention reuse:** We merge the 8-step LoRA into the weights ahead of time, removing adapter math at runtime and speeding up cold boot. On Step 0, we keep text and audio attention full while sparsifying video-only attention; on Step 1, we compute the sparse attention map once (tapering from `12%` to `8%`) and reuse it directly from GPU memory across Steps 2, 4, and 7 inside CUDA Graphs.
- **Skipping redundant denoising steps:** Because adjacent middle steps change very slowly, we estimate 3 of the 8 steps (Steps 3, 5, and 6) from prior velocities instead of running the full DiT — reducing full model evaluations from 8 to 5 while preserving lip-sync and facial structure (`35.5–38.3 dB` PSNR vs. 2-skip).
- **Seam-free tiled 36-layer Video VAE:** Rotating tile boundaries across layers speeds up the full 36-layer Video VAE (`5.9 s → 4.3 s`) while eliminating the vertical seam left by fixed tiling at zero extra runtime cost — matching stock `tela`'s full decoder capacity without distilling to a smaller VAE.

## 4. Blackwell Kernel Optimizations

Hardware CUPTI traces on RTX PRO 6000 (`sm_120a`) showed that the remaining non-GEMM overhead came from intermediate activation writes, quantization staging, and host-device copies. Figure 3 compares the GPU kernel breakdown for a 10 s `T2V` clip before and after our kernel patch (`cpp/optimize.patch`) on the identical 36-layer Video VAE.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=5" />
    <img alt="Figure 3: Proportional CUPTI hardware GPU flame graph on RTX PRO 6000 Blackwell for 10s T2V with the full 36-layer Video VAE." src="assets/flamegraph-compare-light.svg?v=5" width="100%" />
  </picture>
</p>

<sub>Figure 3: Hardware CUPTI GPU kernel breakdown on RTX PRO 6000 for a 10 s `1344×768` `T2V` clip (identical 36-layer Video VAE). Interactive trace archived in [rtx6000_flamegraph_evolution.html](assets/flamegraphs/rtx6000_flamegraph_evolution.html).</sub>

To remove these bottlenecks, we fuse SwiGLU activation with INT8 quantization directly in registers (cutting intermediate activation memory traffic nearly in half), move quantization rotations into warp shuffles instead of shared memory, keep reused sparse attention tables in VRAM so Steps 2, 4, and 7 replay as CUDA Graphs, and compile native `120a-real` binaries without virtual PTX while persisting the CUDA cache. Together, these changes shave **`1.75 s`** of pure GPU kernel time off every 10 s clip and eliminate the `+10–11 s` first-job JIT stall, bringing cold boot down to `6.9 s`.

## 5. Cost Comparison

Table 1 compares our worst-case task — a **10 s `1344×768` `Ref2VA` lip-sync clip** with synchronized 48 kHz audio (8-bit weights, 8-step LightX2V v1.1, full 36-layer Video VAE; `T2V` runs `12%` faster at `39.8 s` / `$0.039`) — against stock `tela`, B200 `vLLM-Omni`, and published pay-as-you-go hosted API rates at `768p`.

| Setup (`1344×768`, 10 s clip) | 10 s Time | $/sec of video | $/10 s clip | Relative cost |
|---|---:|---:|---:|---:|
| **RTX PRO 6000 · `minimax-h3-blackwell`** | **`45.0 s`** | **`$0.0044`** | **`$0.044`** | **`1.0×`** |
| **RTX PRO 6000 · stock `tela`** | `98.9 s` | `$0.0100` | `$0.100` | `2.3×` |
| **B200 · `vLLM-Omni`** | `65.5 s` | `$0.0152` | `$0.152` | `3.5×` |
| Hosted **MiniMax H3 Turbo** (`fal.ai`) | — | `$0.0400` | `$0.400` | `9.1×` |
| Hosted **MiniMax H3** (`fal.ai`) | — | `$0.0600` | `$0.600` | `13.6×` |
| Hosted **MiniMax H3** (`OpenRouter` / MiniMax API) | — | `$0.0800` | `$0.800` | `18.2×` |

<sub>Table 1: Worst-case (`Ref2VA`) self-hosted cost using on-demand Modal all-in hourly rates (`$3.52/hr` RTX PRO 6000 `2c/4G`, `$3.64/hr` stock `tela` `4c/8G`, `$8.38/hr` B200 `8c/64G`; both RTX PRO 6000 rows run the full 36-layer Video VAE, while B200 `vLLM-Omni` runs the 12-layer LightVAE) versus published pay-as-you-go `768p` hosted API output rates, excluding extra reference-input surcharges.</sub>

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

Side-by-side outputs (`1344×768`, 24 fps, identical prompts and reference inputs) comparing **B200 `vLLM-Omni`** against **RTX PRO 6000 `minimax-h3-blackwell`** (8-bit INT8, full 36-layer Video VAE):

### 10 s Text-to-Video (Cinematic Tracking Shot)

| B200 · `vLLM-Omni` (`61.9 s` · `$0.144`) | RTX PRO 6000 · `minimax-h3-blackwell` (`39.8 s` · `$0.039`) |
|---|---|
| ![B200 10s Kyoto rain alley preview](assets/samples/kyoto_b200_preview.webp) | ![RTX PRO 6000 10s Kyoto rain alley preview](assets/samples/kyoto_rtx6000_preview.webp) |
| [Full 1344×768 MP4 (17.8 MB)](assets/samples/kyoto_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (6.7 MB)](assets/samples/kyoto_10s_rtx6000_int8.mp4) |

### 5 s Image-to-Video (Animated Diagram · Text Preservation)

| B200 · `vLLM-Omni` (`35.6 s` · `$0.083`) | RTX PRO 6000 · `minimax-h3-blackwell` (`22.1 s` · `$0.022`) |
|---|---|
| ![B200 5s diagram preview](assets/samples/diagram_b200_preview.webp) | ![RTX PRO 6000 5s diagram preview](assets/samples/diagram_rtx6000_preview.webp) |
| [Full 1344×768 MP4 (5.1 MB)](assets/samples/diagram_5s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (0.7 MB)](assets/samples/diagram_5s_rtx6000_int8.mp4) |

### 10 s Reference-to-Video (English Forced-Audio Lip-Sync)

| B200 · `vLLM-Omni` (`65.5 s` · `$0.152`) | RTX PRO 6000 · `minimax-h3-blackwell` (`45.0 s` · `$0.044`) |
|---|---|
| ![B200 10s English Ref2VA preview](assets/samples/presenter_en_b200_preview.webp) | ![RTX PRO 6000 10s English Ref2VA preview](assets/samples/presenter_en_rtx6000_preview.webp) |
| [Full 1344×768 MP4 + English audio (6.8 MB)](assets/samples/presenter_en_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 + 48 kHz English audio (3.5 MB)](assets/samples/presenter_en_10s_rtx6000_int8.mp4) |

Figure 4 shows native 100%-zoom `280×280` crops from frame 120 comparing the unoptimized 36-layer INT8 baseline against our optimized engine on the identical 36-layer Video VAE (zero tile seams).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/visual-parity-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/visual-parity-light.svg" />
    <img alt="Figure 4: 100%-zoom INT8 visual parity crops on the identical 36-layer Video VAE." src="assets/visual-parity-light.svg" width="100%" />
  </picture>
</p>
