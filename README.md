# minimax-h3-blackwell

Serving MiniMax-H3 on `vLLM-Omni` needs an NVIDIA B200 (`150 GiB` VRAM, `20+ GB` PyTorch image) and takes **155 s** to cold-boot.

Bare-metal C++20/CUDA inference via [sfumato-ai/tela](https://github.com/sfumato-ai/tela) eliminates the Python ML stack and boots in seconds, enabling aggressive scale-down serving. Out of the box on an RTX PRO 6000, however, its warm throughput still trails B200.

The goal of this project is faster-than-B200 throughput with fast cold boots, targeting an **RTX PRO 6000 Blackwell** across **every MiniMax-H3 task**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=5" />
    <img alt="Figure 1: 10s 1344x768 MiniMax-H3 warm and cold time-to-clip comparing B200 vLLM-Omni, RTX PRO 6000 stock tela, and RTX PRO 6000 minimax-h3-blackwell." src="assets/gpu-benchmarks-light.svg?v=5" width="100%" />
  </picture>
</p>

<sub>Figure 1: Warm steady-state and cold-start wall time for a 10 s `1344×768` 24 fps clip.</sub>

## Contents

- [1. Architecture](#1-architecture)
- [2. Why Stock `tela` Trails B200](#2-why-stock-tela-trails-b200)
- [3. Schedule and Decoder](#3-schedule-and-decoder)
- [4. Blackwell Kernel Optimizations](#4-blackwell-kernel-optimizations)
- [5. Cost Comparison](#5-cost-comparison)
- [Quickstart](#quickstart) · [Samples](#samples) · [License](#license)

## 1. Architecture

MiniMax-H3 models joint video and audio generation through a single unified pipeline across Text-to-Video (`T2V`), First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`). As illustrated in Figure 2, prompts are encoded once by a 32B Qwen3-VL backbone at layer 50 and projected by a Token Refiner, while reference frames and audio guides pass through the video and audio VAE encoders. A 50-block, 33B joint Omni DiT then denoises concatenated video and audio latents over an 8-step schedule before decoding through a 12-layer video LightVAE and an Audio VAE with BigVGAN.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=5" />
    <img alt="Figure 2: MiniMax-H3 Omni pipeline mapped to CPU and RTX Blackwell GPU." src="assets/architecture-light.svg?v=5" width="100%" />
  </picture>
</p>

<sub>Figure 2: End-to-end execution across host CPU and RTX Blackwell (`sm_120a`) GPU.</sub>

## 2. Why Stock `tela` Trails B200

We benchmarked unmodified [sfumato-ai/tela](https://github.com/sfumato-ai/tela) on an RTX PRO 6000 using its recommended fast configuration (default Spark attention at 20% top-k, 8-step LightX2V v1.1 LoRA, built-in 36-layer VAE, standard build). Although cold boot drops from `154.6 s` on B200 `vLLM-Omni` to `16.6 s`, a 10 s clip still takes `88.0 s` warm (`98.9 s` on `Ref2VA`) versus `61.9 s` (`65.5 s`) on B200 for three reasons:

- **Redundant denoising and attention work:** Stock `tela` evaluates all 8 DiT steps (2 full dense warmup steps + 6 sparse steps), recomputing sparse attention maps and copying them over PCIe on every step without CUDA Graphs.
- **Heavy 36-layer video decoder:** Stock `tela` decodes through all 36 ViT3D VAE layers and lacks support for the standard 12-layer LightVAE decoder.
- **Unfused kernels and cold-start JIT:** Runtime LoRA math, unfused intermediate memory writes, and virtual PTX compilation add extra GPU overhead on every step plus a `+10 s` JIT stall on the first cold job.

## 3. Schedule and Decoder

Three schedule and decoder changes address the first two bottlenecks while keeping the exact same 8-bit (`INT8`) DiT weights and 8-step LightX2V v1.1 schedule:

- **Offline LoRA folding and attention reuse:** We merge the 8-step LoRA into the weights ahead of time, removing adapter math at runtime and speeding up cold boot. On Step 0, we keep text and audio attention full while sparsifying video-only attention; on Step 1, we compute the sparse attention map once (tapering from `12%` to `8%`) and reuse it directly from GPU memory across Steps 2, 4, and 7 inside CUDA Graphs.
- **Skipping redundant denoising steps:** Because adjacent middle steps change very slowly, we estimate 3 of the 8 steps (Steps 3, 5, and 6) from prior velocities instead of running the full DiT — reducing full model evaluations from 8 to 5 while preserving lip-sync and facial structure (`35.5–38.3 dB` PSNR).
- **Seam-free 12-layer LightVAE:** Adding support for the standard 12-layer LightVAE decoder (converted to INT8) cuts 10 s video decoding from `5.9 s` to `1.5 s`. Rotating tile boundaries across layers eliminates the vertical seam left by fixed tiling at zero extra runtime cost (`38.7 dB` PSNR vs. the 36-layer decoder).

## 4. Blackwell Kernel Optimizations

Hardware CUPTI traces on RTX PRO 6000 (`sm_120a`) showed that the remaining non-GEMM overhead came from intermediate activation writes, quantization staging, and host-device copies. Figure 3 compares the GPU kernel breakdown for a 10 s `T2V` clip before and after our kernel patch (`cpp/optimize.patch`) and 12-layer LightVAE integration.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=4" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=4" />
    <img alt="Figure 3: Proportional CUPTI hardware GPU flame graph on RTX PRO 6000 Blackwell for 10s T2V." src="assets/flamegraph-compare-light.svg?v=4" width="100%" />
  </picture>
</p>

<sub>Figure 3: Hardware CUPTI GPU kernel breakdown on RTX PRO 6000 for a 10 s `1344×768` `T2V` clip. Interactive trace archived in [rtx6000_flamegraph_evolution.html](assets/flamegraphs/rtx6000_flamegraph_evolution.html).</sub>

To remove these bottlenecks, we fuse SwiGLU activation with INT8 quantization directly in registers (cutting intermediate activation memory traffic nearly in half), move quantization rotations into warp shuffles instead of shared memory, keep reused sparse attention tables in VRAM so Steps 2, 4, and 7 replay as CUDA Graphs, and compile native `120a-real` binaries without virtual PTX while persisting the CUDA cache. Together, these changes shave **`4.24 s`** of GPU time off every 10 s clip and eliminate the `+10–11 s` first-job JIT stall, bringing cold boot down to `6.9 s`.

## 5. Cost Comparison

Table 1 compares our worst-case task — a **10 s `1344×768` `Ref2VA` lip-sync clip** with synchronized 48 kHz audio (8-bit weights, 8-step LightX2V v1.1, standard 12-layer LightVAE; `T2V` runs `12%` faster at `37.2 s` / `$0.036`) — against stock `tela`, B200 `vLLM-Omni`, and published pay-as-you-go hosted API rates at `768p`.

| Setup (`1344×768`, 10 s clip) | 10 s Time | $/sec of video | $/10 s clip | Relative cost |
|---|---:|---:|---:|---:|
| **RTX PRO 6000 · `minimax-h3-blackwell`** | **`42.3 s`** | **`$0.0041`** | **`$0.041`** | **`1.0×`** |
| **RTX PRO 6000 · stock `tela`** | `98.9 s` | `$0.0100` | `$0.100` | `2.4×` |
| **B200 · `vLLM-Omni`** | `65.5 s` | `$0.0152` | `$0.152` | `3.7×` |
| Hosted **MiniMax H3 Turbo** (`fal.ai`) | — | `$0.0400` | `$0.400` | `9.7×` |
| Hosted **MiniMax H3** (`fal.ai`) | — | `$0.0600` | `$0.600` | `14.5×` |
| Hosted **MiniMax H3** (`OpenRouter` / MiniMax API) | — | `$0.0800` | `$0.800` | `19.4×` |

<sub>Table 1: Worst-case (`Ref2VA`) self-hosted cost using on-demand Modal all-in hourly rates (`$3.52/hr` RTX PRO 6000 `2c/4G`, `$3.64/hr` stock `tela` `4c/8G`, `$8.38/hr` B200 `8c/64G`; stock `tela` runs its built-in 36-layer VAE) versus published pay-as-you-go `768p` hosted API output rates, excluding extra reference-input surcharges.</sub>

## Quickstart

Pull the prebuilt Blackwell `sm_120a` image from GHCR and mount a persistent `/models` volume:

```bash
# 1. Download base INT8 + Qwen3-VL + VAEs and pre-fold 8-step v1.1 LoRAs onto /models
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  prepare-weights --models-dir /models --bake-int8

# 2. Convert the 12-layer LightVAE BF16 decoder to ConvRot-INT8 (pure NumPy, zero PyTorch)
docker run --rm -v "$(pwd)/models:/models" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  convert-lightvae --src /models/vae/lightvae-lite-h3-decoder.safetensors \
                   --out /models/vae/minimax_h3_lightvae_12layer_int8_convrot.safetensors

# 3. Launch the HTTP server (serves T2V, I2V/FL2VA, and Ref2VA with 12-layer LightVAE)
docker run --rm --gpus all -p 8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  serve --listen 0.0.0.0:8765 --partition fl2va --lightvae
```

Omit `--lightvae` (or pass `--no-lightvae`) to fall back to the 36-layer INT8 ViT3D decoder.

### Python API

Embed `H3Server` in any container worker (`4 CPU / 8 GiB RAM` for `6.9 s` scale-to-zero cold starts, or `2 CPU / 4 GiB RAM` for warm pools):

```python
from pathlib import Path
from minimax_h3_blackwell import H3Server, ServerConfig

with H3Server(ServerConfig(
    models_dir=Path("/models"),
    cache_dir=Path("/cache"),
    partition="fl2va",
    lightvae=True,
)) as server:
    result = server.render(
        prompt="Slow cinematic push-in across a sunlit brass watchmaker workbench",
        output_path=Path("/outputs/clip.mp4"),
        duration_sec=10.0,
        seed=42,
    )
```

## Samples

Outputs rendered on RTX PRO 6000 Blackwell (`sm_120a`, 8-bit INT8, 12-layer LightVAE, `1344×768`, 24 fps):

| 10 s Text-to-Video (`37.2 s` · `$0.036`) | 10 s Lip-Sync Reference-to-Video (`42.3 s` · `$0.041`) |
|---|---|
| ![10s T2V preview](assets/samples/broll_preview.webp) | ![10s lip-sync Ref2VA preview](assets/samples/presenter_preview.webp) |
| [Full 1344×768 MP4 (3.4 MB)](assets/samples/broll_10s_rtx6000_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_fl2va_10s_contact_sheet.png) | [Full 1344×768 MP4 + 48 kHz audio (4.2 MB)](assets/samples/presenter_10s_rtx6000_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_ref2va_10s_contact_sheet.png) |

Figure 4 shows native 100%-zoom `280×280` crops from frame 120 across the 36-layer baseline, optimized 36-layer INT8, and optimized 12-layer LightVAE (`38.72 dB` PSNR / `0.9753` SSIM VAE parity, zero tile seams).

![Figure 4: 100%-zoom INT8 visual parity crops](assets/samples/rtx6000_100pct_detail_crops.png)

## License

- The wrapper package (`minimax_h3_blackwell/`), CLI, tests, `Dockerfile`, workflows, and documentation in this repository are licensed under the **MIT License** ([LICENSE](LICENSE)).
- `cpp/optimize.patch` and the compiled CUDA binaries packaged in the GHCR container images are derivative works of [sfumato-ai/tela](https://github.com/sfumato-ai/tela) and remain subject to the **Sfumato Source-Available Community License v1.0** ([LICENSE-TELA](LICENSE-TELA)), which is free for personal, academic, and commercial use under `$1M` annual gross revenue and `< $1M` cumulative external funding (see Section 3 of `LICENSE-TELA` for entities at or above that threshold).
- Pretrained model weights (MiniMax-H3, Qwen3-VL, LightX2V Turbo LoRAs, and LightVAE) remain subject to their respective original licenses and are not redistributed in this repository or container image.
