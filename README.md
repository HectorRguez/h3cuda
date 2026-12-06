# minimax-h3-blackwell

**A standalone, pure-MIT, PyTorch-less C++20/CUDA inference engine (`h3bw`) for MiniMax-H3 — built from the ground up for single-GPU NVIDIA RTX Blackwell (`sm_120a`).**

Serving MiniMax-H3 on `vLLM-Omni` requires an NVIDIA B200 (`150 GB` GPU memory, `20+ GB` PyTorch container) and takes **140 s** to cold-boot. Existing native C++ runtimes like `tela` remove PyTorch but rely on a source-available license with a `$1M` commercial cap, custom repacked weights, and defaults tuned for smaller consumer cards that leave RTX PRO 6000 Blackwell hardware underutilized.

`minimax-h3-blackwell` is a completely independent engine (`csrc/`, zero `tela`, zero PyTorch) that loads official HuggingFace `MiniMaxAI/MiniMax-H3` checkpoints directly in native Blackwell **FP8 (`E4M3`)** with one fast, high-fidelity schedule baked in out of the box:

- **Faster than B200 `vLLM-Omni` and faster than step-skipped `tela` on a single RTX PRO 6000:** **`67.4 s`** warm 10 s `Ref2VA` (`1.4 s` faster than B200's `68.8 s`, `14.2 s` faster than `tela` with 2-step TeaCache skipping at `81.6 s`, `22.8 s` faster than `tela` 7/8 Taylor at `90.2 s`, and `31.5 s` faster than stock `tela` 8/8 at `98.9 s`), **`64.3 s`** warm 10 s `T2V`, **`~19 s`** cold boot on a `2 CPU / 4 GiB RAM` container (`> 7×` faster than B200), and **`$0.066` per 10 s clip** versus **`$0.160`** on B200 (`2.4×` cheaper).
- **Single high-fidelity default baked in:** Combines 2 full-attention warmup steps, 20% Spark block-sparse attention with VRAM mask reuse, non-consecutive `6/8` Taylor step skipping, and a VRAM-backed FP8 interior-layer attention cache (`29.6–35.4 dB PSNR` / `0.902–0.987 SSIM` vs exact `8/8`, while keeping the full 36-layer Video VAE intact).
- **Precomputed Exact AdaLN & `< 1 ms` model hot-swapping:** Precomputing the fixed timestep modulation projections shrinks each 33B DiT checkpoint from `34 GB` to **`21.2 GB`**, keeping both `FL2VA` and `Ref2VA` DiTs, Qwen3-VL 32B, the full 36-layer Video VAE, and the VRAM FP8 attention cache resident in `96 GB` simultaneously for **`< 1 ms`** switching with `9.6 GiB` VRAM still free.
- **Pure MIT license, official weights, and ComfyUI support:** Compiles in `~12 s` into a `~8 MB` native Blackwell binary, ships a lean `~1.1 GB` GHCR image, and drops straight into `ComfyUI/custom_nodes/`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=16" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=16" />
    <img alt="Figure 1: 10s 1344x768 MiniMax-H3 Ref2VA warm and cold time-to-clip comparing B200 vLLM-Omni, L40S tela, RTX PRO 6000 tela (8/8 default and 7/8 Taylor), and standalone RTX PRO 6000 minimax-h3-blackwell." src="assets/gpu-benchmarks-light.svg?v=16" width="100%" />
  </picture>
</p>

<sub>Figure 1: Warm steady-state and cold-start wall time for a 10 s `1344×768` 24 fps `Ref2VA` clip on the full 36-layer Video VAE. `minimax-h3-blackwell` finishes warm `Ref2VA` in `67.4 s` (`1.4 s` faster than B200 `vLLM-Omni`, `22.8 s` faster than `tela` 7/8 Taylor, `31.5 s` faster than stock `tela` 8/8) and cold start-to-clip in `98.0 s` (`> 2×` faster than B200's `209.0 s`).</sub>

## Contents

- [1. Architecture](#1-architecture)
- [2. Built for Single-GPU Blackwell](#2-built-for-single-gpu-blackwell)
- [3. Default Schedule and Attention](#3-default-schedule-and-attention)
- [4. Performance Breakdown](#4-performance-breakdown)
- [5. Cost Comparison](#5-cost-comparison)
- [Quickstart](#quickstart) · [ComfyUI Nodes](#comfyui-nodes) · [Samples](#samples)

## 1. Architecture

MiniMax-H3 generates joint video and audio in one unified pipeline across Text-to-Video (`T2V`), First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`). As shown in Figure 2, prompts are encoded once by Qwen3-VL 32B (native FP8, first 50 layers) while reference images and 32 kHz audio guides pass through the 3D CNN video encoder and FP32 DAC audio encoder. The 33B joint DiT then runs the baked-in Blackwell FP8 LightX2V v1.1 schedule before the full 36-layer ViT3D video decoder and FP32 BigVGAN audio decoder stream frames directly into FFmpeg.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=11" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=11" />
    <img alt="Figure 2: Standalone h3bw MiniMax-H3 Blackwell FP8 pipeline mapped onto CPU and RTX PRO 6000 GPU." src="assets/architecture-light.svg?v=11" width="100%" />
  </picture>
</p>

<sub>Figure 2: End-to-end execution of the standalone `h3bw` engine on a single RTX PRO 6000 Blackwell GPU (`2 CPU / 4 GiB RAM` host).</sub>

## 2. Built for Single-GPU Blackwell

Rather than patching a consumer-GPU runtime or requiring a multi-GPU cluster, `h3bw` (`csrc/`) is engineered around the exact memory and compute profile of a single `96 GB` RTX PRO 6000 Blackwell card:

- **Direct HuggingFace FP8 baking (`h3bw bake`):** Reads official `MiniMaxAI/MiniMax-H3` checkpoints and `lightx2v/Minimax-h3-Turbo` v1.1 LoRAs directly, merges all 312 LoRA adapters in FP32 on the GPU, and exports native Blackwell `E4M3` FP8 weights — no third-party repacked checkpoints needed.
- **Exact precomputed AdaLN (`−12.8 GB` per DiT):** MiniMax-H3's per-block timestep modulation layers account for `13B` parameters (`12.2 GiB`) per DiT checkpoint, even though they depend only on the fixed 8-step schedule. Precomputing those modulation rows in FP32 during `h3bw bake` shrinks each DiT from `34.0 GB` to **`21.2 GB`** with zero quality loss, boots in `~19 s` on `2 CPU / 4 GiB RAM`, and lets both `FL2VA` and `Ref2VA` stay resident in `96 GB` VRAM simultaneously (**`< 1 ms`** hot-swap, `9.6 GiB` VRAM headroom to spare even with the FP8 attention cache active).
- **Zero-PyTorch native kernels:** Hardware 2D TMA (`CUtensorMap` + `mbarrier`) Blackwell `mma.m16n8k32` FP8 FlashAttention with zero-shuffle `P@V` and 0 register spills across all kernels (3 CTAs/SM for both dense and 20% Spark block-sparse), fused QKV-split/QK-Norm/3D-RoPE-to-FP8 kernels for both DiT (`D=128`) and Video VAE (`D=64`), pre-graph autotuned `cuBLASLt` FP8 GEMMs (`~900 TFLOPS` peak), fused 1-pass residual-add + RMSNorm + AdaLN-to-FP8 kernels, full CUDA Graph replay across every evaluated step, and a BF16-residual batched (`B=14`) CUDA-Graph 36-layer Video VAE decoder with async pinned-memory FFmpeg streaming.

## 3. Default Schedule and Attention

Out of the box — with zero flags — `h3bw` runs a single tuned setup designed to maximize visual fidelity while beating B200 wall time on a single RTX PRO 6000:

- **2 full-attention warmup steps (Steps 0–1):** Keeps global composition, typography, and motion trajectories exact before any sparsity or caching activates.
- **20% Spark block-sparse attention with VRAM mask reuse:** Computes the top-20% block routing mask once on Step 2 and reuses it from `334 MB` VRAM across subsequent sparse steps (`--spark-topk 0.20`).
- **Non-consecutive `6/8` Taylor step skipping (`--step-skips 2`):** Evaluates Steps `0, 1, 2, 4, 6, 7` and extrapolates Steps `3` and `5` from cached DiT velocity states.
- **VRAM FP8 interior-layer attention cache (`--attn-cache-skips 1`):** Caches interior DiT layers (`10..44`) from Step `4` into spare VRAM in `E4M3` FP8 and reuses them on Step `6` while keeping all 54 MLPs, AdaLN, outer layers (`0..9`, `45..53`), and final Step `7` completely live.

Across all three benchmark scenes (`1344×768`, 24 fps, full 36-layer Video VAE), this default achieves **`29.56 dB / 0.902 SSIM`** on 10 s Kyoto `T2V` (`64.3 s`), **`35.41 dB / 0.987 SSIM`** on 5 s Diagram `I2V` (`29.4 s`), and **`33.13 dB / 0.948 SSIM`** on 10 s Presenter `Ref2VA` (`67.4 s`) relative to exact zero-skip `8/8`. If you ever want the uncached `8/8` reference pass (`81.2 s` T2V / `85.1 s` Ref2VA — still `13.8 s` faster than stock `tela` `8/8`), pass `--step-skips 0 --attn-cache-skips 0`.

## 4. Performance Breakdown

Figure 3 compares measured end-to-end stage latency for a 10 s `1344×768` `Ref2VA` clip on RTX PRO 6000 (full 36-layer Video VAE) across stock `tela` (`8/8` default), step-skipped `tela` (`6/8` via `--step-cache tea`, skipping the exact same 2 steps), standalone `minimax-h3-blackwell` (`h3bw`), and B200 `vLLM-Omni`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=12" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=12" />
    <img alt="Figure 3: Measured 10s Ref2VA stage breakdown on RTX PRO 6000 comparing stock tela (8/8), step-skipped tela (6/8 TeaCache), B200 vLLM-Omni, and standalone minimax-h3-blackwell (h3bw)." src="assets/flamegraph-compare-light.svg?v=12" width="100%" />
  </picture>
</p>

<sub>Figure 3: Measured wall-time breakdown on RTX PRO 6000 for a 10 s `1344×768` `Ref2VA` clip (full 36-layer Video VAE). Even when `tela` enables `--step-cache tea` to skip the exact same 2 steps (`81.6 s`), `h3bw` finishes `14.2 s` faster (`67.4 s`, `59.3 s` DiT, `7.2 s` VAE) and switches `FL2VA ↔ Ref2VA` in `< 1 ms`.</sub>

## 5. Cost Comparison

| Setup (`1344×768`, 10 s `Ref2VA` clip) | 10 s Time | $/sec of video | $/10 s clip |
|---|---:|---:|---:|
| **RTX PRO 6000 · `minimax-h3-blackwell`** | 67.4 s | **$0.0066** | **$0.066** |
| RTX PRO 6000 · `tela` (`6/8` TeaCache) | 81.6 s | $0.0083 | $0.083 |
| RTX PRO 6000 · `tela` (`7/8` Taylor) | 90.2 s | $0.0091 | $0.091 |
| RTX PRO 6000 · `tela` (`8/8` default) | 98.9 s | $0.0100 | $0.100 |
| L40S · `tela` (`8/8` default) | 174.8 s | $0.0108 | $0.108 |
| B200 · `vLLM-Omni` | 68.8 s | $0.0160 | $0.160 |
| Hosted MiniMax H3 Turbo (`fal.ai`) | — | $0.0400 | $0.400 |
| Hosted MiniMax H3 (`fal.ai`) | — | $0.0600 | $0.600 |
| Hosted MiniMax H3 (`OpenRouter` / MiniMax API) | — | $0.0800 | $0.800 |

<sub>Table 1: Worst-case (`Ref2VA`, 10 s `1344×768`, full 36-layer Video VAE) self-hosted cost using on-demand Modal all-in hourly rates (`$3.52/hr` RTX PRO 6000 `2c/4G` for `minimax-h3-blackwell`, `$3.64/hr` RTX PRO 6000 `4c/8G` for `tela`, `$2.23/hr` L40S `4c/8G`, `$8.38/hr` B200 `8c/64G`) versus published pay-as-you-go `768p` hosted API output rates. Passing `--step-skips 0 --attn-cache-skips 0` runs exact `8/8` on `minimax-h3-blackwell` (`85.1 s`, `$0.083/clip`).</sub>

## Quickstart

Pull the prebuilt standalone Blackwell image from GHCR and mount a persistent `/models` volume:

```bash
# 1. Download official MiniMaxAI/MiniMax-H3 + LightX2V v1.1 LoRAs and bake native FP8 weights onto /models
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  prepare-weights --models-dir /models

# 2. Launch the HTTP server (single high-fidelity fast default, <1 ms fl2va <-> ref2va hot-swap)
docker run --rm --gpus all -p 8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  serve --listen 0.0.0.0:8765 --partition fl2va
```

### Python API

Embed `H3Server` in any `2 CPU / 4 GiB RAM` GPU worker:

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

### ComfyUI Nodes

Clone this repository directly into your ComfyUI `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HectorRguez/minimax-h3-blackwell.git
```

Restart ComfyUI to register three native nodes under **MiniMax-H3 Blackwell**:
- **MiniMax-H3 Blackwell (T2V)** — Text-to-Video (`IMAGE` frames + `video_path`)
- **MiniMax-H3 Blackwell (I2V / FL2VA)** — First-frame Image-to-Video
- **MiniMax-H3 Blackwell (Ref2VA Lip-Sync)** — Reference image + audio lip-sync (`IMAGE` + `AUDIO` + `video_path`)

Point each node's `server_url` (default `http://127.0.0.1:8765`) at a running `minimax-h3-blackwell serve` instance or Docker container.

## Samples

Standard **16:9 (`1920×1080`, 24 fps)** 3-way side-by-side comparisons with live synchronized detail zooms (identical prompts, seed `42`, reference inputs, and full 36-layer Video VAE) comparing **B200 `vLLM-Omni` (`8/8`)**, **RTX PRO 6000 `tela` (`--step-cache taylor`, `7/8`)**, and standalone **RTX PRO 6000 `minimax-h3-blackwell` (`h3bw` default)**:

### 10 s Text-to-Video (Cinematic Tracking Shot · Live 2× Detail Zoom)

![3-way 10s Kyoto rain alley comparison with live 2x zoom](assets/samples/kyoto_10s_3way_preview.webp?v=1)

- **1080p 3-Way Comparison Video:** [kyoto_10s_3way_compare.mp4 (8.9 MB)](assets/samples/kyoto_10s_3way_compare.mp4)
- **Full `1344×768` Raw Clips:** [B200 `vLLM-Omni` (`65.7 s`, 19 MB)](assets/samples/kyoto_10s_b200_vllm_omni.mp4) · [RTX PRO 6000 `tela` 7/8 (`81.0 s`, 4.8 MB)](assets/samples/kyoto_10s_tela_taylor.mp4) · [RTX PRO 6000 `minimax-h3-blackwell` (`64.3 s`, 7.6 MB)](assets/samples/kyoto_10s_rtx6000_fp8.mp4)

### 5 s Image-to-Video (Optical Prism Diagram · Live 2× Text & Spectrum Zoom)

![3-way 5s optical prism diagram comparison with live 2x zoom](assets/samples/diagram_5s_3way_preview.webp?v=1)

- **1080p 3-Way Comparison Video:** [diagram_5s_3way_compare.mp4 (1.9 MB)](assets/samples/diagram_5s_3way_compare.mp4)
- **Full `1344×768` Raw Clips:** [B200 `vLLM-Omni` (`26.5 s`, 4.6 MB)](assets/samples/diagram_5s_b200_vllm_omni.mp4) · [RTX PRO 6000 `tela` 7/8 (`35.9 s`, 0.8 MB)](assets/samples/diagram_5s_tela_taylor.mp4) · [RTX PRO 6000 `minimax-h3-blackwell` (`29.4 s`, 1.2 MB)](assets/samples/diagram_5s_rtx6000_fp8.mp4)

### 10 s Reference-to-Video (English Forced-Audio Lip-Sync · Live 1.5× Face & Mouth Zoom)

![3-way 10s English Ref2VA lip-sync comparison with live 1.5x zoom](assets/samples/presenter_en_10s_3way_preview.webp?v=1)

- **1080p 3-Way Comparison Video (with 32 kHz English Audio):** [presenter_en_10s_3way_compare.mp4 (3.9 MB)](assets/samples/presenter_en_10s_3way_compare.mp4)
- **Full `1344×768` Raw Clips:** [B200 `vLLM-Omni` (`68.8 s`, 7.1 MB)](assets/samples/presenter_en_10s_b200_vllm_omni.mp4) · [RTX PRO 6000 `tela` 7/8 (`90.2 s`, 2.3 MB)](assets/samples/presenter_en_10s_tela_taylor.mp4) · [RTX PRO 6000 `minimax-h3-blackwell` (`67.4 s`, 2.4 MB)](assets/samples/presenter_en_10s_rtx6000_fp8.mp4)

Figure 4 shows static 3-way detail crops taken directly from the three comparisons above on the full 36-layer Video VAE.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/visual-parity-dark.svg?v=9" />
    <source media="(prefers-color-scheme: light)" srcset="assets/visual-parity-light.svg?v=9" />
    <img alt="Figure 4: 3-way detail crops comparing B200 vLLM-Omni, RTX PRO 6000 tela (7/8 Taylor), and standalone RTX PRO 6000 minimax-h3-blackwell across T2V, I2V diagram, and Ref2VA English lip-sync." src="assets/visual-parity-light.svg?v=9" width="100%" />
  </picture>
</p>
