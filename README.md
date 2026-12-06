# minimax-h3-blackwell

**A standalone, pure-MIT, PyTorch-less C++20/CUDA inference engine (`h3bw`) for MiniMax-H3 — built from the ground up for single-GPU NVIDIA RTX Blackwell (`sm_120a`).**

Serving MiniMax-H3 on `vLLM-Omni` requires an NVIDIA B200 (`150 GB` GPU memory, `20+ GB` PyTorch container) and takes **140 s** to cold-boot. Existing native C++ runtimes like `tela` remove PyTorch but rely on a source-available license with a `$1M` commercial cap, custom repacked weights, and defaults tuned for smaller consumer cards that leave RTX PRO 6000 Blackwell hardware underutilized.

`minimax-h3-blackwell` is a completely independent engine (`csrc/`, zero `tela`, zero PyTorch) that loads official HuggingFace `MiniMaxAI/MiniMax-H3` checkpoints directly in native Blackwell **FP8 (`E4M3`)** and runs all **8/8 denoising steps** by default:

- **Faster and cheaper than `tela` on a single RTX PRO 6000:** **`85.1 s`** warm 10 s `Ref2VA` (`13.8 s` faster than `tela`'s `98.9 s`), **`81.2 s`** warm 10 s `T2V`, **`~18 s`** cold boot on a `2 CPU / 4 GiB RAM` container (`~8×` faster than B200), and **`$0.083` per 10 s clip** — nearly half the cost of B200 `vLLM-Omni` (`$0.160`).
- **Precomputed Exact AdaLN & `< 1 ms` model hot-swapping:** Precomputing the fixed timestep modulation projections shrinks each 33B DiT checkpoint from `34 GB` to **`21.2 GB`**, keeping both `FL2VA` and `Ref2VA` models, Qwen3-VL 32B, and the full 36-layer Video VAE resident in `96 GB` simultaneously for **`< 1 ms`** switching with `16.7 GiB` VRAM still free.
- **Pure MIT license, official weights, and ComfyUI support:** Compiles in `~10 s` into a `~8 MB` native Blackwell binary, ships a lean `~1.1 GB` GHCR image, and drops straight into `ComfyUI/custom_nodes/`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=14" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=14" />
    <img alt="Figure 1: 10s 1344x768 MiniMax-H3 Ref2VA warm and cold time-to-clip comparing B200 vLLM-Omni, L40S tela, RTX PRO 6000 tela, and standalone RTX PRO 6000 minimax-h3-blackwell (all running 8/8 zero-skip steps)." src="assets/gpu-benchmarks-light.svg?v=14" width="100%" />
  </picture>
</p>

<sub>Figure 1: Warm steady-state and cold-start wall time for a 10 s `1344×768` 24 fps `Ref2VA` clip (full `8/8` zero-skip LightX2V v1.1 schedule and full 36-layer Video VAE on every engine).</sub>

## Contents

- [1. Architecture](#1-architecture)
- [2. Built for Single-GPU Blackwell](#2-built-for-single-gpu-blackwell)
- [3. Schedule and Attention](#3-schedule-and-attention)
- [4. Performance Breakdown](#4-performance-breakdown)
- [5. Cost Comparison](#5-cost-comparison)
- [Quickstart](#quickstart) · [ComfyUI Nodes](#comfyui-nodes) · [Samples](#samples)

## 1. Architecture

MiniMax-H3 generates joint video and audio in one unified pipeline across Text-to-Video (`T2V`), First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`). As shown in Figure 2, prompts are encoded once by Qwen3-VL 32B (native FP8, first 50 layers) while reference images and 32 kHz audio guides pass through the 3D CNN video encoder and FP32 DAC audio encoder. The 33B joint DiT then runs all 8 denoising steps in native Blackwell FP8 before the full 36-layer ViT3D video decoder and FP32 BigVGAN audio decoder stream frames directly into FFmpeg.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=10" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=10" />
    <img alt="Figure 2: Standalone h3bw MiniMax-H3 Blackwell FP8 pipeline mapped onto CPU and RTX PRO 6000 GPU." src="assets/architecture-light.svg?v=10" width="100%" />
  </picture>
</p>

<sub>Figure 2: End-to-end execution of the standalone `h3bw` engine on a single RTX PRO 6000 Blackwell GPU (`2 CPU / 4 GiB RAM` host).</sub>

## 2. Built for Single-GPU Blackwell

Rather than patching a consumer-GPU runtime or requiring a multi-GPU cluster, `h3bw` (`csrc/`) is engineered around the exact memory and compute profile of a single `96 GB` RTX PRO 6000 Blackwell card:

- **Direct HuggingFace FP8 baking (`h3bw bake`):** Reads official `MiniMaxAI/MiniMax-H3` checkpoints and `lightx2v/Minimax-h3-Turbo` v1.1 LoRAs directly, merges all 312 LoRA adapters in FP32 on the GPU, and exports native Blackwell `E4M3` FP8 weights — no third-party repacked checkpoints needed.
- **Exact precomputed AdaLN (`−12.8 GB` per DiT):** MiniMax-H3's per-block timestep modulation layers account for `13B` parameters (`12.2 GiB`) per DiT checkpoint, even though they depend only on the fixed 8-step schedule. Precomputing those modulation rows in FP32 during `h3bw bake` shrinks each DiT from `34.0 GB` to **`21.2 GB`** with zero quality loss, boots in `~18 s` on `2 CPU / 4 GiB RAM`, and lets both `FL2VA` and `Ref2VA` stay resident in `96 GB` VRAM simultaneously (**`< 1 ms`** hot-swap, `16.7 GiB` VRAM headroom to spare).
- **Zero-PyTorch native kernels:** Hardware 2D TMA (`CUtensorMap` + `mbarrier`) Blackwell `mma.m16n8k32` FP8 FlashAttention with zero-shuffle `P@V` and 0 register spills across all kernels (3 CTAs/SM for both dense and 20% Spark block-sparse), fused QKV-split/QK-Norm/3D-RoPE-to-FP8 kernels for both DiT (`D=128`) and Video VAE (`D=64`), pre-graph autotuned `cuBLASLt` FP8 GEMMs (`~900 TFLOPS` peak), fused 1-pass residual-add + RMSNorm + AdaLN-to-FP8 kernels, full CUDA Graph replay across every step, and a BF16-residual batched (`B=14`) CUDA-Graph 36-layer Video VAE decoder with async pinned-memory FFmpeg streaming.

## 3. Schedule and Attention

By default, `h3bw` evaluates **all `8/8` denoising steps** (`--step-skips 0`) with 2 full-attention warmup steps (Steps 0–1) followed by 20% top-k Spark block-sparse attention (Steps 2–7, routing mask computed once on Step 2 and cached in `334 MB` VRAM for Steps 3–7). Full dense attention (`--attention dense`), tighter Spark sparsity (`--spark-topk 0.15`), VRAM-backed selective attention caching (`--attn-cache-skips 1..2`, which caches interior-layer attention outputs in spare VRAM while keeping all 8 MLPs and AdaLN live), and middle-step skipping (`--step-skips 1..3`) can be toggled per server or per request:

| Mode | Strategy | 10 s `T2V` time / cost | 10 s `Ref2VA` time / cost |
|---|---|---:|---:|
| **`8/8` (default)** | Zero skips, 2-Dense + 20% Spark | 81.2 s · $0.079 | 85.1 s · $0.083 |
| `8/8` + `--attn-cache-skips 2` | VRAM FP8 attn cache on Steps 3 & 5 (all 8 MLPs live; `29.3 dB` / `0.903 SSIM`) | 76.1 s · $0.074 | — |
| `6/8` (`--step-skips 2`) | Non-consecutive Taylor skip (Steps 3, 5; `29.8 dB` / `0.912 SSIM`) | 67.5 s · $0.066 | 70.8 s · $0.069 |
| `5/8` (`--step-skips 3`) | Fastest (Steps 3, 4, 6; faster than B200 wall time) | 60.6 s · $0.059 | 63.7 s · $0.062 |

<sub>Measured on a single RTX PRO 6000 (`2 CPU / 4 GiB RAM`, `$3.52/hr` Modal rate), `1344×768` 24 fps, identical prompts, seed `42`, native FP8 weights, and full 36-layer Video VAE.</sub>

## 4. Performance Breakdown

Figure 3 compares measured end-to-end stage latency for a 10 s `1344×768` `Ref2VA` clip (`8/8` zero-skip, full 36-layer Video VAE) on RTX PRO 6000 between `tela` and standalone `minimax-h3-blackwell` (`h3bw`).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=10" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=10" />
    <img alt="Figure 3: Measured 10s Ref2VA stage breakdown on RTX PRO 6000 comparing tela against standalone minimax-h3-blackwell (h3bw)." src="assets/flamegraph-compare-light.svg?v=10" width="100%" />
  </picture>
</p>

<sub>Figure 3: Measured wall-time breakdown on RTX PRO 6000 for a 10 s `1344×768` `Ref2VA` clip (`8/8` zero-skip, full 36-layer Video VAE). `h3bw` finishes the 33B DiT in `77.1 s` (`−13.9 s` vs `tela`'s `91.0 s`), cuts total wall time by `13.8 s`, decodes the 36-layer Video VAE in `7.3 s`, and switches `FL2VA ↔ Ref2VA` in `< 1 ms`.</sub>

## 5. Cost Comparison

| Setup (`1344×768`, 10 s clip, `8/8` zero-skip) | 10 s Time | $/sec of video | $/10 s clip |
|---|---:|---:|---:|
| **RTX PRO 6000 · `minimax-h3-blackwell`** | 85.1 s | **$0.0083** | **$0.083** |
| RTX PRO 6000 · `tela` | 98.9 s | $0.0100 | $0.100 |
| L40S · `tela` | 174.8 s | $0.0108 | $0.108 |
| B200 · `vLLM-Omni` | 68.8 s | $0.0160 | $0.160 |
| Hosted MiniMax H3 Turbo (`fal.ai`) | — | $0.0400 | $0.400 |
| Hosted MiniMax H3 (`fal.ai`) | — | $0.0600 | $0.600 |
| Hosted MiniMax H3 (`OpenRouter` / MiniMax API) | — | $0.0800 | $0.800 |

<sub>Table 1: Worst-case (`Ref2VA`, full `8/8` zero-skip) self-hosted cost using on-demand Modal all-in hourly rates (`$3.52/hr` RTX PRO 6000 `2c/4G` for `minimax-h3-blackwell`, `$3.64/hr` RTX PRO 6000 `4c/8G` for `tela`, `$2.23/hr` L40S `4c/8G`, `$8.38/hr` B200 `8c/64G`; all four self-hosted setups run all `8/8` denoising steps and the full 36-layer Video VAE) versus published pay-as-you-go `768p` hosted API output rates. Enabling optional `--step-skips 3` lowers RTX PRO 6000 `Ref2VA` to `63.7 s` (`$0.062/clip`, `5.1 s` faster than B200).</sub>

## Quickstart

Pull the prebuilt standalone Blackwell image from GHCR and mount a persistent `/models` volume:

```bash
# 1. Download official MiniMaxAI/MiniMax-H3 + LightX2V v1.1 LoRAs and bake native FP8 weights onto /models
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  prepare-weights --models-dir /models

# 2. Launch the HTTP server (full 8/8 zero-skip by default, <1 ms fl2va <-> ref2va hot-swap)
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

Side-by-side outputs (`1344×768`, 24 fps, identical prompts, reference inputs, full `8/8` zero-skip steps, and full 36-layer Video VAE) comparing **B200 `vLLM-Omni`** against standalone **RTX PRO 6000 `minimax-h3-blackwell` (`h3bw` FP8)**:

### 10 s Text-to-Video (Cinematic Tracking Shot)

| B200 · `vLLM-Omni` (`65.7 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`81.2 s`) |
|---|---|
| ![B200 10s Kyoto rain alley preview](assets/samples/kyoto_b200_preview.webp?v=4) | ![RTX PRO 6000 10s Kyoto rain alley preview](assets/samples/kyoto_rtx6000_preview.webp?v=8) |
| [Full 1344×768 MP4 (18.9 MB)](assets/samples/kyoto_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (7.4 MB)](assets/samples/kyoto_10s_rtx6000_fp8.mp4) |

### 5 s Image-to-Video (Animated Diagram · Text Preservation)

| B200 · `vLLM-Omni` (`26.5 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`36.8 s`) |
|---|---|
| ![B200 5s diagram preview](assets/samples/diagram_b200_preview.webp?v=4) | ![RTX PRO 6000 5s diagram preview](assets/samples/diagram_rtx6000_preview.webp?v=8) |
| [Full 1344×768 MP4 (4.7 MB)](assets/samples/diagram_5s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (1.2 MB)](assets/samples/diagram_5s_rtx6000_fp8.mp4) |

### 10 s Reference-to-Video (English Forced-Audio Lip-Sync)

| B200 · `vLLM-Omni` (`68.8 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`85.1 s`) |
|---|---|
| ![B200 10s English Ref2VA preview](assets/samples/presenter_en_b200_preview.webp?v=4) | ![RTX PRO 6000 10s English Ref2VA preview](assets/samples/presenter_en_rtx6000_preview.webp?v=8) |
| [Full 1344×768 MP4 + English audio (7.4 MB)](assets/samples/presenter_en_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 + 32 kHz English audio (2.4 MB)](assets/samples/presenter_en_10s_rtx6000_fp8.mp4) |

Figure 4 shows native 100%-zoom `280×280` pixel crops taken directly from the three `8/8` zero-skip sample outputs above comparing B200 `vLLM-Omni` against standalone RTX PRO 6000 `minimax-h3-blackwell` (`h3bw` FP8) on the full 36-layer Video VAE.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/visual-parity-dark.svg?v=7" />
    <source media="(prefers-color-scheme: light)" srcset="assets/visual-parity-light.svg?v=7" />
    <img alt="Figure 4: 100%-zoom native pixel crops comparing B200 vLLM-Omni against standalone RTX PRO 6000 minimax-h3-blackwell (h3bw FP8, 8/8 zero-skip) across T2V, I2V diagram, and Ref2VA English lip-sync." src="assets/visual-parity-light.svg?v=7" width="100%" />
  </picture>
</p>
