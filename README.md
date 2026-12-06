# minimax-h3-blackwell

Serving MiniMax-H3 on `vLLM-Omni` requires an NVIDIA B200 (`150 GB` GPU memory, `20+ GB` PyTorch image) and takes **140 s** to cold-boot.

Native C++/CUDA inference via [sfumato-ai/tela](https://github.com/sfumato-ai/tela) removes the Python ML stack and boots in seconds, making scale-to-zero serving practical. Because upstream `tela` is tuned to fit MiniMax-H3 onto smaller consumer GPUs, its defaults stay memory-conservative even on a **`96 GB` RTX PRO 6000 Blackwell** — leaving performance, cold-start speed, and multi-model residency on the table.

This project unlocks the full `96 GB` RTX PRO 6000 Blackwell GPU with **zero skipped denoising steps** — delivering **`8.5–10.4 s` faster renders than stock `tela`**, **`6.9 s` cold boots** (`20×` faster than B200), **`< 1 ms` dual-model hot-swapping**, and **nearly half the per-clip cost of B200** across every MiniMax-H3 task without compromising visual quality.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=12" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=12" />
    <img alt="Figure 1: 10s 1344x768 MiniMax-H3 warm and cold time-to-clip comparing B200 vLLM-Omni, L40S stock tela, RTX PRO 6000 stock tela, and RTX PRO 6000 minimax-h3-blackwell (all running 8/8 zero-skip steps)." src="assets/gpu-benchmarks-light.svg?v=12" width="100%" />
  </picture>
</p>

<sub>Figure 1: Warm steady-state and cold-start wall time for a 10 s `1344×768` 24 fps clip (identical 8-bit weights, full `8/8` zero-skip LightX2V v1.1 schedule, and full 36-layer Video VAE on every engine).</sub>

## Contents

- [1. Architecture](#1-architecture)
- [2. Why Stock `tela` Leaves Blackwell Performance on the Table](#2-why-stock-tela-leaves-blackwell-performance-on-the-table)
- [3. Schedule and Attention](#3-schedule-and-attention)
- [4. Blackwell Kernel Optimizations](#4-blackwell-kernel-optimizations)
- [5. Cost Comparison](#5-cost-comparison)
- [Quickstart](#quickstart) · [Samples](#samples)

## 1. Architecture

MiniMax-H3 handles joint video and audio generation in a single pipeline across Text-to-Video (`T2V`), First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`). As shown in Figure 2, prompts are encoded once by Qwen3-VL 32B, while reference images and audio guides pass through the video and audio encoders. A 33B joint video-audio transformer then runs all 8 denoising steps before the full 36-layer video decoder and audio decoder reconstruct the final MP4.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=9" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=9" />
    <img alt="Figure 2: MiniMax-H3 pipeline mapped to CPU and RTX PRO 6000 Blackwell GPU." src="assets/architecture-light.svg?v=9" width="100%" />
  </picture>
</p>

<sub>Figure 2: End-to-end execution across host CPU and RTX PRO 6000 Blackwell GPU.</sub>

## 2. Why Stock `tela` Leaves Blackwell Performance on the Table

We benchmarked unmodified [sfumato-ai/tela](https://github.com/sfumato-ai/tela) on both an L40S (`48 GB`) and an RTX PRO 6000 (`96 GB`) using its recommended preset (2 full-attention warmup steps followed by 20% sparse attention, all `8/8` denoising steps, 8-step LightX2V v1.1 LoRA, full 36-layer video decoder). On an L40S, stock `tela` takes `157.2 s` warm (`174.8 s` on `Ref2VA`) — slower and more expensive per clip than an RTX PRO 6000. Moving to an RTX PRO 6000 cuts warm latency to `88.0 s` (`98.9 s` on `Ref2VA`) and cold boot to `16.6 s` (vs. `140.2 s` on B200 `vLLM-Omni`), yet still leaves substantial Blackwell hardware unused for two reasons:

- **Memory-conservative defaults:** Engineered for smaller consumer GPUs, stock `tela` shuttles sparse-attention routing tables through system RAM, disables GPU graph replay on 10 s clips, reloads video decoder weights per clip, and evicts the active model when switching between `T2V`/`I2V` and `Ref2VA` — even though `96 GB` of GPU memory easily holds both 8-bit models (`21 GB` each), the 32B text encoder, full 36-layer video decoder, and routing caches at the same time with zero offloading.
- **Extra memory traffic and cold-start compilation:** Applying the 8-step LoRA on the fly, writing intermediate tensors out to GPU memory between ops, waiting until video decode completes before starting H.264 encoding, and compiling GPU kernels on the first request add overhead to every clip plus a `+10 s` stall on the first render.

## 3. Schedule and Attention

We keep **stock `tela`'s exact 8/8 denoising schedule** (zero skipped steps by default), **2 full-attention warmup steps**, **20% sparse attention budget**, **8-bit weights**, and **full 36-layer video decoder** completely untouched across every task:

- **Pre-folded weights and on-GPU routing reuse:** Because `96 GB` of GPU memory removes memory pressure, all weights, decoders, and sparse routing tables stay permanently resident on the GPU. We merge the 8-step LoRA into the weights ahead of time (removing per-step adapter overhead and cutting cold boot from `16.6 s` to `6.9 s`), keep Steps 0 and 1 at 100% full attention to lock scene composition and sharp detail, compute the 20% sparse routing layout once on Step 2, and reuse it directly from GPU memory across Steps 3–7.
- **Zero step skipping by default (optional opt-in speed modes):** By default (`--step-skips 0`), every one of the 8 denoising steps is evaluated in full so output quality is strictly unchanged. For latency-critical workloads that want to match or beat B200 on single-clip wall time, `--step-skips 2` or `--step-skips 3` can be enabled per server or per request (and when generating native audio `T2VA`, skips are gated on audio stability):

| Mode (`--step-skips`) | Skipped steps | 10 s `T2V` time / cost | 10 s `T2V` vs `8/8` | 10 s `Ref2VA` time / cost | 10 s `Ref2VA` vs `8/8` |
|---|---|---:|---:|---:|---:|
| **`8/8` (`0` — default)** | None | 79.5 s · $0.078 | reference | 88.5 s · $0.086 | reference |
| `6/8` (`2` — non-consecutive) | Steps 4, 6 | 65.8 s · $0.064 | 39.9 dB · SSIM 0.980 | 72.8 s · $0.071 | 44.3 dB · SSIM 0.987 |
| `5/8` (`3` — fastest) | Steps 3, 5, 6 | 58.3 s · $0.057 | 36.0 dB · SSIM 0.966 | 64.0 s · $0.063 | 32.1 dB · SSIM 0.934 |

<sub>All three modes run on the identical Blackwell engine, 36-layer Video VAE, prompts, and seed (`42`) at `$3.52/hr` (`2c/4G`). On `Ref2VA`, forced 48 kHz audio is bit-exact (`corr = 1.0000`) across all modes.</sub>

## 4. Blackwell Kernel Optimizations

Hardware profiling on RTX PRO 6000 showed that the main bottlenecks were memory-transfer and softmax stalls in attention, redundant intermediate writes, partial GPU graph capture, per-clip video decoder reloads, model reloads on checkpoint switches, and waiting for H.264 encoding after decode finished. Figure 3 compares the GPU time breakdown for a 10 s `8/8` zero-skip `T2V` clip before and after our patch (`cpp/optimize.patch`) on the identical 36-layer video decoder.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=8" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=8" />
    <img alt="Figure 3: Proportional GPU time breakdown on RTX PRO 6000 Blackwell for 10s 8/8 zero-skip T2V with the full 36-layer Video VAE." src="assets/flamegraph-compare-light.svg?v=8" width="100%" />
  </picture>
</p>

<sub>Figure 3: Measured GPU kernel breakdown on RTX PRO 6000 for a 10 s `1344×768` `8/8` zero-skip `T2V` clip (identical 36-layer Video VAE). Interactive trace archived in [rtx6000_flamegraph_evolution.html](assets/flamegraphs/rtx6000_flamegraph_evolution.html).</sub>

Five targeted changes eliminate those bottlenecks without skipping steps or changing visual quality:

- **Faster Blackwell attention (`−6.25 s`):** Uses Blackwell's hardware bulk-copy engine and overlaps softmax math with matrix multiplies across both full (`−4.24 s`) and sparse (`−2.01 s`) attention.
- **Fused activations and cache-friendly tiling:** Fuses feed-forward activations with 8-bit quantization in registers and sizes chunks to stay hot inside the GPU's `128 MB` L2 cache, cutting memory traffic.
- **Full GPU graph replay & resident video decoder:** Keeps routing tables and 36-layer video decoder weights resident on the GPU so every sparse denoising step (`7` graph replays per `8/8` clip) and the video decoder replay as pre-recorded GPU graphs with zero per-clip weight reloads.
- **Instant `fl2va ↔ ref2va` hot-swap (`< 1 ms`):** On `96 GB` GPUs, both 8-bit models (`21 GB` each), the 32B text encoder, 36-layer video decoder, and per-model GPU graphs stay resident in **`48.3 GB / 96 GB`** of GPU memory simultaneously — switching between `T2V`/`I2V` and `Ref2VA` on a single server takes `< 1 ms` (`0.02–0.16 ms` measured) instead of reloading from disk (`~6–31 s`).
- **Live MP4 encoding & native Blackwell binaries:** Streams decoded frames directly into FFmpeg while the GPU decodes the next batch (removing `~1.7 s` of post-decode wait), and pre-compiles native Blackwell binaries with a persistent shader cache to eliminate the `+10–11 s` first-clip compilation stall.

Together, these changes remove **`6.81 s`** of pure GPU compute plus **`~1.7 s`** of encoding wait from every `8/8` 10 s clip (`−8.5 s` on `T2V`, `−10.4 s` on `Ref2VA`), bring cold boot down to `6.9 s`, and run at **98.4% GPU utilization** near the 600 W hardware ceiling.

## 5. Cost Comparison

| Setup (`1344×768`, 10 s clip, `8/8` zero-skip) | 10 s Time | $/sec of video | $/10 s clip |
|---|---:|---:|---:|
| **RTX PRO 6000 · `minimax-h3-blackwell`** | 88.5 s | **$0.0086** | **$0.086** |
| RTX PRO 6000 · stock `tela` | 98.9 s | $0.0100 | $0.100 |
| L40S · stock `tela` | 174.8 s | $0.0108 | $0.108 |
| B200 · `vLLM-Omni` | 68.8 s | $0.0160 | $0.160 |
| Hosted MiniMax H3 Turbo (`fal.ai`) | — | $0.0400 | $0.400 |
| Hosted MiniMax H3 (`fal.ai`) | — | $0.0600 | $0.600 |
| Hosted MiniMax H3 (`OpenRouter` / MiniMax API) | — | $0.0800 | $0.800 |

<sub>Table 1: Worst-case (`Ref2VA`, zero skipped steps) self-hosted cost using on-demand Modal all-in hourly rates (`$3.52/hr` RTX PRO 6000 `2c/4G`, `$3.64/hr` RTX PRO 6000 stock `tela` `4c/8G`, `$2.23/hr` L40S `4c/8G`, `$8.38/hr` B200 `8c/64G`; all four self-hosted setups run all `8/8` denoising steps and the identical full 36-layer Video VAE) versus published pay-as-you-go `768p` hosted API output rates, excluding extra reference-input surcharges. Enabling optional `--step-skips 3` lowers RTX PRO 6000 `Ref2VA` to `64.0 s` (`$0.063/clip`).</sub>

## Quickstart

Pull the prebuilt Blackwell image from GHCR and mount a persistent `/models` volume:

```bash
# 1. Download 8-bit weights + Qwen3-VL + decoders and pre-fold the 8-step v1.1 LoRAs onto /models
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  prepare-weights --models-dir /models --bake-int8

# 2. Launch the HTTP server (full 8/8 zero-skip by default, <1 ms fl2va <-> ref2va hot-swap)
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

Side-by-side outputs (`1344×768`, 24 fps, identical prompts, reference inputs, full `8/8` zero-skip steps, and full 36-layer Video VAE) comparing **B200 `vLLM-Omni`** against **RTX PRO 6000 `minimax-h3-blackwell`**:

### 10 s Text-to-Video (Cinematic Tracking Shot)

| B200 · `vLLM-Omni` (`65.7 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`79.5 s`) |
|---|---|
| ![B200 10s Kyoto rain alley preview](assets/samples/kyoto_b200_preview.webp?v=4) | ![RTX PRO 6000 10s Kyoto rain alley preview](assets/samples/kyoto_rtx6000_preview.webp?v=6) |
| [Full 1344×768 MP4 (18.9 MB)](assets/samples/kyoto_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (5.1 MB)](assets/samples/kyoto_10s_rtx6000_int8.mp4) |

### 5 s Image-to-Video (Animated Diagram · Text Preservation)

| B200 · `vLLM-Omni` (`26.5 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`35.4 s`) |
|---|---|
| ![B200 5s diagram preview](assets/samples/diagram_b200_preview.webp?v=4) | ![RTX PRO 6000 5s diagram preview](assets/samples/diagram_rtx6000_preview.webp?v=6) |
| [Full 1344×768 MP4 (4.7 MB)](assets/samples/diagram_5s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 (0.8 MB)](assets/samples/diagram_5s_rtx6000_int8.mp4) |

### 10 s Reference-to-Video (English Forced-Audio Lip-Sync)

| B200 · `vLLM-Omni` (`68.8 s`) | RTX PRO 6000 · `minimax-h3-blackwell` (`88.5 s`) |
|---|---|
| ![B200 10s English Ref2VA preview](assets/samples/presenter_en_b200_preview.webp?v=4) | ![RTX PRO 6000 10s English Ref2VA preview](assets/samples/presenter_en_rtx6000_preview.webp?v=6) |
| [Full 1344×768 MP4 + English audio (7.4 MB)](assets/samples/presenter_en_10s_b200_vllm_omni.mp4) | [Full 1344×768 MP4 + 48 kHz English audio (2.3 MB)](assets/samples/presenter_en_10s_rtx6000_int8.mp4) |

Figure 4 shows native 100%-zoom `280×280` pixel crops taken directly from the three `8/8` zero-skip sample outputs above comparing B200 `vLLM-Omni` against RTX PRO 6000 `minimax-h3-blackwell` on the identical full 36-layer Video VAE.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/visual-parity-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/visual-parity-light.svg?v=5" />
    <img alt="Figure 4: 100%-zoom native pixel crops comparing B200 vLLM-Omni against RTX PRO 6000 minimax-h3-blackwell (8/8 zero-skip) across T2V, I2V diagram, and Ref2VA English lip-sync on the identical full 36-layer Video VAE." src="assets/visual-parity-light.svg?v=5" width="100%" />
  </picture>
</p>
