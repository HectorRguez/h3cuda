# minimax-h3-blackwell

Serving MiniMax-H3 on `vLLM-Omni` needs an NVIDIA B200 (`150 GiB` VRAM, `20+ GB` PyTorch image) and takes **155 s** to cold-boot.

Bare-metal C++20/CUDA inference via [sfumato-ai/tela](https://github.com/sfumato-ai/tela) eliminates the Python ML stack and boots in seconds, enabling aggressive scale-down serving. Out of the box on an RTX PRO 6000, however, its warm throughput still trails B200.

The goal of this project is faster-than-B200 throughput with fast cold boots at nearly **4× lower cost** (and **10–19× cheaper** than hosted H3 APIs), targeting an **RTX PRO 6000 Blackwell** across **every MiniMax-H3 task**.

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
- [3. Denoising Schedule and Decoder](#3-denoising-schedule-and-decoder)
- [4. Blackwell Kernel Optimizations](#4-blackwell-kernel-optimizations)
- [5. Evaluation and Cost](#5-evaluation-and-cost)
- [6. Reproducibility](#6-reproducibility) · [Samples](#samples) · [License](#license)

## 1. Architecture

MiniMax-H3 models joint video and audio generation through a single unified pipeline across Text-to-Video (`T2V`), First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`). As illustrated in Figure 2, prompts are encoded once by a 32B Qwen3-VL backbone at layer 50 and projected by a Token Refiner, while reference frames and audio guides pass through the video and audio VAE encoders. A 50-block, 33B joint Omni DiT then denoises concatenated video and audio latents over an 8-step flow-matching schedule before decoding through a 12-layer video LightVAE and an Audio VAE with BigVGAN.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=4" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=4" />
    <img alt="Figure 2: MiniMax-H3 Omni pipeline mapped to CPU and RTX Blackwell GPU." src="assets/architecture-light.svg?v=4" width="100%" />
  </picture>
</p>

<sub>Figure 2: End-to-end execution across host CPU and RTX Blackwell (`sm_120a`) GPU.</sub>

Built on the C++20/CUDA runtime from [sfumato-ai/tela](https://github.com/sfumato-ai/tela), the container omits PyTorch, Triton, and Python ML dependencies entirely. The image (`~1.1 GB`) consists of one native `sm_120a` binary, `libcudart` and `libcublasLt`, `ffmpeg`, and a thin Python HTTP/CLI wrapper. Model weights mount at `/models` and stream directly into VRAM without allocating a Python host heap, allowing the full stack to run inside `4 GiB` of host RAM. On an RTX PRO 6000 (96 GB), a single task partition occupies `27.5 GiB` of VRAM, so both `FL2VA` and `Ref2VA` remain co-resident in `50.8 GiB` with zero switching latency.

## 2. Why Stock `tela` Trails B200

To isolate where time is lost, we benchmarked unmodified `sfumato-ai/tela` on an RTX PRO 6000 using its recommended fast configuration (default Spark attention at 20% top-k, 8-step LightX2V v1.1 LoRA, built-in 36-layer ViT3D VAE, standard build). Although cold boot drops from `154.6 s` on B200 `vLLM-Omni` to `16.6 s`, warm generation for a 10 s clip takes `88.0 s` (`98.9 s` on `Ref2VA`), compared to `61.9 s` (`65.5 s`) on B200.

Three orthogonal bottlenecks account for this gap:

| Bottleneck | Stock `tela` behavior | Measured impact (10 s clip) |
|---|---|---|
| Denoising & attention schedule | 2 dense warmup steps + 6 uncached Spark 20% steps; per-step reblock copies over PCIe without CUDA Graphs | `80.7 s` DiT compute (`T2V`) |
| Video VAE depth | Full 36-layer ViT3D decode; no support for dynamic 12-layer LightVAE decoders or seam-free tile sharing | `5.9 s` video decode |
| Non-MMA kernels & JIT | Runtime LoRA folding, BF16 SwiGLU intermediate buffers, shared-memory ConvRot staging, and virtual PTX JIT | `4.2–4.7 s` extra GPU time; `+10.0 s` cold Job-1 JIT |

Each optimization in Sections 3 and 4 directly targets one of these three axes while holding 8-bit (`INT8`) DiT weights and the 8-step LightX2V v1.1 time grid fixed.

## 3. Denoising Schedule and Decoder

Figure 3 compares the stock execution schedule against the optimized schedule on the same 8-step LightX2V v1.1 knots.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/denoising-timeline-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/denoising-timeline-light.svg?v=5" />
    <img alt="Figure 3: 8-step denoising schedule comparing stock tela against minimax-h3-blackwell." src="assets/denoising-timeline-light.svg?v=5" width="100%" />
  </picture>
</p>

<sub>Figure 3: Step-level execution schedule for stock `tela` versus `minimax-h3-blackwell`.</sub>

### 3.1 Pre-Folded Weights and Attention Reuse

We fold the 8-step LightX2V v1.1 Turbo LoRA offline once into the INT8 checkpoint rather than applying LoRA branches at runtime, eliminating both per-layer LoRA arithmetic and cold-start adapter loading.

On Step 0, we replace full dense self-attention with spatiotemporal radial sparsity restricted strictly to video-to-video blocks, keeping text conditioning and audio-to-video cross-attention dense so prompt adherence and lip-sync remain intact. On Step 1, we compute the Spark sparse block table once and taper top-k sparsity from `12%` to `8%`. Because block routing stabilizes after Step 1, we reuse the same block table across Steps 2, 4, and 7 directly from VRAM, eliminating repeated reblocking and enabling CUDA Graph capture on all three reused steps.

### 3.2 Second-Order Velocity Extrapolation

Full 8-step evaluation recomputes closely correlated velocity fields across adjacent mid-trajectory steps. We apply second-order TaylorSeer extrapolation to skip 3 of the 8 DiT evaluations (Steps 3, 5, and 6), reducing computed DiT passes from 8 to 5. On `Ref2VA`, combining block reuse with TaylorSeer preserves reference geometry and lip articulation (`35.5–38.3 dB` PSNR and `0.970–0.981` SSIM against 2-skip evaluation), whereas 4-step distillation degrades facial structure (Section 5.3).

### 3.3 Seam-Free 12-Layer LightVAE

The 12-layer LightVAE decoder is widely adopted as the standard production decoder (including on `vLLM-Omni`), but stock `tela` assumes a fixed 36-layer ViT3D topology. We add dynamic layer-count support and a pure-NumPy ConvRot-256 INT8 converter (`38.7 dB` PSNR and `0.975` SSIM against the 36-layer decoder), bringing 10 s video decode down from `5.86 s` to `1.49 s` GPU time.

Standard TileShare further reduces VAE attention cost, but fixed Voronoi tile ownership across layers produces a faint vertical seam at `x = 672` even at `47.0 dB` PSNR. Rotating tile ownership across four alternating phases every layer eliminates the seam completely at zero runtime overhead.

## 4. Blackwell Kernel Optimizations

Every backend change was guided by hardware CUPTI concurrent-kernel traces collected directly on RTX PRO 6000 (`sm_120a`). Figure 4 shows the proportional GPU time breakdown on a shared `0–46 s` axis before and after our kernel patch (`cpp/optimize.patch`) and 12-layer LightVAE integration.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=3" />
    <img alt="Figure 4: Proportional CUPTI hardware GPU flame graph on RTX PRO 6000 Blackwell." src="assets/flamegraph-compare-light.svg?v=3" width="100%" />
  </picture>
</p>

<sub>Figure 4: Hardware CUPTI GPU kernel breakdown on RTX PRO 6000 for 10 s `1344×768` clips. Interactive trace archived in [rtx6000_flamegraph_evolution.html](assets/flamegraphs/rtx6000_flamegraph_evolution.html).</sub>

Four kernel and compilation changes account for the `-4.24 s` (`T2V`) and `-4.73 s` (`Ref2VA`) reduction in GPU execution time and the elimination of cold-start JIT stalls:

- **Fused Tile-INT8 SwiGLU bridge:** Rather than writing BF16 SwiGLU activations to global memory and re-reading them for INT8 quantization, each 16-thread half-warp reduces its 128-column tile in registers via warp shuffles and emits packed INT8 values plus one FP32 scale (`1.03 B/element`). Intermediate activation DRAM traffic drops by `48.4%`, reducing `dual_swiglu` from `8.33 s` to `7.04 s` and `quant_norm` from `1.89 s` to `1.17 s` on 10 s `T2V`.
- **Warp-shuffle ConvRot-256:** Replacing shared-memory staging with register warp shuffles and fast float-to-INT8 conversion removes staging overhead across both DiT and VAE quantization kernels.
- **VRAM-resident block caches and Spark CUDA Graphs:** Keeping reused block tables resident in VRAM whenever at least `4 GiB` of headroom is available cuts host-device copy time by `47.5%` (`T2V`) to `56.0%` (`Ref2VA`) and allows Steps 2, 4, and 7 to execute as captured CUDA Graphs. In addition, double-buffering the sparse attention summary loop keeps shared memory at `33.8 KB` (`2 CTAs/SM`), hiding summary latency without sacrificing occupancy.
- **Native `120a-real` compilation:** Compiling native Blackwell SASS without virtual PTX and persisting `CUDA_CACHE_PATH` removes the `+10–11 s` one-time JIT stall on the first cold job, lowering cold boot to `6.9 s` (`4c/8G`) and cold Job-1 latency on 5 s clips from `29.6 s` to `18.4 s`.

## 5. Evaluation and Cost

### 5.1 Experimental Setup

All self-hosted measurements use identical prompts, seeds, `1344×768` 24 fps resolution (`243` frames = 10 s), 8-bit weights, 8-step LightX2V v1.1, and 48 kHz forced audio on `Ref2VA`. Both `minimax-h3-blackwell` and `vLLM-Omni` use the 12-layer LightVAE decoder; stock `tela` runs its built-in 36-layer decoder because it does not support dynamic 12-layer checkpoints.

### 5.2 Cost Comparison

Table 1 reports our worst-case workload — a 10 s `Ref2VA` lip-sync clip with synchronized 48 kHz audio — against stock `tela`, `vLLM-Omni` on B200, and published pay-as-you-go hosted API endpoints at `768p`. On `T2V`, `minimax-h3-blackwell` runs `12%` faster (`37.2 s`, `$0.036` per 10 s clip).

| Setup (`1344×768`, 10 s clip) | 10 s Time | $/sec of video | $/10 s clip | Relative cost |
|---|---:|---:|---:|---:|
| **RTX PRO 6000 · `minimax-h3-blackwell`** | **`42.3 s`** | **`$0.0041`** | **`$0.041`** | **`1.0×`** |
| **RTX PRO 6000 · stock `tela`** | `98.9 s` | `$0.0100` | `$0.100` | `2.4×` |
| **B200 · `vLLM-Omni`** | `65.5 s` | `$0.0152` | `$0.152` | `3.7×` |
| Hosted **MiniMax H3 Turbo** (`fal.ai`) | — | `$0.0400` | `$0.400` | `9.7×` |
| Hosted **MiniMax H3** (`fal.ai`) | — | `$0.0600` | `$0.600` | `14.5×` |
| Hosted **MiniMax H3** (`OpenRouter` / MiniMax API) | — | `$0.0800` | `$0.800` | `19.4×` |

<sub>Table 1: Worst-case (`Ref2VA`) self-hosted cost using on-demand Modal all-in hourly rates (`$3.52/hr` RTX PRO 6000 `2c/4G`, `$3.64/hr` stock `tela` `4c/8G`, `$8.38/hr` B200 `8c/64G`) versus published pay-as-you-go `768p` hosted API output rates, excluding extra reference-input surcharges.</sub>

### 5.3 Variations and Negative Results

Each optimization was retained only when same-GPU A/B evaluation showed a net speedup with unchanged 8-bit visual fidelity. Table 2 summarizes the principal variations we evaluated and discarded.

| Variation | Observed effect on RTX PRO 6000 | Reason discarded |
|---|---|---|
| 4-bit DiT (`NVFP4` / `NVFP4A8`) | Baked `NVFP4` saved `3.3 s` (`37.2 → 33.9 s`); runtime `:branch` LoRA (`44.9–59.2 s`) was slower than INT8 | Camera zoom/framing drift on `Ref2VA` (`17.4 dB` PSNR); keeping one canonical 8-bit tier preserves framing |
| 4-step Turbo (`v1.3` / `v1.0`) | Saved `~5 s` (auto-disables TaylorSeer below 5 steps, so 4 vs. 5 DiT passes) | Facial geometry distortion, ~15° jaw skew, and reference breakdown (`13.96 dB` PSNR) |
| 3-stage `exact_sparse_kernel` | Increased shared memory from `33.8 KB` to `50.7 KB` | Cut occupancy from `2` to `1 CTA/SM`, regressing sparse attention throughput |
| Fixed TileShare / early start layers | Matched runtime speed of 4-phase TileShare | Persistent vertical seam at `x = 672` (fixed) or facial seams when starting before layer 4 (12L) |
| INT4 video VAE (`vae-video-dec=int4`) | Unsupported on Blackwell (`sm_120`) | `s4x4` MMA is absent on `sm_120`; 12-layer ConvRot-INT8 LightVAE is faster with zero cold quantize lag |
| `8 CPU / 64 GiB` container sizing | Identical inference latency to `2c/4G` and `4c/8G` | Added `+$0.89/hr` of host billing over `2c/4G` (`+$0.13/hr`) without throughput gain |

<sub>Table 2: Ablated variations measured on RTX PRO 6000 and excluded from the default engine configuration.</sub>

## 6. Reproducibility

### Quickstart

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

Figure 5 shows native 100%-zoom `280×280` crops from frame 120 across the 36-layer baseline, optimized 36-layer INT8, and optimized 12-layer LightVAE (`38.72 dB` PSNR / `0.9753` SSIM VAE parity, zero tile seams).

![Figure 5: 100%-zoom INT8 visual parity crops](assets/samples/rtx6000_100pct_detail_crops.png)

## License

- The wrapper package (`minimax_h3_blackwell/`), CLI, tests, `Dockerfile`, workflows, and documentation in this repository are licensed under the **MIT License** ([LICENSE](LICENSE)).
- `cpp/optimize.patch` and the compiled CUDA binaries packaged in the GHCR container images are derivative works of [sfumato-ai/tela](https://github.com/sfumato-ai/tela) and remain subject to the **Sfumato Source-Available Community License v1.0** ([LICENSE-TELA](LICENSE-TELA)), which is free for personal, academic, and commercial use under `$1M` annual gross revenue and `< $1M` cumulative external funding (see Section 3 of `LICENSE-TELA` for entities at or above that threshold).
- Pretrained model weights (MiniMax-H3, Qwen3-VL, LightX2V Turbo LoRAs, and LightVAE) remain subject to their respective original licenses and are not redistributed in this repository or container image.
