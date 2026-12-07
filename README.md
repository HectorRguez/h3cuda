# h3cuda

**The cheapest way to self-host 8-step MiniMax-H3: a standalone, MIT-licensed C++/CUDA engine built for a single NVIDIA RTX PRO 6000 Blackwell GPU.**

Serving MiniMax-H3 with the official `vLLM-Omni` stack requires an expensive B200 GPU and over two minutes just to boot. `h3cuda` removes PyTorch completely, loads the official HuggingFace weights directly in Blackwell FP8, and generates a 10-second `768p` audio-video clip slightly faster than a B200 at less than half the cost on a single RTX PRO 6000.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=19" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=19" />
    <img alt="10-second 768p MiniMax-H3 generation time comparing h3cuda on RTX PRO 6000 against B200 vLLM-Omni, RTX PRO 6000 tela, and L40S tela." src="assets/gpu-benchmarks-light.svg?v=19" width="100%" />
  </picture>
</p>

## Cost Comparison

| Setup (`1344×768`, 10 s lip-sync clip, default) | 10 s Time | $/sec of video | $/10 s clip |
|---|---:|---:|---:|
| **RTX PRO 6000 · `h3cuda`** | 67.4 s | **$0.0066** | **$0.066** |
| RTX PRO 6000 · `tela` | 98.9 s | $0.0100 | $0.100 |
| L40S · `tela` | 174.8 s | $0.0108 | $0.108 |
| B200 · `vLLM-Omni` | 68.8 s | $0.0160 | $0.160 |
| Hosted MiniMax H3 Turbo (`fal.ai`) | — | $0.0400 | $0.400 |
| Hosted MiniMax H3 (`fal.ai`) | — | $0.0600 | $0.600 |
| Hosted MiniMax H3 (`OpenRouter` / MiniMax API) | — | $0.0800 | $0.800 |

<sub>Measured out of the box with default settings and the full 36-layer Video VAE, priced at on-demand Modal rates ($3.52/hr RTX PRO 6000 for <code>h3cuda</code>, $3.64/hr RTX PRO 6000 for <code>tela</code>, $2.23/hr L40S, $8.38/hr B200) vs published 768p hosted API pricing.</sub>

## Samples

Every comparison below runs the **default out-of-the-box setup** for each engine on identical prompts, seed `42`, and input references: **B200 `vLLM-Omni`** (left), **RTX PRO 6000 `tela`** (center), and **RTX PRO 6000 `h3cuda`** (right).

### Text-to-Video: Vintage U47 Studio Microphone

> *"Symmetrical close-up centered on a silver U47 studio condenser microphone against dark charcoal. Warm key light sweeps slowly across the fine woven steel wire mesh and brushed 'U47' badge."*

![3-way comparison of U47 studio microphone wire mesh across B200 vLLM-Omni, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/mic_10s_3way_preview.webp?v=1)

- **1080p Comparison Video:** [mic_10s_3way_compare.mp4](assets/samples/mic_10s_3way_compare.mp4)
- **Raw Clips:** [B200 `vLLM-Omni`](assets/samples/mic_10s_b200_vllm_omni.mp4) · [RTX 6000 `tela`](assets/samples/mic_10s_tela_default.mp4) · [RTX 6000 `h3cuda`](assets/samples/mic_10s_rtx6000_fp8.mp4)

### Image-to-Video: Hohmann Orbital Transfer

> *"Static technical animation of the Hohmann orbital transfer schematic. The white spacecraft glides smoothly along the cyan arc toward the Moon while every gridline and label stays razor-sharp."*

![3-way comparison of Hohmann orbital transfer fine text and motion across B200 vLLM-Omni, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/orbital_5s_3way_preview.webp?v=4)

- **1080p Comparison Video:** [orbital_5s_3way_compare.mp4](assets/samples/orbital_5s_3way_compare.mp4)
- **Raw Clips:** [B200 `vLLM-Omni`](assets/samples/orbital_5s_b200_vllm_omni.mp4) · [RTX 6000 `tela`](assets/samples/orbital_5s_tela_default.mp4) · [RTX 6000 `h3cuda`](assets/samples/orbital_5s_rtx6000_fp8.mp4)

### Reference Lip-Sync: Studio Portrait

> *"Static documentary medium close-up of the woman speaking calmly to camera in her sunlit studio. Preserve natural skin micro-pores, faint freckles, crisp eyelashes, and backlit hair wisps."*

![3-way comparison of studio portrait lip-sync skin texture across B200 vLLM-Omni, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/portrait_10s_3way_preview.webp?v=1)

- **1080p Comparison Video (with Audio):** [portrait_10s_3way_compare.mp4](assets/samples/portrait_10s_3way_compare.mp4)
- **Raw Clips:** [B200 `vLLM-Omni`](assets/samples/portrait_10s_b200_vllm_omni.mp4) · [RTX 6000 `tela`](assets/samples/portrait_10s_tela_default.mp4) · [RTX 6000 `h3cuda`](assets/samples/portrait_10s_rtx6000_fp8.mp4)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/visual-parity-dark.svg?v=13" />
    <source media="(prefers-color-scheme: light)" srcset="assets/visual-parity-light.svg?v=13" />
    <img alt="Matched detail crops comparing B200 vLLM-Omni, RTX 6000 tela, and RTX 6000 h3cuda across woven microphone mesh, orbital telemetry typography, and portrait skin texture." src="assets/visual-parity-light.svg?v=13" width="100%" />
  </picture>
</p>

## How It Works

MiniMax-H3 is a large joint video-and-audio model: it pairs a 32B text/vision encoder (`Qwen3-VL`) with two separate 33B video diffusion models (one for Text/Image-to-Video and one for Reference Lip-Sync) plus a 36-layer video decoder and an audio decoder.

`h3cuda` makes this entire system fast and affordable on a single 96 GB GPU through three straightforward ideas.

### 1. Fit Both 33B Video Models Inside 96 GB

Normally, holding the text encoder and both 33B video models in GPU memory at once takes over 100 GB, forcing you to either rent a B200 or repeatedly unload and reload models from disk whenever you switch between text-to-video and lip-sync.

Inside MiniMax-H3, however, **13B of each 33B model's parameters (`12.8 GB`) exist solely to turn the current step number into per-layer scale and shift vectors (AdaLN).** Because an 8-step turbo model always runs the exact same 8 step numbers on every clip, those layers always output the exact same numbers.

During one-time weight setup (`h3cuda prepare-weights`), `h3cuda` evaluates those layers once in full precision and saves the tiny lookup table instead. That shrinks each 33B model from `34 GB` to `21.2 GB` with **zero mathematical approximation**, keeping both models resident in 96 GB VRAM simultaneously for instant (`< 1 ms`) task switching and `~19 s` cold boot.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/memory-layout-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/memory-layout-light.svg?v=1" />
    <img alt="GPU memory layout showing how precomputing fixed timestep tables shrinks each 33B model from 34 GB to 21.2 GB so both models fit inside 96 GB VRAM with 9.6 GB free." src="assets/memory-layout-light.svg?v=1" width="100%" />
  </picture>
</p>

### 2. Cut Denoising Time Without Blurring Fine Detail

In an 8-step diffusion model, not every step needs the same amount of work:

- **Steps 0 and 1 stay 100% dense:** Full attention across every token locks down global composition, small text, and motion paths before any shortcut turns on.
- **Step 2 builds one sparse routing map:** From Step 2 onward, only the top 20% most relevant token blocks attend to each other. That block map is computed once and reused from GPU memory (`334 MB`).
- **Steps 3 and 5 are skipped (never two in a row):** Instead of running the 33B model again, `h3cuda` extrapolates the next velocity state directly from previous steps.
- **Step 6 reuses middle-layer attention from Step 4:** The deep middle layers (`10–44`) change slowly late in denoising, so Step 4 saves their attention outputs in spare VRAM (FP8) and Step 6 reuses them while keeping outer layers, MLPs, and the final Step 7 polish completely live.
- **The 36-layer Video VAE stays intact:** We never prune or aggressively quantize the video decoder, which keeps subtle skin pores, eyelashes, and thin typography crisp instead of waxy.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/schedule-timeline-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/schedule-timeline-light.svg?v=1" />
    <img alt="8-step denoising timeline showing dense warmup on steps 0-1, reusable 20% sparse map from step 2, skipped steps 3 and 5, middle-layer attention reuse from step 4 to step 6, and final live polish on step 7." src="assets/schedule-timeline-light.svg?v=1" width="100%" />
  </picture>
</p>

Want the uncached 8-of-8 pass instead? Pass `--step-skips 0 --attn-cache-skips 0`.

### 3. Drop PyTorch and Drive Blackwell Directly

`h3cuda` is a clean-room, MIT-licensed C++/CUDA engine with zero Python or PyTorch in the inference loop. It compiles into a single `~8 MB` binary, runs comfortably on a minimal `2 CPU / 4 GB RAM` container, merges official HuggingFace weights and Turbo LoRAs directly into native Blackwell FP8, and streams finished frames straight into FFmpeg.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=13" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=13" />
    <img alt="Five-stage pipeline diagram showing inputs, Qwen3-VL text encoding, 33B FP8 video-audio generation, 36-layer video VAE and 32 kHz audio decoding, and streaming MP4 output on a single RTX PRO 6000." src="assets/architecture-light.svg?v=13" width="100%" />
  </picture>
</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=15" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=15" />
    <img alt="Stage-by-stage latency breakdown comparing h3cuda, B200 vLLM-Omni, and tela for a 10-second lip-sync clip." src="assets/flamegraph-compare-light.svg?v=15" width="100%" />
  </picture>
</p>

<details>
<summary>Under the hood: Blackwell kernels &amp; validation numbers</summary>

- **Native Blackwell FP8 (`sm_120a`) attention:** Custom 2D TMA (`CUtensorMap` + `mbarrier`) FP8 FlashAttention kernels with zero register spills for both dense and 20% Spark block-sparse passes.
- **Fused DiT &amp; VAE ops:** Fused QKV-split/QK-Norm/3D-RoPE-to-FP8, single-pass residual-add + RMSNorm + AdaLN-to-FP8, pre-graph autotuned `cuBLASLt` FP8 GEMMs, full CUDA Graph replay across every evaluated step, and a batched (`B=14`) BF16-residual Video VAE decoder with async pinned-memory FFmpeg output.
- **Validation fidelity:** Across our `1344×768` 24 fps validation suite, the default schedule measures `29.6–35.4 dB PSNR` / `0.902–0.987 SSIM` against the uncached `8/8` pass (`81.2 s` T2V / `85.1 s` lip-sync).

</details>

## Quickstart

Pull the prebuilt Blackwell Docker image from GHCR and mount a persistent `/models` volume:

```bash
# 1. Download official MiniMax-H3 + Turbo LoRA weights and prepare native FP8 checkpoints (one-time)
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/h3cuda:sm120 \
  prepare-weights --models-dir /models

# 2. Start the HTTP server (supports instant <1 ms switching between T2V/I2V and Lip-Sync)
docker run --rm --gpus all -p 8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/h3cuda:sm120 \
  serve --listen 0.0.0.0:8765 --partition fl2va
```

### Python API

```python
from pathlib import Path
from h3cuda import H3Server, ServerConfig

with H3Server(ServerConfig(
    models_dir=Path("/models"),
    cache_dir=Path("/cache"),
    partition="fl2va",
)) as server:
    result = server.render(
        prompt="Symmetrical close-up of a silver studio microphone with warm key light sweeping across the wire mesh",
        out=Path("/outputs/clip.mp4"),
        seconds=10.0,
        seed=42,
    )
```

### ComfyUI Nodes

Clone directly into your ComfyUI `custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HectorRguez/h3cuda.git
```

This adds three nodes under **MiniMax-H3 Blackwell** (**T2V**, **I2V / FL2VA**, and **Ref2VA Lip-Sync**). Point each node's `server_url` (default `http://127.0.0.1:8765`) at your running `h3cuda` server.
