# h3cuda

A standalone C++/CUDA engine (MIT, no PyTorch) that serves 8-step MiniMax-H3 on one 96 GB RTX PRO 6000 Blackwell.

It keeps both 33B video models in VRAM, runs faster than `tela` on the same GPU across every task (`93.7 s` vs `96.1 s` on 10 s lip-sync, `87.1 s` vs `88.5 s` on 10 s T2V, `36.3 s` vs `39.0 s` on 5 s I2V, and `36.5 s` vs `46.3 s` on 5 s lip-sync), and costs `$0.0092` per second of video, against `$0.04` for hosted H3 Turbo on `fal.ai`. Weights are FP8; DiT attention and the video VAE run in BF16, which keeps small text sharp.

> **Quick glossary:** **T2V** = Text-to-Video · **I2V** (`FL2VA`) = Image-to-Video (first/last frame) · **Ref2VA** = Reference-to-Video & Audio (identity-preserving video or lip-sync) · **DiT** = 33B Diffusion Transformer · **VAE** = 36-layer Video Decoder · **BF16 / FP8** = 16-bit vs 8-bit floating point.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=31" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=31" />
    <img alt="Per-task 768p MiniMax-H3 warm generation time comparing B200 vLLM-Omni, RTX PRO 6000 tela, and RTX PRO 6000 h3cuda across 10s Lip-Sync, 10s T2V, 5s I2V, and 5s Lip-Sync, all using the full 36-layer Video VAE." src="assets/gpu-benchmarks-light.svg?v=31" width="100%" />
  </picture>
</p>

<sub>Per-task 768p warm generation time and Modal compute cost (all using the full 36-layer Video VAE) across B200 <code>vLLM-Omni</code>, RTX PRO 6000 <code>tela</code>, and RTX PRO 6000 <code>h3cuda</code>. On 5 s image-only <code>Ref2VA</code> (no lip-sync), B200 runs in <code>25.6 s</code> (<code>$0.0119/s</code>), <code>h3cuda</code> in <code>36.9 s</code> (<code>$0.0072/s</code>), and <code>tela v0.5.1</code> in <code>53.0 s</code> cold.</sub>

## Samples

All samples use default settings and the same prompts, references, and seed 42. tela is v0.5.1; tela and h3cuda both run on an RTX PRO 6000.

### T2V: Kyoto Rainy Alley

![3-way comparison of rainy Kyoto alley across fal.ai H3 Turbo, RTX PRO 6000 tela, and RTX PRO 6000 h3cuda](assets/samples/kyoto_10s_3way_preview.webp?v=5)

All three render this scene cleanly; tela's reflections are slightly softer and the two characters walk awkwardly.

### I2V: Orbital Transfer

![3-way comparison of Hohmann orbital transfer fine text and motion across fal.ai H3 Turbo, RTX PRO 6000 tela, and RTX PRO 6000 h3cuda](assets/samples/orbital_5s_3way_preview.webp?v=10)

tela draws a cyan streak from the spacecraft that corrupts "0.965" in the final second; h3cuda and fal.ai keep every label legible.

### Ref2VA: Watchmaker Bench

![3-way comparison of Ref2VA without driving audio across fal.ai H3 Turbo, RTX PRO 6000 tela, and RTX PRO 6000 h3cuda](assets/samples/watchmaker_ref2va_5s_3way_preview.webp?v=5)

fal.ai and h3cuda keep the watchmaker's identity and the workshop background; tela darkens the background and smears a reflection across the bench.

### Ref2VA (lip-sync)

![3-way comparison of studio pop-filter wire mesh lip-sync across fal.ai H3 Turbo, RTX PRO 6000 tela, and RTX PRO 6000 h3cuda](assets/samples/popfilter_5s_3way_preview.webp?v=6)

fal.ai and h3cuda keep a single pop-filter ring; tela adds a second ring across her face. h3cuda holds the reference framing, fal.ai crops in slightly, and tela crops in a lot.

![3-way comparison of master horologist lip-sync across fal.ai H3 Turbo, RTX PRO 6000 tela, and RTX PRO 6000 h3cuda](assets/samples/craftsman_10s_3way_preview.webp?v=8)

fal.ai and h3cuda keep the reference framing; tela zooms onto the face.

tela puts reference-audio tokens between the portrait and the video tokens, which loosens the framing; h3cuda keeps the video tokens next to the portrait.

## Cost Comparison

| Setup (768p, 10 s lip-sync clip, default) | 10 s Time | $/sec of video |
|---|---:|---:|
| **RTX PRO 6000 · h3cuda** | **93.7 s** | **$0.0092** |
| RTX PRO 6000 · tela | 96.1 s | $0.0097 |
| B200 · vLLM-Omni | 66.4 s | $0.0155 |
| Hosted MiniMax H3 Turbo (fal.ai) | — | $0.0400 |

<sub>On-demand Modal rates (full 36-layer Video VAE everywhere): $3.52/hr RTX PRO 6000 (h3cuda), $3.64/hr with the host RAM tela needs, $8.38/hr B200. fal.ai is the cheapest published 768p hosted price.</sub>

## How It Works

MiniMax-H3 pairs a 32B text/vision encoder (Qwen3-VL) with two 33B video diffusion models (one for T2V/I2V and one for Ref2VA), plus a 36-layer video VAE and an audio VAE.

### No PyTorch

- **No PyTorch:** one C++/CUDA binary; the host needs 2 CPUs and 4 GB of RAM.
- **FP8 weights, BF16 attention:** the DiT and Qwen3-VL linear weights are FP8 (E4M3), merged from the official weights and Turbo LoRAs in FP32. All 50 layers of DiT attention and the whole video VAE run in BF16, because FP8's 3-bit mantissa distorts small text.
- **CUDA graph replay:** every denoising step and VAE tile batch is captured once and replayed, so the host launches nothing during a render. Frames are converted to YUV420p on the GPU and piped to FFmpeg.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=17" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=17" />
    <img alt="Five-stage pipeline diagram showing inputs, Qwen3-VL text encoding, 33B FP8 weights with BF16 attention video-audio generation, BF16 video VAE and FP32 32 kHz audio decoding, and streaming MP4 output on a single RTX PRO 6000." src="assets/architecture-light.svg?v=17" width="100%" />
  </picture>
</p>

<sub>End-to-end pipeline on one RTX PRO 6000: a standalone C++/CUDA binary runs every stage on the GPU and streams finished frames to FFmpeg.</sub>

### Both models in 96 GB

Holding the 32B text encoder, VAEs, and both 33B video models (T2V/I2V and Ref2VA) in naive FP8 takes 109 GB, overflowing a 96 GB RTX PRO 6000.

- **AdaLN precomputation:** inside each of the 50 transformer blocks sits an AdaLN conditioning projection whose only input is the denoising step number. During `prepare-weights`, h3cuda evaluates those projections in FP32 at the 8 fixed steps and stores the outputs in a ~0.3 GB lookup table instead of the full projection weights, bringing each 33B DiT down to 19.7 GB in VRAM.
- **79.5 GB peak with both models loaded:** the figure gives the breakdown. Once loaded, both models stay in VRAM with nothing reloaded to switch between them, so switching takes under 1 ms.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/memory-layout-dark.svg?v=13" />
    <source media="(prefers-color-scheme: light)" srcset="assets/memory-layout-light.svg?v=13" />
    <img alt="GPU memory layout comparing vLLM-Omni, tela default INT8, naive FP8 without AdaLN precomputation, and h3cuda fitting both FP8 DiTs plus Qwen3-VL, BF16 Video VAE, Audio VAE, and live 10 s workspace in 79.5 GB peak VRAM." src="assets/memory-layout-light.svg?v=13" width="100%" />
  </picture>
</p>

<sub>Naive FP8 needs 109 GB; AdaLN precomputation and buffer reuse bring the peak to 79.5 GB.</sub>

### The denoising schedule

MiniMax-H3 Turbo uses a shift = 6 rectified-flow schedule (σ = 1.000 → 0.977 → 0.947 → 0.909 → 0.857 → 0.783 → 0.667 → 0.462 → 0.000). h3cuda evaluates 6 of the 8 steps:

- **Step 0 is dense:** full attention over every token sets composition, text, and motion.
- **Steps 1, 2, 4, 6, and 7 are sparse (`spark`):** each step computes a new routing map, keeps every conditioning block (text, visual references, audio), and attends to the top 25% of video blocks. On fine text this is within 0.02 dB of dense attention at 2.1× the speed.
- **Steps 3 and 5 are skipped:** they reuse the velocity from steps 2 and 4. Under shift = 6 most of the change in σ comes late: steps 6 and 7 carry 66.7% of it, steps 3 and 5 only 16.8%. No two skips are adjacent.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/schedule-timeline-dark.svg?v=9" />
    <source media="(prefers-color-scheme: light)" srcset="assets/schedule-timeline-light.svg?v=9" />
    <img alt="8-step denoising timeline showing dense BF16 attention on step 0, sparse 25% BF16 Spark attention on steps 1, 2, 4, 6, and 7, and velocity-reuse skip arrows from step 2 to step 3 and step 4 to step 5." src="assets/schedule-timeline-light.svg?v=9" width="100%" />
  </picture>
</p>

<sub>6 of 8 steps evaluated: dense on step 0, sparse on 1, 2, 4, 6, and 7, skipped on 3 and 5.</sub>

## Quickstart

Pull the prebuilt Blackwell Docker image from GHCR and mount persistent `/models`, `/cache`, and `/outputs` volumes:

```bash
# 1. Download MiniMax-H3 + Turbo LoRA weights and prepare FP8 checkpoints (one-time)
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/h3cuda:sm120 \
  prepare-weights --models-dir /models

# 2. Start the HTTP server (bound to localhost on the host; /render has no auth)
docker run --rm --gpus all -p 127.0.0.1:8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/h3cuda:sm120 \
  serve --listen 0.0.0.0:8765

# 3. Render a 10 s 768p clip (writes ./outputs/clip.mp4)
curl -s http://127.0.0.1:8765/render \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Symmetrical close-up of a silver studio microphone with warm key light sweeping across the wire mesh", "out": "/outputs/clip.mp4", "frames": 243, "seed": 42}'
```

### Python API

The `h3cuda` Python package is preinstalled in the Docker image, or install it on a host that has the `h3cuda` binary (`H3CUDA_BIN`):

```bash
pip install git+https://github.com/HectorRguez/h3cuda
```

`H3Server` starts and manages its own server process, so run this via `docker run --entrypoint python3` (instead of alongside `serve`) or on a host with local paths:

```python
from pathlib import Path
from h3cuda import H3Server, ServerConfig

with H3Server(ServerConfig(
    models_dir=Path("/models"),
    cache_dir=Path("/cache"),
)) as server:
    result = server.render(
        prompt="Symmetrical close-up of a silver studio microphone with warm key light sweeping across the wire mesh",
        out=Path("/outputs/clip.mp4"),
        seconds=10.0,
        seed=42,
    )
```

### ComfyUI Nodes

Clone into the ComfyUI `custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/HectorRguez/h3cuda.git
```

This adds three nodes under MiniMax-H3 Blackwell for T2V, I2V, and Ref2VA (lip-sync). Point each node's `server_url` (default `http://127.0.0.1:8765`) at the running `h3cuda` server.
