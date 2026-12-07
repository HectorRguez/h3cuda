# h3cuda

**The cheapest way to self-host 8-step MiniMax-H3 at near-full parity with H3 Turbo: a standalone, MIT-licensed C++/CUDA engine built for a single NVIDIA RTX PRO 6000 Blackwell GPU.**

Serving MiniMax-H3 with `vLLM-Omni` requires an expensive B200 GPU and over two minutes to boot, while consumer INT8 engines like `tela` use custom quantizations, trade away fine detail and lose reference framing on audio-driven portraits. Additionally, since `tela` is optimized for low memory usage, it does not reach the maximum throughput for a given GPU.

`h3cuda` removes PyTorch completely, runs official HuggingFace weights directly in native Blackwell FP8 with the full BF16 Video VAE, and delivers **near-full visual parity with `fal.ai`'s post-trained H3 Turbo at 6× lower cost**. 

Compared to `tela`, it runs 30% faster on the same RTX PRO 6000, avoids INT8 fine-detail artifacts, and holds exact reference portrait framing.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=26" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=26" />
    <img alt="10-second 768p MiniMax-H3 generation time comparing B200 vLLM-Omni, L40S tela, RTX PRO 6000 tela, and h3cuda on RTX PRO 6000." src="assets/gpu-benchmarks-light.svg?v=26" width="100%" />
  </picture>
</p>

<sub>10-second 768p audio-video generation time (warm render and boot + render) comparing B200 <code>vLLM-Omni</code>, L40S <code>tela</code>, RTX PRO 6000 <code>tela</code>, and RTX PRO 6000 <code>h3cuda</code>.</sub>

## Samples

Every comparison below runs the **default out-of-the-box setup** on identical prompts, seed `42`, and input references: **Hosted `fal.ai` H3 Turbo**, **RTX PRO 6000 `tela` (`v0.5.1`)**, and **RTX PRO 6000 `h3cuda`**.

### Text-to-Video: Kyoto Rainy Alley

![3-way comparison of rainy Kyoto alley across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/kyoto_10s_3way_preview.webp?v=3)

All three render this baseline scene cleanly at matched scale: `h3cuda` tracks hosted `fal.ai` H3 Turbo in wet cobblestone reflections, warm paper lanterns, and smooth dolly motion, while `tela` holds similar overall quality with slightly softer reflections.

### Image-to-Video: Orbital Transfer with tiny font

![3-way comparison of Hohmann orbital transfer fine text and motion across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/orbital_5s_3way_preview.webp?v=8)

Hosted `fal.ai` H3 Turbo and `h3cuda` keep the orbital diagram geometry and `"v = 6.84 km/s · e = 0.965"` readable through the final frame (`fal.ai` keeps `"VEHICLE"` slightly cleaner than `h3cuda`). `tela` shoots a thin cyan streak upward from the spacecraft and the trailing `"0.965"` drifts in the final second where the streak crosses it.

### Reference-to-Video: Watchmaker Bench (No Lip-Sync)

![3-way comparison of dynamic Ref2VA without driving audio across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/watchmaker_ref2va_5s_3way_preview.webp?v=1)

With only a single reference image and no driving audio (`mode="ref2va"`, `audio="generate"`), both `fal.ai` H3 Turbo and `h3cuda` place the watchmaker into a smooth push-in dolly shot while preserving his identity, brass spectacles, tweed vest, and bright antique workshop shelves from `<Picture 1>` (with `fal.ai` pushing closer onto the pocket watch gears). `tela` drops the workshop background into dark brown tones, softens facial identity, and produces a smeared orange reflection blob across the workbench.

### Reference-to-video with audio

![3-way comparison of studio pop-filter wire mesh lip-sync across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/popfilter_5s_3way_preview.webp?v=4)

Hosted `fal.ai` H3 Turbo and `h3cuda` both keep a clean single steel pop-filter ring with natural lip sync behind the woven mesh. `h3cuda` matches the input reference framing nearly 1:1 (headroom, acoustic booth, and microphone), `fal.ai` zooms in moderately to a tighter portrait crop, and `tela` zooms in aggressively and hallucinates a second inner pop-filter hoop across her face.

![3-way comparison of master horologist lip-sync across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/craftsman_10s_3way_preview.webp?v=6)

All three keep skin pores, wrinkles, beard strands, and brass spectacles sharp. Hosted `fal.ai` H3 Turbo and `h3cuda` both preserve the exact centered medium close-up and antique workshop background of the input reference, while `tela` zooms tightly onto his face.

> **Built for talking avatars:** Driving a reference portrait with a locked audio track is the core workflow for AI avatars and dubbing. `h3cuda` locks the driving audio directly onto the output track so generated frames stay anchored right next to the reference portrait (preserving studio and workshop framing), whereas `tela` prepends reference-audio tokens between the portrait and video, weakening framing lock and causing tight zoom-ins.

## Cost Comparison

| Setup (`1344×768`, 10 s lip-sync clip, default) | 10 s Time | ¢/sec of video |
|---|---:|---:|
| **RTX PRO 6000 · `h3cuda`** | 67.4 s | **0.66¢** |
| RTX PRO 6000 · `tela` | 96.1 s | 0.97¢ |
| L40S · `tela` | 174.8 s | 1.08¢ |
| B200 · `vLLM-Omni` | 68.8 s | 1.60¢ |
| Hosted MiniMax H3 Turbo (`fal.ai`) | — | 4.00¢ |

<sub>Measured out of the box with default settings and the full 36-layer Video VAE (latest <code>tela v0.5.1</code>), priced at on-demand Modal rates ($3.52/hr RTX PRO 6000 for <code>h3cuda</code>, $3.64/hr RTX PRO 6000 for <code>tela</code>, $2.23/hr L40S, $8.38/hr B200) vs the cheapest published 768p hosted API baseline (H3 Turbo on <code>fal.ai</code>).</sub>


## How It Works

MiniMax-H3 is a large joint video-and-audio model: it pairs a 32B text/vision encoder (`Qwen3-VL`) with two separate 33B video diffusion models (one for Text/Image-to-Video and one for Reference Lip-Sync) plus a 36-layer video decoder and an audio decoder.

`h3cuda` makes this entire system fast and affordable on a single 96 GB GPU through three straightforward ideas.

### 1. Drop PyTorch and Drive Blackwell Directly

Serving MiniMax-H3 through `vLLM-Omni` wraps every stage in PyTorch and Python orchestration, taking over two minutes just to boot and requiring an expensive B200 GPU.

`tela` (`v0.5.1`, BSL-1.1) also removes PyTorch into a standalone C++/CUDA engine built primarily for 6–24 GB consumer GPUs. Even with its latest seam-free feathered INT8 Video VAE and kernel updates, its default 8-step setup leans on **INT8 (`convrot`) quantization** across the text encoder, 33B video model, and Video VAE, folds BF16 LoRAs back into INT8, and automatically **turns off CUDA Graphs at 10-second `768p` token counts** (`cuda_graph=OFF`), leaving throughput on the table on a 96 GB RTX PRO 6000 (`96.1 s` warm).

`h3cuda` is built from scratch specifically for a single **96 GB RTX PRO 6000 Blackwell**:

- **Zero Python or PyTorch:** Compiles into a single `~8 MB` MIT-licensed C++/CUDA binary that runs comfortably on a minimal `2 CPU / 4 GB RAM` host container.
- **Native Blackwell FP8 + BF16 Video VAE:** Merges official HuggingFace weights and Turbo LoRAs directly in FP32 into native Blackwell `E4M3` FP8, while keeping the full 36-layer Video VAE in BF16 so fine text, skin texture, and wire meshes stay sharp.
- **Full CUDA Graph replay at 10 s `768p`:** Captures and replays every evaluated denoising step with zero host launch gaps, then streams finished frames straight into FFmpeg (`67.4 s` warm, `98.0 s` cold start-to-clip).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=15" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=15" />
    <img alt="Five-stage pipeline diagram showing inputs, Qwen3-VL text encoding, 33B FP8 video-audio generation, 36-layer video VAE and 32 kHz audio decoding, and streaming MP4 output on a single RTX PRO 6000." src="assets/architecture-light.svg?v=15" width="100%" />
  </picture>
</p>

<sub>End-to-end pipeline on a single RTX PRO 6000 with zero PyTorch: one standalone 8 MB C++/CUDA binary runs every stage on GPU and streams finished frames straight to FFmpeg.</sub>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=21" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=21" />
    <img alt="Stage-by-stage latency breakdown comparing B200 vLLM-Omni, tela, and h3cuda for a 10-second lip-sync clip." src="assets/flamegraph-compare-light.svg?v=21" width="100%" />
  </picture>
</p>

<sub>Where the time goes for a 10-second 768p lip-sync clip across B200 <code>vLLM-Omni</code>, RTX PRO 6000 <code>tela</code>, and RTX PRO 6000 <code>h3cuda</code>.</sub>

### 2. Fit as much as possible on the 96 GB

Holding the 32B text encoder, VAEs, and both 33B video models (T2V/I2V and Lip-Sync) in standard FP8 takes `109 GB`, overflowing a `96 GB` RTX PRO 6000.

The reason each 33B model is so large (`34 GB` in FP8) comes down to one surprising architectural quirk: inside every one of its 50 transformer blocks sits a huge conditioning matrix (`AdaLN`) whose **only input is the current denoising step number** (Step 0, Step 1, ..., Step 7). Those matrices never look at your prompt, your reference image, your audio, or your video pixels, yet across 50 blocks they take up **12.8 GB** (nearly 40% of the entire model).

Because an 8-step turbo model always runs the **exact same 8 step numbers** on every clip, those 12.8 GB of weights always output the **exact same numbers** every single time. During one-time weight setup (`h3cuda prepare-weights`), `h3cuda` evaluates those matrices once in full FP32 precision, saves their outputs in a tiny **~0.3 GB lookup table**, and drops the 12.8 GB of weights completely. At inference time, each step simply reads its precomputed row from the table: **zero mathematical approximation, zero quality loss**, shrinking each official FP8 model from `34 GB` to `21.2 GB`.

**Why this beats `tela`'s memory layout on a 96 GB server:**
- **`tela` relies on third-party quantized checkpoints and a single-model consumer layout:** Instead of loading official HuggingFace weights, `tela` depends on pre-pruned community checkpoints that approximate the timestep network with a **rank-8 low-rank curve** and quantize the DiT, Qwen3-VL, and Video VAE to **INT8** (or 4-bit weights). Because `tela` targets 6–24 GB cards, its server only keeps **one 33B video model (`~23.5 GB`)** resident in VRAM, streams the text encoder (`25.6 GB` INT8, or `14.7 GB` 4-bit) over PCIe from host RAM (requiring `> 40 GB` of system RAM to keep INT8 codecs warm), and reloads checkpoints when switching between T2V/I2V and Lip-Sync.
- **`h3cuda` keeps the entire official FP8 stack permanently in 96 GB VRAM:** By shrinking both official FP8 models to `21.2 GB` losslessly, `h3cuda` fits **Qwen3-VL (`32 GB`) + T2V/I2V (`21.2 GB`) + Lip-Sync (`21.2 GB`) + full BF16 VAEs (`12 GB`) = `86.4 GB`** simultaneously on one card with `9.6 GB` free. That gives you zero approximation, zero PCIe weight streaming, **`< 1 ms` task switching**, `~19 s` cold boot, and only `4 GB` of host RAM.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/memory-layout-dark.svg?v=7" />
    <source media="(prefers-color-scheme: light)" srcset="assets/memory-layout-light.svg?v=7" />
    <img alt="GPU memory layout comparing official vLLM-Omni, standard FP8, tela default INT8, and h3cuda with precomputed lookup tables fitting both official FP8 models inside 96 GB VRAM." src="assets/memory-layout-light.svg?v=7" width="100%" />
  </picture>
</p>

<sub>How both 33B video models fit inside a single 96 GB GPU: precomputing the fixed 8-step lookup table shrinks each official FP8 model from 34 GB to 21.2 GB with zero approximation.</sub>

### 3. Cut Denoising Time Without Blurring Fine Detail

In an 8-step diffusion model, not every step needs the same amount of work:

- **Steps 0 and 1 stay 100% dense:** Full attention across every token locks down global composition, small text, and motion paths before any shortcut turns on.
- **Step 2 builds one sparse routing map:** From Step 2 onward, only the top 20% most relevant token blocks attend to each other. That block map is computed once and reused from GPU memory (`334 MB`).
- **Steps 3 and 5 are skipped (never two in a row):** Instead of running the 33B model again, `h3cuda` extrapolates the next velocity state directly from previous steps.
- **Step 6 reuses middle-layer attention from Step 4:** The deep middle layers (`10–44`) change slowly late in denoising, so Step 4 saves their attention outputs in spare VRAM (FP8) and Step 6 reuses them while keeping outer layers, MLPs, and the final Step 7 polish completely live.
- **The 36-layer Video VAE stays intact:** We never prune or aggressively quantize the video decoder, which keeps subtle skin pores, eyelashes, and thin typography crisp instead of waxy.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/schedule-timeline-dark.svg?v=4" />
    <source media="(prefers-color-scheme: light)" srcset="assets/schedule-timeline-light.svg?v=4" />
    <img alt="8-step denoising timeline showing dense warmup on steps 0-1, reusable 20% sparse map from step 2, skipped steps 3 and 5, middle-layer attention reuse from step 4 to step 6, and final live polish on step 7." src="assets/schedule-timeline-light.svg?v=4" width="100%" />
  </picture>
</p>

<sub>How the 8-step schedule cuts denoising time without losing sharpness: only 6 steps run the 33B model (never two skips in a row), early layout stays 100% dense, and the full 36-layer Video VAE stays untouched.</sub>

Want the uncached 8-of-8 pass instead? Pass `--step-skips 0 --attn-cache-skips 0`.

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

This adds three nodes under **MiniMax-H3 Blackwell** (**T2V**, **I2V / FL2VA**, and **Ref2VA / Lip-Sync**). Point each node's `server_url` (default `http://127.0.0.1:8765`) at your running `h3cuda` server.
