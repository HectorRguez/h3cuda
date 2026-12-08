# h3cuda

**The cleanest way to self-host 8-step MiniMax-H3 at full visual parity with H3 Turbo: a standalone, MIT-licensed C++/CUDA engine built for a single NVIDIA RTX PRO 6000 Blackwell GPU.**

Serving MiniMax-H3 with `vLLM-Omni` requires an expensive B200 GPU, takes over two minutes to boot, and quantizes attention to FP8—softening tiny text. Consumer INT8 engines like `tela` rely on community INT8 weights, offload the text encoder to host RAM, and lose reference framing on audio-driven portraits.

`h3cuda` removes PyTorch completely, runs official HuggingFace weights directly with **zero-quantization BF16 DiT attention**, a **100% native BF16 36-layer Video VAE**, and native Blackwell FP8 DiT/text weights, delivering **full visual parity with `fal.ai`'s post-trained H3 Turbo at 4.2× lower cost**.

Compared to `tela` on the same RTX PRO 6000, it runs faster on 5 s I2V (`37.3 s` vs `41.1 s`) and 10 s T2V (`91.5 s` vs `96.1 s`), boots in `9.1 s` with both 33B models resident simultaneously (`< 1 ms` partition swap, `2 CPU / 4 GB RAM` host), eliminates fine-text artifacts, and holds exact reference portrait framing.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=28" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=28" />
    <img alt="10-second 768p MiniMax-H3 generation time comparing B200 vLLM-Omni, L40S tela, RTX PRO 6000 tela, and h3cuda on RTX PRO 6000." src="assets/gpu-benchmarks-light.svg?v=28" width="100%" />
  </picture>
</p>

<sub>10-second 768p lip-sync generation time (warm render and cold boot + first render with mounted <code>/cache</code>) comparing B200 <code>vLLM-Omni</code>, L40S <code>tela</code>, RTX PRO 6000 <code>tela</code>, and RTX PRO 6000 <code>h3cuda</code> (10 s T2V warm: <code>91.5 s</code>; 5 s I2V warm: <code>37.3 s</code> vs <code>41.1 s</code> on <code>tela</code>).</sub>

## Samples

Every comparison below runs the **default out-of-the-box setup** on identical prompts, seed `42`, and input references: **Hosted `fal.ai` H3 Turbo**, **RTX PRO 6000 `tela` (`v0.5.1`)**, and **RTX PRO 6000 `h3cuda`**.

### Text-to-Video: Kyoto Rainy Alley

![3-way comparison of rainy Kyoto alley across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/kyoto_10s_3way_preview.webp?v=5)

All three render this baseline scene cleanly at matched scale: `h3cuda` tracks hosted `fal.ai` H3 Turbo in wet cobblestone reflections, crisp lantern calligraphy, and smooth dolly motion, while `tela` holds similar overall quality with slightly softer reflections.

### Image-to-Video: Orbital Transfer with tiny font

![3-way comparison of Hohmann orbital transfer fine text and motion across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/orbital_5s_3way_preview.webp?v=10)

With zero-quantization BF16 DiT attention, pinned conditioning blocks, and a 100% native BF16 36-layer Video VAE, `h3cuda` keeps every hairline formula and label—`"TRANSFER VEHICLE"`, `"v = 6.84 km/s · e = 0.965"`, and `"TOTAL dV = 3.94 km/s"`—razor-sharp through the final frame (`30.56 dB` / `18.73 dB` edge PSNR, beating both `fal.ai` and `tela` while running `3.8 s` faster than `tela`). `tela` shoots a thin cyan streak upward from the spacecraft that corrupts `"0.965"` in the final second.

### Reference-to-Video: Watchmaker Bench (No Lip-Sync)

![3-way comparison of dynamic Ref2VA without driving audio across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/watchmaker_ref2va_5s_3way_preview.webp?v=3)

With only a single reference image and no driving audio (`mode="ref2va"`, `audio="generate"`), both `fal.ai` H3 Turbo and `h3cuda` place the watchmaker into a smooth push-in dolly shot while preserving his identity, brass spectacles, tweed vest, and bright antique workshop shelves from `<Picture 1>` (with `fal.ai` pushing closer onto the pocket watch gears). `tela` drops the workshop background into dark brown tones, softens facial identity, and produces a smeared orange reflection blob across the workbench.

### Reference-to-video with audio

![3-way comparison of studio pop-filter wire mesh lip-sync across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/popfilter_5s_3way_preview.webp?v=6)

Hosted `fal.ai` H3 Turbo and `h3cuda` both keep a clean single steel pop-filter ring with natural lip sync behind the woven mesh. `h3cuda` matches the input reference framing nearly 1:1 (headroom, acoustic booth, and microphone), `fal.ai` zooms in moderately to a tighter portrait crop, and `tela` zooms in aggressively and hallucinates a second inner pop-filter hoop across her face.

![3-way comparison of master horologist lip-sync across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/craftsman_10s_3way_preview.webp?v=8)

All three keep skin pores, wrinkles, beard strands, and brass spectacles sharp. Hosted `fal.ai` H3 Turbo and `h3cuda` both preserve the exact centered medium close-up and antique workshop background of the input reference, while `tela` zooms tightly onto his face.

> **Built for talking avatars:** Driving a reference portrait with a locked audio track is the core workflow for AI avatars and dubbing. `h3cuda` locks the driving audio directly onto the output track so generated frames stay anchored right next to the reference portrait (preserving studio and workshop framing), whereas `tela` prepends reference-audio tokens between the portrait and video, weakening framing lock and causing tight zoom-ins.

## Cost Comparison

| Setup (`1344×768`, 10 s lip-sync clip, default) | 10 s Time | ¢/sec of video |
|---|---:|---:|
| **RTX PRO 6000 · `h3cuda` (BF16 Attn + BF16 VAE)** | 97.2 s | **0.95¢** |
| RTX PRO 6000 · `tela` | 96.1 s | 0.97¢ |
| L40S · `tela` | 174.8 s | 1.08¢ |
| B200 · `vLLM-Omni` | 68.8 s | 1.60¢ |
| Hosted MiniMax H3 Turbo (`fal.ai`) | — | 4.00¢ |

<sub>Measured out of the box with default settings and the full 36-layer Video VAE (latest <code>tela v0.5.1</code>), priced at on-demand Modal rates ($3.52/hr RTX PRO 6000 with <code>2 CPU / 4 GB RAM</code> for <code>h3cuda</code>, $3.64/hr RTX PRO 6000 with host RAM for <code>tela</code>, $2.23/hr L40S, $8.38/hr B200) vs the cheapest published 768p hosted API baseline (H3 Turbo on <code>fal.ai</code>). On 10 s T2V (<code>91.5 s</code>), <code>h3cuda</code> drops to <code>0.89¢/sec</code>.</sub>


## How It Works

MiniMax-H3 is a large joint video-and-audio model: it pairs a 32B text/vision encoder (`Qwen3-VL`) with two separate 33B video diffusion models (one for Text/Image-to-Video and one for Reference Lip-Sync) plus a 36-layer video decoder and an audio decoder.

`h3cuda` makes this entire system fast, sharp, and affordable on a single 96 GB GPU through three straightforward ideas.

### 1. Drop PyTorch and Drive Blackwell Directly

Serving MiniMax-H3 through `vLLM-Omni` wraps every stage in PyTorch and Python orchestration, taking over two minutes just to boot and requiring an expensive B200 GPU.

`h3cuda` is built from scratch specifically for a single **96 GB RTX PRO 6000 Blackwell**:

- **Zero Python or PyTorch:** Compiles into a single standalone MIT-licensed C++/CUDA binary that runs comfortably on a minimal `2 CPU / 4 GB RAM` host container.
- **No unnecessary quantization (BF16 Attention + 100% BF16 Video VAE):** We only quantize the huge 33B DiT and 32B Qwen3-VL linear weights (merging official HuggingFace weights and Turbo LoRAs in FP32 into native Blackwell `E4M3` FP8). All **50 layers of DiT attention** run in custom zero-spill `sm_120a` **BF16 FlashAttention-2** (`~408 TFLOPS` sustained, avoiding FP8 `E4M3` 3-bit mantissa distortion on small text), and the entire **36-layer Video VAE** (every linear weight, residual, `D=64` FlashAttention-2 layer, and deterministic `mode()` image encoder) runs in **100% native BF16/FP32**.
- **Full CUDA Graph replay at 10 s `768p`:** Captures and replays every evaluated denoising step and Video VAE tile batch with zero host launch gaps and strict byte-exact determinism, then converts frames to BT.601 YUV420p on GPU and pipes straight into FFmpeg (`97.2 s` warm 10 s lip-sync / `91.5 s` warm 10 s T2V / `37.3 s` warm 5 s I2V, `107.1 s` cold boot-to-clip with persistent `/cache`, `9.1 s` cold boot / `5.8 s` warm restart).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=16" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=16" />
    <img alt="Five-stage pipeline diagram showing inputs, Qwen3-VL text encoding, 33B FP8 weights with BF16 attention video-audio generation, 100% BF16 36-layer video VAE and FP32 32 kHz audio decoding, and streaming MP4 output on a single RTX PRO 6000." src="assets/architecture-light.svg?v=16" width="100%" />
  </picture>
</p>

<sub>End-to-end pipeline on a single RTX PRO 6000 with zero PyTorch: one standalone C++/CUDA binary runs every stage on GPU and streams finished frames straight to FFmpeg.</sub>

### 2. Fit the Entire Dual-Model Stack Inside 96 GB

Holding the 32B text encoder, VAEs, and both 33B video models (T2V/I2V and Ref2VA/Lip-Sync) in naive FP8 takes `109 GB`, overflowing a `96 GB` RTX PRO 6000.

`h3cuda` solves this directly from the **official unmodified HuggingFace MiniMax-H3 weights + official Turbo LoRAs**—folding LoRAs in FP32, keeping DiT/Qwen3-VL linear weights in native FP8, and keeping DiT attention and the full 36-layer Video VAE in native BF16 (rather than relying on third-party INT8 or 4-bit community checkpoints):

- **One-time AdaLN precomputation (`-12.8 GB` per 33B DiT):** Inside every one of the 50 transformer blocks sits an `AdaLN` conditioning projection whose only input is the denoising step number. During one-time `prepare-weights`, `h3cuda` evaluates those projections in FP32 at the fixed 8-step knots, saves the exact outputs into a `~0.3 GB` lookup table (`0.0` algebraic error; pass `precompute_adaln=false` to retain full dynamic weights for arbitrary schedules), and drops `12.8 GB` of weights per model—shrinking each official FP8 DiT from `34 GB` to `19.7 GB` in VRAM. *(This achieves the same `~12.8 GB`/model reduction as the low-rank AdaLN curves baked into community checkpoints, using a zero-dependency exact lookup for fixed 8-step serving.)*
- **Zero-copy buffer discipline (`79.9 GB` peak with both 33B models resident):** Pairing that reduction with host-streamed `embed_tokens` (`Qwen3-VL` takes `23.8 GB` in VRAM), fresh per-step routing (no `1.5 GB` persistent mask cache), and dead-slab aliasing fits **`Qwen3-VL` (`23.8 GB`) + `T2V/I2V` (`19.7 GB`) + `Ref2VA/Lip-Sync` (`19.7 GB`) + 100% BF16 36L Video VAE (`4.5 GB`), FP32 Audio VAE & live 10 s BF16 attention workspace (`12.2 GB`) = `79.9 GB` peak** on a single card with **`15.1 GB` free**. That means zero PCIe weight streaming, `< 1 ms` (`0.014 ms`) task switching between T2V/I2V and Ref2VA, `9.1 s` cold boot (`5.8 s` warm restart), and a `2 CPU / 4 GB RAM` host footprint.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/memory-layout-dark.svg?v=11" />
    <source media="(prefers-color-scheme: light)" srcset="assets/memory-layout-light.svg?v=11" />
    <img alt="GPU memory layout comparing official vLLM-Omni, tela default INT8, naive FP8 without AdaLN precomputation, and h3cuda fitting both official FP8 DiTs plus Qwen3-VL, 100% BF16 36L Video VAE, Audio VAE, and live 10 s workspace in 79.9 GB peak VRAM." src="assets/memory-layout-light.svg?v=11" width="100%" />
  </picture>
</p>

<sub>How the full dual-model FP8 + BF16 stack fits inside one 96 GB GPU: one-time AdaLN precomputation and buffer aliasing bring live 10 s dual-model peak VRAM down to 79.9 GB (15.1 GB free, &lt;1 ms partition hot-swap).</sub>

### 3. Cut Denoising Time Without Blurring Fine Detail

Because fitting both 33B models into 96 GB still leaves `15.1 GB` of free VRAM, `h3cuda` avoids every quantization shortcut that degrades fine details—keeping all 50 layers of DiT attention and the full 36-layer Video VAE in native BF16—and instead earns its speedup from two targeted schedule choices grounded in MiniMax-H3's `shift = 6` rectified-flow curve (`σ = 1.000 → 0.977 → 0.947 → 0.909 → 0.857 → 0.783 → 0.667 → 0.462 → 0.000`):

- **Step 0 stays 100% dense BF16:** Full attention across every token locks down global composition, small text, and motion paths.
- **Steps 1, 2, 4, 6, and 7 run fresh 25% BF16 Spark with pinned conditioning:** Every sparse step computes a fresh per-step block routing map (zero stale masks, zero persistent mask VRAM), **unconditionally pins every prefix conditioning block (`text + visual refs + audio`, `0..video_start`)**, and attends to the top `25%` of video blocks in full BF16 precision—matching 100% dense 8/8 BF16 attention to `0.02 dB` on fine text at `2.1×` the speed.
- **Why we skip Steps 3 and 5 instead of later steps:** Under `shift = 6`, denoising travel is heavily back-loaded—Steps 6 (`Δσ = 20.5%`) and 7 (`Δσ = 46.2%`) together carry **`66.7%` of total `Δσ`**, where sharp textures, typography, and motion endpoints are resolved. Reusing Step 2's and Step 4's rectified-flow velocities on earlier interior Steps 3 (`Δσ = 5.2%`) and 5 (`Δσ = 11.6%`) skips only **`16.8%` of total `Δσ`** with never two skips in a row, while keeping both final high-leverage steps 100% live in BF16. By contrast, `tela`'s opt-in `{4, 6}` skip schedule skips `28.0%` of `Δσ` including the `20.5%` penultimate Step 6.
- **The 36-layer Video VAE stays 100% native BF16:** Every linear projection, residual, and `D=64` FlashAttention-2 layer runs without FP8 quantization, keeping subtle skin pores, eyelashes, and thin monospace typography razor-sharp instead of waxy.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/schedule-timeline-dark.svg?v=8" />
    <source media="(prefers-color-scheme: light)" srcset="assets/schedule-timeline-light.svg?v=8" />
    <img alt="8-step BF16 denoising timeline showing dense BF16 step 0, fresh pinned-prefix 25% BF16 Spark on steps 1, 2, 4, 6, and 7, and velocity-reuse skips on steps 3 and 5 before decoding through the 100% BF16 Video VAE." src="assets/schedule-timeline-light.svg?v=8" width="100%" />
  </picture>
</p>

<sub>Default 6/8 BF16 denoising schedule: dense BF16 on Step 0, fresh pinned-prefix 25% BF16 Spark on Steps 1, 2, 4, 6, and 7, velocity-reuse skips on earlier low-Δσ Steps 3 &amp; 5, and full 100% BF16 36-layer Video VAE decoding.</sub>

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
