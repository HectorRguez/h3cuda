# h3cuda

**The cheapest way to self-host 8-step MiniMax-H3 at near-full parity with H3 Turbo: a standalone, MIT-licensed C++/CUDA engine built for a single NVIDIA RTX PRO 6000 Blackwell GPU.**

Serving MiniMax-H3 with `vLLM-Omni` requires an expensive B200 GPU and over two minutes to boot, while consumer INT8 engines like `tela` use custom quantizations, trade away fine detail and lose reference framing on audio-driven portraits. Additionally, since `tela` is optimized for low memory usage, it does not reach the maximum throughput for a given GPU.

`h3cuda` removes PyTorch completely, runs official HuggingFace weights directly in native Blackwell FP8 with the full BF16 Video VAE, and delivers **near-full visual parity with `fal.ai`'s post-trained H3 Turbo at 6× lower cost**. 

Compared to `tela`, it runs 29% faster on the same RTX PRO 6000, avoids INT8 fine-detail artifacts, and holds exact reference portrait framing.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=27" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=27" />
    <img alt="10-second 768p MiniMax-H3 generation time comparing B200 vLLM-Omni, L40S tela, RTX PRO 6000 tela, and h3cuda on RTX PRO 6000." src="assets/gpu-benchmarks-light.svg?v=27" width="100%" />
  </picture>
</p>

<sub>10-second 768p audio-video generation time (warm render and cold boot + first render with mounted <code>/cache</code>) comparing B200 <code>vLLM-Omni</code>, L40S <code>tela</code>, RTX PRO 6000 <code>tela</code>, and RTX PRO 6000 <code>h3cuda</code>.</sub>

## Samples

Every comparison below runs the **default out-of-the-box setup** on identical prompts, seed `42`, and input references: **Hosted `fal.ai` H3 Turbo**, **RTX PRO 6000 `tela` (`v0.5.1`)**, and **RTX PRO 6000 `h3cuda`**.

### Text-to-Video: Kyoto Rainy Alley

![3-way comparison of rainy Kyoto alley across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/kyoto_10s_3way_preview.webp?v=4)

All three render this baseline scene cleanly at matched scale: `h3cuda` tracks hosted `fal.ai` H3 Turbo in wet cobblestone reflections, warm paper lanterns, and smooth dolly motion, while `tela` holds similar overall quality with slightly softer reflections.

### Image-to-Video: Orbital Transfer with tiny font

![3-way comparison of Hohmann orbital transfer fine text and motion across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/orbital_5s_3way_preview.webp?v=9)

Hosted `fal.ai` H3 Turbo and `h3cuda` keep the orbital diagram geometry and `"v = 6.84 km/s · e = 0.965"` readable through the final frame (`fal.ai` keeps `"VEHICLE"` slightly cleaner than `h3cuda`). `tela` shoots a thin cyan streak upward from the spacecraft and the trailing `"0.965"` drifts in the final second where the streak crosses it.

### Reference-to-Video: Watchmaker Bench (No Lip-Sync)

![3-way comparison of dynamic Ref2VA without driving audio across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/watchmaker_ref2va_5s_3way_preview.webp?v=2)

With only a single reference image and no driving audio (`mode="ref2va"`, `audio="generate"`), both `fal.ai` H3 Turbo and `h3cuda` place the watchmaker into a smooth push-in dolly shot while preserving his identity, brass spectacles, tweed vest, and bright antique workshop shelves from `<Picture 1>` (with `fal.ai` pushing closer onto the pocket watch gears). `tela` drops the workshop background into dark brown tones, softens facial identity, and produces a smeared orange reflection blob across the workbench.

### Reference-to-video with audio

![3-way comparison of studio pop-filter wire mesh lip-sync across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/popfilter_5s_3way_preview.webp?v=5)

Hosted `fal.ai` H3 Turbo and `h3cuda` both keep a clean single steel pop-filter ring with natural lip sync behind the woven mesh. `h3cuda` matches the input reference framing nearly 1:1 (headroom, acoustic booth, and microphone), `fal.ai` zooms in moderately to a tighter portrait crop, and `tela` zooms in aggressively and hallucinates a second inner pop-filter hoop across her face.

![3-way comparison of master horologist lip-sync across fal.ai H3 Turbo, RTX 6000 tela, and RTX 6000 h3cuda](assets/samples/craftsman_10s_3way_preview.webp?v=7)

All three keep skin pores, wrinkles, beard strands, and brass spectacles sharp. Hosted `fal.ai` H3 Turbo and `h3cuda` both preserve the exact centered medium close-up and antique workshop background of the input reference, while `tela` zooms tightly onto his face.

> **Built for talking avatars:** Driving a reference portrait with a locked audio track is the core workflow for AI avatars and dubbing. `h3cuda` locks the driving audio directly onto the output track so generated frames stay anchored right next to the reference portrait (preserving studio and workshop framing), whereas `tela` prepends reference-audio tokens between the portrait and video, weakening framing lock and causing tight zoom-ins.

## Cost Comparison

| Setup (`1344×768`, 10 s lip-sync clip, default) | 10 s Time | ¢/sec of video |
|---|---:|---:|
| **RTX PRO 6000 · `h3cuda`** | 68.7 s | **0.67¢** |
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

`h3cuda` is built from scratch specifically for a single **96 GB RTX PRO 6000 Blackwell**:

- **Zero Python or PyTorch:** Compiles into a single standalone MIT-licensed C++/CUDA binary that runs comfortably on a minimal `2 CPU / 4 GB RAM` host container.
- **Native Blackwell FP8 + BF16 Video VAE:** Merges official HuggingFace weights and Turbo LoRAs directly in FP32 into native Blackwell `E4M3` FP8, while keeping the full 36-layer Video VAE in BF16 so fine text, skin texture, and wire meshes stay sharp.
- **Full CUDA Graph replay at 10 s `768p`:** Captures and replays every evaluated denoising step with zero host launch gaps and strict byte-exact determinism, then converts frames to BT.601 YUV420p on GPU and pipes straight into FFmpeg (`68.7 s` warm, `82.5 s` cold boot-to-clip with persistent `/cache`, `11.8 s` cold boot / `4.8 s` warm restart).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=15" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=15" />
    <img alt="Five-stage pipeline diagram showing inputs, Qwen3-VL text encoding, 33B FP8 video-audio generation, 36-layer video VAE and 32 kHz audio decoding, and streaming MP4 output on a single RTX PRO 6000." src="assets/architecture-light.svg?v=15" width="100%" />
  </picture>
</p>

<sub>End-to-end pipeline on a single RTX PRO 6000 with zero PyTorch: one standalone C++/CUDA binary runs every stage on GPU and streams finished frames straight to FFmpeg.</sub>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=22" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=22" />
    <img alt="Stage-by-stage latency breakdown comparing B200 vLLM-Omni, tela, and h3cuda for a 10-second lip-sync clip." src="assets/flamegraph-compare-light.svg?v=22" width="100%" />
  </picture>
</p>

<sub>Where the time goes for a 10-second 768p lip-sync clip across B200 <code>vLLM-Omni</code>, RTX PRO 6000 <code>tela</code>, and RTX PRO 6000 <code>h3cuda</code>.</sub>

### 2. Fit the Entire Dual-Model Stack Inside 96 GB

Holding the 32B text encoder, VAEs, and both 33B video models (T2V/I2V and Ref2VA/Lip-Sync) in naive FP8 takes `109 GB`, overflowing a `96 GB` RTX PRO 6000.

`h3cuda` solves this directly from the **official unmodified HuggingFace MiniMax-H3 weights + official Turbo LoRAs**—folding LoRAs in FP32 and keeping the DiTs/Qwen3-VL in native FP8 and the 36-layer Video VAE in BF16 (rather than relying on third-party INT8 or 4-bit community checkpoints):

- **One-time AdaLN precomputation (`-12.8 GB` per 33B DiT):** Inside every one of the 50 transformer blocks sits an `AdaLN` conditioning projection whose only input is the denoising step number. During one-time `prepare-weights`, `h3cuda` evaluates those projections in FP32 at the fixed 8-step knots, saves the exact outputs into a `~0.3 GB` lookup table (`0.0` algebraic error; pass `precompute_adaln=false` to retain full dynamic weights for arbitrary schedules), and drops `12.8 GB` of weights per model—shrinking each official FP8 DiT from `34 GB` to `19.7 GB` in VRAM. *(This achieves the same `~12.8 GB`/model reduction as the low-rank AdaLN curves baked into community checkpoints, using a zero-dependency exact lookup for fixed 8-step serving.)*
- **Zero-copy buffer discipline (`77.5 GB` peak with both 33B models resident):** Pairing that reduction with host-streamed `embed_tokens` (`Qwen3-VL` takes `23.8 GB` in VRAM), a compact `uint16_t` sparse routing mask, and scratch-slab aliasing fits **`Qwen3-VL` (`23.8 GB`) + `T2V/I2V` (`19.7 GB`) + `Ref2VA/Lip-Sync` (`19.7 GB`) + full 36L BF16 Video VAE, Audio VAE & live 10 s workspace (`14.3 GB`) = `77.5 GB` peak** on a single card with **`17.6 GB` free**. That means zero PCIe weight streaming, `< 1 ms` (`0.02 ms`) task switching between T2V/I2V and Ref2VA, `11.8 s` cold boot (`4.8 s` warm restart), and a `2 CPU / 4 GB RAM` host footprint.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/memory-layout-dark.svg?v=10" />
    <source media="(prefers-color-scheme: light)" srcset="assets/memory-layout-light.svg?v=10" />
    <img alt="GPU memory layout comparing official vLLM-Omni, tela default INT8, naive FP8 without AdaLN precomputation, and h3cuda fitting both official FP8 models plus Qwen3-VL, BF16 VAEs, and live workspace in 77.5 GB peak VRAM." src="assets/memory-layout-light.svg?v=10" width="100%" />
  </picture>
</p>

<sub>How the full dual-model official FP8 + BF16 stack fits inside one 96 GB GPU: one-time AdaLN precomputation and buffer aliasing bring live 10 s dual-model peak VRAM down to 77.5 GB (17.6 GB free, &lt;1 ms partition hot-swap).</sub>

### 3. Cut Denoising Time Without Blurring Fine Detail

In an 8-step diffusion model, not every step needs the same amount of work:

- **Steps 0 and 1 stay 100% dense:** Full attention across every token locks down global composition, small text, and motion paths before any shortcut turns on.
- **Step 2 builds one sparse routing map:** From Step 2 onward, only the top 20% most relevant token blocks attend to each other. That block map is computed once and reused from GPU memory across Steps 4, 6, and 7.
- **Steps 3 and 5 reuse the previous step's velocity (never two skips in a row):** Instead of running the 33B model again on Steps 3 and 5, `h3cuda` integrates forward along Step 2's and Step 4's rectified-flow velocity (`0 ms` DiT, equivalent to merging those Euler intervals), while keeping every evaluated step—including both high-leverage final steps (Steps 6 and 7)—a **full 50-layer live pass**.
- **The 36-layer Video VAE stays intact:** We never prune or aggressively quantize the video decoder, which keeps subtle skin pores, eyelashes, and thin typography crisp instead of waxy.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/schedule-timeline-dark.svg?v=6" />
    <source media="(prefers-color-scheme: light)" srcset="assets/schedule-timeline-light.svg?v=6" />
    <img alt="Simplified 8-step denoising timeline showing dense warmup on steps 0-1, reusable 20% sparse block map computed once on step 2, velocity-reuse skips on steps 3 and 5, and full live passes on steps 4, 6, and 7." src="assets/schedule-timeline-light.svg?v=6" width="100%" />
  </picture>
</p>

<sub>How the simplified 8-step schedule cuts denoising time without losing sharpness: only 6 steps run the 33B model (never two skips in a row), early layout stays 100% dense, every evaluated step runs all 50 layers live, and the full 36-layer Video VAE stays untouched.</sub>

Want the uncached 8-of-8 pass instead? Pass `--step-skips 0`.

<details>
<summary>Under the hood: Blackwell kernels &amp; validation numbers</summary>

- **Native Blackwell FP8 (`sm_120a`) kernels:** Custom 3-stage 2D TMA (`CUtensorMap` + `mbarrier`) FP8 FlashAttention for both dense and 20% Spark block-sparse passes (zero-atomic radix top-k, compact `uint16_t` mask reuse), fused TMA FP8 DualSwiGLU, fused FP8 GEMM + AdaLN residual epilogue, and L2-hot split QKV with dead-slab aliasing.
- **Fast boot, conditioning &amp; decoding:** Multi-threaded `O_DIRECT`/cached `pread` pinned-DMA single-slab weight loading, disk-persisted `cuBLASLt` autotune cache, Tensor Core BF16 Qwen3-VL ViT + 50-layer vision-prefix KV cache (`6.5×` faster re-prompting on the same reference image) + host-streamed `embed_tokens`, batched `D=64` TMA BF16-residual Video VAE (`6.6 s` for 10 s 768p) with GPU BT.601 YUV420p output and overlapped Audio VAE decode, and byte-exact CUDA Graph determinism (`PSNR = ∞`, `SSIM = 1.0000` across repeated runs).
- **Validation fidelity:** Across all five `1344×768` 24 fps README scenes, the default 6/8 velocity-reuse schedule measures **`28.9–37.1 dB PSNR` / `0.872–0.985 SSIM`** against the uncached `8/8` pass (`78.0 s` T2V / `81.6 s` lip-sync).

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
