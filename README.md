# minimax-h3-blackwell

Serving MiniMax-H3 on `vLLM-Omni` requires an NVIDIA B200 (`150 GiB` VRAM, `20+ GB` PyTorch image, `$8.38/hr`) and takes **155 s** to cold-boot — designed to stay warm 24/7, not to scale to zero. Bare-metal C++20/CUDA inference via [sfumato-ai/tela](https://github.com/sfumato-ai/tela) eliminates the Python ML stack and boots in seconds on `4 GiB` of host RAM, **but out of the box on RTX PRO 6000 Blackwell it is slower than B200** (`88.0 s` Spark / `145.1 s` Dense per 10 s clip, plus `+10 s` of Job-1 PTX JIT).

`minimax-h3-blackwell` optimizes the engine specifically for the **RTX Blackwell (`sm_120`)** GPU generation (RTX PRO 6000, RTX 5090, RTX PRO 5000/4500, RTX 5080) across **every MiniMax-H3 task** — Text-to-Video (`T2V`), Image/First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video lip-sync (`Ref2VA`) — beating B200 `vLLM-Omni` on both warm and cold throughput while keeping all of bare-metal C++'s memory and cold-start advantages.

We ship one stripped C++20/CUDA binary (`120a-real`, zero PTX) in a **~1.1 GB** PyTorch-less runtime image. On an NVIDIA RTX PRO 6000 Blackwell (`$3.52/hr` all-in on Modal with `2 CPU / 4 GiB RAM`), it boots in **6.9 s** (`4c/8G`), renders a 10 s `1344×768` clip in **37.2 s** warm (**`$0.036`**) and **44.1 s** cold (**`$0.045`**) — **2.36×–3.90× faster than stock `tela`** on the same GPU, and **1.66× faster warm, 4.91× faster cold, and 3.96×–11.2× cheaper** than B200 `vLLM-Omni`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=3" />
    <img alt="10s 1344x768 MiniMax-H3 warm and cold time-to-clip and all-in Modal cost comparing B200 vLLM-Omni, RTX PRO 6000 stock tela (Dense and Spark 0.20), and RTX PRO 6000 minimax-h3-blackwell" src="assets/gpu-benchmarks-light.svg?v=3" width="100%" />
  </picture>
</p>

<sub>Modal all-in billing (GPU + CPU + RAM) · 10 s `1344×768` 24 fps clip (`243` frames, 8-step LightX2V v1.1, identical 8-bit DiT weights) · Warm steady-state vs Cold (container boot + first 10 s clip)</sub>

## Contents

- [1. MiniMax-H3 architecture and Blackwell `sm_120` fit](#1-minimax-h3-architecture-and-blackwell-sm_120-fit)
- [2. Why stock `tela` is slow out of the box — and how we fix it](#2-why-stock-tela-is-slow-out-of-the-box--and-how-we-fix-it)
- [3. Kernel fusion and CUPTI flame-graph profile](#3-kernel-fusion-and-cupti-flame-graph-profile)
- [4. Cold start, scaling curves, and container sizing](#4-cold-start-scaling-curves-and-container-sizing)
- [5. Summary](#5-summary)
- [Quickstart](#quickstart) · [Serverless integration](#serverless-integration) · [Samples](#samples) · [Tried and dropped](#tried-and-dropped) · [License](#license)

## 1. MiniMax-H3 architecture and Blackwell `sm_120` fit

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=3" />
    <img alt="MiniMax-H3 Omni architecture mapped to CPU and RTX Blackwell GPU: CPU prompt/media ingest, Qwen3-VL 32B INT8 Layer-50 text encoder and refiner, 33B 50-block Omni DiT in an 8-step Flow Solver loop (5 computed steps + 3 TaylorSeer extrapolations), 12-layer ConvRot-INT8 LightVAE with 4-phase TileShare, Audio VAE + BigVGAN, and CPU FFmpeg muxing." src="assets/architecture-light.svg?v=3" width="100%" />
  </picture>
</p>

Built on the open C++20/CUDA runtime from [sfumato-ai/tela](https://github.com/sfumato-ai/tela), the container ships zero Python ML frameworks — no PyTorch, no Triton, no vLLM — just one native `sm_120a` CUDA binary, `libcudart` + `libcublasLt`, `ffmpeg`, and a thin Python CLI/HTTP orchestrator (`minimax-h3-blackwell`). Weights mount at `/models` and stream directly into GPU VRAM without passing through a Python host heap.

Every MiniMax-H3 modality (`T2V`, `I2V`/`FL2VA`, `Ref2VA` audio+video lip-sync) shares the same 50-block 33B Omni DiT, Qwen3-VL 32B Layer-50 encoder, and ViT3D/LightVAE decoder, so one `120a-real` binary accelerates all of them across the RTX Blackwell generation:

- **RTX PRO 6000 Blackwell (96 GB, 600 W):** A single partition uses `27.5 GiB` VRAM; **both `FL2VA` and `Ref2VA` stay co-resident in `50.8 / 97.9 GiB` VRAM** for `0 ms` task switching.
- **RTX 5090 (32 GB, 575 W):** Fits the entire `27.5 GiB` 8-bit pipeline `50/50` resident with zero block streaming (`~41–45 s` per 10 s clip).
- **RTX PRO 5000 / 4500 & RTX 5080 (16–48 GB):** Automatic hugepage block streaming handles 16–24 GB Blackwell cards out of the box using the exact same `sm_120a` binary.

## 2. Why stock `tela` is slow out of the box — and how we fix it

Running stock `sfumato-ai/tela` unmodified on an RTX PRO 6000 (`4c/8G`, `$3.64/hr`) boots in `16.6 s`, but a 10 s `1344×768` clip still takes **`145.1 s` (Dense)** or **`88.0 s` (default Spark 0.20)** — **`98.9 s`** on 10 s `Ref2VA` — slower than B200 `vLLM-Omni` (`61.9 s` / `65.5 s`). Four bottlenecks explain the gap:

1. **8 full DiT evaluations with uncached attention (`dit 80.7 s` Spark / `138.2 s` Dense):** Stock `tela` runs 2 full dense warmup steps plus 6 Spark 20% sparse steps, recomputing block tables and copying reblock buffers across PCIe every step without CUDA Graph capture.
2. **Full 36-layer ViT3D VAE decode (`5.86 s` per 10 s clip):** Stock `tela` decodes every video latent through all 36 ViT3D layers with no TileShare reuse and no dynamic layer support for distilled 12-layer LightVAE decoders.
3. **Runtime LoRA application & un-fused BF16 intermediates:** Applying the 8-step Turbo LoRA at runtime adds per-layer compute and slows cold boot, while BF16 SwiGLU intermediate buffers and shared-memory ConvRot staging burn `4.2–4.7 s` of extra non-MMA kernel time on RTX PRO 6000.
4. **Virtual PTX JIT on every cold container (`+10–11 s` on Job 1):** Compiling virtual PTX architectures stalls the very first render (`44.0 s` vs `34.0 s` warm on a 5 s stock `tela` clip).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/denoising-timeline-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/denoising-timeline-light.svg?v=3" />
    <img alt="8-step denoising timeline comparing stock tela (8 full steps and 36-layer VAE, 88.0s Spark / 145.1s Dense) against minimax-h3-blackwell (Radial Step-0, 1 Spark reblock, 3 VRAM-cached CUDA Graph replays, 3 TaylorSeer extrapolations, and 4-phase alternating TileShare 12-layer LightVAE, 37.2s)." src="assets/denoising-timeline-light.svg?v=3" width="100%" />
  </picture>
</p>

Four changes replace the stock schedule while keeping identical 8-bit (`INT8`) DiT weights and 8-step LightX2V v1.1 knots:

- **Pre-folded 8-step v1.1 INT8 weights:** Fold the Turbo LoRA offline once (`--lora none` at runtime), removing runtime LoRA overhead and accelerating cold boot.
- **Radial Step-0 (`--radial-warmup 4`) + tapered Spark (`0.12 → 0.08`) + `--reblock-reuse-all on`:** Applies spatiotemporal radial sparsity only to video↔video blocks on Step 0 (keeping audio↔video cross-sync and text conditioning 100% dense), builds the Spark block table once on Step 1, and replays it from VRAM across Steps 2, 4, and 7 inside CUDA Graphs.
- **2nd-order TaylorSeer (`--step-cache taylor --taylor-skips 3`; `reuse+taylor --reuse-blocks 45` on `Ref2VA`):** Smoothly extrapolates latent velocity across 3 of the 8 steps (`35.5–38.3 dB` PSNR / `0.970–0.981` SSIM vs 2-skip), preserving lip-sync where 4-step distillation degrades.
- **4-phase alternating TileShare + 12-layer ConvRot-INT8 LightVAE:** Standard fixed TileShare leaves a faint vertical seam at `x = 672` (even at `47.0 dB` PSNR) from fixed Voronoi tile ownership across layers. Rotating tile ownership across 4 alternating phases eliminates the seam **100% at `0.00 ms` extra cost**. Paired with dynamic `num_layers` support and our pure-NumPy ConvRot-256 INT8 converter for the 12-layer LightVAE decoder (`0.993–1.000` weight alignment, **`38.7 dB` PSNR / `0.975` SSIM** vs the 36-layer decoder), 10 s VAE decode drops **`3.9×`** (`5.86 → 1.49 s` GPU on RTX PRO 6000) with zero seams at `--vae-tileshare 4`.

## 3. Kernel fusion and CUPTI flame-graph profile

Every kernel change was measured with zero-overhead `LD_PRELOAD` CUPTI `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` traces directly on RTX PRO 6000 Blackwell (`sm_120a`). Below is the proportional GPU kernel breakdown on a shared `0 → 46 s` axis before and after our kernel patch and 12-layer LightVAE:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=3" />
    <img alt="Proportional RTX PRO 6000 CUPTI GPU flame graph on a shared 0 to 46 second scale: T2V/FL2VA shrinks from 39.39s to 35.15s (-4.24s) and Ref2VA reaches 40.22s (-4.73s) after Tile-INT8 SwiGLU fusion, warp-shuffle ConvRot, VRAM ReblockCache with CUDA Graphs, and 12-layer LightVAE." src="assets/flamegraph-compare-light.svg?v=3" width="100%" />
  </picture>
</p>

`cpp/optimize.patch` removes the remaining non-MMA bottlenecks on `sm_120a`:

- **1-byte Tile-INT8 `dual_swiglu` bridge (`swiglu_quant=ON`):** Each 16-thread half-warp reduces its 128-column SwiGLU tile in registers via warp-shuffles and writes `uint2` INT8 + 1 FP32 tile scale (`1.03 B/elem`), cutting intermediate `act_buf` DRAM traffic by **48.4%** (`dual_swiglu 8.33 → 7.04 s`, `quant_norm 1.89 → 1.17 s` on 10 s T2V).
- **Zero-SMEM warp-shuffle ConvRot-256 (`rotate_group8`) + CVT-free `to_s8_fast`:** Eliminates shared-memory rotation staging and float-to-int conversion overhead across DiT and VAE quantization kernels.
- **VRAM-resident `ReblockCache` & `ReuseCache` + Spark CUDA Graphs (`replays=3`):** Keeps reused block tables in VRAM whenever `≥ 4 GiB` headroom exists, cutting `TOTAL_MEMCPY_MS` by **`-47.5%` (FL2VA)** to **`-56.0%` (Ref2VA)** and enabling CUDA Graph replay on reused Spark steps `2, 4, 7`.
- **Reverse-sink double-buffered `exact_sparse_kernel`:** Keeps shared memory at `33.8 KB` (`2 CTAs/SM`) while hiding summary-loop latency (`attend_dense 6.19 → 5.44 s`, `exact_sparse 6.96 → 6.65 s`).

The full interactive RTX PRO 6000 CUPTI stage flame graph is archived in [assets/flamegraphs/rtx6000_flamegraph_evolution.html](assets/flamegraphs/rtx6000_flamegraph_evolution.html).

## 4. Cold start, scaling curves, and container sizing

Warm-only microbenchmarks miss two production bottlenecks that dominate real serverless cost per clip:

1. **Zero-PTX `120a-real` compilation + persisted `CUDA_CACHE_PATH` (`-11.2 s` cold Job-1 JIT eliminated):** A virtual `sm_120` build paid `+11.2 s` of one-time PTX JIT on the very first render (`29.6 s` vs `18.2 s` warm on 5 s clips). Compiling `-DCMAKE_CUDA_ARCHITECTURES=120a-real` (native SASS, zero PTX) and persisting `CUDA_CACHE_PATH` on the volume (`49/49` cache hits) cut cold boot to **`6.88 s`** (`4c/8G`) and cold Job 1 to **`18.43 s`** (`25.3 s` TTFC vs B200 `vLLM-Omni`'s `176.0 s`).
2. **Host RAM & CPU billing (`-18%` to `-30%` all-in $/clip):** Because there is no Python/PyTorch host heap, the entire 33B DiT + 32B Qwen3-VL + VAE stack runs with **zero OOMs, `0/50` streamed blocks, and zero GPU slowdown in just `4 GiB` host RAM** (`2 CPU / 4 GiB RAM`). Trimming Modal containers from `8c/64G` down to `2c/4G` (`$3.52/hr`) saves `$0.76/hr` of non-GPU billing; `4c/8G` (`$3.64/hr`, +3.6%) cuts cold boot in half (`6.88 s` vs `12.93 s`) for scale-to-zero bursts.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/crossover-curves-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/crossover-curves-light.svg?v=3" />
    <img alt="Cumulative wall time and cumulative all-in cost across 1 to 24 ten-second clips from cold start: RTX PRO 6000 minimax-h3-blackwell stays strictly faster and cheaper than both stock tela and B200 vLLM-Omni for every N." src="assets/crossover-curves-light.svg?v=3" width="100%" />
  </picture>
</p>

Because `minimax-h3-blackwell` on RTX PRO 6000 beats B200 `vLLM-Omni` on **both** cold boot (`6.9 s` vs `154.6 s`) **and** warm per-clip throughput (`37.2 s` vs `61.9 s`), B200 never catches up at any batch size $N \in [1, \infty)$ — saving `$2.95` every 24 clips (`$0.90` vs `$3.85`). Two parallel RTX PRO 6000 workers double throughput (`7.6 min` for 24 clips vs `27.3 min` on B200) at **4.2× lower total cost**.

## 5. Summary

All runs measured on Modal with identical prompts, seeds, `1344×768` 24 fps resolution (`124 f` = 5 s, `243 f` = 10 s), and 48 kHz forced audio on `Ref2VA`, billed at live Modal all-in rates (`GPU + $0.0000131/core/s + $0.00000222/GiB/s`):

| Configuration (8-bit weights, 8-step v1.1) | All-In $/hr | Cold Boot | 5 s T2V | 10 s T2V | 5 s Ref2VA | 10 s Ref2VA | $/10 s T2V | 60 s Batch* | vs B200 (10 s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **RTX PRO 6000 · `minimax-h3-blackwell` + 12L (`2c/4G`)** | `$3.52` | **`6.88 s`**† | **`16.60 s`** | **`37.23 s`** | **`21.11 s`** | **`42.25 s`** | **`$0.0364`** | **`233.4 s` (`$0.228`)** | **`1.66×` faster · `3.96×` cheaper** |
| **RTX PRO 6000 · `minimax-h3-blackwell` + 36L (`2c/4G`)** | `$3.52` | `6.88 s`† | `17.74 s` | `39.77 s` | `22.36 s` | `44.95 s` | `$0.0389` | `249.0 s` (`$0.243`) | `1.56×` faster · `3.70×` cheaper |
| **RTX PRO 6000 · stock `tela` Spark 0.20 (`4c/8G`)** | `$3.64` | `16.55 s`‡ | `34.00 s` | `88.00 s` | `46.29 s` | `98.85 s` | `$0.0890` | `549.7 s` (`$0.556`) | `0.70×` speed · `1.62×` cheaper |
| **RTX PRO 6000 · stock `tela` Dense (`4c/8G`)** | `$3.64` | `16.55 s`‡ | — | `145.14 s` | — | — | `$0.1468` | — | `0.43×` speed · `0.98×` cost |
| **B200 · `vLLM-Omni` (`8c/64G`, FP8 + LightVAE)** | `$8.38` | `154.6 s` | `21.39 s` | `61.90 s` | `23.62 s` | `65.47 s` | `$0.1441` | `378.5 s` (`$0.883`) | `1.00×` baseline |

<sub>*60 s Batch = 4×10 s T2V/FL2VA + 2×10 s Lip-Sync Ref2VA, warm steady state. †Boot shown at `4c/8G` (`$3.64/hr`, +3.6%); `2c/4G` boots in `12.93 s`. ‡Stock `tela` also incurs `+10.0 s` of PTX JIT on cold Job 1 (`114.6 s` / `$0.116` cold TTFC for 10 s Spark).</sub>

## Quickstart

Pull the prebuilt Blackwell `sm_120a` (RTX PRO 6000 / RTX 5090 / RTX PRO 5000 / RTX 5080) runtime image from GHCR and mount your models volume:

```bash
# 1. Download base INT8 + Qwen3-VL + VAEs and pre-fold 8-step v1.1 LoRAs onto /models
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  prepare-weights --models-dir /models --bake-int8

# (Optional) Convert a 12-layer LightVAE BF16 decoder to ConvRot-INT8 (pure NumPy, zero PyTorch)
docker run --rm -v "$(pwd)/models:/models" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  convert-lightvae --src /models/vae/lightvae-lite-h3-decoder.safetensors \
                   --out /models/vae/minimax_h3_lightvae_12layer_int8_convrot.safetensors

# 2. Launch the HTTP server (serves T2V, I2V/FL2VA, and Ref2VA with 12-layer LightVAE)
docker run --rm --gpus all -p 8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  serve --listen 0.0.0.0:8765 --partition fl2va --lightvae
```

- **Full 36-layer ViT3D VAE:** omit `--lightvae` (or pass `--no-lightvae`) to decode with the original 36-layer INT8 VAE (`--vae-tileshare 6`).

## Serverless integration

Minimal Modal worker pulling directly from GHCR with lean container sizing:

```python
from pathlib import Path
import modal

image = modal.Image.from_registry("ghcr.io/hectorrguez/minimax-h3-blackwell:sm120").entrypoint([])
vol = modal.Volume.from_name("minimax-h3-weights")

@app.cls(
    image=image,
    gpu="RTX-PRO-6000",
    cpu=4,          # 4c/8G ($3.64/hr): 6.9s boot for scale-to-zero bursts
    memory=8192,    # or cpu=2, memory=4096 ($3.52/hr) for warm steady-state pools
    volumes={"/models": vol, "/cache": vol},
)
class H3Worker:
    @modal.enter()
    def start(self):
        from minimax_h3_blackwell import H3Server, ServerConfig

        self.server = H3Server(ServerConfig(
            models_dir=Path("/models/models"),
            cache_dir=Path("/cache/cache"),
            partition="fl2va",
            lightvae=True,
        ))
        self.server.start()
```

## Samples

Rendered on **RTX PRO 6000 Blackwell (`sm_120a`, 8-bit INT8 + 12-layer LightVAE, `1344×768`, 24 fps)**:

| 10 s Text-to-Video (`37.23 s` · `$0.036`) | 10 s Lip-Sync Reference-to-Video (`42.25 s` · `$0.041`) |
|---|---|
| ![10s T2V preview](assets/samples/broll_preview.webp) | ![10s lip-sync Ref2VA preview](assets/samples/presenter_preview.webp) |
| [Full 1344×768 MP4 (3.4 MB)](assets/samples/broll_10s_rtx6000_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_fl2va_10s_contact_sheet.png) | [Full 1344×768 MP4 + 48 kHz audio (4.2 MB)](assets/samples/presenter_10s_rtx6000_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_ref2va_10s_contact_sheet.png) |

**100%-zoom native pixel parity (`280×280` crops from `1344×768`, frame 120):** Baseline 36-layer INT8, Optimized 36-layer INT8, and Optimized INT8 + 12-layer LightVAE (`38.72 dB` / `0.9753` SSIM VAE parity, zero tile seams) are visually indistinguishable across brass specular detail, skin pores, eyes, and lip articulation:

![100%-zoom INT8 visual parity crops](assets/samples/rtx6000_100pct_detail_crops.png)

## Tried and dropped

<details>
<summary>Every optimization above was kept only if it beat the baseline on RTX PRO 6000 with unchanged 8-bit visual fidelity. These were measured and dropped.</summary>

- **4-bit DiT quantization (`NVFP4` / `NVFP4A8`):** Pre-baked 8-step `NVFP4` on RTX PRO 6000 shaved `3.3 s` (`37.2 → 33.9 s`, `$0.003/clip`) but introduced a minor camera zoom-out/framing drift on `Ref2VA` (`17.4 dB` pixel PSNR); runtime `:branch` LoRA `NVFP4` (`44.9 s`) and `NVFP4A8` (`59.2 s`) were slower than INT8. Keeping a single canonical 8-bit tier preserves reference framing and simplifies deployment.
- **4-Step Turbo (`v1.3` / `v1.0`):** Auto-disables TaylorSeer (`steps < 5`), so it runs 4 full DiT steps vs 5 computed steps in our 8-step schedule (saving only `~5 s`) while causing ~15° jaw skew, closed eyes, distorted geometry, and reference breakdown (`13.96 dB`).
- **3-stage `exact_sparse_kernel`:** Grew SMEM from `33.8 → 50.7 KB`, cutting occupancy from `2 → 1 CTA/SM` and regressing sparse attention throughput.
- **Standard TileShare and early start layers (`ts2`/`ts3`):** Fixed Voronoi ownership left a faint vertical seam at `x = 672` even at `47.0 dB` PSNR; starting earlier than layer 6 (36L) or layer 4 (12L) re-introduced facial seams. Replaced with 4-phase alternating TileShare.
- **`--quant vae-video-dec=int4`:** `s4x4` MMA is not supported on Blackwell (`sm_120`), and 12-layer ConvRot-INT8 LightVAE is both much faster (`3.9×` vs 36L) and incurs zero cold-boot quantization lag.
- **64 GiB RAM / 8 CPU containers:** Added `+$0.89/hr` of non-GPU billing with zero inference speedup over `2c/4G` (`+$0.13/hr`) or `4c/8G` (`+$0.25/hr`).

</details>

## License

- The wrapper package (`minimax_h3_blackwell/`), CLI, tests, `Dockerfile`, workflows, and documentation in this repository are licensed under the **MIT License** ([LICENSE](LICENSE)).
- `cpp/optimize.patch` and the compiled CUDA binaries packaged in the GHCR container images are derivative works of [sfumato-ai/tela](https://github.com/sfumato-ai/tela) and remain subject to the **Sfumato Source-Available Community License v1.0** ([LICENSE-TELA](LICENSE-TELA)), which is free for personal, academic, and commercial use under `$1M` annual gross revenue and `< $1M` cumulative external funding (see Section 3 of `LICENSE-TELA` for entities at or above that threshold).
- Pretrained model weights (MiniMax-H3, Qwen3-VL, LightX2V Turbo LoRAs, and LightVAE) remain subject to their respective original licenses and are not redistributed in this repository or container image.
