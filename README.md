# minimax-h3-blackwell

Serving MiniMax-H3 (`33B` joint audio+video DiT + `32B` Qwen3-VL) on `vLLM-Omni` needs an NVIDIA B200 (`150 GiB` VRAM, `20+ GB` PyTorch image, `$8.38/hr` all-in on Modal) and takes **155 s** to cold-boot. Bare-metal C++20/CUDA inference eliminates the Python ML stack and boots in seconds — but an unoptimized 8-bit run still takes **243 s** per 10 s `1344×768` clip on an L40S (`157 s` with default sparse attention).

The goal of this project is faster-than-B200 throughput with a 7-second cold boot at nearly **4× lower cost per clip**, targeting the **Blackwell `sm_120` GPU generation** (RTX PRO 6000, RTX 5090, RTX PRO 5000/4500, RTX 5080) across **every MiniMax-H3 task** — Text-to-Video (`T2V`), Image/First-Frame-to-Video (`I2V`/`FL2VA`), and Reference-to-Video with synchronized 48 kHz audio and lip-sync (`Ref2VA`) — while keeping the exact same 8-bit (`INT8`) DiT weights and 8-step LightX2V v1.1 schedule.

We ship one stripped C++20/CUDA binary (`120a-real` zero-PTX by default, overridable to Ada `sm_89`) in a **~1.1 GB** PyTorch-less runtime image. On an NVIDIA RTX PRO 6000 Blackwell (`$3.52/hr` all-in on Modal with `2 CPU / 4 GiB RAM`), it boots in **6.9 s** (`4c/8G`), renders a 10 s `1344×768` clip in **37.2 s** warm (**`$0.036`**) and **44.1 s** cold (**`$0.045`**) — **1.66× faster warm, 4.91× faster cold, and 3.96×–11.2× cheaper** than B200 `vLLM-Omni`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=2" />
    <img alt="10s 1344x768 MiniMax-H3 warm and cold time-to-clip and all-in Modal cost across B200 vLLM-Omni, A100-80GB, H100, L40S, and RTX PRO 6000 Blackwell" src="assets/gpu-benchmarks-light.svg?v=2" width="100%" />
  </picture>
</p>

<sub>Modal all-in billing (GPU + CPU + RAM) · 10 s `1344×768` 24 fps clip (`243` frames, 8-step LightX2V v1.1, identical 8-bit DiT weights) · Warm steady-state vs Cold (container boot + first 10 s clip)</sub>

## Contents

- [1. Architecture and Blackwell `sm_120` fit](#1-architecture-and-blackwell-sm_120-fit)
- [2. Attention schedule, TaylorSeer, and seam-free LightVAE](#2-attention-schedule-taylorseer-and-seam-free-lightvae)
- [3. Kernel fusion and CUPTI flame-graph evolution](#3-kernel-fusion-and-cupti-flame-graph-evolution)
- [4. Cold start, scaling curves, and container sizing](#4-cold-start-scaling-curves-and-container-sizing)
- [5. Summary](#5-summary)
- [Quickstart](#quickstart) · [Serverless integration](#serverless-integration) · [Samples](#samples) · [Tried and dropped](#tried-and-dropped) · [License](#license)

## 1. Architecture and Blackwell `sm_120` fit

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=2" />
    <img alt="Zero-PyTorch pipeline: a 4-8 GiB RAM container streams weights directly into GPU VRAM, encodes prompts with Qwen3-VL 32B INT8, denoises 50 DiT blocks, decodes via 12-layer ConvRot-INT8 LightVAE with 4-phase TileShare, and muxes 1344x768 24fps H.264 MP4 with 48 kHz audio." src="assets/architecture-light.svg?v=2" width="100%" />
  </picture>
</p>

Built on top of the open C++20/CUDA MiniMax-H3 runtime from [sfumato-ai/tela](https://github.com/sfumato-ai/tela), the container ships zero Python ML frameworks — no PyTorch, no Triton, no vLLM — just a stripped native CUDA binary, `libcudart` + `libcublasLt`, `ffmpeg`, and a lightweight Python CLI/HTTP orchestrator (`minimax-h3-blackwell`). Weights mount at `/models` and stream directly into GPU VRAM.

Because every MiniMax-H3 modality (`T2V`, `I2V`/`FL2VA`, `Ref2VA` lip-sync, and high-res stills) runs through the same 50-block 33B DiT, Qwen3-VL 32B text encoder, and ViT3D/LightVAE decoder, the same `120a-real` binary accelerates all of them across the entire Blackwell `sm_120` generation:

- **RTX PRO 6000 Blackwell (96 GB, 600 W):** Single partition takes `27.5 GiB` VRAM; **both `FL2VA` and `Ref2VA` fit simultaneously in `50.8 / 97.9 GiB` VRAM** for `0 ms` partition switching.
- **RTX 5090 (32 GB, 575 W):** Fits the entire `27.5 GiB` 8-bit pipeline `50/50` resident with zero block streaming (`~41–45 s` per 10 s clip).
- **RTX 5080 (16 GB) & Ada `sm_89` (`L40S`, `L4`, `RTX 4090`):** Automatic hugepage block streaming handles 16–24 GB cards; passing `--build-arg CUDA_ARCH=89-real` builds a native zero-PTX Ada binary.

## 2. Attention schedule, TaylorSeer, and seam-free LightVAE

In an unoptimized 8-step run (`150.0 s` GPU kernel time on L40S), full attention alone consumes **49.9%** of the GPU (`41.9 s` dense warmup + `31.0 s` Spark sparse), and the 36-layer ViT3D decoder adds another `12.5 s`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/denoising-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/denoising-timeline-light.svg?v=2" />
    <img alt="8-step denoising timeline replacing 8 full steps with Radial Step-0, 1 Spark reblock, 3 VRAM-cached CUDA Graph replays, 3 TaylorSeer velocity-extrapolated skips, and 4-phase alternating TileShare 12-layer LightVAE." src="assets/denoising-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Four changes form our single locked production schedule (**Mode B**, identical 8-bit weights and 8-step LightX2V v1.1 knots):

- **Pre-folded 8-step v1.1 INT8 weights:** The Turbo LoRA is folded offline once (`--lora none` at runtime), removing runtime LoRA compute and speeding up cold boot.
- **Radial Step-0 (`--radial-warmup 4`) + tapered Spark (`0.12 → 0.08`) + `--reblock-reuse-all on`:** Applies spatiotemporal radial sparsity only to video↔video blocks on Step 0 (keeping audio↔video cross-sync and text conditioning 100% dense), computes the Spark block map once on Step 1, and reuses it across Steps 2, 4, and 7. Cuts `attend_dense` by **`-79.4%`** (`41.9 → 8.6 s` on L40S) and `exact_sparse_kernel` by **`-64.0%`** (`31.0 → 11.2 s`).
- **2nd-order TaylorSeer (`--step-cache taylor --taylor-skips 3`, `reuse+taylor --reuse-blocks 45` on `Ref2VA`):** Extrapolates latent velocity smoothly across 3 of the 8 steps (`35.5–38.3 dB` PSNR / `0.970–0.981` SSIM vs 2-skip), preserving lip-sync where 4-step distillation fails.
- **4-phase alternating TileShare + 12-layer ConvRot-INT8 LightVAE:** Standard TileShare introduced a faint vertical seam at `x = 672` (even at `47.0 dB` PSNR) from fixed Voronoi tile ownership across layers. Rotating tile ownership across 4 alternating phases eliminated the seam **100% at 0.00 ms extra cost**. Paired with dynamic `num_layers` support and our pure-NumPy ConvRot-256 INT8 converter for the 12-layer LightVAE decoder (`0.993–1.000` weight alignment, **`38.7 dB` PSNR / `0.975` SSIM** vs the 36-layer decoder), 10 s VAE decode drops **`2.75×`** (`7.91 → 2.85 s` on L40S; `4.33 → 1.6 s` on RTX PRO 6000) with zero seams at `--vae-tileshare 4`.

## 3. Kernel fusion and CUPTI flame-graph evolution

Every optimization was driven by zero-overhead `LD_PRELOAD` CUPTI `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` traces. Below is the real-time proportional GPU flame graph on a shared `0 → 150 s` axis from baseline L40S Spark 0.20 down to Blackwell `sm_120a`:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flamegraph-compare-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/flamegraph-compare-light.svg?v=2" />
    <img alt="Proportional multi-level CUPTI GPU flame graph on a shared 0 to 150 second scale shrinking from 150.0s baseline down to 60.4s on L40S and 35.8s on RTX PRO 6000 Blackwell." src="assets/flamegraph-compare-light.svg?v=2" width="100%" />
  </picture>
</p>

`cpp/optimize.patch` (`0` `perf_lint.py` violations) removes the remaining non-MMA bottlenecks:

- **1-byte Tile-INT8 `dual_swiglu` bridge (`swiglu_quant=ON`):** Each 16-thread half-warp reduces its 128-column SwiGLU tile in registers via warp-shuffles and writes `uint2` INT8 + 1 FP32 tile scale (`1.03 B/elem`), cutting intermediate `act_buf` DRAM traffic by **48.4%** and `quantize_rows` by **`-35.2%`** (DiT `1,092 → 708 ms`, VAE `567 → 371 ms` on L40S).
- **Zero-SMEM warp-shuffle ConvRot-256 (`rotate_group8`) + CVT-free `to_s8_fast`:** Eliminates shared-memory rotation staging and float-to-int conversion overhead across DiT and VAE quantization kernels.
- **VRAM-resident `ReblockCache` & `ReuseCache` + Spark CUDA Graphs (`replays=3`):** Keeps reused block tables in VRAM whenever `≥ 4 GiB` headroom exists, cutting `TOTAL_MEMCPY_MS` by **`-47.5%` (FL2VA)** to **`-56.0%` (Ref2VA)** and enabling CUDA Graph capture on reused Spark steps `2, 4, 7`.
- **Reverse-sink double-buffered `exact_sparse_kernel`:** Keeps shared memory at `33.8 KB` (`2 CTAs/SM`) while hiding summary-loop latency.

Full interactive CUPTI stage flame graphs are archived in [assets/flamegraphs/](assets/flamegraphs/) ([Blackwell stage evolution HTML](assets/flamegraphs/rtx6000_flamegraph_evolution.html), [Ada `sm_89` final SVG](assets/flamegraphs/l40s_opt_v5_final.svg), and [quantization/step comparison SVG](assets/flamegraphs/l40s_quant_step_compare.svg)).

## 4. Cold start, scaling curves, and container sizing

Moving from a 350 W TDP-capped L40S to a 600 W Blackwell `sm_120a` GPU revealed two deployment bottlenecks that didn't show up in warm-only microbenchmarks:

1. **Cold Job-1 PTX JIT tax (`-11.2 s` eliminated):** A standard `sm_120` build paid `+11.2 s` of one-time PTX JIT on the very first render (`29.6 s` vs `18.2 s` warm on 5 s clips). Compiling `-DCMAKE_CUDA_ARCHITECTURES=120a-real` (zero PTX) and persisting `CUDA_CACHE_PATH` on the volume (`49/49` cache hits) cut cold boot to **`6.88 s`** (`4c/8G`) and cold Job 1 to **`18.43 s`** (`25.3 s` TTFC vs B200 `vLLM-Omni`'s `176.0 s`).
2. **Host RAM & CPU billing (`-18%` to `-30%` all-in $/clip):** Because there is no Python/PyTorch heap, the entire 33B DiT + 32B Qwen3-VL + VAE stack runs with **zero OOMs, `0/50` streamed blocks, and zero GPU slowdown in just `4 GiB` host RAM** (`2 CPU / 4 GiB RAM`). Trimming Modal containers from `8c/64G` down to `2c/4G` (`$3.52/hr` on RTX PRO 6000, `$2.12/hr` on L40S) saves `$0.76/hr` of non-GPU billing; `4c/8G` (`$3.64/hr`, +3.6%) cuts cold boot in half (`6.88 s` vs `12.93 s`) for scale-to-zero bursts.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/crossover-curves-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/crossover-curves-light.svg?v=2" />
    <img alt="Cumulative wall time and cumulative all-in cost across 1 to 24 ten-second clips from cold start: RTX PRO 6000 stays strictly faster and cheaper than B200 vLLM-Omni for every N." src="assets/crossover-curves-light.svg?v=2" width="100%" />
  </picture>
</p>

Because RTX PRO 6000 beats B200 `vLLM-Omni` on **both** cold boot (`6.9 s` vs `154.6 s`) **and** warm per-clip speed (`37.2 s` vs `61.9 s`), B200 never overtakes it at any batch size $N \in [1, \infty)$ — saving `$2.95` every 24 clips (`$0.90` vs `$3.85`).

## 5. Summary

All runs measured on Modal with identical prompts, seeds, `1344×768` 24 fps resolution (`124 f` = 5 s, `243 f` = 10 s), and 48 kHz forced audio on `Ref2VA`, billed at live Modal all-in rates (`GPU + $0.0000131/core/s + $0.00000222/GiB/s`):

| Configuration (8-bit weights, 8-step v1.1) | All-In $/hr | Cold Boot | 5 s B-Roll | 10 s B-Roll | 5 s Ref2VA | 10 s Ref2VA | $/10 s B-Roll | 60 s Batch* | vs B200 (10 s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **RTX PRO 6000 · `sm_120a` + 12L (`2c/4G`)** | `$3.52` | **`6.88 s`**† | **`16.60 s`** | **`37.23 s`** | **`21.11 s`** | **`42.25 s`** | **`$0.0364`** | **`233.4 s` (`$0.228`)** | **`1.66×` faster · `3.96×` cheaper** |
| **RTX PRO 6000 · `sm_120a` + 36L VAE (`2c/4G`)** | `$3.52` | `6.88 s`† | `17.74 s` | `39.77 s` | `22.36 s` | `44.95 s` | `$0.0389` | `249.0 s` (`$0.243`) | `1.56×` faster · `3.70×` cheaper |
| **L40S · `sm_89` + 12L (`2c/4G`)** | `$2.12` | `13.6 s`† | `30.7 s` | `68.2 s` | `36.26 s` | `74.62 s` | `$0.0401` | `422.0 s` (`$0.249`) | **`3.59×` cheaper** |
| **H100 · `sm_90` (`4c/16G`)** | `$4.61` | `20.0 s` | `22.42 s` | `50.85 s` | `27.39 s` | `59.66 s` | `$0.0651` | `322.7 s` (`$0.415`) | `1.22×` faster · `2.21×` cheaper |
| **A100-80GB · `sm_80` (`4c/16G`)** | `$3.01` | `18.0 s` | `40.27 s` | `94.86 s` | `48.91 s` | `111.77 s` | `$0.0792` | `603.0 s` (`$0.504`) | `1.82×` cheaper |
| **B200 · `vLLM-Omni` (`8c/64G`, FP8 + LightVAE)** | `$8.38` | `154.6 s` | `21.39 s` | `61.90 s` | `23.62 s` | `65.47 s` | `$0.1441` | `378.5 s` (`$0.883`) | `1.00×` baseline |

<sub>*60 s Batch = 4×10 s B-Roll (`FL2VA`) + 2×10 s Lip-Sync (`Ref2VA`), warm steady state. †Boot shown at `4c/8G` (`$3.64/hr`, +3.6%) for RTX PRO 6000 (`2c/4G` boots in `12.9 s`) and `4c/16G` for L40S (`2c/4G` boots in `20.5 s`).</sub>

## Quickstart

Pull the prebuilt Blackwell `sm_120a` (RTX PRO 6000 / RTX 5090 / RTX 5080) runtime image from GHCR and mount your models volume:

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

# 2. Launch the HTTP server (serves T2V, I2V/FL2VA, and Ref2VA with Mode B + LightVAE-12L)
docker run --rm --gpus all -p 8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/minimax-h3-blackwell:sm120 \
  serve --listen 0.0.0.0:8765 --partition fl2va --lightvae
```

- **Building for other GPU generations:** pass `--build-arg CUDA_ARCH=89-real` (Ada: L40S / L4 / RTX 4090), `90-real` (Hopper: H100), or `"89-real;90-real;120a-real"` to `docker build` (or run the `Publish Docker image to GHCR` workflow via `workflow_dispatch`).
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

Rendered on **RTX PRO 6000 Blackwell (`sm_120a`, 8-bit INT8 + 12-layer LightVAE, Mode B, `1344×768`, 24 fps)**:

| 10 s Text-to-Video (`37.23 s` · `$0.036`) | 10 s Lip-Sync Reference-to-Video (`42.25 s` · `$0.041`) |
|---|---|
| ![10s B-Roll preview](assets/samples/broll_preview.webp) | ![10s lip-sync presenter preview](assets/samples/presenter_preview.webp) |
| [Full 1344×768 MP4 (3.4 MB)](assets/samples/broll_10s_rtx6000_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_fl2va_10s_contact_sheet.png) | [Full 1344×768 MP4 + 48 kHz audio (4.2 MB)](assets/samples/presenter_10s_rtx6000_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_ref2va_10s_contact_sheet.png) |

**100%-zoom native pixel parity (`280×280` crops from `1344×768`, frame 120):** Baseline 36-layer INT8, Optimized 36-layer INT8, and Optimized INT8 + 12-layer LightVAE (`38.72 dB` / `0.9753` SSIM VAE parity, zero tile seams) are visually indistinguishable across brass specular detail, skin pores, eyes, and lip articulation:

![100%-zoom INT8 visual parity crops](assets/samples/rtx6000_100pct_detail_crops.png)

## Tried and dropped

<details>
<summary>Every optimization above was kept only if it beat the baseline in a same-GPU A/B with unchanged 8-bit visual fidelity. These were measured and dropped.</summary>

- **4-bit DiT quantization (`NVFP4` on Blackwell; `W4A8`/`W4A4` on Ada):** Pre-baked 8-step `NVFP4` on RTX PRO 6000 shaved `3.3 s` (`37.2 → 33.9 s`, `$0.003/clip`) but introduced a minor camera zoom-out/framing drift on `Ref2VA` (`17.4 dB` pixel PSNR); runtime `:branch` LoRA `NVFP4` (`44.9 s`) and `NVFP4A8` (`59.2 s`) were slower than INT8. On L40S (`sm_89`), `W4A8` was `+7%` to `+29%` slower than INT8, and baked `W4A4` softened 10 s detail (`edge_sharpness 3.23` vs `3.83`). Keeping a single canonical 8-bit tier preserves reference framing and simplifies deployment.
- **4-Step Turbo (`v1.3` / `v1.0`):** Auto-disables TaylorSeer (`steps < 5`), so it runs 4 full DiT steps vs 5 computed steps in 8-step Mode B (saving only `~5 s`) while causing ~15° jaw skew, closed eyes, distorted geometry, and reference breakdown (`13.96 dB`).
- **`Stages=4` and `SmallN` (`128×128×64 Stages=5`) GEMMs on L40S:** Beat `Stages=3` by `+6–21%` in isolated microbenchmarks, but regressed all three GEMM kernels by `+2.58 s` under real sustained 350 W TDP-capped DiT runs.
- **3-stage `exact_sparse_kernel` on L40S:** Grew SMEM from `33.8 → 50.7 KB`, cutting occupancy from `2 → 1 CTA/SM` and regressing Spark by `+3–4 s`.
- **Standard TileShare and early start layers (`ts2`/`ts3`):** Fixed Voronoi ownership left a faint vertical seam at `x = 672` even at `47.0 dB` PSNR; starting earlier than layer 6 (36L) or layer 4 (12L) re-introduced facial seams. Replaced with 4-phase alternating TileShare.
- **`--quant vae-video-dec=int4`:** Cut 36L VAE `-29%` on L40S (`44 dB / 0.987` SSIM, `+8–15 s` cold quantize lag), but `s4x4` MMA is removed on `sm_90+`, and 12-layer ConvRot-INT8 LightVAE is both faster (`2.75×`) and incurs zero cold-boot quantize lag.
- **64 GiB RAM / 8 CPU containers:** Added `+$0.89/hr` of non-GPU billing with zero inference speedup over `2c/4G` (`+$0.13/hr`) or `4c/8G` (`+$0.25/hr`).

</details>

## License

- The wrapper package (`minimax_h3_blackwell/`), CLI, tests, `Dockerfile`, workflows, and documentation in this repository are licensed under the **MIT License** ([LICENSE](LICENSE)).
- `cpp/optimize.patch` and the compiled CUDA binaries packaged in the GHCR container images are derivative works of [sfumato-ai/tela](https://github.com/sfumato-ai/tela) and remain subject to the **Sfumato Source-Available Community License v1.0** ([LICENSE-TELA](LICENSE-TELA)), which is free for personal, academic, and commercial use under `$1M` annual gross revenue and `< $1M` cumulative external funding (see Section 3 of `LICENSE-TELA` for entities at or above that threshold).
- Pretrained model weights (MiniMax-H3, Qwen3-VL, LightX2V Turbo LoRAs, and LightVAE) remain subject to their respective original licenses and are not redistributed in this repository or container image.
