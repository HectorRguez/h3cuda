# minimax-h3-tela

Serving MiniMax-H3 (`33B` joint audio+video DiT + `32B` Qwen3-VL) on `vLLM-Omni` needs an NVIDIA B200 (`150 GiB` VRAM, `20+ GB` PyTorch image, `$8.38/hr` all-in on Modal) and takes **155 s** to cold-boot. [sfumato-ai/tela](https://github.com/sfumato-ai/tela) runs the same model in pure C++20/CUDA with zero PyTorch and boots in seconds — but stock `tela` takes **243 s** per 10 s `1344×768` clip on an L40S (`157 s` with default Spark).

The goal of this project is faster-than-B200 throughput with a 7-second cold boot at nearly **4× lower cost per clip**, keeping the exact same 8-bit (`INT8`) DiT weights and 8-step LightX2V v1.1 Turbo schedule.

We package one stripped C++20/CUDA binary (`sm_120a` zero-PTX by default, overridable to `sm_89`) in a **~1.1 GB** PyTorch-less runtime image. On an NVIDIA RTX PRO 6000 Blackwell (`$3.52/hr` all-in on Modal with `2 CPU / 4 GiB RAM`), it boots in **6.9 s** (`4c/8G`), renders a warm 10 s `1344×768` clip in **37.2 s** (**`$0.036/clip`** — **1.66× faster** and **3.96× cheaper** than B200 `vLLM-Omni`), and holds both `FL2VA` and `Ref2VA` checkpoints resident in `50.8 / 97.9 GiB` VRAM with zero swap delay.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=1" />
    <img alt="10s 1344x768 MiniMax-H3 warm throughput and all-in Modal cost per clip across B200 vLLM-Omni, A100-80GB, H100, L40S, and RTX PRO 6000 Blackwell" src="assets/gpu-benchmarks-light.svg?v=1" width="100%" />
  </picture>
</p>

<sub>Modal all-in billing (GPU + CPU + RAM) · 10 s `1344×768` 24 fps B-Roll (`243` frames, 8-step LightX2V v1.1 Turbo, warm)</sub>

## Contents

- [1. Architecture](#1-architecture)
- [2. Cutting attention and denoising steps (Mode B)](#2-cutting-attention-and-denoising-steps-mode-b)
- [3. Fusing kernels and eliminating host round-trips](#3-fusing-kernels-and-eliminating-host-round-trips)
- [4. Seam-free TileShare and 12-layer LightVAE](#4-seam-free-tileshare-and-12-layer-lightvae)
- [5. Moving to Blackwell sm_120a (RTX PRO 6000)](#5-moving-to-blackwell-sm_120a-rtx-pro-6000)
- [6. Summary](#6-summary)
- [Quickstart](#quickstart) · [Modal integration](#modal-integration) · [Samples](#samples) · [Tried and dropped](#tried-and-dropped) · [License](#license)

## 1. Architecture

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=1" />
    <img alt="Pipeline: a 4-8 GiB RAM zero-PyTorch container streams weights directly to GPU VRAM, encodes prompts with Qwen3-VL 32B INT8, denoises 50 DiT blocks under Mode B, decodes via 12-layer ConvRot-INT8 LightVAE with 4-phase TileShare, and muxes 1344x768 24fps H.264 MP4 with 48 kHz audio." src="assets/architecture-light.svg?v=1" width="100%" />
  </picture>
</p>

The container carries zero Python ML frameworks — no PyTorch, no Triton, no vLLM — just the stripped `tela` binary, `libcudart` + `libcublasLt`, `ffmpeg`, and a tiny Python CLI/orchestrator (`minimax-h3-tela`). Weights live on a mounted volume (`/models`) and stream straight into GPU VRAM.

Because there is no Python heap duplication, **the entire 33B DiT + 32B Qwen3-VL + VAE stack runs with zero OOMs and zero slowdown inside a `4 GiB` host RAM container** (`2 CPU / 4 GiB RAM`). Dropping Modal containers from `8c/64G` down to `2c/4G` (`$3.52/hr` on RTX PRO 6000, `$2.12/hr` on L40S) cuts `$0.76/hr` of wasted CPU/RAM billing (**`-18%` to `-30%` $/clip**). On a 96 GB RTX PRO 6000, a single checkpoint uses `27.5 GiB` VRAM, and **both `FL2VA` and `Ref2VA` fit simultaneously in `50.8 / 97.9 GiB` VRAM** for zero-millisecond partition switching.

## 2. Cutting attention and denoising steps (Mode B)

Stock `tela` on an L40S (`sm_89`) starts at **243.2 s** per 10 s `1344×768` clip (`157.2 s` with default Spark 0.20). A CUPTI trace of stock Spark 0.20 (`150.0 s` GPU kernel time) showed attention alone consuming **48.6%** of the GPU (`41.9 s` dense warmup + `31.0 s` Spark sparse) and DiT GEMMs taking another **38.5%** (`57.8 s`).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-ladder-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-ladder-light.svg?v=1" />
    <img alt="10s B-Roll warm wall time at each stage: Stock Dense 243.2s, Stock Spark 0.20 157.2s, L40S opt_v4 Mode B 72.7s, L40S opt_v5b + LightVAE-12L 68.2s, RTX PRO 6000 Track A INT8 + 12L 37.2s, RTX PRO 6000 Track B Baked NVFP4 + 12L 33.9s. B200 vLLM-Omni reference: 61.9s." src="assets/step-ladder-light.svg?v=1" width="100%" />
  </picture>
</p>

Four algorithmic and kernel changes in our locked **Mode B** preset cut L40S 10 s latency **3.35×** (`243.2 s → 72.7 s`, `2.16×` vs stock Spark 0.20) while preserving identical 8-bit weights and 8-step LightX2V v1.1 knots:

- **Pre-folded INT8 8-step v1.1 weights:** Folds the Turbo LoRA offline once (`--lora none` at runtime), removing runtime LoRA overhead and cutting cold boot.
- **Radial Step-0 warmup (`--radial-warmup 4`) + tapered Spark top-k (`0.12 → 0.08`):** Sparsifies video↔video attention on Step 0 while keeping audio↔video cross-sync and text conditioning 100% dense. Cuts `attend_dense` by **`-79.4%`** (`41.9 s → 8.6 s`).
- **Reverse-sink double-buffered `exact_sparse_kernel` + `--reblock-reuse-all on`:** Keeps SMEM at `33.8 KB` (`2 CTAs/SM` on `sm_89`) and reuses Spark block maps across refinement steps, cutting `exact_sparse_kernel` by **`-64.0%`** (`31.0 s → 11.2 s`).
- **2nd-order TaylorSeer (`--step-cache taylor --taylor-skips 3`, `reuse+taylor --reuse-blocks 45` on `Ref2VA`):** Smoothly extrapolates velocity across 3 of the 8 denoising steps (`35.5–38.3 dB` PSNR / `0.970–0.981` SSIM vs 2-skip), preserving lip-sync articulation where naive step reduction breaks down.

## 3. Fusing kernels and eliminating host round-trips

After Mode B, **83.5%** of L40S GPU time was pure Tensor Core GEMM/attention compute pinned at its 350 W TDP ceiling, leaving `10.7 s` in quantization, scatter, and host-device copies.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kernel-breakdown-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/kernel-breakdown-light.svg?v=1" />
    <img alt="CUPTI GPU kernel time breakdown shrinking from 157.0s on L40S Stock Spark 0.20 down to 69.9s (opt_v4), 61.5s (opt_v5b + LightVAE-12L), 35.8s (RTX PRO 6000 Track A), and 32.5s (RTX PRO 6000 Track B)." src="assets/kernel-breakdown-light.svg?v=1" width="100%" />
  </picture>
</p>

`cpp/optimize.patch` attacks every remaining non-MMA bottleneck (`0` `perf_lint.py` violations):

- **1-byte Tile-INT8 `dual_swiglu` bridge (`swiglu_quant=ON`):** Each 16-thread half-warp reduces its 128-column SwiGLU tile in registers via warp-shuffles and writes `uint2` INT8 + 1 FP32 tile scale (`1.03 B/elem`), cutting intermediate `act_buf` DRAM traffic by **48.4%** and `quantize_rows` by **`-35.2%`** (DiT `1,092 → 708 ms`, VAE `567 → 371 ms`).
- **Zero-SMEM warp-shuffle ConvRot-256 (`rotate_group8`) + CVT-free `to_s8_fast`:** Eliminates shared-memory rotation staging and `cvta`/float-to-int conversion overhead across DiT and VAE quantization kernels.
- **VRAM-resident `ReblockCache` & `ReuseCache` + Spark CUDA Graphs (`replays=3`):** Keeps reused block tables in VRAM whenever `≥ 4 GiB` headroom exists, cutting `TOTAL_MEMCPY_MS` by **`-47.5%` (FL2VA)** to **`-56.0%` (Ref2VA)** and capturing CUDA Graphs across reused Spark steps `2, 4, 7`.

Interactive CUPTI stage flame graphs are archived in [assets/flamegraphs/](assets/flamegraphs/) ([RTX PRO 6000 stage evolution](assets/flamegraphs/rtx6000_flamegraph_evolution.html), [L40S `opt_v5b` final](assets/flamegraphs/l40s_opt_v5_final.svg), and [L40S quantization/4-step comparison](assets/flamegraphs/l40s_quant_step_compare.svg)).

## 4. Seam-free TileShare and 12-layer LightVAE

B200 `vLLM-Omni` decodes latents with a lightweight distilled 12-layer `LightVAE`, whereas stock `tela` ran the full 36-layer `ViT3D` VAE (`12.5 s` on L40S 10 s).

1. **FP8 ViT3D VAE attention + 4-phase alternating TileShare:** Enabling standard TileShare cut decode to `7.8 s` (`47.0 dB` PSNR), yet 100%-zoom chin/neck inspection caught a faint vertical seam at `x = 672` from fixed Voronoi tile ownership. Rotating tile boundaries across 4 alternating phases eliminated the seam **100% at 0.00 ms extra cost**.
2. **Dynamic 12-layer ConvRot-INT8 LightVAE (`--video-vae-decode`):** Added dynamic `num_layers` support to `video_vae.cpp` and a pure-NumPy converter (`minimax-h3-tela convert-lightvae`) that head-interleaves `to_qkv`, swaps `[up, gate] → [gate, up]` on `ff.w1`, and applies ConvRot-256 INT8 (`0.993–1.000` cosine alignment vs the 36L reference). On 10 s clips, decode drops **`2.75×`** (`7.91 → 2.85 s` on L40S; `4.33 → 1.6 s` on RTX PRO 6000) at **`38.7–38.9 dB` PSNR / `0.976` SSIM** and zero seams at `--vae-tileshare 4`.

## 5. Moving to Blackwell `sm_120a` (RTX PRO 6000)

An L40S caps out at 350 W TDP (`~410–430 TOPS` sustained). Moving the exact same INT8 workload to an **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`sm_120a`, 96 GB GDDR7, 600 W TDP, 188 SMs, `1,792 GB/s`, `$3.39/hr` GPU / `$3.52/hr` all-in at `2c/4G`) flipped the economics completely:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cold-start-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/cold-start-light.svg?v=1" />
    <img alt="Cold boot plus first 5s clip latency: B200 vLLM-Omni 176.0s ($0.410), L40S opt_v5b 44.3s ($0.028), RTX PRO 6000 before JIT fix 37.7s ($0.039), RTX PRO 6000 opt_sm120_v2 25.3s ($0.026)." src="assets/cold-start-light.svg?v=1" width="100%" />
  </picture>
</p>

- **Zero-PTX `120a-real` build + persisted `CUDA_CACHE_PATH`:** The initial `sm_120` build paid a **`+11.2 s` cold Job-1 JIT tax** (`29.6 s` vs `18.2 s` warm). Compiling `-DCMAKE_CUDA_ARCHITECTURES=120a-real` (zero PTX) and persisting `CUDA_CACHE_PATH` on the volume (`49/49` cache hits) dropped cold boot to **`6.88 s`** (`4c/8G`) and cold Job 1 to **`18.43 s`** — **`22.5×` faster boot** and **`15.8×` cheaper cold single-clip TTFC** than B200 `vLLM-Omni`.
- **Track A (Recommended — exact INT8 DiT + LightVAE-12L):** **`16.60 s`** (5 s B-Roll, `$0.0162`) · **`37.23 s`** (10 s B-Roll, **`$0.0364`**) · **`21.11 s`** (5 s Presenter) · **`42.25 s`** (10 s Presenter, **`$0.0413`**) · **`233.4 s` / `$0.228`** per 60 s lesson. B200 `vLLM-Omni` never overtakes it at any clip count $N \in [1, \infty)$.
- **Track B (Fastest — pre-baked 8-step v1.1 `NVFP4` + LightVAE-12L):** Uses Blackwell's native `e2m1` Tensor Cores (`nvfp4_gemm_120a.cu`) with the LoRA baked offline (`--lora none`, `20.1 GiB` VRAM), pushing 10 s B-Roll to **`33.91 s` (`$0.0331`, `1.83×` faster & `4.35×` cheaper than B200)** and 60 s lessons to **`213.5 s` (`$0.209`)** — crisp on B-Roll (`21.1 dB / 0.812` SSIM), with a minor framing zoom-out on Ref2VA presenters (visible in [Samples](#samples) below).

## 6. Summary

All measurements run on Modal with identical prompts, seeds, `1344×768` 24 fps resolution (`124 f` = 5 s, `243 f` = 10 s), and 48 kHz forced Spanish audio for `Ref2VA` presenters, billed at live Modal all-in rates (`GPU + $0.0000131/core/s + $0.00000222/GiB/s`):

| Configuration (Mode B, 8-step v1.1) | All-In $/hr | Cold Boot | 5 s B-Roll | 10 s B-Roll | 10 s Presenter | $/10 s B-Roll | 60 s Lesson* | vs B200 (10 s BR) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **RTX PRO 6000 · Track A INT8 + 12L (`2c/4G`)** *(Rec)* | `$3.52` | **`6.88 s`**† | **`16.60 s`** | **`37.23 s`** | **`42.25 s`** | **`$0.0364`** | **`233.4 s` (`$0.228`)** | **`1.66×` faster · `3.96×` cheaper** |
| **RTX PRO 6000 · Track B NVFP4 + 12L (`2c/4G`)** | `$3.52` | **`6.88 s`**† | **`14.83 s`** | **`33.91 s`** | **`38.92 s`** | **`$0.0331`** | **`213.5 s` (`$0.209`)** | **`1.83×` faster · `4.35×` cheaper** |
| **RTX PRO 6000 · Track A INT8 + 36L VAE (`2c/4G`)** | `$3.52` | `6.88 s`† | `17.74 s` | `39.77 s` | `44.95 s` | `$0.0389` | `249.0 s` (`$0.243`) | `1.56×` faster · `3.70×` cheaper |
| **L40S · `opt_v5b` + LightVAE-12L (`2c/4G`)** | `$2.12` | `13.6 s`† | `30.7 s` | `68.2 s` | `74.62 s` | `$0.0401` | `422.0 s` (`$0.249`) | **`3.59×` cheaper** |
| **L40S · `opt_v5b` Lossless 36L VAE (`2c/4G`)** | `$2.12` | `13.6 s`† | `32.2 s` | `71.9 s` | `79.19 s` | `$0.0423` | `446.0 s` (`$0.262`) | `3.41×` cheaper |
| **H100 · `opt_v4` (`4c/16G`)** | `$4.61` | `20.0 s` | `22.42 s` | `50.85 s` | `59.66 s` | `$0.0651` | `322.7 s` (`$0.415`) | `1.22×` faster · `2.21×` cheaper |
| **A100-80GB · `opt_v4` (`4c/16G`)** | `$3.01` | `18.0 s` | `40.27 s` | `94.86 s` | `111.77 s` | `$0.0792` | `603.0 s` (`$0.504`) | `1.82×` cheaper |
| **B200 · `vLLM-Omni` Prod (`8c/64G`, FP8 + LightVAE)** | `$8.38` | `154.6 s` | `21.39 s` | `61.90 s` | `65.47 s` | `$0.1441` | `378.5 s` (`$0.883`) | `1.00×` baseline |

<sub>*60 s Lesson = 4×10 s B-Roll + 2×10 s Presenter (warm). †Boot shown at `4c/8G` (`$3.64/hr`, +3.6%) for RTX PRO 6000 (`2c/4G` boots in `12.9 s`) and `4c/16G` for L40S (`2c/4G` boots in `20.5 s`).</sub>

## Quickstart

Pull the prebuilt `sm_120a` (RTX PRO 6000 Blackwell / RTX 5090) runtime image from GHCR and mount your models volume:

```bash
# 1. Prepare weights on your mounted volume (downloads base INT8 + Qwen3-VL + VAEs & pre-folds 8-step v1.1 LoRAs)
docker run --rm --gpus all -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" \
  ghcr.io/hectorrguez/minimax-h3-tela:sm120 \
  prepare-weights --models-dir /models --bake-int8

# (Optional) Convert your 12-layer LightVAE BF16 decoder to ConvRot-INT8 (pure NumPy, zero PyTorch)
docker run --rm -v "$(pwd)/models:/models" \
  ghcr.io/hectorrguez/minimax-h3-tela:sm120 \
  convert-lightvae --src /models/vae/lightvae-lite-h3-decoder.safetensors \
                   --out /models/vae/minimax_h3_lightvae_12layer_int8_convrot.safetensors

# 2. Launch the HTTP server with locked Mode B + LightVAE-12L
docker run --rm --gpus all -p 8765:8765 \
  -v "$(pwd)/models:/models" -v "$(pwd)/cache:/cache" -v "$(pwd)/outputs:/outputs" \
  ghcr.io/hectorrguez/minimax-h3-tela:sm120 \
  serve --listen 0.0.0.0:8765 --partition fl2va --lightvae
```

- **Building for other GPUs:** pass `--build-arg CUDA_ARCH=89-real` (L40S / L4 / RTX 4090), `90-real` (H100), or `"89-real;90-real;120a-real"` to `docker build` (or trigger `Publish Docker image to GHCR` via `workflow_dispatch`).
- **Track B (`NVFP4`):** pass `--bake-nvfp4` to `prepare-weights` and `--track nvfp4` to `serve`.

## Modal integration

Drop-in Modal worker pattern (e.g. for `edugenia-self-hosted-infra`) pulling directly from GHCR with lean container sizing:

```python
import modal

image = modal.Image.from_registry("ghcr.io/hectorrguez/minimax-h3-tela:sm120").entrypoint([])
vol = modal.Volume.from_name("edugenia-h3-tela-weights")

@app.cls(
    image=image,
    gpu="RTX-PRO-6000",
    cpu=4,          # 4c/8G ($3.64/hr): 6.9s boot for scale-to-zero burst
    memory=8192,    # or cpu=2, memory=4096 ($3.52/hr) for warm steady-state pools
    volumes={"/models": vol, "/cache": vol},
)
class H3Worker:
    @modal.enter()
    def start(self):
        from pathlib import Path
        from minimax_h3_tela import ServerConfig, TelaServer

        self.server = TelaServer(ServerConfig(
            models_dir=Path("/models/models"),
            cache_dir=Path("/cache/cache"),
            partition="fl2va",
            track="int8",
            lightvae=True,
        ))
        self.server.start()
```

## Samples

All outputs below were rendered on **Modal `RTX-PRO-6000` (`opt_sm120_v2` Track A INT8 + LightVAE-12L, Mode B, `1344×768`, 24 fps)**.

| 10 s B-Roll (`FL2VA`, `37.23 s` · `$0.036`) | 10 s Spanish Lip-Sync Presenter (`Ref2VA`, `42.25 s` · `$0.041`) |
|---|---|
| ![10s B-Roll preview](assets/samples/broll_preview.webp) | ![10s Spanish presenter preview](assets/samples/presenter_preview.webp) |
| [Full 1344×768 MP4 (3.4 MB)](assets/samples/broll_10s_rtx6000_trackA_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_fl2va_10s_contact_sheet.png) | [Full 1344×768 MP4 + 48 kHz audio (4.2 MB)](assets/samples/presenter_10s_rtx6000_trackA_int8_lightvae12.mp4) · [Contact sheet](assets/samples/rtx6000_ref2va_10s_contact_sheet.png) |

**100%-zoom native pixel parity (`280×280` crops from `1344×768`, frame 120):** Columns 1–3 (`Baseline INT8 36L` → `Track A v2 36L` → `Track A v2 + 12L LightVAE`) are visually indistinguishable on brass microscope detail, skin pores, eyes, and lip articulation (`38.72 dB` / `0.9753` SSIM VAE parity, zero tile seams). Column 5 (`Track B Baked NVFP4 + 12L`) stays crisp with a slight framing zoom-out on Ref2VA.

![100%-zoom RTX PRO 6000 visual parity crops](assets/samples/rtx6000_100pct_detail_crops.png)

## Tried and dropped

<details>
<summary>Every optimization above was kept only if it beat the baseline in a same-GPU A/B with verified visual parity. These were measured and rejected.</summary>

- **4-Step Turbo (`v1.3` FL2VA / `v1.0` Ref2VA):** Auto-disables TaylorSeer (`steps < 5`), so it executes 4 full DiT steps vs 5 computed steps in 8-step Mode B (saving only `~5 s`) while introducing ~15° jaw skew, closed eyes, double-tube microscope artifacts, and catastrophic reference breakdown (`13.96 dB`) without Mode B.
- **L40S `dit=w4a8` and `:branch` `dit=w4a4`:** `w4a8` uses the same 733 TOPS `mma_s8` unit as `INT8` while paying INT4 unpack, group rescale, and rank-32 BF16 SVD overhead (`+7%` baked / `+24–29%` with `:branch` slower than `INT8`). Zero-branch baked `w4a4` saved `13–19%` on L40S at the cost of visibly softer 10 s detail (`edge_sharpness 3.23` vs `3.83`).
- **Runtime `:branch` LoRA `NVFP4` (`44.86 s`) and `NVFP4A8` (`59.22 s`) on RTX PRO 6000:** Both were slower than Track A INT8 (`37.23 s`) because the runtime BF16 branch tax outweighed FP4 MMA gains. Only pre-baked `--lora none` NVFP4 (`33.91 s`) beat INT8.
- **`Stages=4` and `SmallN` (`128×128×64 Stages=5`) GEMMs on L40S:** Beat `Stages=3` by `+6–21%` in isolated synthetic microbenchmarks, but regressed all three GEMM kernels by `+2.58 s` under real sustained 350 W TDP-capped DiT runs.
- **3-stage `exact_sparse_kernel` on L40S:** Grew SMEM from `33.8 KB → 50.7 KB`, cutting occupancy from `2 CTAs/SM → 1 CTA/SM` and regressing Spark by `+3–4 s`.
- **Standard TileShare and early start layers (`ts2`/`ts3`):** Fixed Voronoi ownership left a faint vertical seam at `x = 672` even at `47.0 dB` PSNR; starting earlier than layer 6 (36L) or layer 4 (12L) re-introduced nose/chin seams. Replaced with 4-phase alternating TileShare.
- **Mode A (dense Step 0, top-k `0.15 → 0.10`):** Cost `+14.5 s` per 10 s clip on L40S with no perceptible quality gain on Edugenia workloads; retired in favor of Mode B.
- **`--quant vae-video-dec=int4` on `sm_120`:** Cut 36L VAE `-29%` on L40S (`44 dB / 0.987` SSIM, `+8–15 s` cold quantize tax), but `s4x4` MMA is removed on `sm_90+`, and `LightVAE-12L` is both faster (`2.75×`) and incurs zero cold-boot quantize lag.
- **64 GiB RAM / 8 CPU Modal containers:** Added `+$0.89/hr` of non-GPU billing with zero inference speedup over `2c/4G` (`+$0.13/hr`) or `4c/8G` (`+$0.25/hr`).

</details>

## License

- The wrapper package (`minimax_h3_tela/`), CLI, tests, `Dockerfile`, workflows, and documentation in this repository are licensed under the **MIT License** ([LICENSE](LICENSE)).
- `cpp/optimize.patch` and the compiled `tela` binaries packaged in the GHCR container images are derivative works of [sfumato-ai/tela](https://github.com/sfumato-ai/tela) and remain subject to the **Sfumato Source-Available Community License v1.0** ([LICENSE-TELA](LICENSE-TELA)), which is free for personal, academic, and commercial use under `$1M` annual gross revenue and `< $1M` cumulative external funding (see Section 3 of `LICENSE-TELA` for entities at or above that threshold).
- Pretrained model weights (MiniMax-H3, Qwen3-VL, LightX2V Turbo LoRAs, and LightVAE) remain subject to their respective original licenses and are not redistributed in this repository or container image.
