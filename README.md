# tela-rocm-rust

[English](README.md) | [简体中文](README.zh-CN.md)

A **Rust + HIP** inference pipeline for MiniMax‑H3 with two supported AMD targets.

| System and GPU | Supported workload |
|---|---|
| Windows 11 x64, ROCm 10.2, Radeon RX 7900 GRE 16 GB (`gfx1100`) | H3 images and video with generated stereo audio |
| Linux, ROCm/HIP, Radeon RX 6900 XT 16 GB (`gfx1030`) | [H3 text-to-image with `tela-image`](docs/gfx1030.md) |

It was written from scratch against the MiniMax‑H3 algorithm and validated
numerically against a local reference implementation and ComfyUI. The local
upstream reference snapshot (`reference/`) is **not included in public
distributions** and is not relicensed by this project.

## Public release notes

- **Hardware scope.** The Linux target uses INT8 DOT4 and BF16 attention.
  WMMA, Comfy Kitchen and the accelerated video paths require `gfx1100`.
  Linux `gfx1030` support covers text-to-image only. Other cards and OS/GPU
  combinations are unverified. NVIDIA/CUDA is unsupported.
- **Model weights are not bundled.** Obtain the MiniMax‑H3 checkpoints, Qwen
  text encoder/tokenizer, VAE weights and any optional LoRA/upscaler weights
  yourself from their upstream publishers, and comply with their licenses. Point
  the engine at them with `TELA_MODELS` / `TELA_TOKENIZER` or the CLI flags
  shown below. No checkpoint weights are redistributed here.
- **Capability validation is reported honestly.** `doctor --json` marks
  `device_validated: false` for capabilities whose real-GPU/model acceptance is
  still pending (for example the opt-in `video_inpaint`, `video_extend`,
  `video_dub` and `video_upscale` routes; only offline CPU/host logic and
  synthetic FFmpeg checks have been run for those). Treat such routes and
  experimental flags as unvalidated until the documentation records target-GPU
  results.
- **Build and offline tests.** Build with `cargo build --release --locked` in
  `tela-hip`. CPU tests can run offline:
  `cargo test --offline --locked --manifest-path tela-core/Cargo.toml --lib` from
  the repository root. Generate the public ConvRot fixture once with
  `python3 tools/make_convrot_fixture.py` (NumPy). Other integration tests that
  read numerical fixtures under `reference/fixtures/` require those local
  fixtures (not part of the public export); GPU tests need `TELA_GPU=1`, the
  ROCm SDK and model paths.
- **License, modifications and upstream source.** This project is distributed
  under the Sfumato Source-Available Community License 1.0; see `LICENSE`,
  `MODIFICATIONS.md`, `NOTICE` and `THIRD_PARTY_NOTICES.md`. This is a
  source-available license, not an OSI-approved open-source license. Legal
  entities meeting or exceeding its Revenue or Funding Threshold (USD $1,000,000
  annual gross revenue or total cumulative external funding) require a separate
  commercial license from the licensor. This repository is a ROCm/HIP
  re-implementation in Rust of the `sfumato-ai/tela` model math and CLI/protocol
  semantics, not a fork of the upstream C++/CUDA source; modifications are
  recorded in `MODIFICATIONS.md` (upstream license section 4(b)) and downstream
  redistribution remains subject to the same license. Model weights are not
  distributed here and remain subject to their own licenses.
  `tela-hip/csrc/comfy_kitchen/` is Apache-2.0 from Comfy Kitchen with its
  upstream `LICENSE`/`NOTICE` retained. Public distributions exclude
  `reference/` (upstream source under a source-available license) and model
  weights. This project is not affiliated with or endorsed by Sfumato AI.

See the [engine architecture](docs/引擎架构与验证.md), [generation checklist](docs/生成适配清单.md) and [Windows measurements](docs/ROCm10-DiT验证.md).
The [AMD Studio fork](https://github.com/tom8zds/Tela-H3-Studio/tree/feat/rocm-engine) now reuses one local Rust worker across image tasks. With a 2 GiB host cache, subsequent 512² renders of the same prompt took 6.58–6.65 s through Studio, including all six Euler steps. The initial request took 50.73 s.

## Known verification results

The following results were observed on the target Windows 11 / Radeon RX 7900 GRE
16 GB (gfx1100) / ROCm 10.2 machine with the official checkpoints. Video and
upscale entries are functional acceptance runs at small sizes and low step
counts (typically 22 frames, 2 Euler steps, seed 12345), not quality or
throughput benchmarks; `--size` and frame counts are listed where relevant.
Unlisted routes have offline CPU/host tests only, and `doctor --json` continues
to report `device_validated: false` for routes whose broader GPU/model
acceptance is still pending.

| Feature | Test configuration | Observed result |
|---|---|---|
| Image render (baseline) | 512², 6 Euler steps, cold start | 45.59 s total, 4.51 s sampling |
| SeedVR2 3B video latent refine | LMS split, 24 frames | 57.2 s |
| SeedVR2 3B still image | 128×128 → 256×256 PNG | 4.37 s / 4.6 s (CLI / Studio) |
| RelayVSR still image (CLI) | 128×128 → 256×256 PNG | 8.20 s |
| RelayVSR still image (Studio) | 256×256 PNG | 4.4 s |
| Chained upscale after video generation | RelayVSR / SeedVR2 3B, 64→128, 22 frames, original audio | 55.0 s / 39.8 s |
| Chained upscale (Studio) | 512×512, 22 frames | 69.7 s |
| FaceFix video inpaint | 128×128, 22 frames, crop 32,32, 64×64 render → 512×512 | 44.3 s |
| FaceFix video inpaint (Studio) | 256×256, 22 frames, crop 48,48, 160×160 render → 512×512 | 44.6 s |
| RefMod build (`tela refmod`) | 256×256 PNG reference, `f32` | 2.0 s; 25,000 B, format v4, tokens=64 |
| RefMod render (`--refmod` with FL2VA + first frame) | 256×256, 22 frames, 2 steps, seed 12345 | 52.8 s CLI / 46.0 s Studio; outputs byte-identical |

Offline host checks run on Linux with gfx1100 cross-build settings:

| Check | Result |
|---|---|
| `cargo test --offline --locked -p tela-core --lib` | passed |
| `cargo test --offline --locked --lib` (`tela-hip`) | 170 passed, 112 ignored |
| `cargo test --offline --locked --bin tela-image -- studio` | 36 passed |
| `cargo test --offline --locked --bin tela-image -- refmod` | 17 passed (with `ffmpeg`/`ffprobe` on `PATH`) |
| `cargo build --offline --locked --bin tela --bin tela-image` | rc=0 |
| Studio ROCm Python tests / Node UI+i18n tests | all passed |

## FL2VA and Ref2VA video

Build `tela` in `tela-hip`. Set `TELA_MODELS` to the existing model root and
`TELA_TOKENIZER` to the Qwen 2.5 tokenizer directory. The native engine needs
an H3 grouped INT4 video checkpoint, the original INT8 Qwen3-VL text encoder,
the INT8 ConvRot video VAE, and the FP32 audio VAE for generated sound. Use
FFmpeg with libx264 and AAC on `PATH` or supply `--ffmpeg FILE`.

```powershell
cargo build --release --locked --bin tela
.\target\release\tela.exe render --models $env:TELA_MODELS `
  --checkpoint minimax-h3-fl2va-int4.safetensors `
  --prompt 'A single orange tabby cat walks steadily from left to right across a garden path, full body, natural gait, steady camera, soft outdoor ambience.' `
  --size 256x256 --frames 24 --steps 25 --sampler euler --shift 6/3 --cfg 1 `
  --audio generate --seed 12345 --preview on -o garden.mp4
```

Use `--audio none` for silent H.264. `--frames` greater than one selects video.
The output rate is 24 fps. The engine samples on the next `5 + 17n` grid and
trims both tracks to the requested frame count. `--preview-dir DIR` saves one
central latent thumbnail per step. The final video uses the complete 36-layer
video VAE. In the CLI and the Studio fork, FL2VA accepts a prompt, a first
frame, a last frame, or both anchors (`--first-frame`, `--last-frame`). For
Ref2VA pass up to nine ordered images and one optional visual guide video
using repeated `--ref` flags. Video guides require ffprobe. Their audio is
ignored. The default guide area is `0.23mp`. To reproduce the small guide
benchmark use `--ref cat.png:match --ref garden.mp4:0.0625mp`.
The resident image worker and image HTTP routes remain image-only.
See [video setup and measurements](docs/H3视频生成.md) for model overrides,
limits and validation. Start with a short clip. Full-sequence attention is
expensive for large frame grids. The CLI accepts `1280x720` and `720x1280`
by sampling a 736-pixel short edge and cropping eight pixels from each side.
See the [720p block profile and cross-GPU protocol](docs/视频720p性能.md)
for experimental attention settings and the limits of the measurements.
The [25-step video profile](docs/视频25步性能.md) tracks full renders of a
five-second 1312×736 clip with generated audio on the RX 7900 GRE. The first
milestone is 600 seconds and the long-term goal is 300 seconds. Both include
model loading through MP4 output and exclude queue time.

### Native video inpaint, extend, dub and RelayVSR upscale

The same `tela render` entry also exposes four mutually exclusive opt-in video
routes. None of them changes the default FL2VA/Ref2VA video path, the Swap,
Edit or Ref2VA remake routes, or the still-image renderer; an image `--canvas`
keeps the still-image route and video `--canvas` never enters it.

- **Video inpainting**: `tela render --canvas VIDEO [--mask IMAGE|VIDEO[:invert][:grow=N][:feather=N]] [--denoise F in (0,1]] ... -o out.mp4`. The canvas must be a video; sampling uses the internal `5 + 17k` grid with last-frame padding, while delivered video, composite and locked canvas audio are trimmed to the requested frame count. See [video inpainting](docs/视频局部重绘.md).
- **Continuation**: `tela render --extend <path>[:<frames>][:at=<idx>][:no-audio] --prompt TEXT --frames N -o new-clip.mp4`. The continuous tail context is a reference condition; the delivered file contains only the newly sampled `N` frames. `:soft`, `--lora`, video presets, step caches, keyframes and `--ref` are rejected. See [video continuation](docs/视频续写.md).
- **Lossless video dub**: `tela render --dub VIDEO --prompt TEXT --audio generate [--size WxH] -o out.mp4`. A new soundtrack is sampled from the fixed source video condition and the source H.264/HEVC video stream is copied packet-for-packet with `-c:v copy`. `--audio none|forced|auto`, `--frames`, `--extend`, `--canvas`, `--upscaler` and other modifiers are rejected. See [video dub](docs/视频无损配音.md).
- **RelayVSR video and still-image upscaling**: `tela render -i VIDEO --upscaler relayvsr[:x2|x4][:quant=auto|int8|bf16][:detail=0..1][:interval=N][:seed=N][:vae=FILE] -o NEW.mp4` and `tela render -i IMAGE --upscaler relayvsr|relayvsr-x2|relayvsr-x4[:modifiers] -o NEW.png|jpg|jpeg|webp`. Standalone RelayVSR video inference preserves frame rate and audio; still images are decoded/encoded in-process (PNG/JPEG/WebP, exact x2/x4 size, single keyframe/Flash frame). SeedVR2, video/image path mixing, `--frames` and generation-model options are rejected on the standalone path. See [RelayVSR video/image upscaling](docs/RelayVSR视频超分.md).

All four routes are mutually exclusive (`--canvas VIDEO`, `--extend`, `--dub`
and `--upscaler`), validate their own sizes, frame grids, options and
`--vram-budget`, and use `TELA_FFMPEG`/`TELA_FFPROBE` consistently. Conflicting
or unsupported combinations fail during CLI parsing/preflight with a non-zero
exit. `doctor --json` reports `video_inpaint`, `video_extend`, `video_dub` and
`video_upscale` with their limits and keeps `device_validated: false` for all
four: only CPU/offline builds, host logic and synthetic FFmpeg media checks
have been run; real gfx1100 GPU/model/material acceptance is still pending.

### Optional H3 video acceleration on gfx1100

The default remains 25 Euler steps without a step cache or external adapter.
To use a distilled adapter, replace the sampler settings in the example above.
Choose a matching INT4 checkpoint and one of the following recipes.

| Workflow | Adapter or cache | Sampler settings |
|---|---|---|
| FL2VA text or keyframes | `--lora minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors:1:branch` | `--sampler euler --steps 8 --shift 6/3 --cfg 1 --step-cache off` |
| Ref2VA with `--ref` | `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch` | `--sampler lcm --steps 6 --shift 12/3 --cfg 1 --step-cache off` |
| FL2VA text or keyframes | Same LightX2V adapter as above | `--video-preset lightx-fast` (experimental eight-step route, approximate LoRA and VAE) |
| FL2VA text or keyframes | No adapter | `--video-preset czx15` (15 explicit Euler intervals, no Spark) |
| FL2VA text or keyframes | No adapter | `--video-preset czx15-fast` (experimental CZX with CK dense warmup and SOL) |
| Ref2VA with `--ref` | Same Pika Flex v1 adapter as above | `--video-preset pika-fast` (experimental six-step LCM with CK dense warmup and SOL) |
| Base FL2VA or Ref2VA | `--lora none --step-cache taylor --step-cache-thresh 0.15` | `--sampler euler --steps 25 --shift 6/3 --cfg 1` |
| Base FL2VA or Ref2VA | `--lora none --step-cache tea --step-cache-thresh 0.15` | `--sampler euler --steps 25 --shift 6/3 --cfg 1` |

The two experimental staged presets start with tiled dense INT8 attention
for 3 of 15 steps (CZX) or 2 of 6 steps (Pika). Sequences below 12,288
joint tokens stay dense. Larger sequences switch to CK SOL Tiled. Both
use batched video decoding. They preserve their sampler schedules and can
change image and audio quality. Both passed the gfx1100 block transition
checks. Pika completed an end-to-end two-reference comparison, while CZX
still needs a matched full render. See the [measurements](docs/H3视频生成.md#pika-六步水杯双参考对照).

Use `video-check --models DIR --checkpoint FILE --lora FILE:1:branch` for a
read-only inventory. Experimental `TELA_VIDEO_LORA_GEMM=vector128` and
`TELA_VIDEO_ROPE=wave` select the ordered vector branch and fused QKV path.
Unset both to restore `ordered` and `split`. To restore the base schedule,
remove `--video-preset`, `--knots`, `--step-cache-alpha` and `--step-cache-thresh` and pass `--lora none --step-cache off --sampler euler --steps 25 --shift 6/3 --cfg 1`.
The [video guide](docs/H3视频生成.md) separates first-sigma measurements from
end-to-end speed and quality checks.

### Attention and projection choices

The experimental video modes `--quant attn=ck-int8`, `--quant attn=ck-int8-tiled`,
`--quant attn=ck-sol` and `--quant attn=ck-sol-tiled`
use [Comfy Kitchen v0.2.41 HIP kernels](tela-hip/csrc/comfy_kitchen/README.md)
on gfx1100. These modes change attention numerics. SOL also approximates
some video-to-video interactions. Both tiled versions store each 64-key V
block contiguously. The two `ck-int8` modes remain dense. The step count and text encoder stay unchanged.
Windows gfx1100 uses `TELA_VIDEO_GEMM=rank4x4` by default. This reuses
activations across four low-rank components without changing weight storage.
Set `TELA_VIDEO_GEMM=vector` to roll back. Both panel layouts are opt-in on
`gfx1100`: `TELA_VIDEO_GEMM=panels` reorders INT4 weights, and
`TELA_VIDEO_GEMM=panels-qs` also writes INT8 activations and FP32 scales
in the order consumed by WMMA. The latter requires group size 256 for all
200 projections. `video-check` reports `dit_memory_estimate.gemm`. To match
the five-second block test use `TELA_VIDEO_CHUNK=4096`; switching the GEMM
alone does not change chunking, attention or sampling. Set
`TELA_VIDEO_GEMM=rank4x4` to restore the Windows gfx1100 default.
See [TPES](benchmarks/README.md) for `video-compute`, `video-kitchen` and
`video-projections`.
The [Remake comparison](docs/多参考替换性能.md) uses a separate workflow.
`TELA_VIDEO_CHUNK=auto` (default) maximizes resident blocks and normally
prefers larger projection tiles on ties. `off` retains full-length projections.
With any of the four CK modes on gfx1100, `TELA_VIDEO_CK_COMPACT=1`
stores packed V in the consumed BF16 Q allocation. The opt-in `2` layout
also stores packed K there. `TELA_VIDEO_CK_COMPACT=3` additionally reuses
preprocessing scratch for the SOL route list. Dense CK still uses `kv` at
setting `3`. Compact layouts tile input/output projections to fit and favor
a smaller workspace down to 4,096 rows on equal residency. Use `2` to
restore separate SOL scratch, `1` for V only, or unset the variable / use
`0` for the original layout (default). `video-check` with `--free-mib` and
video profiles report the effective `ck_packing` (`separate`, `v`, `kv` or
`kv-live`).
The setting does not select CK attention or change its routing policy.
The separate [Remake diagnostics](docs/Remake视觉条件.md) can plan reference
geometry, encode a video guide and ordered sheets, or request a single
conditioned evaluation. Small Swap and Edit INT4 probes have passed on the
target card. On gfx1100 the engine exposes explicit `remake-swap` with
`--swap-engine viggle_swap|viggle_edit|ref2va`, shared `doctor` capabilities
(`swap_engines`) and per-engine model probing; Studio UI integration and
identity verification are still pending.

## Choosing a render mode

Use the full six-step Euler schedule for H3 Image. Run `tela-image serve`
for [HTTP clients](#http-daemon) or `tela-image --session` for [local JSON
requests](#resident-image-sessions). Both use a [shared host cache](#host-ram-budget)
and keep the DiT and VAE on the GPU when space allows. On the target RX 7900 GRE,
`3360fd4` rendered a 512² image in 45.59 s from a cold start, including 4.51 s
for six Euler steps. A separate masked edit test at strength 0.75 took 3.09 s
on a warm canvas and prompt, using three intervals. See [target results](docs/ROCm10-DiT验证.md).

The [Tela Performance Evaluation System (TPES v0.1)](docs/Performance-Evaluation-System.md) defines the image baseline, cache states, timing boundaries and quality checks for comparing runs.

See the [2 MP single-reference profile](docs/图像2MP性能.md) for the first request, warm reuse, actual row counts and the image workspace comparison. `TELA_IMAGE_PROFILE=1` emits stage times and cache deltas for each image request.

On Windows `gfx1100`, Qwen defaults to `TELA_QWEN_READ=parallel` for both images and video. This uses two independent file readers, not concurrent GPU jobs. Set `ordered` for one reader with buffer reuse or `original` to restore the prior read order and allocations. Windows `gfx1100` image renders now use compact scratch and fused GEMM by default with the Pipeline backend. Set `TELA_IMAGE_COMPACT=0` or `TELA_IMAGE_FUSED_GEMM=0` to opt out independently. Windows `gfx1100` images now default to **BF16 WMMA**. Use `--quant attn=bf16` for the earlier Flash output or set `TELA_IMAGE_WMMA_ATTN=0` for the whole worker with `TELA_INT8_ATTN` unset. The same seed can produce different pixels across attention implementations. For the video defaults and rollback switches see the [video profile](docs/视频25步性能.md). DiT preload lookahead remains off. `tela render --quant attn=bf16-compensated` is an experimental image option that uses a second BF16 WMMA product for softmax rounding residuals. Its generated pixels can differ from the default.

## What works

| Stage | Implementation | Notes |
|---|---|---|
| Text tower (Qwen3‑VL 32B, 50 layers) | HIP INT8 ConvRot, RMSNorm, causal GQA and SwiGLU | Original INT8 checkpoint, streamed by layer |
| Token refiner | HIP BF16 weights and FP32 accumulation | Two blocks, no RoPE |
| DiT (50 blocks × 6 steps) | int8 ConvRot WMMA GEMM + flash attention | 512², 4.51 s sampling on `3360fd4` |
| Image VAE (24 layers) | fp16 rocWMMA‑free SIMT kernels, tiled decode | 512²: 0.35 s decode |

Verified against ComfyUI's own VAE + attention: same latent decodes at **PSNR ≈ 55 dB**.

## Status / roadmap

`docs/GPU化进展与遗留.md` is the working log (Chinese): measurements, dead ends,
and the remaining gaps. Highlights:

- weight cache with admission control (`tela-hip/src/tier_cache.rs`), nibbles stay
  resident in VRAM, blocks preloaded before sampling;
- tiles are 32 pixels: VAE 16× + 2×2 DiT patch, so sizes round up to a multiple of 32;
- the original LDS GEMM probe wrote four rows past its buffer at 2060 rows.
  The corrected kernel passed the same shape on Windows ROCm 10.2 without a
  driver timeout. Windows gfx1100 image builds now use a faster double-buffered pipeline,
- the optional H4 transform reduced sampling from 12.66 s to 7.95 s for one
  512² comparison with identical PNG pixels. At 2060 rows the optional int8
  attention measured 3.802 ms versus 53.965 ms for flash with 1.16% relative
  L2 error on synthetic input. See [target results](docs/ROCm10-DiT验证.md).

## Layout

```
tela-core/        CPU reference: tokenizer, text encoder, refiner, block math, sampler
tela-hip/         HIP kernels (csrc/*.hip), device runners, CLI binaries
  src/bin/tela_image.rs   end-to-end image pipeline
tools/            fixture generators, comparisons against ComfyUI
reference/        internal-only upstream tela source + numerical fixtures (excluded from public export)
docs/             model/format notes and the GPU bring‑up log
```

## Running

### Linux RX 6900 XT

From the repository root, point `HIP_PATH` at the ROCm installation. Set
`HIP_HEADERS` to the directory containing `include/hip` if installed separately.
Linux builds default to `gfx1030`. To select it explicitly, export
`HIP_OFFLOAD_ARCH=gfx1030`. Cargo rebuilds the HIP kernels when this changes.

```bash
export HIP_PATH=/opt/rocm
export LD_LIBRARY_PATH="$HIP_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --release --locked --manifest-path tela-hip/Cargo.toml --bin tela-image
# Run separately on an idle RX 6900 XT (HIP device 0). Requires Python 3 and NumPy.
tools/check-rdna2.sh
```

Set `TELA_TOKENIZER` to an external Qwen tokenizer directory containing `vocab.json`
and `merges.txt`. The [RX 6900 XT guide](docs/gfx1030.md) lists the three required
checkpoints and gives a reproducible two-request session for each image size.

### Windows RX 7900 GRE

Windows defaults to `gfx1100`. Use the ROCm 10.2 SDK (`HIP_PATH`) and the model files.

```
TELA_IMAGE_DIT=<minimax_h3_image_pruned_w4a8.safetensors> \
TELA_TEXT_ENCODER=<qwen3vl_32b_minimax_h3_int8_convrot.safetensors> \
TELA_IMAGE_VAE=<minimax_h3_image_vae_fp16.safetensors> \
TELA_TOKENIZER=<comfy/text_encoders/qwen25_tokenizer> \
cargo run --release --bin tela-image -- \
  --prompt "two cats on a cat tree" --width 1088 --height 1920 --blocks 50 --out cats.png
```

Tests: `cargo nextest run --release` in `tela-core` (always) and `tela-hip`
(GPU tests need `TELA_GPU=1` plus the model paths above). Offline CPU checks:
`cargo test --offline --locked --lib` in `tela-core`. Tests that read
`reference/fixtures/` are skipped or need locally generated fixtures when that
directory is absent from a public export.

Diagnostics: `TELA_BLOCK_TRACE=1` prints per‑phase block timings.

## Initial noise and reproducibility

`tela-image`, `render-preview` and `render-preview-gpu` default to
`--noise gaussian --seed 12345`. Gaussian uses a fresh ChaCha12 stream and
standard normal samples with mean 0 and variance 1. It accepts the full unsigned
64-bit seed range, including zero. Specify a different seed for another sample.
The same numeric seed in ComfyUI can produce different pixels because PyTorch
uses a different random stream and sampling implementation.

For renders from `de03cfc` and earlier with seed 12345, pass
`--noise uniform --seed 12345` to reproduce the legacy xorshift sequence in
[-1, 1]. Uniform accepts unsigned 32-bit seeds only. The choice of noise and
seed never affects the prompt cache key. Record both for image comparisons.

## ROCm 10.2 experiments (Windows, gfx1100)

Run the following in PowerShell from the repository root. The comparison uses
synthetic bf16 inputs and needs no model files. It compares every int8 code and
row scale and reports median times for rotation plus quantization after warm-up.

```powershell
. .\rocm-env.ps1
if ($ROCM_VER -ne '10.2') { throw 'Expected the ROCm 10.2 SDK' }
Set-Location tela-hip
$env:TELA_GPU = '1'
cargo test --release --test convrot_h4 -- --include-ignored --nocapture --test-threads=1
```

Windows gfx1100 builds of `tela-image` default to the four-stage H4 transform
for the standard DiT ConvRot basis. Set `$env:TELA_FAST_ROT = '0'` to use the
dense matrix. Other targets and external library callers keep the dense default.
Both variants compute in f64 and share the same row quantizer. The order of
addition changes, so check real-model output as well as the synthetic tests.

For the experimental dense **int8 attention** path run the two commands below
from the same `tela-hip` directory, with `TELA_GPU=1`. Run the second only after
the tail and head checks pass.

```powershell
cargo test --release --test attn_int8 tails_and_heads -- --nocapture
cargo test --release --test attn_int8 dit_shapes -- --ignored --nocapture
```

`tela render --quant attn=int8` explicitly selects experimental INT8 for the DiT.
Windows `gfx1100` images and videos use `attn=bf16-wmma` with BF16 products and FP32 accumulation.
Other targets retain `attn=bf16`. An explicit image attention selection
wins over the environment. `doctor --json` reports `capabilities.image_attention_default`.
INT8 uses the rotation scratch or the QKV buffer in compact mode.
The comparison includes K centering, Q/K rotation, packing,
int8 WMMA for both products and FP32 online softmax. Timing uses synchronized
medians over five runs after warm-up, excluding allocation and host transfers.
The `< 0.03` relative L2 check on synthetic data is a smoke test. For model
validation compare the same prompt, seed and sampler with only one switch
changed at a time. Use `--quant attn=bf16` for the historical Flash baseline.

`$env:TELA_REG_GEMM = '1'` selects register reuse for the four DiT projections.
It runs on complete 64×128 tiles with the existing 64-row padding. It has no
LDS staging or block barriers. Compare all int32 outputs with the original
WMMA path before trying it in `tela-image`. Benchmarks average five synchronized
launches after warm-up. Run the small test first, with `TELA_GPU=1`.

```powershell
cargo test --release --test gemm_register register_tiles -- --nocapture
cargo test --release --test gemm_register register_dit -- --ignored --nocapture
```

See [ROCm 10.2 target comparisons](docs/ROCm10-DiT验证.md) for the pinned
upstreams and an image A/B run with `--seed 12345` (the default). Unset
`TELA_BLOCK_TRACE` for performance comparisons. Tracing synchronizes each phase.

## Reusing a prompt across seeds

Set `TELA_PROMPT_CACHE_DIR` to a local, user-private directory to reuse the
text tower and refiner output across invocations. The default is off. Example
in PowerShell after setting the model variables and building `tela-image`.

```powershell
$env:TELA_PROMPT_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'tela\prompt-cache'
foreach ($seed in 12345,12346) {
    .\target\release\tela-image.exe --prompt 'two cats on a cat tree' --size 512 --seed $seed --out "cats-$seed.png"
}
```

A `prompt_cache=hit` loads only the exact f32 conditioning tensor. Noise,
sampling, and VAE decoding run for each image. Tokenization still runs. The key
covers the resulting IDs in order, text layer count, cache format version,
and the canonical paths, sizes and modification times of both the encoder and
DiT files. Clear the cache if replacing weights while preserving all three file
attributes. Size and SHA-256 are checked on read. Cache I/O failures fall back to
live encoding. Entries contain prompt-derived data and persist until removed.
Unset `TELA_PROMPT_CACHE_DIR` to bypass both reads and writes. Video tasks
use a separate cache key that also includes positions, tags, and all visual
features supplied to Qwen. Video reference encoding still runs on each task.

## Live terminal progress and previews

`tela-image` shows tokenizer and GPU setup, prompt conditioning, DiT preload,
sampling, VAE load/upload/decode and wall time. Text and DiT load speeds count
completed projection weight bytes per elapsed second, including processing.
These are effective rates. File mapping is reported separately. Step summaries
include sigma, step time, average steps/s and the estimated time left in sampling.

```powershell
.\target\release\tela-image.exe --prompt 'two cats on a cat tree' --size 512 --preview auto --preview-dir cats-steps --out cats.png
```

The default `--preview auto` prints a color half-block image after every step
on compatible terminals and a grayscale ASCII image on plain terminals. Use
`--preview ansi`, `--preview ascii` or `--preview off` to override. Diagnostics
and previews go to stderr. In auto mode a redirected stderr contains line-based
progress and no terminal images. `--preview-dir` independently saves `step-01.png`
through `step-06.png` at 1/16 resolution for a six-step run. Use a separate directory per render to avoid replacing files or retaining stale steps.
Each preview projects the step's 24-channel clean latent estimate to RGB using
the MiniMax H3 calibration from `patientx-cfz/comfyui-rocm` (`2df27575`,
`comfy/latent_formats.py`). Only the final output runs the full VAE.

## Resident image sessions

Use `--session` to render sequentially in one local process. The tokenizer,
DiT mapping, GPU blocks and VAE weights can stay alive. Recently used prompt
conditions are cached in RAM independently of `TELA_PROMPT_CACHE_DIR`. A new
sequence runs conditioning or uses the optional disk cache. The sampler state,
noise and activation buffers are per image. Before each phase the session can evict
blocks for working space. `session reused=` and per-image disk loads report
what stayed resident. Restart after replacing any model file.

```powershell
@'
{"prompt":"two cats on a cat tree","seed":12345,"out":"one.png","dump_latent":"one.bin"}
{"prompt":"two cats on a cat tree","seed":12346,"out":"two.png","dump_latent":"two.bin"}
'@ | .\target\release\tela-image.exe --session --size 512 --preview off
```

The same commands can be entered interactively as one JSON object per line.
Each object requires `out`. It can also override `prompt`, `seed`, `noise`,
`steps`, `solver`, `preview`, `preview_dir`, `dump_latent`, `refs` (ordered local file paths), `ref_edge`, `canvas`, `mask` (CLI suffixes), `denoise` and `diff_diffusion`. Keep size, layer counts and weight
selection fixed for the session. `exit` or EOF releases the weights.

## Experimental denoising schedules and GEMM

`--steps 6` uses the full PDD grid. `--steps 5` uses grid indices
`0,1,2,4,5,6` and `--steps 4` uses `0,1,3,5,6`. The solver spans the matching
sigma intervals and combines the corresponding output heads by interval width.
All image schedules default to `euler` as in upstream H3 Image. Use
`--solver res_multistep` to compare the previous integrator. The refiner now
uses Q/K normalization without position rotation, as in tela and ComfyUI.
This changes prompt conditioning and invalidates old disk cache entries. The
Qwen tower and the joint DiT retain their original positional encoding.
Shortened schedules can change composition and detail. Each displayed preview still
corresponds to one solver update.

`--forecast audit` keeps all six evaluations and logs the relative L1 error
of predicting clean latents from the preceding two real observations. A numeric
`--forecast` value in [0,1] permits one predicted update at step 4 or 5 when
the preceding measured error is at most that value. A failed gate runs the
full model. No forecast can replace the final step. This heuristic does not
verify the current prediction and can affect image quality. It is disabled
by default and only available on the six-step grid. Use audit results to
choose experiments. Confirm content and fidelity over multiple seeds.

`tela-image` on Windows gfx1100 defaults to double-buffered LDS GEMM. Set
`TELA_PIPELINE_GEMM=0` and `TELA_REG_GEMM=0` for direct-load WMMA. An explicit
`TELA_PIPELINE_GEMM=1` takes priority over `TELA_REG_GEMM`. Verify with
`cargo test --release --lib pipeline_canary -- --ignored --nocapture`,
then `cargo test --release --test gemm_lds NAME -- --ignored --exact --nocapture`
for `pipeline_edges`, `pipeline_shapes`, `pipeline_timing`, in order.

## Host RAM budget

`--ram-budget 8gb` allows up to 8 GiB of reusable host cache payloads across
requests. Accepted units are `mb`, `mib`, `gb`, `gib` (binary). The CLI takes
precedence over `TELA_RAM_BUDGET`, then `TELA_HOST_TIER_MB`. Resident sessions
default to `auto`, half of available RAM above a 4 GiB working margin at startup.
The effective limit can shrink under memory pressure. Use `0` to disable host
retention. One-shot commands default to zero.

The shared byte budget covers original int8 text projections, recent prompt
conditions (up to 64 MiB), reference features, edit conditions, canvas latents
and the host tier for streamed DiT blocks. It does
not cap process RSS, mapped checkpoint pages, working tensors, transfer buffers
or VRAM. Layers are admitted on demand without changing their quantization.
`projection_ram_hit_bytes` counts text projection bytes served from RAM.
`file_read_bytes` counts projection reads issued by the process. OS caching
can reduce the corresponding physical disk traffic further.
The session also retains the GPU VAE when there is room. It can drop the VAE
or demote DiT blocks when the next phase needs VRAM. Restart when replacing
model files.

All prompt lengths use the HIP Qwen and refiner path. The previous
`TELA_TE_PIPELINE` switch no longer changes production inference. The disk cache
uses a new namespace for the BF16 refiner. Old files are left intact. A canvas
without visual references can reuse the same condition as plain text. The
change in arithmetic can change the image at the same seed across builds.

## HTTP daemon

Build the release binary in `tela-hip` and keep the model environment variables
from the running example. `serve`, `daemon` and `--daemon` start the same
foreground service. It holds a single model set, with one GPU worker and a
bounded queue. Ctrl+C stops accepting requests and lets the worker finish.

```powershell
cargo build --locked --release --bin tela-image
.\target\release\tela-image.exe serve --listen 127.0.0.1:8765 --ram-budget 8gb
```

In another PowerShell window, run a request without a server-side output file.

```powershell
$base = 'http://127.0.0.1:8765'
$body = @{model='tela';prompt='two cats on a cat tree';size='512x512';seed=12345;response_format='b64_json'} | ConvertTo-Json
$response = Invoke-RestMethod -Method Post -Uri "$base/v1/images/generations" -ContentType 'application/json' -Body $body
[IO.File]::WriteAllBytes((Join-Path $PWD 'cats.png'), [Convert]::FromBase64String($response.data[0].b64_json))
Invoke-RestMethod "$base/health"
```

The supported subset of `sfumato-ai/tela` image serving is synchronous. It
covers generation, [reference-guided editing](#reference-guided-image-editing)
and [masked canvas edits](#masked-canvas-edits). The image HTTP service does
not handle video, checkpoint switching or server-side input paths. The Qwen3-VL text tower uses the unchanged INT8 checkpoint.

| Route | Behavior |
|---|---|
| `GET /livez`, `/readyz`, `/health`, `/metrics` | Live queue counters and last completed job's memory snapshot. Check `residency` in `/health` for budget, retained bytes and cumulative text file reads. |
| `GET /v1/models`, `/v1/models/{id}` | The configured DiT checkpoint. `tela`, `default`, full filename or stem select the same model. |
| `POST /v1/images/generations` | JSON `prompt`, `size` (`WIDTHxHEIGHT`, default `512x512`) or `width` and `height`, optional `model`, `seed`, `steps`, `noise` and `response_format`. Fixed `n=1`, `cfg=1`, `stream=false`, PNG. The daemon chooses and returns a random seed when omitted. |
| `POST /v1/images/edits` | A prompt, a canvas or 1–4 references, and an optional mask via multipart uploads or JSON data URIs. Same output as generations. |
| `GET /v1/images/{id}/content` | PNG for `response_format=url`. The most recent eight URL results are retained separately in memory. Set `--public-url` when the listener address cannot be used by clients. |
| `POST /free` | Release DiT, VAE, text conditions, host weights and stored URL responses. Disk cache files remain on disk. The next request reloads weights. |

Default listener is `127.0.0.1:8765`. Use `--port`, `--listen IP:PORT` or
`TELA_LISTEN` to configure it. Set `TELA_API_KEY`, `--api-key-file` or
`--api-key` for Bearer or `x-api-key` authorization on `/v1/*` and `/free`.
Health and metrics endpoints stay public. Use a trusted network or a TLS
proxy for remote access. Default queue depth is 4 (`--max-queue`), full queues
return 503. Generation requests are limited to 64 KiB JSON, 512 prompt tokens, 6144 pixels
per side and 16,384 target patches after rounding up to multiples of 32.

To release model caches on a dedicated test instance, send `POST /free` and check `residency` in `/health`.

## Reference-guided image editing

The H3 Image checkpoint accepts a source picture followed by optional references.
Address them in order as `Picture 1`, `Picture 2`, etc. This is generative
editing. The model may change pixels outside the requested object.

Rust decodes PNG, JPEG and WebP, applies orientation and resizes the pictures.
HIP runs the FP16 H3 image encoder and the BF16 Qwen3-VL vision transformer,
including its three DeepStack outputs. The engine reads the two original
checkpoints directly, with no separate interpreter, external model process
or temporary feature file. A missing visual tower or encoder is an error.

From `tela-hip` in PowerShell, with the existing model variables set, run

```powershell
.\target\release\tela-image.exe --size 512 --seed 12345 --ref cat.png --ref-edge 192 `
  --prompt 'Change the background of Picture 1 to a garden' --out garden.png
.\target\release\tela-image.exe --size 512 --seed 12345 --ref cat.png --ref fox.png --ref-edge 192 `
  --prompt 'Place the cat in Picture 1 beside the fox in Picture 2 on a snowy path' --out both.png
```

An HTTP client can post the same images to the running daemon. Repeat the
`image` part for each input, or send JSON with `image` as an array of
`data:image/png;base64,...` strings. `ref` and `refs` are accepted as aliases.

```powershell
curl.exe http://127.0.0.1:8765/v1/images/edits `
  -F 'image=@cat.png' -F 'image=@fox.png' -F 'size=512x512' -F 'seed=12345' `
  -F 'ref_edge=192' -F 'response_format=url' `
  -F 'prompt=Place the cat in Picture 1 beside the fox in Picture 2 on a snowy path'
```

JPEG, PNG and WebP uploads are limited to 16 MiB and 32 megapixels per picture,
32 MiB per HTTP edit request. On Windows gfx1100, `tela render` and Studio
use area sizing for standalone single-reference edits at 12,288 target patches
or more (including all Studio 16 MP presets). `--ref image.png:0.92mp` uses
an area cap; without a suffix this mode assumes 0.92 MP. To reproduce older
results use `--ref-sizing legacy` or set an explicit `--ref-edge`. Smaller
presets, multiple references, canvas and HTTP still use the legacy policy.
In that policy `--ref-edge` defaults to 320 pixels. It controls
reference resolution independently of output size. It accepts multiples of 32
from 64 to 1024. Inputs are downscaled to fit and rounded to a 32-pixel grid,
with at least 64 pixels on each axis. This is lower than upstream's typical
1024-pixel short edge, so small details can be lost. Limits are 1024 total
reference patches, 1536 multimodal prefix tokens and 16,384 target patches for edits.
Local CLI and Studio files can be up to 68 MiB each, allowing full-size RGB8
PNG inputs. HTTP upload limits are unchanged. See the [native large image
plan](docs/原生大图.md) for 8/16 MP validation status and `image-check`.

In `--session` and HTTP mode the in-process host cache retains each picture's
unperturbed VAE latent, merged vision embedding and three DeepStack features.
The picture key includes the input bytes and reference edge. The final edit
condition key includes ordered picture identities, tokens and text layer count.
Changing the seed reuses both caches but generates fresh target noise and
reference augmentation. Changing the prompt reuses picture features. Changing
one picture only re-encodes the new one. The two edit caches share the host
budget with the text weights, prompt conditions and host DiT tier. Use
`--ram-budget 0` to disable retention, and `POST /free` to release it. The
`/health` residency block reports `reference_bytes`, `edit_condition_bytes`
and their hit and miss counters. Restart the process after replacing weights.

`--ref-features` still accepts trusted, marked feature files from earlier GPU
builds. Native GPU posterior noise uses a fixed seed of 42 with its own Philox
stream. Do not expect identical pixels to the old external encoder.

## Masked canvas edits

Use `--canvas` for the base image. A mask uses **white for editable pixels,
black for protected pixels, and gray for blending**. It uses RGB luminance.
Use lossless masks with the same orientation and dimensions as the canvas.
The engine scales and center-crops each input to fill the requested size.
Black pixels in the **processed** mask preserve the corresponding decoded,
resized canvas RGB exactly in the final PNG. Previews show latent estimates.

```powershell
.\target\release\tela.exe render --size 512x512 --frames 1 --audio none `
  --canvas cat.png --mask 'sofa.png:grow=4:feather=4' --denoise 1 `
  --diff-diffusion auto --seed 12345 --steps 6 --sampler euler `
  --prompt 'a bright emerald green velvet sofa' -o green.png
```

- `:invert`, `:grow=N` and `:feather=N` apply in that order. Radii range from
  0 to 512 pixels. Use zero for both to preserve every original black pixel.
  An all-black mask skips sampling. Omitting the mask edits the entire canvas.
- `--denoise` accepts `(0, 1]`. CLI and HTTP default to 1. Studio starts at 0.75.
  Full strength uses all six Euler intervals. Strength 0.75 uses the final three
  original intervals and their original prediction heads. A fully white mask
  at strength 1 leaves no source constraint. Use a lower strength or a separate
  reference if the subject should stay recognizable. Forecasting is unavailable.
- `--diff-diffusion auto|on|off` controls when gray latent cells become editable.
  Auto enables it for a fractional latent mask. Full-resolution compositing still
  uses continuous opacity. Output sizes round up to multiples of 32, with 64–6144
  pixels per side and at most 16,384 target patches.

```powershell
curl.exe http://127.0.0.1:8765/v1/images/edits `
  -F 'canvas=@cat.png' -F 'mask=@sofa.png' -F 'size=512x512' -F 'seed=12345' `
  -F 'mask_invert=false' -F 'mask_grow=0' -F 'mask_feather=0' `
  -F 'denoise=1' -F 'diff_diffusion=auto' -F 'response_format=url' `
  -F 'prompt=a bright emerald green velvet sofa'
```

JSON accepts `canvas` and `mask` as data URIs, `mask_invert` as a boolean and
`mask_grow` and `mask_feather` as integers. With no `canvas`, sending `mask` or
`denoise` promotes the first `image` to the canvas. Up to four remaining images
are numbered references in upload order. Use `image` alone for reference-guided
editing. A warm session caches the encoded canvas by target dimensions and RGB,
independent of mask and seed. Check `residency.canvas_hits` and `canvas_bytes`
in `/health`. `POST /free` clears this cache along with other resident weights.

## Studio CLI

Build `cargo build --locked --release --bin tela --bin tela-image` in `tela-hip`.
The native `tela` binary accepts `--version`, `doctor --json`, `render --help`,
`render` for H3 Image and `serve`. See [Studio setup and workflow scope](docs/Tela-H3-Studio.md)
for model selection, AMD detection, current limitations and the Rust HTTP test.
