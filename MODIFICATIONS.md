# Modifications relative to `sfumato-ai/tela`

Upstream: `sfumato-ai/tela` (C++20 + CUDA inference engine; its README describes
the upstream as source-available under BUSL-1.1 with a future change to
Apache-2.0). The local reference snapshot under `reference/tela` is for internal
numerical comparison only and does **not** include an upstream `LICENSE` file.
The sibling ROCm/PyTorch reference `zjarlin/tela-rocm` is distributed under the
Sfumato Source-Available Community License 1.0; that licence text is reproduced
verbatim in this repository's top-level `LICENSE`.

This repository is a **ROCm/HIP re-implementation and port of the same model
math and CLI/protocol semantics in Rust**, not a fork of the upstream C++/CUDA
tree. It does not contain or redistribute the upstream source: the local
`reference/` directory is excluded from public exports and is not part of the
public distribution. Per section 4(b) of the licence, this file records the
modifications. This repository is distributed under the upstream licence in
`LICENSE`; downstream redistribution and derivative works remain subject to the
same licence terms, including section 3's commercial-licence requirement.

## What was reused (unchanged semantics)

* **Checkpoint formats.** Safetensors tensor names and shapes; ConvRot INT8
  (`comfy_quant`: `int8_tensorwise`, `convrot`, `convrot_groupsize=256`); INT8
  ConvRot and NVFP4-AWQ layouts for the Qwen3-VL text encoder; grouped INT4
  video DiT checkpoint layout; FP16/INT8 image and video VAE checkpoints; FP32
  BigVGAN audio VAE; LightX2V FL2VA and Pika Flex Ref2VA LoRA layouts and scales.
* **Model topology.** MiniMax-H3 DiT with hidden 5376, 56 heads, head dimension
  128, FFN 14336, 50 blocks plus 2 token-refiner blocks; Qwen3-VL-32B text tower
  truncated to 50 layers (hidden 5120, 64 query heads / 8 KV heads, MRoPE
  (24, 20, 20), theta 5e6, no final norm); ViT3D video VAE decoder/encoder (2048
  dimensions, 36 blocks, patch 16x2x2, temporal chunking 17:3); BigVGAN 32 kHz
  stereo audio decoder; Qwen 2.5 tokenizer vocabulary and merges.
* **Sampling and schedule semantics.** Flow matching conventions, simple sigma
  grid, Euler and `res_multistep` integration, shift values 6/3 and 12/3, the
  CZX 15-step curve, Pika Flex Ref2VA six-step LCM schedule, LightX2V eight-step
  FL2VA recipe, audio shift, CFG branch handling, the `5 + 17n` video frame
  grid with last-frame trimming, and the documented noise-stream conventions.
* **Numerical semantics.** 256-wide ConvRot Hadamard rotation, K centering and V
  scaling, per-head RMSNorm with split-half RoPE, AdaLN modulation curves, PDD
  head blending, and the res_multistep recurrence. Outputs were checked against
  local reference captures and ComfyUI on the target card where documented.
* **CLI and protocol semantics.** `render`, `serve`, `doctor` and `video-check`
  subcommands; image CLI flags and Studio-compatible parameter pairs; `@UTF-8`
  prompt files; ordered `--ref` images and guide videos with area limits; video
  options `--canvas`, `--extend`, `--dub`, `--upscaler`, `--video-preset` and
  `--lora`; the resident JSON-line image session and HTTP image daemon request
  model; ANSI/ASCII step previews; capability and `doctor --json` field names;
  24 fps H.264 MP4 output with optional AAC audio.

## What was rewritten

| area | upstream | here |
|---|---|---|
| language and runtime | C++20 and CUDA/PTX (or PyTorch for the ROCm reference) | Rust host crates `tela-core` and `tela-hip` plus hand-written HIP kernels under `tela-hip/csrc/*.hip`; no Python or CUDA runtime |
| INT8 ConvRot GEMM and activation rotation | custom CUDA `mma` / cuBLAS kernels | HIP WMMA, LDS and four-stage H4 rotation kernels (`convrot_*.hip`, `w4a8.hip`, `video_gemm.hip`), per-row quantization and BF16 epilogues |
| attention | FlashAttention-2, SageAttention and Spark variants | project HIP BF16 WMMA/Flash and INT8 attention, plus the retained Apache-2.0 Comfy Kitchen HIP attention kernels (`tela-hip/csrc/comfy_kitchen/**`) with dense and tiled SOL modes |
| INT4/NVFP4 weights | fused CUDA dequantization kernels | HIP INT4/INT8 loaders and per-projection dequantization (`video_int4.rs`, `w4a8.hip`) with host-side planning |
| image and video VAEs, audio VAE | CUDA decoders/encoders | HIP kernels (`vae_ops.hip`, `video_decode.hip`, `video_encode.hip`, `audio_decode.hip`, `audio_encode.hip`) with temporal chunking, spatial tiling and overlap stitching |
| media layer | upstream embedded media path | FFmpeg and ffprobe CLI integration: `libx264`/AAC MP4 output, H.264/HEVC stream copy for lossless dubbing, stream inspection, temporary-file cleanup and output publication guards |
| Studio / ROCm adaptation | upstream Studio integration | Rust worker entry points (`studio.rs`, `daemon.rs`, `resident.rs`, `session.rs`, `residency.rs`) preserving Studio-compatible parameters, resident worker reuse, host RAM cache, VRAM residency planning and HTTP upload/queue restrictions |
| video routes and presets | upstream FL2VA/Ref2VA and presets | Rust FL2VA/Ref2VA pipelines plus project-defined `--canvas` inpainting, `--extend` continuation, `--dub` dubbing, RelayVSR `--upscaler`, CZX/Pika/LightX2V presets, staged Comfy Kitchen residency, residual step caches and forecast gates |
| CLI, service and tooling | upstream CLI (`render`), no image HTTP daemon | `tela` and `tela-image` binaries, HTTP image daemon, resident JSON-line sessions, capability reporting, Cargo workspace tests, synthetic fixture generators and the public export script |

This repository does not copy upstream source files. `reference/` (including
upstream source snapshots, fixtures and their third-party tree) is excluded from
the public distribution and is not relicensed by this project.

## Known deviations and unvalidated items

* **Platform scope.** Validation targets Windows 11 x64 with an AMD Radeon RX
  7900 GRE (gfx1100, 16 GB) under ROCm 10.2 / HIP. Other gfx1100 cards and Linux
  may work but are not validated; NVIDIA/CUDA and other architectures are not
  supported by this repository.
* **Model weights are separate.** MiniMax-H3 checkpoints, Qwen text
  encoder/tokenizer, image/video/audio VAE weights, LoRA adapters and
  RelayVSR/SeedVR2 weights are not distributed with this repository and remain
  subject to their own licences (licence section 5). Users must obtain them from
  their upstream publishers.
* **Experimental numerical paths.** INT8/BF16 attention variants, Comfy Kitchen
  INT8/SOL tiled modes, staged acceleration presets (CZX, Pika, LightX2V),
  compact workspace layouts and step-cache/forecast options can change output
  pixels or audio relative to the baseline schedule. They are documented as
  experimental or opt-in; the same seed across attention implementations need
  not produce identical pixels.
* **Device validation pending.** `video_inpaint`, `video_extend`, `video_dub`
  and `video_upscale` report `device_validated: false`: only offline CPU/host
  logic, compilation checks and synthetic FFmpeg media checks have been run.
  Real-gpu/model/material acceptance and long-run memory checks are still
  pending.
* **Incomplete or absent features.** Long-video context window splitting and
  multi-window generation are not implemented; upstream Spark/TeaCache variants
  are not fully ported; Viggle Remake/Edit support is limited to diagnostics and
  has no Studio UI integration or identity acceptance; SeedVR2, FaceFix,
  RefMod, ControlNet, Dials, storyboards, original-audio reuse and video
  replacement are not implemented.
* **Media and release pipeline.** Audio follows upstream BigVGAN conventions but
  is generated and muxed through FFmpeg; output depends on the installed FFmpeg
  build. The local `reference/tela` snapshot has no upstream `LICENSE` file, so
  the top-level `LICENSE` is the Sfumato Source-Available Community License 1.0
  text from `reference/tela-rocm-py/LICENSE`. If the upstream BUSL-1.1 text is
  chosen as the final top-level licence, it must be supplied from the upstream
  repository and replace `LICENSE`.
