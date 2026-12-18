# Third-party notices and provenance

This file inventories third-party components referenced by the public
`tela-rocm-rust` distribution. It is informational; the authoritative license
texts remain in each component or upstream project.

The project itself is distributed under the Sfumato Source-Available Community
License Version 1.0 (see `LICENSE` and `MODIFICATIONS.md`). This is a
source-available license, not an OSI-approved open-source license; legal
entities meeting or exceeding its Revenue or Funding Threshold (USD $1,000,000
annual gross revenue or total cumulative external funding) require a separate
commercial license from the licensor. Model weights remain subject to their own
licenses. `reference/` is excluded from public distributions.

## 1. Rust crate dependencies

License expressions below are taken from each crate's `Cargo.toml` metadata via
`cargo metadata --offline` over `tela-core/Cargo.lock`, `tela-hip/Cargo.lock` and
`benchmarks/Cargo.lock`. All are permissive licenses (MIT, Apache-2.0, BSD-2/3-Clause,
Zlib, 0BSD, Unlicense, Unicode-3.0, or combinations with optional copyleft
alternatives; `MIT/Apache-2.0` in the table abbreviates a choice between the MIT
and Apache-2.0 alternatives, so consult each crate's `Cargo.toml` for the exact
SPDX expression). Redistributing source or binaries requires retaining the
applicable copyright and license notices; consult each crate for its full text.

| Crate | Version | License |
|---|---:|---|
| `adler2` | 2.0.1 | 0BSD OR MIT/Apache-2.0 |
| `atomic-waker` | 1.1.2 | Apache-2.0 OR MIT |
| `autocfg` | 1.5.1 | Apache-2.0 OR MIT |
| `axum` | 0.8.9 | MIT |
| `axum-core` | 0.5.6 | MIT |
| `base64` | 0.22.1 | MIT/Apache-2.0 |
| `bitflags` | 1.3.2 | MIT/Apache-2.0 |
| `bitflags` | 2.13.2 | MIT/Apache-2.0 |
| `block-buffer` | 0.10.4 | MIT/Apache-2.0 |
| `bytemuck` | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| `byteorder-lite` | 0.1.0 | Unlicense OR MIT |
| `bytes` | 1.12.2 | MIT |
| `cfg-if` | 1.0.5 | MIT/Apache-2.0 |
| `cpufeatures` | 0.2.17 | MIT/Apache-2.0 |
| `crc32fast` | 1.5.6 | MIT/Apache-2.0 |
| `crossterm` | 0.28.1 | MIT |
| `crossterm_winapi` | 0.9.1 | MIT |
| `crypto-common` | 0.1.7 | MIT/Apache-2.0 |
| `digest` | 0.10.7 | MIT/Apache-2.0 |
| `encoding_rs` | 0.8.35 | (Apache-2.0 OR MIT) AND BSD-3-Clause |
| `errno` | 0.3.15 | MIT/Apache-2.0 |
| `fdeflate` | 0.3.7 | MIT/Apache-2.0 |
| `flate2` | 1.1.11 | MIT/Apache-2.0 |
| `futures-core` | 0.3.34 | MIT/Apache-2.0 |
| `futures-task` | 0.3.34 | MIT/Apache-2.0 |
| `futures-util` | 0.3.34 | MIT/Apache-2.0 |
| `generic-array` | 0.14.7 | MIT |
| `getrandom` | 0.3.4 | MIT/Apache-2.0 |
| `http` | 1.6.0 | MIT/Apache-2.0 |
| `http-body` | 1.1.0 | MIT |
| `http-body-util` | 0.1.5 | MIT |
| `httparse` | 1.10.1 | MIT/Apache-2.0 |
| `httpdate` | 1.0.3 | MIT/Apache-2.0 |
| `hyper` | 1.13.1 | MIT |
| `hyper-util` | 0.1.21 | MIT |
| `image` | 0.25.8 | MIT/Apache-2.0 |
| `image-webp` | 0.2.5 | MIT/Apache-2.0 |
| `itoa` | 1.0.19 | MIT/Apache-2.0 |
| `libc` | 0.2.191 | MIT/Apache-2.0 |
| `libm` | 0.2.16 | MIT |
| `linux-raw-sys` | 0.4.15 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| `lock_api` | 0.4.14 | MIT/Apache-2.0 |
| `matchit` | 0.8.4 | MIT AND BSD-3-Clause |
| `memchr` | 2.8.4 | Unlicense OR MIT |
| `memmap2` | 0.9.12 | MIT/Apache-2.0 |
| `mime` | 0.3.18 | MIT/Apache-2.0 |
| `miniz_oxide` | 0.8.9 | MIT OR Zlib OR Apache-2.0 |
| `miniz_oxide` | 0.9.1 | MIT OR Zlib OR Apache-2.0 |
| `mio` | 1.2.5 | MIT |
| `moxcms` | 0.7.11 | BSD-3-Clause OR Apache-2.0 |
| `multer` | 3.1.0 | MIT |
| `num-traits` | 0.2.19 | MIT/Apache-2.0 |
| `parking_lot` | 0.12.5 | MIT/Apache-2.0 |
| `parking_lot_core` | 0.9.12 | MIT/Apache-2.0 |
| `percent-encoding` | 2.3.2 | MIT/Apache-2.0 |
| `pin-project-lite` | 0.2.19 | Apache-2.0 OR MIT |
| `png` | 0.17.16 | MIT/Apache-2.0 |
| `png` | 0.18.1 | MIT/Apache-2.0 |
| `ppv-lite86` | 0.2.21 | MIT/Apache-2.0 |
| `proc-macro2` | 1.0.107 | MIT/Apache-2.0 |
| `pxfm` | 0.1.30 | BSD-3-Clause OR Apache-2.0 |
| `quick-error` | 2.0.1 | MIT/Apache-2.0 |
| `quote` | 1.0.47 | MIT/Apache-2.0 |
| `r-efi` | 5.3.0 | MIT/Apache-2.0 OR LGPL-2.1-or-later |
| `rand` | 0.8.8 | MIT/Apache-2.0 |
| `rand_chacha` | 0.3.1 | MIT/Apache-2.0 |
| `rand_core` | 0.6.4 | MIT/Apache-2.0 |
| `rand_distr` | 0.4.3 | MIT/Apache-2.0 |
| `redox_syscall` | 0.5.18 | MIT |
| `rustix` | 0.38.44 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| `scopeguard` | 1.2.0 | MIT/Apache-2.0 |
| `serde` | 1.0.230 | MIT/Apache-2.0 |
| `serde_core` | 1.0.230 | MIT/Apache-2.0 |
| `serde_derive` | 1.0.230 | MIT/Apache-2.0 |
| `serde_json` | 1.0.157 | MIT/Apache-2.0 |
| `serde_path_to_error` | 0.1.20 | MIT/Apache-2.0 |
| `sha2` | 0.10.9 | MIT/Apache-2.0 |
| `signal-hook-registry` | 1.4.9 | MIT/Apache-2.0 |
| `simd-adler32` | 0.3.10 | MIT |
| `slab` | 0.4.12 | MIT |
| `smallvec` | 1.16.6 | MIT/Apache-2.0 |
| `socket2` | 0.6.5 | MIT/Apache-2.0 |
| `spin` | 0.9.9 | MIT |
| `syn` | 2.0.119 | MIT/Apache-2.0 |
| `syn` | 3.0.10 | MIT/Apache-2.0 |
| `sync_wrapper` | 1.0.3 | Apache-2.0 |
| `tokio` | 1.54.1 | MIT |
| `tokio-macros` | 2.7.2 | MIT |
| `tower` | 0.5.3 | MIT |
| `tower-layer` | 0.3.3 | MIT |
| `tower-service` | 0.3.3 | MIT |
| `try-lock` | 0.2.5 | MIT |
| `typenum` | 1.20.1 | MIT/Apache-2.0 |
| `unicode-ident` | 1.0.27 | (MIT/Apache-2.0) AND Unicode-3.0 |
| `version_check` | 0.9.5 | MIT/Apache-2.0 |
| `want` | 0.3.2 | MIT |
| `wasi` | 0.11.1+wasi-snapshot-preview1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| `wasip2` | 1.0.4+wasi-0.2.12 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| `winapi` | 0.3.9 | MIT/Apache-2.0 |
| `winapi-i686-pc-windows-gnu` | 0.4.0 | MIT/Apache-2.0 |
| `winapi-x86_64-pc-windows-gnu` | 0.4.0 | MIT/Apache-2.0 |
| `windows-link` | 0.2.1 | MIT/Apache-2.0 |
| `windows-sys` | 0.52.0 | MIT/Apache-2.0 |
| `windows-sys` | 0.61.2 | MIT/Apache-2.0 |
| `windows-targets` | 0.52.6 | MIT/Apache-2.0 |
| `windows_aarch64_gnullvm` | 0.52.6 | MIT/Apache-2.0 |
| `windows_aarch64_msvc` | 0.52.6 | MIT/Apache-2.0 |
| `windows_i686_gnu` | 0.52.6 | MIT/Apache-2.0 |
| `windows_i686_gnullvm` | 0.52.6 | MIT/Apache-2.0 |
| `windows_i686_msvc` | 0.52.6 | MIT/Apache-2.0 |
| `windows_x86_64_gnu` | 0.52.6 | MIT/Apache-2.0 |
| `windows_x86_64_gnullvm` | 0.52.6 | MIT/Apache-2.0 |
| `windows_x86_64_msvc` | 0.52.6 | MIT/Apache-2.0 |
| `wit-bindgen` | 0.57.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| `zerocopy` | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| `zerocopy-derive` | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| `zlib-rs` | 0.6.9 | Zlib |
| `zmij` | 1.0.23 | MIT |
| `zune-core` | 0.4.12 | MIT/Apache-2.0 OR Zlib |
| `zune-jpeg` | 0.4.21 | MIT/Apache-2.0 OR Zlib |

## 2. Native HIP/C++ sources

- `tela-hip/csrc/comfy_kitchen/**` except the three RDNA2 files below: HIP attention sources and headers from
  **Comfy Kitchen v0.2.41** (`cbc44a5b7cc3b8f910ef76ae5251c94971eb05d1`,
  `comfy_kitchen/backends/hip`). Upstream is Apache-2.0; its `LICENSE` and
  `NOTICE` are retained in `tela-hip/csrc/comfy_kitchen/`. The upstream NOTICE
  records SageAttention-derived portions (Apache-2.0) and lists other upstream
  distribution components (PyTorch, PyTorch AO, FlashAttention, nanobind under
  BSD-3-Clause; CUDA runtime EULA) that are not linked by this native HIP-only
  build. Local H3/gfx1100 adaptations are listed in
  `tela-hip/csrc/comfy_kitchen/README.md`.
- `tela-hip/csrc/comfy_kitchen/mma_gfx103x.h` and
  `tela-hip/csrc/comfy_kitchen/sage_attention/sage_attn_gfx103x.{h,hip}`
  come from LuXuxue/comfy-kitchen-igpu `ebbcedbda64119b05255eb0518b0cd309390d348`
  (community PR 206, Apache-2.0, SageAttention team and Comfy Org). The same
  LICENSE and NOTICE apply. See the directory README for hashes and modifications.
- `tela-hip/csrc/*.hip` outside `comfy_kitchen/`: project-authored kernels.
  Header review found no third-party copyright or SPDX notices; algorithm
  notes reference public model formats and the upstream engine for numerical
  comparison only. Confirm ownership with the project maintainers before
  relicensing outside this repository.
- `rust-hip-probe/**`: project-authored Rust/HIP probe code.

## 3. Test fixtures

All fixtures live under `reference/fixtures/`, which is excluded from public
export by `tools/export-public.sh`. Provenance:

- Synthetic fixtures generated by scripts in `tools/` (`convrot_small`,
  `sampler`, `vae`, `dit_block`, `adaln_curve`, `refiner`, `text_encoder`,
  `image_model`, `norm_glu`) contain synthetic or reduced tensors.
- `real_w4a8_slice.safetensors` is a small slice cut from a real MiniMax-H3
  W4A8 checkpoint (see `tools/make_real_slice_fixture.py`) and is derived from
  model weights whose own license terms govern redistribution. Treat it as a
  redistribution risk and do not publish it without confirming the checkpoint
  license.
- `tokenizer.safetensors` stores token IDs produced with the Qwen tokenizer
  (see `tools/make_tokenizer_fixture.py`). Its provenance follows the Qwen
  model tokenizer license; do not publish it without confirming that license.
- `h3_image_*_header.json` are checkpoint header extracts; they inherit the
  checkpoint's terms and are likewise excluded from public export.

## 4. Model weights and upstream reference source

- Model weights (MiniMax-H3 checkpoints, Qwen text encoders/tokenizers, VAE
  weights, LoRA adapters, RelayVSR/SeedVR2 weights) are **not distributed**
  with this repository. Users must obtain them from their upstream publishers
  and comply with those licenses.
- `reference/tela` and `reference/tela-rocm-py` are upstream snapshots under
  the **Sfumato Source-Available Community License 1.0** (non-open-source;
  `reference/tela-rocm-py/LICENSE`; the `reference/tela` README additionally
  references BUSL-1.1/enterprise terms). They are retained only for internal
  development comparison, are not relicensed by this project, and are
  **excluded from the public distribution** (`reference/` is excluded by the
  export script). `reference/tela/native/third_party` (CUTLASS, nlohmann) is
  inside `reference/` and therefore excluded as well.

## 5. Upstream network helper scripts

`tools/fetch-src.ps1` and `tools/fetch-tela-src.ps1` download upstream source
files on demand; they are not run during a public export and do not distribute
upstream code.
