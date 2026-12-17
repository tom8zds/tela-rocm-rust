//! Standalone pixel upscaling models: RelayVSR video and SeedVR2 3B video/still-image.
//!
//! RelayVSR (`relayvsr`) is a 1-step Wan2.2-style video DiT with a per-frame Flash VAE
//! decoder; SeedVR2 3B additionally supports PNG/JPEG/WebP still images (T=1 single frame).
//! See `docs/RelayVSR视频超分.md` / `docs/SeedVR2视频超分.md` for the supported scales,
//! weight formats, algorithm coverage and limits.

pub mod relayvsr;
pub mod seedvr2;

pub use relayvsr::{
    flash_decode_windows, kv_cache_update, relay_chunk_size, relay_keyframes, relay_latent_size,
    ArchConfig, FlashConfig, FlashWindow, KvCacheUpdate, RelayOptions, WeightFormat,
};

pub use seedvr2::{SeedVr2Options, SeedVr2Plan};
