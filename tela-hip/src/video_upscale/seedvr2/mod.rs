//! SeedVR2 3B standalone video and still-image (T=1) super-resolution (x2) inference engine.
//!
//! Host-only `prepare` performs strict checkpoint/VAE probes and the shared
//! planner preflight; `upscale_video` runs the EMA VAE encoder, windowed DiT
//! sampler and EMA VAE decoder. Weight loading and device tests are compile-only
//! in offline CI (real 3B weights + gfx1100 device validation is tracked in 本地验收项).

pub mod engine;
pub mod ffi;
pub mod weights;

pub use crate::video_upscale::VideoIo;
pub use engine::{prepare, upscale_video, Prepared};

#[cfg(test)]
mod tests;
