//! RelayVSR standalone video upscaling: model probing/planning (host) plus the
//! HIP DiT + Flash VAE inference engine.

pub mod engine;
pub mod ffi;
pub mod seedvr2;
pub mod weights;

pub use engine::{prepare, upscale_video, Prepared, VideoIo};

#[cfg(test)]
mod tests;
