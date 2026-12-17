//! RelayVSR (1-step Wan2.2-style video DiT + per-frame Flash VAE) core contracts.

pub mod assets;
pub mod config;
pub mod image;
pub mod ops;
pub mod plan;
pub mod probe;
pub mod schedule;

pub use assets::{
    is_bare_filename, model_search_roots, resolve_checkpoint, resolve_vae, DEFAULT_DIT_BF16,
    DEFAULT_DIT_INT8, DEFAULT_VAE_X2,
};
pub use config::*;
pub use image::*;
pub use ops::*;
pub use plan::*;
pub use probe::*;
pub use schedule::*;

#[cfg(test)]
mod tests;
