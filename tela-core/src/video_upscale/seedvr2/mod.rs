//! SeedVR2 3B standalone video and still-image super-resolution (x2) core contracts.
//!
//! Pure host code: option/asset resolution, still-image format/size contracts,
//! strict safetensors header probing, window/temporal/spatial schedules, memory
//! preflight planning, and CPU numerical references for DiT kernels, EMA VAE ops
//! and per-frame color fix.
//!
//! Reference implementation: `reference/tela/native/src/models/seedvr2/`.

pub mod assets;
pub mod color_fix;
pub mod config;
pub mod image;
pub mod ops;
pub mod plan;
pub mod probe;
pub mod vae_ref;
pub mod window;

pub use assets::{is_bare_filename, model_search_roots, resolve_checkpoint, resolve_vae};
pub use color_fix::apply_color_fix;
pub use config::*;
pub use image::*;
pub use ops::*;
pub use plan::*;
pub use probe::{probe_arch, probe_vae, validate_dit_tensors, validate_vae_tensors};
pub use vae_ref::*;
pub use window::*;

#[cfg(test)]
mod tests;
