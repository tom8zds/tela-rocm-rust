//! Still-image contracts for RelayVSR standalone x2/x4 upscaling.
//!
//! Mirrors the reference single-frame path (`models/relayvsr/pipeline.cpp`,
//! `engine/media.cpp::read_picture`/`write_image`): a still image is a
//! one-frame clip (`t_in == 1`), so the DiT runs exactly one keyframe
//! (`relay_keyframes(1, _) == [0]`) and the Flash VAE runs a single decode
//! window `[0, 0]` that emits frame 0. Unlike multi-frame video, the reference
//! applies no even-dimension mask when `t_in == 1`:
//! `out_w = width * upscale_factor`, `out_h = height * upscale_factor`
//! (requested dimensions default to the native scaled size). The latent grid
//! still rounds up to the latent stride and the Flash VAE pads/crops back to
//! the exact output size, so non-32/16-multiple dimensions are accepted.

use super::schedule::{flash_decode_windows, relay_keyframes, relay_latent_size, FlashWindow};

/// Supported input and output image extensions (lower-case, without dot).
pub const STILL_IMAGE_EXTENSIONS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];

/// Single-frame RelayVSR schedule: one keyframe, one Flash decode window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StillImageSchedule {
    pub keyframes: Vec<usize>,
    pub windows: Vec<FlashWindow>,
    pub h_lat: usize,
    pub w_lat: usize,
}

/// Compute the single-frame keyframe/Flash-window schedule and latent grid,
/// independent of `interval` (which still has to be positive, matching the
/// reference option validation).
pub fn still_image_schedule(
    height: usize,
    width: usize,
    interval: usize,
    latent_stride: i32,
) -> Result<StillImageSchedule, String> {
    let keyframes = relay_keyframes(1, interval)?;
    let windows = flash_decode_windows(&keyframes)?;
    let (h_lat, w_lat) = relay_latent_size(height, width, latent_stride)?;
    Ok(StillImageSchedule {
        keyframes,
        windows,
        h_lat,
        w_lat,
    })
}

/// Output dimensions for a single-frame still image at `upscale_factor` (x2/x4).
///
/// The reference pipeline computes `native = input * arch.upscale_factor` and,
/// because `t_in == 1`, keeps `out_h/out_w = native` without the even mask it
/// applies to multi-frame video. `out >= 2x2` is enforced like the reference.
pub fn still_image_output_size(
    width: u32,
    height: u32,
    upscale_factor: i32,
) -> Result<(u32, u32), String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "image dimensions {width}x{height} must be positive"
        ));
    }
    if upscale_factor != 2 && upscale_factor != 4 {
        return Err(format!(
            "relayvsr: scale x{upscale_factor} is not supported (supported: x2, x4)"
        ));
    }
    let scale = upscale_factor as u32;
    let out_w = width
        .checked_mul(scale)
        .ok_or_else(|| "relayvsr: image output width overflow".to_string())?;
    let out_h = height
        .checked_mul(scale)
        .ok_or_else(|| "relayvsr: image output height overflow".to_string())?;
    if out_w < 2 || out_h < 2 {
        return Err("relayvsr: target dimensions must be at least 2x2".into());
    }
    Ok((out_w, out_h))
}
