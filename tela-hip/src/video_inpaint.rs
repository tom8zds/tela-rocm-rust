//! HIP wrappers and canvas encoding for H3 video region inpainting.
//!
//! The host-side mask, schedule and composite math lives in
//! [`tela_core::video_inpaint`]; this module only owns GPU buffers and the
//! three sampling protection kernels.
use crate::{hip_error, video_encode::Encoder, DeviceBuffer};
use std::{ffi::c_void, io::Read};
use tela_core::{video_encoder::Clip, MappedSafeTensors};

pub use tela_core::video_inpaint::*;

type In = *const c_void;
type Out = *mut c_void;
type Result<T> = std::result::Result<T, String>;

extern "C" {
    fn tela_video_inpaint_input(
        x: In,
        noise: In,
        clean: In,
        mask: In,
        out: Out,
        count: i32,
        aug: f32,
    ) -> i32;
    fn tela_video_inpaint_velocity(x_in: In, mask: In, denoised: Out, count: i32) -> i32;
    fn tela_video_inpaint_euler(
        x: Out,
        pos: In,
        neg: In,
        clean: In,
        mask: In,
        count: i32,
        a: f32,
        b: f32,
        cfg: f32,
        gain: f32,
        invalid: Out,
    ) -> i32;
}

fn count(buffer: &DeviceBuffer) -> Result<i32> {
    if !buffer.bytes.is_multiple_of(4) || buffer.bytes / 4 > 65535 * 96 {
        return Err("inpaint latent buffer size out of range".into());
    }
    Ok((buffer.bytes / 4) as i32)
}

fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(hip_error(rc))
    }
}

pub fn mask_input(
    x: &DeviceBuffer,
    noise: &DeviceBuffer,
    clean: &DeviceBuffer,
    mask: &DeviceBuffer,
    out: &mut DeviceBuffer,
    aug: f32,
) -> Result<()> {
    let count = count(x)?;
    if noise.bytes != x.bytes
        || clean.bytes != x.bytes
        || mask.bytes != x.bytes
        || out.bytes != x.bytes
    {
        return Err("inpaint mask input buffer size mismatch".into());
    }
    if !aug.is_finite() || !(0. ..=1.).contains(&aug) {
        return Err("inpaint visual augmentation must be in [0, 1]".into());
    }
    check(unsafe {
        tela_video_inpaint_input(x.ptr, noise.ptr, clean.ptr, mask.ptr, out.ptr, count, aug)
    })
}

/// Apply the reference velocity mask to a video head prediction in place:
/// `denoised = mask * denoised + (1 - mask) * x_in`.
pub fn velocity_mask(
    x_in: &DeviceBuffer,
    mask: &DeviceBuffer,
    denoised: &mut DeviceBuffer,
) -> Result<()> {
    let count = count(x_in)?;
    if mask.bytes != x_in.bytes || denoised.bytes != x_in.bytes {
        return Err("inpaint velocity mask buffer size mismatch".into());
    }
    check(unsafe { tela_video_inpaint_velocity(x_in.ptr, mask.ptr, denoised.ptr, count) })
}

/// Fused CFG combine, mask_output and Euler update for the video latent.
#[allow(clippy::too_many_arguments)]
pub fn euler_update(
    x: &mut DeviceBuffer,
    pos: &DeviceBuffer,
    neg: Option<&DeviceBuffer>,
    clean: &DeviceBuffer,
    mask: &DeviceBuffer,
    ratio: f64,
    cfg: f32,
    gain: f32,
    invalid: &mut DeviceBuffer,
) -> Result<()> {
    let count = count(x)?;
    if pos.bytes != x.bytes
        || clean.bytes != x.bytes
        || mask.bytes != x.bytes
        || neg.is_some_and(|n| n.bytes != x.bytes)
        || invalid.bytes < 4
        || !ratio.is_finite()
        || !cfg.is_finite()
        || !gain.is_finite()
    {
        return Err("inpaint Euler buffer size or coefficient mismatch".into());
    }
    check(unsafe {
        tela_video_inpaint_euler(
            x.ptr,
            pos.ptr,
            neg.map_or(std::ptr::null(), |n| n.ptr),
            clean.ptr,
            mask.ptr,
            count,
            ratio as f32,
            (1. - ratio) as f32,
            cfg,
            gain,
            invalid.ptr,
        )
    })
}

/// Encode a complete padded RGB24 canvas clip with the gfx1100 H3 video VAE
/// encoder and return a channel-major `[24, T, H/16, W/16]` latent.
/// The source must contain exactly `clip.frames()` packed RGB frames.
pub fn encode_canvas(
    vae: &MappedSafeTensors,
    clip: Clip,
    rgb: &[u8],
    mut progress: impl FnMut(usize, usize),
) -> Result<Vec<f32>> {
    let expected = clip
        .frames()
        .checked_mul(clip.frame_bytes())
        .ok_or("inpaint canvas pixel size overflow")?;
    if rgb.len() != expected {
        return Err(format!(
            "inpaint canvas has {} RGB bytes, expected {expected} for {} frames of {}x{}",
            rgb.len(),
            clip.frames(),
            clip.size().0,
            clip.size().1
        ));
    }
    let encoder = Encoder::load(vae)?;
    let mut source: &[u8] = rgb;
    let rows = encoder.encode(clip, &mut source, &mut progress)?;
    let (w, h) = clip.size();
    tela_core::video_inpaint::patch_rows_to_channel_major(
        &rows,
        clip.latent_frames(),
        h / 16,
        w / 16,
    )
}

/// Validate the reference visual augmentation value used by mask_input.
pub fn visual_aug() -> f32 {
    tela_core::video_inpaint::VISUAL_AUG
}

/// Kept as an explicit read adapter so callers can stream a file-like canvas
/// through the same exact-length path as an in-memory RGB buffer.
pub fn encode_canvas_reader(
    vae: &MappedSafeTensors,
    clip: Clip,
    mut source: impl Read,
    mut progress: impl FnMut(usize, usize),
) -> Result<Vec<f32>> {
    let encoder = Encoder::load(vae)?;
    let rows = encoder.encode(clip, &mut source, &mut progress)?;
    let (w, h) = clip.size();
    tela_core::video_inpaint::patch_rows_to_channel_major(
        &rows,
        clip.latent_frames(),
        h / 16,
        w / 16,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_mirrors_match_core_reference_equations() {
        let x = [0.8f32, 0.4, 0.2];
        let noise = [-1f32, 2., 3.];
        let clean = [0.1f32, 0.2, 0.3];
        let mask = [0f32, 0.5, 1.];
        assert_eq!(
            mask_input_host(
                &x,
                &noise,
                &clean,
                &mask,
                tela_core::video_inpaint::VISUAL_AUG
            ),
            mask_input_host(&x, &noise, &clean, &mask, visual_aug())
        );
        assert_eq!(velocity_mask_host(&x, &mask, &clean)[0], x[0]);
        assert_eq!(velocity_mask_host(&x, &mask, &clean)[2], clean[2]);
        let updated = inpaint_update_host(&x, &clean, None, &clean, &[0., 0., 0.], 0., 1., 1.);
        assert_eq!(updated, clean);
    }

    #[test]
    #[ignore = "requires an idle ROCm gfx1100 GPU"]
    fn inpaint_kernels_compile_and_run() -> Result<()> {
        let n = 16;
        let x = DeviceBuffer::upload(&vec![0.5f32; n])?;
        let noise = DeviceBuffer::upload(&vec![-1f32; n])?;
        let clean = DeviceBuffer::upload(&vec![0.25f32; n])?;
        let mask = DeviceBuffer::upload(&vec![0.5f32; n])?;
        let mut input = DeviceBuffer::new(n * 4)?;
        mask_input(
            &x,
            &noise,
            &clean,
            &mask,
            &mut input,
            tela_core::video_inpaint::VISUAL_AUG,
        )?;
        let mut denoised = DeviceBuffer::upload(&vec![0.75f32; n])?;
        velocity_mask(&input, &mask, &mut denoised)?;
        let mut latent = DeviceBuffer::upload(&vec![0.5f32; n])?;
        let mut invalid = DeviceBuffer::upload(&[0u32])?;
        euler_update(
            &mut latent,
            &denoised,
            None,
            &clean,
            &mask,
            0.5,
            1.,
            1.,
            &mut invalid,
        )?;
        let mut values = vec![0f32; n];
        latent.download(&mut values)?;
        assert!(values.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
