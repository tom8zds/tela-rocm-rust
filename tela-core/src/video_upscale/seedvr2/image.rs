//! Still-image contracts for SeedVR2 3B standalone x2 upscaling.
//!
//! Mirrors the reference still-image path (`inpaint::is_image_path`,
//! `media.cpp::read_picture`/`write_image`, and `pipeline.cpp` with `t_in == 1`,
//! where `out_h`/`out_w` keep the exact `target_h`/`target_w` instead of the
//! even-dimension mask applied to multi-frame video).

use super::config::{check_scale_supported, SeedVr2Error};

/// Supported input and output image extensions (lower-case, without dot).
pub const STILL_IMAGE_EXTENSIONS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
/// Maximum input width/height accepted for still-image upscaling.
pub const MAX_STILL_IMAGE_SIDE: u32 = 16384;
/// Maximum input pixel count accepted for still-image upscaling (32 MP).
pub const MAX_STILL_IMAGE_PIXELS: u64 = 32_000_000;
/// Maximum encoded input file size accepted for still-image decoding (MiB).
pub const MAX_STILL_IMAGE_FILE_BYTES: u64 = 256 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StillImageFormat {
    Png,
    Jpeg,
    Webp,
}

impl StillImageFormat {
    /// Map an extension (with or without a leading dot, any case) to a format.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpeg),
            "webp" => Some(Self::Webp),
            _ => None,
        }
    }

    /// Detect a supported image format from file magic bytes rather than the
    /// filename extension.
    pub fn from_magic(bytes: &[u8]) -> Option<Self> {
        if bytes.len() >= 8 && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
            return Some(Self::Png);
        }
        if bytes.len() >= 3 && bytes[..3] == [0xFF, 0xD8, 0xFF] {
            return Some(Self::Jpeg);
        }
        if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            return Some(Self::Webp);
        }
        None
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Webp => "webp",
        }
    }

    /// Canonical file extension without the leading dot.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }
}

/// True when `ext` (without dot, any case) is one of the supported extensions.
pub fn is_still_image_extension(ext: &str) -> bool {
    StillImageFormat::from_extension(ext).is_some()
}

/// Validate still-image input dimensions against the supported bounds.
pub fn validate_still_image_dimensions(width: u32, height: u32) -> Result<(), SeedVr2Error> {
    if width == 0 || height == 0 {
        return Err(format!("image dimensions {width}x{height} must be positive").into());
    }
    if width > MAX_STILL_IMAGE_SIDE || height > MAX_STILL_IMAGE_SIDE {
        return Err(format!(
            "image dimensions {width}x{height} exceed the maximum side {MAX_STILL_IMAGE_SIDE}"
        )
        .into());
    }
    let pixels = width as u64 * height as u64;
    if pixels > MAX_STILL_IMAGE_PIXELS {
        return Err(format!(
            "image dimensions {width}x{height} ({pixels} pixels) exceed the maximum of {MAX_STILL_IMAGE_PIXELS} pixels"
        )
        .into());
    }
    Ok(())
}

/// Output dimensions for a single-frame still image at `scale`.
///
/// Unlike multi-frame video (which masks output dimensions to even values for
/// H.264), the reference still-image path keeps the exact scaled target:
/// `out_w = round(width * scale)`, `out_h = round(height * scale)`, minimum 2.
/// Spatial padding to 16 happens inside the VAE and is cropped back before
/// encoding.
pub fn still_image_output_size(
    width: u32,
    height: u32,
    scale: f32,
) -> Result<(u32, u32), SeedVr2Error> {
    validate_still_image_dimensions(width, height)?;
    check_scale_supported(scale)?;
    let scaled = |v: u32| -> Result<u32, SeedVr2Error> {
        let out = ((v as f64) * (scale as f64)).round().max(2.0);
        if !out.is_finite() || out > (i32::MAX as f64) {
            return Err(format!("image dimension {v} scaled by x{scale} overflows").into());
        }
        Ok(out as u32)
    };
    Ok((scaled(width)?, scaled(height)?))
}
