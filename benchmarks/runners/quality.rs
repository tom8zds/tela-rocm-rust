//! Compare engine RGB8 PNGs locally. These are differences from a baseline,
//! not measures of how closely a generated subject resembles a reference.
use crate::{json, Result, Value};
use sha2::{Digest, Sha256};
use std::{fs::File, io::BufReader};
fn read(path: &str) -> Result<(usize, usize, Vec<u8>)> {
    let mut reader = png::Decoder::new(BufReader::new(File::open(path)?)).read_info()?;
    let info = reader.info();
    let (w, h) = (info.width as usize, info.height as usize);
    if info.color_type != png::ColorType::Rgb
        || info.bit_depth != png::BitDepth::Eight
        || info.animation_control.is_some()
        || !(1..=32_000_000).contains(&(w * h))
    {
        return Err("expected a still RGB8 engine PNG up to 32 MP".into());
    }
    let mut data = vec![0; w * h * 3];
    let frame = reader.next_frame(&mut data)?;
    if frame.buffer_size() != data.len() {
        return Err("invalid RGB frame length".into());
    }
    reader.finish()?;
    Ok((w, h, data))
}
fn compare(a: &[u8], b: &[u8], w: usize, h: usize) -> Value {
    let mut sse = 0u64;
    let mut changed = 0u64;
    let mut max = 0;
    for (x, y) in a.as_chunks::<3>().0.iter().zip(b.as_chunks::<3>().0) {
        changed += u64::from(x != y);
        for c in 0..3 {
            let d = x[c].abs_diff(y[c]);
            max = max.max(d);
            sse += u64::from(d).pow(2);
        }
    }
    let luma = |slice: &[u8], i: usize| {
        (299. * slice[i] as f64 + 587. * slice[i + 1] as f64 + 114. * slice[i + 2] as f64) / 1000.
    };
    let (mut sum, mut windows) = (0., 0u64);
    for top in (0..h).step_by(8) {
        for left in (0..w).step_by(8) {
            let (mut ax, mut ay, mut xx, mut yy, mut xy, mut n) = (0., 0., 0., 0., 0., 0.);
            for row in top..(top + 8).min(h) {
                for col in left..(left + 8).min(w) {
                    let offset = 3 * (row * w + col);
                    let (x, y) = (luma(a, offset), luma(b, offset));
                    ax += x;
                    ay += y;
                    xx += x * x;
                    yy += y * y;
                    xy += x * y;
                    n += 1.;
                }
            }
            let (mx, my) = (ax / n, ay / n);
            let (vx, vy, cov) = (
                (xx / n - mx * mx).max(0.),
                (yy / n - my * my).max(0.),
                xy / n - mx * my,
            );
            let (c1, c2) = (2.55f64.powi(2), 7.65f64.powi(2));
            sum += ((2. * mx * my + c1) * (2. * cov + c2)
                / ((mx * mx + my * my + c1) * (vx + vy + c2)))
                .clamp(-1., 1.);
            windows += 1;
        }
    }
    json!({"schema_version":"0.2","width":w,"height":h,"rgb_exact":sse==0,"changed_pixels":changed,"max_abs_channel":max,
        "baseline_rgb_sha256":format!("{:x}",Sha256::digest(a)),"candidate_rgb_sha256":format!("{:x}",Sha256::digest(b)),
        "psnr_db":(sse!=0).then(||10.*(255.*255.*a.len() as f64/sse as f64).log10()),
        "psnr_infinite":sse==0,"ssim_y_8x8":if sse==0{1.}else{sum/windows as f64},"human_review":null})
}
pub fn files(left: &str, right: &str) -> Result<Value> {
    let (w, h, a) = read(left)?;
    let (x, y, b) = read(right)?;
    if (w, h) != (x, y) {
        return Err("PNG dimensions differ; resizing would invalidate the comparison".into());
    }
    Ok(compare(&a, &b, w, h))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_and_constant_difference() {
        let a = vec![0; 9 * 7 * 3];
        let b = vec![255; 9 * 7 * 3];
        let same = compare(&a, &a, 9, 7);
        assert_eq!(same["ssim_y_8x8"], 1.);
        assert!(same["psnr_db"].is_null());
        let diff = compare(&a, &b, 9, 7);
        assert_eq!(diff["psnr_db"], 0.);
        assert_eq!(diff["changed_pixels"], 63);
        assert!((diff["ssim_y_8x8"].as_f64().unwrap() - 1. / 10001.).abs() < 1e-12);
    }
}
