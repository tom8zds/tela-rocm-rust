//! AdaLN curves: how the image checkpoint turns a timestep into modulation vectors.
//!
//! The image model does not carry a time-embedding MLP. It stores a 1025x8 table of curve
//! samples and a tiny projection, exactly as `tela` does:
//!
//! ```text
//! position = clamp(t, 0, 1) * (1025 - 1)
//! low      = min(floor(position), 1023)
//! w        = position - low
//! start    = table[low],  end = table[low + 1]
//! curve    = |w| < 0.5 ? start + w * (end - start)
//!                      : end - (end - start) * (1 - w)     // same value, other rounding
//!
//! mod[t]   = curve(t) @ W^T + b                              // W: [out, 8], b: [out]
//! ```
//!
//! The two branches are algebraically identical but round differently; tela's kernel picks
//! the second for `w >= 0.5`, so a bit-comparable port must do the same.

/// Number of sampled points in the curve table.
pub const CURVE_POINTS: usize = 1025;
/// Width of one curve sample (the "8" in the checkpoint's `[1025, 8]`).
pub const CURVE_WIDTH: usize = 8;

/// Interpolate one 8-wide row of the curve table at timestep `t`.
///
/// Mirrors `curve_kernel` in `models/h3/kernels/dit_embed.cu`, including its
/// `|w| < 0.5` branch selection.
pub fn sample_curve(table: &[f32], t: f32) -> [f32; CURVE_WIDTH] {
    assert!(
        table.len() >= CURVE_POINTS * CURVE_WIDTH,
        "curve table must be [{CURVE_POINTS}, {CURVE_WIDTH}]"
    );
    let clamped = t.clamp(0.0, 1.0);
    let position = clamped * (CURVE_POINTS as f32 - 1.0);
    let low = (position.floor() as usize).min(CURVE_POINTS - 2);
    let w = position - low as f32;

    let mut out = [0.0f32; CURVE_WIDTH];
    for (j, slot) in out.iter_mut().enumerate() {
        let start = table[low * CURVE_WIDTH + j];
        let end = table[(low + 1) * CURVE_WIDTH + j];
        *slot = if w.abs() < 0.5 {
            start + w * (end - start)
        } else {
            end - (end - start) * (1.0 - w)
        };
    }
    out
}

/// `out = curve @ W^T + b`, with `W: [out_size, 8]` and `b: [out_size]`.
///
/// tela accumulates this projection in f32 on the GPU (`project_adaln`); the reference here
/// uses f64 and casts at the end, which is what the numpy golden does.
pub fn project_adaln(curve: &[f32], w: &[f32], bias: &[f32], out_size: usize) -> Vec<f32> {
    assert_eq!(curve.len(), CURVE_WIDTH, "curve must be [{CURVE_WIDTH}]");
    assert_eq!(w.len(), out_size * CURVE_WIDTH, "W must be [out_size, {CURVE_WIDTH}]");
    assert_eq!(bias.len(), out_size, "bias must be [out_size]");

    let mut out = vec![0.0f32; out_size];
    for i in 0..out_size {
        let row = &w[i * CURVE_WIDTH..(i + 1) * CURVE_WIDTH];
        let mut acc = 0.0f64;
        for j in 0..CURVE_WIDTH {
            acc += curve[j] as f64 * row[j] as f64;
        }
        out[i] = (acc + bias[i] as f64) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_interpolation_endpoints_are_exact() {
        // A table whose rows are 10 * row_index makes the interpolation easy to check.
        let mut table = vec![0.0f32; CURVE_POINTS * CURVE_WIDTH];
        for p in 0..CURVE_POINTS {
            for j in 0..CURVE_WIDTH {
                table[p * CURVE_WIDTH + j] = (p * 10) as f32 + j as f32;
            }
        }
        assert_eq!(sample_curve(&table, 0.0)[0], 0.0);
        assert_eq!(sample_curve(&table, 1.0)[0], 10240.0);
        // Halfway between points 0 and 1.
        let mid = sample_curve(&table, 0.5 / 1024.0);
        assert!((mid[0] - 5.0).abs() < 1e-3, "got {}", mid[0]);
    }

    #[test]
    fn clamping_pins_out_of_range_timesteps() {
        let mut table = vec![0.0f32; CURVE_POINTS * CURVE_WIDTH];
        for p in 0..CURVE_POINTS {
            table[p * CURVE_WIDTH] = p as f32;
        }
        assert_eq!(sample_curve(&table, -5.0)[0], 0.0);
        assert_eq!(sample_curve(&table, 5.0)[0], (CURVE_POINTS - 1) as f32);
    }
}
