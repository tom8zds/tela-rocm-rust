//! Normalisation and activations used by the DiT block.
//!
//! `ada_rms_norm` mirrors `ada_norm_kernel` in `kernels/norm/norm.cu` with
//! `center_mean = false` (the DiT default in `nn/norm.h`), i.e. RMSNorm followed by the
//! AdaLN affine: `y = h * rsqrt(mean(h^2) + eps) * w * (1 + scale) + shift`.
//!
//! `silu` mirrors `silu_f32` in `kernels/common/convert.cuh`: `x / (1 + exp(-x))`.
//!
//! tela rounds the output of both to bf16; [`to_bf16`] is provided so callers can reproduce
//! that, and the parity test compares after that rounding.

/// bf16 rounding, round-to-nearest-even, keeping the value in f32.
///
/// Same effect as `__float2bfloat16_rn` followed by a widen back to f32.
pub fn to_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    if x.is_nan() {
        return x;
    }
    // Round-to-nearest-even on the low 16 bits.
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    f32::from_bits(rounded & 0xffff_0000)
}

/// Round a slice to bf16 in place (value-wise; still stored as f32).
pub fn round_bf16_slice(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        *v = to_bf16(*v);
    }
}

/// `silu(x) = x / (1 + exp(-x))`, in f32 like the kernel.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU: `silu(gate) * up` elementwise.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    for i in 0..gate.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// AdaLN-modulated RMSNorm for one row.
///
/// * `h`      — row of `cols` values (already bf16-rounded)
/// * `weight` — `[cols]`, the block's `norm1`/`norm2` weight
/// * `shift`  — `[cols]`, from the adaln table
/// * `scale`  — `[cols]`, from the adaln table
///
/// The sum of squares is accumulated sequentially in f32 so the result is reproducible;
/// tela reduces it across a block, which differs by a few ulps — after the bf16 rounding
/// the two agree.
pub fn ada_rms_norm(h: &[f32], weight: &[f32], shift: &[f32], scale: &[f32], eps: f32) -> Vec<f32> {
    let cols = h.len();
    assert_eq!(weight.len(), cols);
    assert_eq!(shift.len(), cols);
    assert_eq!(scale.len(), cols);

    let mut ss = 0.0f32;
    for &v in h {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();

    let mut out = vec![0.0f32; cols];
    for c in 0..cols {
        let normed = h[c] * inv * weight[c];
        out[c] = to_bf16(normed * (1.0 + scale[c]) + shift[c]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_matches_half_to_even() {
        // Values that are exactly representable in bf16 (8-bit mantissa incl. implicit bit).
        assert_eq!(to_bf16(1.0), 1.0);
        assert_eq!(to_bf16(1.0078125), 1.0078125); // 1 + 2^-7
        assert_eq!(to_bf16(2.0), 2.0);
        assert_eq!(to_bf16(0.5), 0.5);
        // 1 + 2^-10 is not representable and rounds down to 1.0.
        assert_eq!(to_bf16(1.0 + 2f32.powi(-10)), 1.0);
        // Exactly halfway between 1.0 and 1 + 2^-7 rounds to even, i.e. 1.0.
        let halfway = 1.0f32 + 2f32.powi(-8);
        assert_eq!(to_bf16(halfway), 1.0);
    }

    #[test]
    fn silu_matches_the_definition() {
        assert!((silu(0.0) - 0.0).abs() < 1e-7);
        assert!((silu(1.0) - (1.0 / (1.0 + (-1.0f32).exp()))).abs() < 1e-7);
        assert!(silu(-10.0) > -1e-3 && silu(-10.0) < 0.0);
    }

    #[test]
    fn rms_norm_with_identity_affine_is_plain_rms() {
        let h = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![1.0f32; 4];
        let zero = vec![0.0f32; 4];
        let out = ada_rms_norm(&h, &w, &zero, &zero, 0.0);
        // mean square = (1+4+9+16)/4 = 7.5, rms = 2.7386...
        let inv = 1.0 / 7.5f32.sqrt();
        for (i, v) in out.iter().enumerate() {
            let want = to_bf16(h[i] * inv);
            assert_eq!(*v, want);
        }
    }
}
