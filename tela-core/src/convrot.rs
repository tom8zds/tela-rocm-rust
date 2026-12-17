//! ConvRot INT8: the 256-wide Hadamard basis tela stores its quantized weights in.
//!
//! Semantics copied from `tela-rocm/weights.py`:
//!   * weights are stored as int8 codes + one f32 scale per output row, **already in the
//!     rotated basis**;
//!   * activations are rotated by the same H (per 256-wide group of the K axis) and then
//!     quantized per row, so `(x璺疕)(W璺疕)宀偓 == x璺疻宀偓`;
//!   * the GEMM accumulates in int32 and is rescaled in f32: `y = acc * sx * sw`.
//!
//! This module is the CPU reference. A GPU kernel must reproduce these numbers.

/// Width of the ConvRot group; the basis is a 256x256 Hadamard matrix.
pub const GROUP: usize = 256;

/// `H4/2`: the seed of the Kronecker construction.
const H4: [[f64; 4]; 4] = [
    [1.0, 1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0, 1.0],
];

/// Row-major `GROUP x GROUP` Hadamard, `(H4/2)` to the 4th Kronecker power.
///
/// Symmetric and orthogonal: `H璺疕宀偓 = I`, which is why rotating both sides cancels out.
pub fn hadamard256() -> Vec<f64> {
    let mut m: Vec<f64> = H4.iter().flatten().map(|v| v / 2.0).collect();
    let mut n = 4usize;
    for _ in 0..3 {
        // kron(m, H4/2)
        let mut out = vec![0.0f64; (n * 4) * (n * 4)];
        for i in 0..n {
            for j in 0..n {
                let a = m[i * n + j];
                for r in 0..4 {
                    for c in 0..4 {
                        out[(i * 4 + r) * (n * 4) + (j * 4 + c)] = a * (H4[r][c] / 2.0);
                    }
                }
            }
        }
        m = out;
        n *= 4;
    }
    debug_assert_eq!(n, GROUP);
    m
}

/// Cached `hadamard256()`; building the matrix is cheap but it is used per linear layer.
pub fn hadamard256_cached() -> &'static [f64] {
    use std::sync::OnceLock;
    static H: OnceLock<Vec<f64>> = OnceLock::new();
    H.get_or_init(hadamard256).as_slice()
}

/// `x.view(m, k/GROUP, GROUP) @ H`, accumulated in f64 like the reference does.
///
/// Returns `None` when K is not a multiple of `GROUP`; the reference passes those
/// through unrotated.
pub fn rotate_activations(x: &[f32], m: usize, k: usize, h: &[f64]) -> Option<Vec<f64>> {
    if k % GROUP != 0 {
        return None;
    }
    debug_assert_eq!(h.len(), GROUP * GROUP);
    let groups = k / GROUP;
    let mut out = vec![0.0f64; m * k];
    for row in 0..m {
        for g in 0..groups {
            let src = &x[row * k + g * GROUP..row * k + (g + 1) * GROUP];
            let dst = &mut out[row * k + g * GROUP..row * k + (g + 1) * GROUP];
            for (j, d) in dst.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for (i, &s) in src.iter().enumerate() {
                    acc += s as f64 * h[i * GROUP + j];
                }
                *d = acc;
            }
        }
    }
    Some(out)
}

/// Per-row symmetric int8 quantization, round-half-to-even like numpy/torch.
///
/// `scale = max|x| / 127` per row, floored at 1e-30, and returned as f32 (as the
/// reference does). The division and rounding happen in f64.
pub fn quantize_rows(x: &[f64], m: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; m * k];
    let mut scales = vec![0f32; m];
    for row in 0..m {
        let src = &x[row * k..(row + 1) * k];
        let amax = src.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let scale = (amax.max(1e-30)) / 127.0;
        scales[row] = scale as f32;
        let dst = &mut q[row * k..(row + 1) * k];
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            let r = (v / scale).round_ties_even().clamp(-127.0, 127.0);
            *d = r as i8;
        }
    }
    (q, scales)
}

/// Backend for the int8 matmul inside a [`ConvRotInt8Linear`].
///
/// The CPU implementation lives here; a GPU one can be plugged in from another crate (see
/// `tela-hip`), which is what makes the same model code run on either.
pub trait Int8Matmul {
    /// `acc[m, n] = q[m, k] 璺?codes宀偓`, int32 accumulate.
    fn matmul(&self, q: &[i8], m: usize) -> Result<Vec<i32>, String>;

    /// Optionally fuse rotation, quantization and the GEMM in one backend call.
    ///
    /// Returning `None` means "do it on the host and call [`Self::matmul`]".
    fn fused(&self, _x: &[f32], _m: usize) -> Option<Result<(Vec<i32>, Vec<f32>), String>> {
        None
    }
}

/// A ConvRot INT8 linear layer: `[N, K]` codes in the rotated basis, `[N]` row scales.
pub struct ConvRotInt8Linear {
    /// `[N, K]`, row-major. `None` when the weights only live on the device.
    pub codes: Option<Vec<i8>>,
    /// `[N]`, one f32 scale per output row.
    pub scale: Vec<f32>,
    /// `[N]`, optional.
    pub bias: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
    /// Optional accelerated backend; `None` runs the scalar CPU loop.
    pub device: Option<std::sync::Arc<dyn Int8Matmul>>,
}

impl ConvRotInt8Linear {
    pub fn new(codes: Vec<i8>, scale: Vec<f32>, bias: Option<Vec<f32>>, n: usize, k: usize) -> Self {
        assert_eq!(codes.len(), n * k, "codes must be [N, K]");
        assert_eq!(scale.len(), n, "scale must be [N]");
        if let Some(b) = &bias {
            assert_eq!(b.len(), n, "bias must be [N]");
        }
        Self { codes: Some(codes), scale, bias, n, k, device: None }
    }

    /// A layer whose codes live on an accelerator; the host keeps only the row scales.
    pub fn new_device_only(
        scale: Vec<f32>,
        bias: Option<Vec<f32>>,
        n: usize,
        k: usize,
        device: std::sync::Arc<dyn Int8Matmul>,
    ) -> Self {
        assert_eq!(scale.len(), n, "scale must be [N]");
        Self { codes: None, scale, bias, n, k, device: Some(device) }
    }

    fn matmul(&self, q: &[i8], m: usize) -> Vec<i32> {
        match &self.device {
            Some(dev) => dev
                .matmul(q, m)
                .unwrap_or_else(|e| panic!("device matmul failed: {e}")),
            None => {
                let codes = self
                    .codes
                    .as_ref()
                    .expect("a linear layer needs either host codes or a device backend");
                let mut acc = vec![0i32; m * self.n];
                for i in 0..m {
                    for j in 0..self.n {
                        let mut s = 0i32;
                        for kk in 0..self.k {
                            s += q[i * self.k + kk] as i32 * codes[j * self.k + kk] as i32;
                        }
                        acc[i * self.n + j] = s;
                    }
                }
                acc
            }
        }
    }

    /// Dequantize to a `[N, K]` f32 weight, undoing the ConvRot basis.
    ///
    /// Mirrors `Int8ConvRotLinear.dequant(rotate_back=True)`: `codes * scale` is computed
    /// in **f64** (numpy does the same before the matmul), then each 256-wide group is
    /// multiplied by H with f64 accumulation and cast back to f32 at the very end.
    pub fn dequant(&self, h: &[f64]) -> Vec<f32> {
        let mut w = vec![0.0f64; self.n * self.k];
        let codes = self.codes.as_ref().expect("dequant needs host codes");
        for row in 0..self.n {
            let s = self.scale[row] as f64;
            for col in 0..self.k {
                w[row * self.k + col] = codes[row * self.k + col] as f64 * s;
            }
        }
        if self.k % GROUP != 0 {
            return w.iter().map(|&v| v as f32).collect();
        }
        let groups = self.k / GROUP;
        let mut out = vec![0.0f32; self.n * self.k];
        for row in 0..self.n {
            for g in 0..groups {
                let base = row * self.k + g * GROUP;
                for j in 0..GROUP {
                    let mut acc = 0.0f64;
                    for i in 0..GROUP {
                        acc += w[base + i] * h[i * GROUP + j];
                    }
                    out[base + j] = acc as f32;
                }
            }
        }
        out
    }

    /// `y = x @ W宀偓 (+ bias)` with dynamic per-row INT8 activation quantization.
    ///
    /// `x` is `[m, k]` f32; the result is `[m, n]` f32 (the reference casts to bf16 at
    /// the end, which this CPU reference keeps in f32 on purpose).
    pub fn forward(&self, x: &[f32], m: usize, h: &[f64]) -> Vec<f32> {
        assert_eq!(x.len(), m * self.k, "x must be [m, k]");

        // The optional device transform is only defined for the canonical
        // basis. Preserve the host reference for custom matrices and layouts.
        let fused = if m > 0 && self.k % GROUP == 0 && std::ptr::eq(h, hadamard256_cached()) {
            self.device.as_ref().and_then(|device| device.fused(x, m))
        } else {
            None
        };
        let (acc, sx) = if let Some(result) = fused {
            result.expect("device rotation and GEMM failed")
        } else {
            let rot = rotate_activations(x, m, self.k, h)
                .unwrap_or_else(|| x.iter().map(|&v| v as f64).collect());
            let (q, sx) = quantize_rows(&rot, m, self.k);
            (self.matmul(&q, m), sx)
        };
        let mut y = vec![0.0f32; m * self.n];
        for i in 0..m {
            for j in 0..self.n {
                // Same operation order as the reference: (acc -> f32) * sx, then * sw, then + bias.
                let mut v = (acc[i * self.n + j] as f32) * sx[i];
                v *= self.scale[j];
                if let Some(b) = &self.bias {
                    v += b[j];
                }
                y[i * self.n + j] = v;
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hadamard_is_orthogonal() {
        let h = hadamard256();
        // Check a handful of rows: H璺疕宀偓 == I.
        for a in [0usize, 1, 17, 128, 255] {
            for b in [0usize, 1, 17, 128, 255] {
                let mut acc = 0.0f64;
                for k in 0..GROUP {
                    acc += h[a * GROUP + k] * h[b * GROUP + k];
                }
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((acc - want).abs() < 1e-12, "H璺疕宀偓[{a}][{b}] = {acc}, want {want}");
            }
        }
    }

    #[test]
    fn rotation_roundtrip_preserves_dot_products() {
        // (x璺疕)璺?w璺疕)宀偓 == x璺痺宀偓 閳?the identity the whole scheme rests on.
        let h = hadamard256();
        let n = 4;
        let k = GROUP;
        let m = 3;
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 53 % 97) as f32 - 48.0) / 23.0).collect();

        let xr = rotate_activations(&x, m, k, &h).unwrap();
        let wr = rotate_activations(&w, n, k, &h).unwrap();

        for i in 0..m {
            for j in 0..n {
                let mut direct = 0.0f64;
                let mut rotated = 0.0f64;
                for t in 0..k {
                    direct += x[i * k + t] as f64 * w[j * k + t] as f64;
                    rotated += xr[i * k + t] * wr[j * k + t];
                }
                assert!((direct - rotated).abs() < 1e-9, "{direct} vs {rotated}");
            }
        }
    }
}




