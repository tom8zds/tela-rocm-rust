//! Full-precision (bf16-held) linear layers.
//!
//! The token refiner and the image VAE store their weights in F16/BF16 rather than the
//! ConvRot INT8 format the DiT blocks use, so they need a plain `y = x @ W^T + b` path.
//! This is a straightforward CPU reference; the GPU version will use the same operand
//! layouts.

/// Backend that runs the `y = x @ W^T + b` multiply somewhere other than the host.
/// GPU backends can be bound to a render thread and its active device.
/// Sharing a weight within one model does not require cross-thread access.
pub trait Bf16Matmul {
    fn forward(&self, x: &[f32], m: usize) -> Result<Vec<f32>, String>;
}

/// A `[n, k]` row-major weight plus an optional `[n]` bias, held as f32.
///
/// With a backend the host `w` may be empty: the weights then live wherever the backend
/// put them.
pub struct LinearBf16 {
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
    backend: Option<std::sync::Arc<dyn Bf16Matmul>>,
}

impl LinearBf16 {
    pub fn new(w: Vec<f32>, b: Option<Vec<f32>>, n: usize, k: usize) -> Self {
        assert_eq!(w.len(), n * k, "weight must be [n, k]");
        if let Some(bias) = &b {
            assert_eq!(bias.len(), n, "bias must be [n]");
        }
        Self { w, b, n, k, backend: None }
    }

    /// Backend-held weights; `b` is kept for callers that only need the bias values.
    pub fn with_backend(
        backend: std::sync::Arc<dyn Bf16Matmul>,
        b: Option<Vec<f32>>,
        n: usize,
        k: usize,
    ) -> Self {
        Self { w: Vec::new(), b, n, k, backend: Some(backend) }
    }

    /// `y[m, n] = x[m, k] @ W^T + b`, accumulated in f32.
    pub fn forward(&self, x: &[f32], m: usize) -> Vec<f32> {
        self.try_forward(x, m).expect("linear forward failed")
    }

    /// Same as [`Self::forward`], but surfaces backend errors.
    pub fn try_forward(&self, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        assert_eq!(x.len(), m * self.k, "x must be [m, k]");
        if let Some(backend) = &self.backend {
            return backend.forward(x, m);
        }
        let mut y = vec![0.0f32; m * self.n];
        for r in 0..m {
            let xr = &x[r * self.k..(r + 1) * self.k];
            for o in 0..self.n {
                let wr = &self.w[o * self.k..(o + 1) * self.k];
                let mut acc = 0.0f32;
                for kk in 0..self.k {
                    acc += xr[kk] * wr[kk];
                }
                if let Some(bias) = &self.b {
                    acc += bias[o];
                }
                y[r * self.n + o] = acc;
            }
        }
        Ok(y)
    }
}

/// Row-major `[n, k]` chunk of a bigger matrix, for tests that slice a checkpoint tensor.
pub fn slice_rows(data: &[f32], row_stride: usize, start_row: usize, rows: usize) -> Vec<f32> {
    data[start_row * row_stride..(start_row + rows) * row_stride].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_weight_passes_values_through() {
        let k = 4;
        let n = 4;
        let mut w = vec![0.0f32; n * k];
        for i in 0..4 {
            w[i * k + i] = 1.0;
        }
        let lin = LinearBf16::new(w, None, n, k);
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(lin.forward(&x, 1), x);
    }
}
