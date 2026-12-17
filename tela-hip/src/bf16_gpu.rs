//! Full-precision (f16-held) linear layers on the device.
//!
//! Backs [`tela_core::linear_bf16::LinearBf16`] for the token refiner: the checkpoint holds
//! bf16 weights, which are uploaded once, converted to f16 in place, and multiplied with the
//! small-`m` kernel. Rows are prompt tokens (a handful), so the weights are read exactly
//! once per call and the arithmetic is memory-bound.

use std::ffi::c_void;

use crate::vae_gpu::f16_bits;
use crate::{hip_error, DeviceBuffer};
use std::os::raw::c_int;

extern "C" {
    fn hip_gemm_f16_small_m(
        x: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn hip_bf16_to_f16(src: *const c_void, dst: *mut c_void, n: i64) -> c_int;
}

/// An `[n, k]` f16 weight (plus optional f32 bias) resident on the device.
pub struct Bf16LinearGpu {
    w: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    pub n: usize,
    pub k: usize,
}

impl Bf16LinearGpu {
    /// Upload raw bf16 weight bytes (`n * k * 2`) and convert them to f16 on the device.
    pub fn from_bf16_bytes(
        bytes: &[u8],
        n: usize,
        k: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self, String> {
        if bytes.len() != n * k * 2 {
            return Err(format!(
                "weight must be {} bf16 bytes, got {}",
                n * k * 2,
                bytes.len()
            ));
        }
        let w = DeviceBuffer::new(bytes.len())?;
        w.write_at(0, bytes)?;
        let rc = unsafe { hip_bf16_to_f16(w.ptr as *const c_void, w.ptr, (n * k) as i64) };
        if rc != 0 {
            return Err(hip_error(rc));
        }
        let bias = match bias {
            Some(b) if b.len() == n => Some(DeviceBuffer::upload(b)?),
            Some(_) => return Err("bias length mismatch".into()),
            None => None,
        };
        Ok(Self { w, bias, n, k })
    }

    pub fn device_bytes(&self) -> usize {
        self.n * self.k * 2 + self.bias.as_ref().map(|_| self.n * 4).unwrap_or(0)
    }
}

impl tela_core::linear_bf16::Bf16Matmul for Bf16LinearGpu {
    fn forward(&self, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        if x.len() != m * self.k {
            return Err(format!("x must be [{m}, {}], got {}", self.k, x.len()));
        }
        // The kernel handles at most 8 rows per launch (one warp group of rows); longer
        // inputs are split into row chunks so prompts of any length stay on the fast path.
        const CHUNK: usize = 8;
        let mut y = vec![0f32; m * self.n];
        let mut start = 0usize;
        while start < m {
            let rows = (m - start).min(CHUNK);
            let xf16: Vec<u16> = x[start * self.k..(start + rows) * self.k]
                .iter()
                .map(|&v| f16_bits(v))
                .collect();
            let d_x = DeviceBuffer::upload(&xf16)?;
            let d_y = DeviceBuffer::new(rows * self.n * 4)?;
            let rc = unsafe {
                hip_gemm_f16_small_m(
                    d_x.ptr,
                    self.w.ptr,
                    self.bias.as_ref().map(|b| b.ptr).unwrap_or(std::ptr::null_mut()),
                    d_y.ptr,
                    rows as c_int,
                    self.n as c_int,
                    self.k as c_int,
                )
            };
            if rc != 0 {
                return Err(hip_error(rc));
            }
            d_y.download(&mut y[start * self.n..(start + rows) * self.n])?;
            start += rows;
        }
        Ok(y)
    }
}
