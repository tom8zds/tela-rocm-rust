use super::{
    weights::{Layer, Model, Norm},
    Result,
};
use crate::{hipMemcpy, hip_error, DeviceBuffer as Buf, HipMemcpyKind};
use std::{ffi::c_void, ptr::null};

type In = *const c_void;
type Out = *mut c_void;
extern "C" {
    fn tela_aenc_conv(
        x: In,
        w: In,
        bias: In,
        residual: In,
        y: Out,
        rows: i32,
        input: i32,
        out: i32,
        taps: i32,
        stride: i32,
        dilation: i32,
        pad: i32,
    ) -> i32;
    fn tela_aenc_snake(x: In, alpha: In, y: Out, count: i32, width: i32) -> i32;
    fn tela_aenc_norm(x: In, gamma: In, beta: In, y: Out, rows: i32, width: i32) -> i32;
    fn tela_aenc_attention(qkv: In, pooled: Out, steps: i32) -> i32;
    fn tela_aenc_gate(g: Out, up: In, count: i32) -> i32;
}

fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(hip_error(rc))
    }
}

// Each stream occupies a contiguous [rows, width] matrix. The caller limits
// PCM chunks to 224 steps and the full head to the gfx1100 LDS bound.
pub(super) struct Signal {
    data: Buf,
    rows: usize,
    width: usize,
}

impl Signal {
    pub fn empty(rows: usize, width: usize) -> Result<Self> {
        let count = rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| n > 0 && n <= i32::MAX as usize - 255)
            .ok_or("invalid audio encoder allocation")?;
        Ok(Self {
            data: Buf::new(count * 4)?,
            rows,
            width,
        })
    }

    fn conv(
        &self,
        layer: &Layer<'_>,
        stride: usize,
        dilation: usize,
        residual: Option<&Self>,
    ) -> Result<Self> {
        let out = layer.bias.len();
        let rows = self.rows / stride;
        if self.width != layer.input
            || !self.rows.is_multiple_of(stride)
            || residual.is_some_and(|r| r.rows != rows || r.width != out)
        {
            return Err("incompatible audio encoder convolution".into());
        }
        let pad = if stride == 1 {
            dilation * (layer.taps - 1) / 2
        } else {
            stride.div_ceil(2)
        };
        let w = Buf::upload_direct(layer.weight)?;
        let b = Buf::upload(&layer.bias)?;
        let y = Self::empty(rows, out)?;
        check(unsafe {
            tela_aenc_conv(
                self.data.ptr,
                w.ptr,
                b.ptr,
                residual.map_or(null(), |r| r.data.ptr),
                y.data.ptr,
                self.rows as i32,
                self.width as i32,
                out as i32,
                layer.taps as i32,
                stride as i32,
                dilation as i32,
                pad as i32,
            )
        })?;
        Ok(y)
    }

    fn snake(&self, alpha: &[f32]) -> Result<Self> {
        if alpha.len() != self.width {
            return Err("invalid audio Snake width".into());
        }
        let a = Buf::upload(alpha)?;
        let y = Self::empty(self.rows, self.width)?;
        check(unsafe {
            tela_aenc_snake(
                self.data.ptr,
                a.ptr,
                y.data.ptr,
                (self.data.bytes / 4) as i32,
                self.width as i32,
            )
        })?;
        Ok(y)
    }

    fn norm(&self, norm: &Norm) -> Result<Self> {
        if norm.gamma.len() != self.width || norm.beta.len() != self.width {
            return Err("invalid audio LayerNorm width".into());
        }
        let gamma = Buf::upload(&norm.gamma)?;
        let beta = Buf::upload(&norm.beta)?;
        let y = Self::empty(self.rows, self.width)?;
        check(unsafe {
            tela_aenc_norm(
                self.data.ptr,
                gamma.ptr,
                beta.ptr,
                y.data.ptr,
                (2 * self.rows) as i32,
                self.width as i32,
            )
        })?;
        Ok(y)
    }

    // audio_vae.cpp:115-150. Halos participate in every convolution, but only
    // the core rows of the last convolution enter the full causal sequence.
    pub fn chunk(model: &Model<'_>, samples: &[f32]) -> Result<Self> {
        let pcm = Self {
            data: Buf::upload(samples)?,
            rows: samples.len() / 2,
            width: 1,
        };
        let mut x = pcm.conv(&model.stem, 1, 1, None)?;
        for block in &model.blocks {
            for unit in &block.units {
                let wide = x
                    .snake(&unit.first)?
                    .conv(&unit.wide, 1, unit.dilation, None)?;
                x = wide
                    .snake(&unit.second)?
                    .conv(&unit.narrow, 1, 1, Some(&x))?;
            }
            x = x
                .snake(&block.alpha)?
                .conv(&block.down, block.stride, 1, None)?;
        }
        x.snake(&model.alpha)?.conv(&model.last, 1, 1, None)
    }

    pub fn copy_core(
        &mut self,
        chunk: &Self,
        start: usize,
        trim: usize,
        count: usize,
    ) -> Result<()> {
        if self.width != chunk.width || start + count > self.rows || trim + count > chunk.rows {
            return Err("invalid audio chunk range".into());
        }
        let bytes = self.width * 4;
        for s in 0..2 {
            check(unsafe {
                hipMemcpy(
                    self.data.ptr.byte_add((s * self.rows + start) * bytes),
                    chunk.data.ptr.byte_add((s * chunk.rows + trim) * bytes),
                    count * bytes,
                    HipMemcpyKind::DeviceToDevice,
                )
            })?;
        }
        Ok(())
    }

    // audio_vae.cpp:178-211. Project both branches from the same encoder
    // output. In particular the MLP takes two successive normalizations.
    pub fn head(&self, model: &Model<'_>) -> Result<Vec<f32>> {
        let pooled = Self::empty(self.rows, 32)?;
        {
            let qkv = self.norm(&model.norm1)?.conv(&model.qkv, 1, 1, None)?;
            check(unsafe { tela_aenc_attention(qkv.data.ptr, pooled.data.ptr, self.rows as i32) })?;
        }
        let direct = self.norm(&model.norm3)?.conv(&model.proj, 1, 1, None)?;
        let mixed = pooled.conv(&model.attn_proj, 1, 1, Some(&direct))?;
        let norm = mixed.norm(&model.norm2)?.norm(&model.norm_mlp)?;
        let gate = norm.conv(&model.gate, 1, 1, None)?;
        let up = norm.conv(&model.up, 1, 1, None)?;
        check(unsafe { tela_aenc_gate(gate.data.ptr, up.data.ptr, (gate.data.bytes / 4) as i32) })?;
        let z = gate
            .conv(&model.down, 1, 1, Some(&mixed))?
            .conv(&model.mean_proj, 1, 1, None)?;
        let mut values = vec![0.; self.rows * 64];
        z.data.download(&mut values)?;
        Ok(values)
    }
}
