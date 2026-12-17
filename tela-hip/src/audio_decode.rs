//! H3 FP32 stereo audio decoder. 40 latent ticks/s, 32,000 samples/s.
use crate::{hip_error, DeviceBuffer as Buf};
use std::{ffi::c_void, ptr::null};
use tela_core::{video::inspect_audio_vae, MappedSafeTensors};
type In = *const c_void;
type Out = *mut c_void;
type Result<T> = std::result::Result<T, String>;
extern "C" {
    fn tela_audio_denorm(z: In, mean: In, stddev: In, y: Out, ticks: i32) -> i32;
    fn tela_audio_conv(
        x: In,
        w: In,
        b: In,
        res: In,
        y: Out,
        rows: i32,
        input: i32,
        channels: i32,
        taps: i32,
        dilation: i32,
        stride: i32,
    ) -> i32;
    fn tela_audio_snake(x: In, params: In, up: Out, out: Out, rows: i32, channels: i32) -> i32;
    fn tela_audio_avg(a: In, b: In, c: In, dst: Out, n: i32) -> i32;
}
fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(hip_error(rc))
    }
}
fn load(st: &MappedSafeTensors, key: &str, n: usize) -> Result<Buf> {
    let raw = st.bytes(key).map_err(|e| e.to_string())?;
    if raw.len() != 4 * n || st.meta(key).map_err(|e| e.to_string())?.dtype != tela_core::Dtype::F32
    {
        return Err(format!("wrong FP32 audio parameter {key}"));
    }
    Buf::upload(raw)
}
struct Signal {
    data: Buf,
    rows: usize,
    dim: usize,
}
impl Signal {
    fn new(rows: usize, dim: usize) -> Result<Self> {
        Ok(Self {
            rows,
            dim,
            data: Buf::new(2 * rows * dim * 4)?,
        })
    }
    fn snake(&self, st: &MappedSafeTensors, name: &str) -> Result<Self> {
        let mut params = Vec::new();
        for (suffix, n) in [
            ("upsample.filter", 12),
            ("downsample.lowpass.filter", 12),
            ("act.alpha", self.dim),
            ("act.beta", self.dim),
        ] {
            let key = format!("{name}.{suffix}");
            let part = st.f32(&key).map_err(|e| e.to_string())?;
            if part.len() != n {
                return Err(format!("invalid {key}"));
            }
            params.extend(part);
        }
        let params = Buf::upload(&params)?;
        let up = Buf::new(2 * self.data.bytes)?;
        let out = Self::new(self.rows, self.dim)?;
        check(unsafe {
            tela_audio_snake(
                self.data.ptr,
                params.ptr,
                up.ptr,
                out.data.ptr,
                self.rows as i32,
                self.dim as i32,
            )
        })?;
        Ok(out)
    }
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        st: &MappedSafeTensors,
        name: &str,
        channels: usize,
        taps: usize,
        stride: usize,
        dilation: usize,
        residual: Option<&Self>,
    ) -> Result<Self> {
        let w = load(st, &format!("{name}.weight"), channels * self.dim * taps)?;
        let b = if channels == 1 {
            None
        } else {
            Some(load(st, &format!("{name}.bias"), channels)?)
        };
        let y = Self::new(self.rows * stride, channels)?;
        if residual.is_some_and(|r| r.rows != y.rows || r.dim != y.dim) {
            return Err("audio residual mismatch".into());
        }
        check(unsafe {
            tela_audio_conv(
                self.data.ptr,
                w.ptr,
                b.as_ref().map_or(null(), |v| v.ptr),
                residual.map_or(null(), |r| r.data.ptr),
                y.data.ptr,
                self.rows as i32,
                self.dim as i32,
                channels as i32,
                taps as i32,
                dilation as i32,
                stride as i32,
            )
        })?;
        Ok(y)
    }
    fn branch(&self, st: &MappedSafeTensors, idx: usize, taps: usize) -> Result<Self> {
        let p = format!("decoder.resblocks.{idx}");
        let mut last = None;
        for (j, dilation) in [1, 3, 5].into_iter().enumerate() {
            let residual = last.as_ref().unwrap_or(self);
            let y = residual
                .snake(st, &format!("{p}.activations.{}", j * 2))?
                .conv(
                    st,
                    &format!("{p}.convs1.{j}"),
                    self.dim,
                    taps,
                    1,
                    dilation,
                    None,
                )?
                .snake(st, &format!("{p}.activations.{}", j * 2 + 1))?
                .conv(
                    st,
                    &format!("{p}.convs2.{j}"),
                    self.dim,
                    taps,
                    1,
                    1,
                    Some(residual),
                )?;
            last = Some(y);
        }
        last.ok_or_else(|| "empty audio branch".into())
    }
}
fn chunk(st: &MappedSafeTensors, z: &[f32], ticks: usize) -> Result<Vec<f32>> {
    let mean = load(st, "latents_mean", 32)?;
    let stddev = load(st, "latents_std", 32)?;
    let input = Buf::upload(z)?;
    let latent = Signal::new(ticks, 32)?;
    check(unsafe {
        tela_audio_denorm(
            input.ptr,
            mean.ptr,
            stddev.ptr,
            latent.data.ptr,
            ticks as i32,
        )
    })?;
    let mut x = latent.conv(st, "dec_in_proj", 2048, 1, 1, 1, None)?.conv(
        st,
        "decoder.conv_pre",
        1024,
        7,
        1,
        1,
        None,
    )?;
    for (i, stride) in [5, 5, 2, 2, 2, 2, 2].into_iter().enumerate() {
        let up = x.conv(
            st,
            &format!("decoder.ups.{i}.0"),
            x.dim / 2,
            if stride == 5 { 9 } else { 4 },
            stride,
            1,
            None,
        )?;
        let a = up.branch(st, i * 3, 3)?;
        let b = up.branch(st, i * 3 + 1, 7)?;
        let c = up.branch(st, i * 3 + 2, 11)?;
        check(unsafe {
            tela_audio_avg(
                a.data.ptr,
                b.data.ptr,
                c.data.ptr,
                up.data.ptr,
                (up.data.bytes / 4) as i32,
            )
        })?;
        x = up;
        eprintln!("Audio VAE stage {}/7", i + 1);
    }
    let out =
        x.snake(st, "decoder.activation_post")?
            .conv(st, "decoder.conv_post", 1, 7, 1, 1, None)?;
    let mut pcm = vec![0f32; ticks * 800 * 2];
    out.data.download(&mut pcm)?;
    if !pcm.iter().all(|v| v.is_finite()) {
        return Err("nonfinite audio VAE output".into());
    }
    Ok(pcm)
}
/// Return interleaved left and right PCM. Long clips use a 32-tick halo.
pub fn decode(st: &MappedSafeTensors, z: &[f32], ticks: usize) -> Result<Vec<f32>> {
    if ticks == 0 || ticks.checked_mul(64) != Some(z.len()) {
        return Err("invalid audio latent dimensions".into());
    }
    inspect_audio_vae(st)?;
    let mut pcm = Vec::new();
    let stride = if ticks <= 320 { ticks } else { 256 };
    for start in (0..ticks).step_by(stride) {
        let stop = (start + stride).min(ticks);
        let low = start.saturating_sub(32);
        let high = (stop + 32).min(ticks);
        let mut local = Vec::with_capacity((high - low) * 64);
        for row in z.chunks_exact(ticks) {
            local.extend_from_slice(&row[low..high]);
        }
        let samples = chunk(st, &local, high - low)?;
        pcm.extend_from_slice(&samples[(start - low) * 1600..(stop - low) * 1600]);
    }
    Ok(pcm)
}
