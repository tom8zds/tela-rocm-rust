//! Validate the complete encoder before the first HIP allocation. Keep the large
//! OIK matrices mapped so only the current layer has to be resident on device.
use super::{MappedSafeTensors, Result};
use tela_core::{video::inspect_audio_vae, Dtype};

fn raw<'a>(st: &'a MappedSafeTensors, key: &str, shape: &[usize]) -> Result<&'a [u8]> {
    let m = st.meta(key).map_err(|e| e.to_string())?;
    if m.dtype != Dtype::F32
        || m.shape != shape
        || m.end - m.start != 4 * shape.iter().product::<usize>()
    {
        return Err(format!("expected FP32 {shape:?} for {key}"));
    }
    let data = st
        .payload_range(m.start..m.end)
        .map_err(|e| e.to_string())?;
    if data
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&v| !f32::from_le_bytes(v).is_finite())
    {
        return Err(format!("nonfinite audio parameter {key}"));
    }
    Ok(data)
}

fn vector(st: &MappedSafeTensors, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    raw(st, key, shape)?;
    st.f32(key).map_err(|e| e.to_string())
}

pub(super) struct Layer<'a> {
    pub weight: &'a [u8],
    pub bias: Vec<f32>,
    pub input: usize,
    pub taps: usize,
}

pub(super) struct Norm {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

pub(super) struct Unit<'a> {
    pub dilation: usize,
    pub first: Vec<f32>,
    pub wide: Layer<'a>,
    pub second: Vec<f32>,
    pub narrow: Layer<'a>,
}

pub(super) struct Block<'a> {
    pub units: Vec<Unit<'a>>,
    pub alpha: Vec<f32>,
    pub down: Layer<'a>,
    pub stride: usize,
}

pub(super) struct Model<'a> {
    pub stem: Layer<'a>,
    pub blocks: Vec<Block<'a>>,
    pub alpha: Vec<f32>,
    pub last: Layer<'a>,
    pub norm1: Norm,
    pub norm3: Norm,
    pub qkv: Layer<'a>,
    pub proj: Layer<'a>,
    pub attn_proj: Layer<'a>,
    pub norm2: Norm,
    pub norm_mlp: Norm,
    pub gate: Layer<'a>,
    pub up: Layer<'a>,
    pub down: Layer<'a>,
    pub mean_proj: Layer<'a>,
    pub mean: Vec<f32>,
    pub stddev: Vec<f32>,
}

impl<'a> Model<'a> {
    // models/h3/audio_vae_weights.cpp:111-166. A linear has no tap axis.
    pub fn load(st: &'a MappedSafeTensors) -> Result<Self> {
        let mean = vector(st, "latents_mean", &[32])?;
        let stddev = vector(st, "latents_std", &[32])?;
        if stddev.iter().any(|&v| v <= 0.) {
            return Err("latents_std must be positive".into());
        }
        inspect_audio_vae(st)?;
        let layer = |name: &str, out, input, taps: usize| -> Result<Layer<'a>> {
            let dims = [out, input, taps];
            let shape = if taps == 0 { &dims[..2] } else { &dims[..] };
            Ok(Layer {
                weight: raw(st, &format!("{name}.weight"), shape)?,
                bias: vector(st, &format!("{name}.bias"), &[out])?,
                input,
                taps: taps.max(1),
            })
        };
        let alpha = |name: &str, width| -> Result<Vec<f32>> {
            let data = vector(st, &format!("{name}.alpha"), &[1, width, 1])?;
            if data.contains(&-1e-9) {
                return Err(format!("singular Snake coefficient {name}.alpha"));
            }
            Ok(data)
        };
        let norm = |name: &str, width| -> Result<Norm> {
            Ok(Norm {
                gamma: vector(st, &format!("pre_block.{name}.weight"), &[width])?,
                beta: vector(st, &format!("pre_block.{name}.bias"), &[width])?,
            })
        };
        let mut blocks = Vec::new();
        for (i, stride) in [2, 4, 4, 5, 5].into_iter().enumerate() {
            let name = format!("encoder.block.{}.block", i + 1);
            let dim = 64 << i;
            let mut units = Vec::new();
            for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
                let unit = format!("{name}.{j}.block");
                units.push(Unit {
                    dilation,
                    first: alpha(&format!("{unit}.0"), dim)?,
                    wide: layer(&format!("{unit}.1"), dim, dim, 7)?,
                    second: alpha(&format!("{unit}.2"), dim)?,
                    narrow: layer(&format!("{unit}.3"), dim, dim, 1)?,
                });
            }
            blocks.push(Block {
                units,
                alpha: alpha(&format!("{name}.3"), dim)?,
                down: layer(&format!("{name}.4"), 2 * dim, dim, 2 * stride)?,
                stride,
            });
        }
        let mut bias = Vec::with_capacity(6144);
        for part in ["q_bias", "zero_k_bias", "v_bias"] {
            bias.extend(vector(st, &format!("pre_block.attn.{part}"), &[2048])?);
        }
        Ok(Self {
            stem: layer("encoder.block.0", 64, 1, 7)?,
            blocks,
            alpha: alpha("encoder.block.6", 2048)?,
            last: layer("encoder.block.7", 2048, 2048, 3)?,
            norm1: norm("norm1", 2048)?,
            norm3: norm("norm3", 2048)?,
            qkv: Layer {
                weight: raw(st, "pre_block.attn.qkv.weight", &[6144, 2048])?,
                bias,
                input: 2048,
                taps: 1,
            },
            proj: layer("pre_block.proj", 32, 2048, 0)?,
            attn_proj: layer("pre_block.attn.proj", 32, 32, 0)?,
            norm2: norm("norm2", 32)?,
            norm_mlp: norm("mlp.norm", 32)?,
            gate: layer("pre_block.mlp.w0", 64, 32, 0)?,
            up: layer("pre_block.mlp.w1", 64, 32, 0)?,
            down: layer("pre_block.mlp.w2", 32, 64, 0)?,
            mean_proj: layer("mean_proj", 32, 32, 1)?,
            mean,
            stddev,
        })
    }
}
