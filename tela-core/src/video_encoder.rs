//! H3 video-VAE analysis transform. The ConvRot checkpoint quantizes the
//! decoder linears; the causal convolutions here are floating-point tensors.
use crate::{Dtype, MappedSafeTensors};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Input,
    First,
    Shortcut,
    Second { projected: bool },
    Down { time_stride: usize },
    Output,
    Moments,
}

#[derive(Debug)]
pub struct Layer {
    pub name: String,
    pub norm: Option<String>,
    pub input: usize,
    pub output: usize,
    pub op: Op,
}
impl Layer {
    pub fn kernel(&self) -> usize {
        match self.op {
            Op::Shortcut | Op::Moments => 1,
            _ => 3,
        }
    }
    pub fn shape(&self) -> [usize; 5] {
        let k = self.kernel();
        [self.output, self.input, k, k, k]
    }
}

/// Execution order; shortcut reads the original (not normalized) residual.
pub fn layers() -> Vec<Layer> {
    use Op::*;
    let mut layers = Vec::new();
    let mut push = |name, norm, input, output, op| {
        layers.push(Layer {
            name,
            norm,
            input,
            output,
            op,
        });
    };
    push("encoder.conv_in".into(), None, 3, 128, Input);
    let mut cin = 128;
    for (level, cout) in [128, 256, 256, 512, 512, 1024].into_iter().enumerate() {
        for block in 0..2 {
            let p = format!("encoder.down.{level}.block.{block}");
            push(
                format!("{p}.conv1"),
                Some(format!("{p}.norm1")),
                cin,
                cout,
                First,
            );
            if cin != cout {
                push(format!("{p}.nin_shortcut"), None, cin, cout, Shortcut);
            }
            push(
                format!("{p}.conv2"),
                Some(format!("{p}.norm2")),
                cout,
                cout,
                Second {
                    projected: cin != cout,
                },
            );
            cin = cout;
        }
        if level < 4 {
            let time_stride = if matches!(level, 1 | 2) { 2 } else { 1 };
            push(
                format!("encoder.down.{level}.downsample.conv"),
                None,
                cin,
                cin,
                Down { time_stride },
            );
        }
    }
    push(
        "encoder.conv_out".into(),
        Some("encoder.norm_out".into()),
        cin,
        48,
        Output,
    );
    push("quant_conv".into(), None, 48, 48, Moments);
    layers
}

/// Independent of the decoder preflight. Text-only rendering does not need
/// to parse the complete encoder or read any convolution payloads.
pub fn inspect(st: &MappedSafeTensors) -> Result<Vec<Layer>, String> {
    let float = |name: &str, dims: &[usize]| {
        super::video::expect(st, name, &[Dtype::F16, Dtype::BF16, Dtype::F32], dims)
    };
    for key in ["latents_mean", "latents_std"] {
        float(key, &[24])?;
    }
    let layers = layers();
    for l in &layers {
        float(&format!("{}.weight", l.name), &l.shape())?;
        float(&format!("{}.bias", l.name), &[l.output])?;
        if let Some(name) = &l.norm {
            for part in ["weight", "bias"] {
                float(&format!("{name}.{part}"), &[l.input])?;
            }
        }
    }
    Ok(layers)
}

/// Raw encoder input, not a request to extend a clip to a future 5+17n
/// boundary. A single sheet has no temporal padding. The final video group
/// only contributes its first two latent frames, even when it has 17 inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clip {
    width: usize,
    height: usize,
    frames: usize,
}
impl Clip {
    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self, String> {
        if !(32..=4096).contains(&width)
            || !(32..=4096).contains(&height)
            || width % 32 != 0
            || height % 32 != 0
            || !(1..=65535).contains(&frames)
        {
            return Err(
                "video encoder needs 32..4096 sides divisible by 32 and 1..65535 frames".into(),
            );
        }
        let clip = Self {
            width,
            height,
            frames,
        };
        if clip.rows() > 65535 {
            return Err("video encoder sequence exceeds 65535 rows".into());
        }
        Ok(clip)
    }
    pub fn size(self) -> (usize, usize) {
        (self.width, self.height)
    }
    pub fn frames(self) -> usize {
        self.frames
    }
    pub fn groups(self) -> usize {
        self.frames.div_ceil(17)
    }
    pub fn depth(self) -> usize {
        if self.frames == 1 {
            1
        } else {
            17
        }
    }
    pub fn latent_frames(self) -> usize {
        if self.frames == 1 {
            1
        } else {
            self.groups() * 5 - 3
        }
    }
    pub fn rows(self) -> usize {
        (self.width / 32) * (self.height / 32) * self.latent_frames()
    }
    pub fn frame_bytes(self) -> usize {
        self.width * self.height * 3
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::Geometry;

    #[test]
    fn encoder_graph_is_causal_and_complete() {
        let graph = layers();
        assert_eq!(graph.len(), 34);
        assert_eq!(graph.iter().filter(|l| l.norm.is_some()).count(), 25);
        assert_eq!(graph.iter().filter(|l| l.op == Op::Shortcut).count(), 3);
        let (mut c, mut t, mut side) = (3, 17usize, 256);
        for l in graph {
            match l.op {
                Op::Shortcut => {
                    assert_eq!(l.output, c);
                    assert_eq!(l.input * 2, c);
                    continue;
                }
                Op::Down { time_stride } => {
                    t = t.div_ceil(time_stride);
                    side /= 2;
                }
                _ => (),
            }
            assert_eq!(l.input, c);
            c = l.output;
        }
        assert_eq!((c, t, side), (48, 5, 16));
    }
    #[test]
    fn encoder_raw_length_differs_from_generation_padding() {
        for (n, t) in [
            (1, 1),
            (2, 2),
            (5, 2),
            (17, 2),
            (18, 7),
            (22, 7),
            (34, 7),
            (35, 12),
            (120, 37),
            (124, 37),
        ] {
            assert_eq!(Clip::new(64, 96, n).unwrap().latent_frames(), t);
        }
        for n in 2..=240 {
            let g = Geometry::new(96, 64, n).unwrap();
            assert_eq!(Clip::new(96, 64, g.frames).unwrap().rows(), g.video_rows);
        }
        for args in [
            (0, 32, 1),
            (64, 64, 0),
            (32, 48, 1),
            (4096, 4096, 22),
            (32, 32, usize::MAX),
        ] {
            assert!(Clip::new(args.0, args.1, args.2).is_err());
        }
    }
}
