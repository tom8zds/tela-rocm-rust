//! H3 video geometry and checkpoint contracts. No model execution in this module.
use crate::{Dtype, MappedSafeTensors, TensorMeta};
use std::collections::BTreeSet;
use Dtype::{BF16, F16, F32, I8, U8};

pub const BLOCKS: usize = 50;
pub const LINEARS: [(&str, usize, usize); 4] = [
    ("attn.qkv_proj", 21504, 5376),
    ("attn.out_proj", 5376, 7168),
    ("mlp.fc1", 28672, 5376),
    ("mlp.fc2", 5376, 14336),
];

#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub latent_frames: usize,
    pub audio_ticks: usize,
    pub video_rows: usize,
}
/// Pixel-frame offset of one causal video-VAE latent frame.
pub(crate) fn latent_start(t:usize)->usize {
    (t/5)*17+[0,1,5,9,13][t%5]
}
impl Geometry {
    /// At 24 fps H3 pads to 5 + 17n frames. Each additional clip introduces
    /// five latent frames. Audio has two streams at 40 Hz, 800 samples per tick.
    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self, String> {
        if width == 0 || height == 0 || width % 32 != 0 || height % 32 != 0 || frames < 2 {
            return Err(
                "video needs positive dimensions divisible by 32 and at least 2 frames".into(),
            );
        }
        if frames > i32::MAX as usize || width.max(height) > i32::MAX as usize {
            return Err("video dimensions exceed i32".into());
        }
        let clips = frames.saturating_sub(5).div_ceil(17);
        let frames = 5 + 17 * clips;
        let latent_frames = 2 + 5 * clips;
        let audio_ticks = (frames * 5 + 1) / 3;
        let video_rows = (width / 32)
            .checked_mul(height / 32)
            .and_then(|n| n.checked_mul(latent_frames))
            .filter(|n| {
                n.checked_add(2 * audio_ticks)
                    .is_some_and(|rows| rows <= i32::MAX as usize)
            })
            .ok_or("video sequence exceeds i32")?;
        Ok(Self {
            width,
            height,
            frames,
            latent_frames,
            audio_ticks,
            video_rows,
        })
    }
    pub fn target_rows(&self) -> usize {
        self.video_rows + 2 * self.audio_ticks
    }
    /// Target-only layout after the text and any fixed conditioning segments.
    pub fn positions(&self, origin: f64) -> impl Iterator<Item = [f32; 3]> {
        let (y, x) = crate::model::frame_grid(self.height / 16, self.width / 16);
        let ticks = self.audio_ticks;
        let audio = [x[0], x[x.len() - 1]].into_iter().flat_map(move |side| {
            (0..ticks).map(move |i| [(origin + i as f64) as f32, 0., side as f32])
        });
        let video = (0..self.video_rows).map(move |i| {
            let t = i / (y.len() * x.len());
            let pixel_start = latent_start(t);
            [
                (origin + pixel_start as f64 * (5. / 3.)) as f32,
                y[i / x.len() % y.len()] as f32,
                x[i % x.len()] as f32,
            ]
        });
        audio.chain(video)
    }
}

#[derive(Debug)]
pub struct Projection {
    pub prefix: String,
    pub n: usize,
    pub k: usize,
    pub group: usize,
    pub rank: usize,
}
#[derive(Debug)]
pub struct VideoDit {
    pub root: String,
    pub layers: Vec<Projection>,
    pub groups: BTreeSet<usize>,
    pub ranks: BTreeSet<usize>,
}

fn check(meta: &TensorMeta, key: &str, types: &[Dtype], shape: &[usize]) -> Result<(), String> {
    let bytes = shape
        .iter()
        .try_fold(meta.dtype.size(), |a, &b| a.checked_mul(b));
    if !types.contains(&meta.dtype)
        || meta.shape != shape
        || bytes != meta.end.checked_sub(meta.start)
    {
        return Err(format!(
            "{key}: expected {types:?} {shape:?}, found {:?} {:?} ({} bytes)",
            meta.dtype,
            meta.shape,
            meta.end.saturating_sub(meta.start)
        ));
    }
    Ok(())
}
pub(crate) fn expect(
    st: &MappedSafeTensors,
    key: &str,
    types: &[Dtype],
    shape: &[usize],
) -> Result<(), String> {
    check(st.meta(key).map_err(|e| e.to_string())?, key, types, shape)
}

fn layout(k: usize, scales: &[usize], up: &[usize]) -> Result<(usize, usize), String> {
    let groups = scales.get(1).copied().unwrap_or_default();
    let rank = up.get(1).copied().unwrap_or_default();
    if groups == 0 || k % groups != 0 || !matches!(k / groups, 64 | 128 | 256) {
        return Err(format!(
            "unsupported scale layout for K={k}, groups={groups}"
        ));
    }
    if !(8..=64).contains(&rank) || rank % 8 != 0 {
        return Err(format!("invalid compensation rank {rank}"));
    }
    Ok((k / groups, rank))
}

impl Projection {
    pub fn inspect(
        st: &MappedSafeTensors,
        prefix: String,
        n: usize,
        k: usize,
    ) -> Result<Self, String> {
        let shape = |field: &str| {
            st.meta(&format!("{prefix}.{field}"))
                .map(|m| m.shape.as_slice())
                .map_err(|e| e.to_string())
        };
        let (group, rank) = layout(k, shape("w_scale")?, shape("lora_up")?)
            .map_err(|e| format!("{prefix}: {e}"))?;
        let tensor = |field: &str, dtype, shape: &[usize]| {
            expect(st, &format!("{prefix}.{field}"), &[dtype], shape)
        };
        tensor("q_weight", U8, &[n, k / 2])?;
        tensor("w_scale", F16, &[n, k / group])?;
        tensor("smooth_scale", BF16, &[k])?;
        tensor("lora_down", BF16, &[rank, k])?;
        tensor("lora_up", BF16, &[n, rank])?;
        Ok(Self {
            prefix,
            n,
            k,
            group,
            rank,
        })
    }
}
// Some Ref2VA files store dense tensors under model.diffusion_model. but
// leave the quantized projections at the top level. Resolve each projection
// independently and require all five components to share its prefix.
fn resolve_root(preferred: &str, key: &str, has: impl Fn(&str) -> bool) -> Result<String, String> {
    for root in [preferred, "", "model.diffusion_model.", "diffusion_model."] {
        if has(&format!("{root}{key}")) {
            return Ok(root.to_owned());
        }
    }
    Err(format!("missing video tensor {key}"))
}

impl VideoDit {
    pub fn tensor_name(&self, st: &MappedSafeTensors, key: &str) -> Result<String, String> {
        let prefix = resolve_root(&self.root, key, |name| st.has(name))?;
        Ok(format!("{prefix}{key}"))
    }
    pub fn inspect(st: &MappedSafeTensors) -> Result<Self, String> {
        let root = resolve_root("", "adaln_t_table", |name| st.has(name))?;
        let tensor = |key: &str, types: &[Dtype], shape: &[usize]| {
            let prefix = resolve_root(&root, key, |name| st.has(name))?;
            expect(st, &format!("{prefix}{key}"), types, shape)
        };
        tensor("adaln_t_table", &[F32], &[1025, 8])?;
        tensor("rope.inv_freq", &[F32], &[16])?;
        tensor("condition_proj.weight", &[BF16], &[5376, 5120])?;
        tensor("condition_proj.bias", &[BF16], &[5376])?;
        for (kind, width) in [("video", 96), ("audio", 32)] {
            tensor(
                &format!("{kind}_patch_proj.weight"),
                &[F32, BF16],
                &[5376, width],
            )?;
            tensor(&format!("{kind}_patch_proj.bias"), &[F32, BF16], &[5376])?;
            tensor(
                &format!("final_layer.{kind}_out.weight"),
                &[F32, BF16],
                &[width, 5376],
            )?;
            tensor(
                &format!("final_layer.{kind}_out.bias"),
                &[F32, BF16],
                &[width],
            )?;
        }
        tensor("final_layer.norm.weight", &[BF16, F32], &[5376])?;
        tensor(
            "final_layer.adaln_proj.linear.weight",
            &[F16, BF16, F32],
            &[10752, 8],
        )?;
        tensor(
            "final_layer.adaln_proj.linear.bias",
            &[F16, BF16, F32],
            &[10752],
        )?;
        let mut layers = Vec::with_capacity(BLOCKS * 4);
        for i in 0..BLOCKS {
            for (suffix, dim) in [
                ("norm1", 5376),
                ("norm2", 5376),
                ("attn.q_norm", 128),
                ("attn.k_norm", 128),
            ] {
                tensor(
                    &format!("blocks.{i}.{suffix}.weight"),
                    &[BF16, F32, F16],
                    &[dim],
                )?;
            }
            tensor(
                &format!("blocks.{i}.adaln_proj.linear.weight"),
                &[F16, BF16, F32],
                &[96768, 8],
            )?;
            tensor(
                &format!("blocks.{i}.adaln_proj.linear.bias"),
                &[F16, BF16, F32],
                &[96768],
            )?;
            for (name, n, k) in LINEARS {
                let base = format!("blocks.{i}.{name}");
                let prefix = resolve_root(&root, &format!("{base}.q_weight"), |name| st.has(name))?;
                layers.push(Projection::inspect(st, format!("{prefix}{base}"), n, k)?);
            }
        }
        let groups = layers.iter().map(|p| p.group).collect();
        let ranks = layers.iter().map(|p| p.rank).collect();
        Ok(Self {
            root,
            layers,
            groups,
            ranks,
        })
    }
}

/// Verify the ConvRot decoder's 36 layers and the encoder/decoder interfaces.
pub fn inspect_video_vae(st: &MappedSafeTensors) -> Result<(), String> {
    let float = |key: &str, dims: &[usize]| expect(st, key, &[F32, BF16, F16], dims);
    float("encoder.conv_in.weight", &[128, 3, 3, 3, 3])?;
    float("post_quant_conv.weight", &[24, 24, 1, 1, 1])?;
    for key in ["latents_mean", "latents_std", "post_quant_conv.bias"] {
        float(key, &[24])?;
    }
    float("decoder.x_embedder.weight", &[2048, 24])?;
    float("decoder.x_embedder.bias", &[2048])?;
    float("decoder.register_tokens", &[1, 4, 2048])?;
    float("decoder.proj_out.weight", &[3072, 2048])?;
    float("decoder.proj_out.bias", &[3072])?;
    for i in 0..36 {
        let p = format!("decoder.transformer_blocks.{i}");
        for suffix in ["norm1.weight", "norm2.weight", "scale1", "scale2"] {
            float(&format!("{p}.{suffix}"), &[2048])?;
        }
        for (name, n, k) in [
            ("attn.to_qkv", 6144, 2048),
            ("attn.to_out", 2048, 2048),
            ("ff.w1", 16384, 2048),
            ("ff.w2", 2048, 8192),
        ] {
            let key = format!("{p}.{name}");
            expect(st, &format!("{key}.weight"), &[I8], &[n, k])?;
            let scale = format!("{key}.weight_scale");
            let dims = st.meta(&scale).map_err(|e| e.to_string())?.shape.len();
            if dims == 2 {
                float(&scale, &[n, 1])?;
            } else {
                float(&scale, &[n])?;
            }
            float(&format!("{key}.bias"), &[n])?;
        }
    }
    Ok(())
}

/// Check the audio codec's five encoder strides and seven decoder stages.
pub fn inspect_audio_vae(st: &MappedSafeTensors) -> Result<(), String> {
    let f = |key: &str, shape: &[usize]| expect(st, key, &[F32], shape);
    f("encoder.block.0.weight", &[64, 1, 7])?;
    let mut channels = 64;
    for (i, stride) in [2, 4, 4, 5, 5].into_iter().enumerate() {
        f(
            &format!("encoder.block.{}.block.4.weight", i + 1),
            &[channels * 2, channels, stride * 2],
        )?;
        channels *= 2;
    }
    f("encoder.block.7.weight", &[2048, 2048, 3])?;
    f("mean_proj.weight", &[32, 32, 1])?;
    f("latents_mean", &[32])?;
    f("latents_std", &[32])?;
    f("dec_in_proj.weight", &[2048, 32, 1])?;
    f("decoder.conv_pre.weight", &[1024, 2048, 7])?;
    channels = 1024;
    for (i, taps) in [9, 9, 4, 4, 4, 4, 4].into_iter().enumerate() {
        f(
            &format!("decoder.ups.{i}.0.weight"),
            &[channels, channels / 2, taps],
        )?;
        channels /= 2;
        for (j, width) in [3, 7, 11].into_iter().enumerate() {
            let rb = format!("decoder.resblocks.{}", 3 * i + j);
            for bank in [1, 2] {
                for m in 0..3 {
                    f(
                        &format!("{rb}.convs{bank}.{m}.weight"),
                        &[channels, channels, width],
                    )?;
                }
            }
        }
    }
    f("decoder.conv_post.weight", &[1, 8, 7])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clip_padding_and_positions() {
        for (frames, padded, t, a) in [
            (2, 5, 2, 8),
            (5, 5, 2, 8),
            (6, 22, 7, 37),
            (73, 73, 22, 122),
            (120, 124, 37, 207),
            (240, 243, 72, 405),
        ] {
            let g = Geometry::new(512, 256, frames).unwrap();
            assert_eq!((g.frames, g.latent_frames, g.audio_ticks), (padded, t, a));
            assert_eq!(g.positions(6.).count(), g.target_rows());
            assert_eq!(g.video_rows, t * 128);
        }
        let g = Geometry::new(64, 64, 22).unwrap();
        let p: Vec<_> = g.positions(6.).collect();
        assert_eq!(p[0], [6., 0., 0.]);
        assert_eq!(p[37], [6., 0., 16.]);
        for (t, f) in [0, 1, 5, 9, 13, 17, 18].into_iter().enumerate() {
            assert!((p[74 + 4 * t][0] - (6. + f as f32 * 5. / 3.)).abs() < 1e-5);
        }
        assert!(Geometry::new(1080, 1920, 120).is_err());
        assert!(Geometry::new(512, 512, 1).is_err());
    }
    #[test]
    fn mixed_ref2va_names_do_not_mix_projection_components() {
        let names = [
            "model.diffusion_model.adaln_t_table",
            "blocks.0.attn.qkv_proj.q_weight",
            "model.diffusion_model.blocks.0.norm1.weight",
            "model.diffusion_model.blocks.49.mlp.fc2.q_weight",
        ];
        let has = |name: &str| names.contains(&name);
        let root = resolve_root("", "adaln_t_table", has).unwrap();
        assert_eq!(root, "model.diffusion_model.");
        assert_eq!(
            resolve_root(&root, "blocks.0.attn.qkv_proj.q_weight", has).unwrap(),
            ""
        );
        assert_eq!(
            resolve_root(&root, "blocks.49.mlp.fc2.q_weight", has).unwrap(),
            root
        );
        assert!(resolve_root(&root, "blocks.0.attn.qkv_proj.w_scale", has).is_err());
    }
    #[test]
    fn grouped_int4_contract() {
        assert_eq!(layout(5376, &[21504, 21], &[21504, 32]).unwrap(), (256, 32));
        assert!(layout(5376, &[21504, 0], &[21504, 32]).is_err());
        assert!(layout(5376, &[21504, 22], &[21504, 32]).is_err());
        assert!(layout(5376, &[21504, 21], &[21504, 0]).is_err());
        let mut meta = TensorMeta {
            dtype: U8,
            shape: vec![16, 128],
            start: 10,
            end: 2058,
        };
        assert!(check(&meta, "q_weight", &[U8], &[16, 128]).is_ok());
        assert!(check(&meta, "q_weight", &[I8], &[16, 128]).is_err());
        meta.end -= 1;
        assert!(check(&meta, "q_weight", &[U8], &[16, 128]).is_err());
    }
}

/// H3 base Euler grid. Sigma follows the video time shift. The sound branch
/// sees the same raw time through its own shift.
#[derive(Clone, Copy, Debug)]
pub struct VideoStep {
    pub video: f32,
    pub audio: f32,
    pub next: f32,
    pub audio_scale: f32,
}
/// Tela 5ace00d models/common/sampler.h::shift_sigma.
pub(crate) fn audio_sigma(video: f32, sv: f32, sa: f32) -> f32 {
    let raw = video / (sv + video * (1. - sv));
    sa * raw / (1. + (sa - 1.) * raw)
}

/// Upstream Studio 7f4cb79 builtin_czx15. These are explicit sigmas;
/// shift is used to derive the joint audio schedule, not to warp them again.
pub const CZX_KNOTS: [f32; 16] = [
    1., 0.99, 0.975, 0.95, 0.915, 0.87, 0.81, 0.735, 0.645, 0.545, 0.435, 0.325, 0.22, 0.13, 0.055, 0.,
];
pub const CZX_SHIFT: [f32; 2] = [12., 3.];
pub fn czx_grid() -> [VideoStep; 15] {
    let [sv, sa] = CZX_SHIFT;
    std::array::from_fn(|i| VideoStep {
        video: CZX_KNOTS[i],
        audio: audio_sigma(CZX_KNOTS[i], sv, sa),
        next: CZX_KNOTS[i + 1],
        audio_scale: sv / sa,
    })
}

/// Ref2VA Pika Flex v1 uses explicit sigmas, not six evenly spaced steps.
/// Values match models/h3/{pipeline.cpp,config.h,pack.cpp} and default.txt.
pub const PIKA_KNOTS: [f32; 7] = [1., 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.];
pub const PIKA_SHIFT: [f32; 2] = [12., 3.];
pub fn pika_grid() -> [VideoStep; 6] {
    let [sv, sa] = PIKA_SHIFT;
    std::array::from_fn(|i| VideoStep {
        video: PIKA_KNOTS[i],
        audio: audio_sigma(PIKA_KNOTS[i], sv, sa),
        next: PIKA_KNOTS[i + 1],
        audio_scale: sv / sa,
    })
}

/// Initial noise uses streams 0/1, reference conditioning uses 2/3.
/// The last LCM step has zero sigma and consumes no random numbers.
pub fn pika_noise_streams(step: usize) -> Option<[u32; 2]> {
    (step < PIKA_KNOTS.len() - 2).then(|| [4 + 2 * step as u32, 5 + 2 * step as u32])
}

pub fn euler_grid(steps: usize, sv: f32, sa: f32) -> Result<Vec<VideoStep>, String> {
    if !(1..=1000).contains(&steps)
        || ![sv, sa].iter().all(|v| v.is_finite() && *v > 0.)
        || !(sv / sa).is_finite()
    {
        return Err("expected 1..1000 steps and positive finite shifts".into());
    }
    let sigma = |i| {
        let raw = 1. - i as f32 / steps as f32;
        sv * raw / (1. + (sv - 1.) * raw)
    };
    (0..steps)
        .map(|i| {
            let video = sigma(i);
            let next = sigma(i + 1);
            let audio = audio_sigma(video, sv, sa);
            if !(video > next && next >= 0. && video <= 1. && audio > 0. && audio <= 1.) {
                return Err("non-decreasing or invalid video schedule".into());
            }
            Ok(VideoStep {
                video,
                audio,
                next,
                audio_scale: sv / sa,
            })
        })
        .collect()
}

// Philox4x32-10, with independent counters for video and stereo audio.
fn philox(index: u64, stream: u32, seed: u64) -> [u32; 4] {
    let mut v = [index as u32, (index >> 32) as u32, stream, 0];
    let (mut a, mut b) = (seed as u32, (seed >> 32) as u32);
    for _ in 0..10 {
        let l = 0xD2511F53u64 * v[0] as u64;
        let r = 0xCD9E8D57u64 * v[2] as u64;
        v = [
            (r >> 32) as u32 ^ v[1] ^ a,
            r as u32,
            (l >> 32) as u32 ^ v[3] ^ b,
            l as u32,
        ];
        a = a.wrapping_add(0x9E3779B9);
        b = b.wrapping_add(0xBB67AE85);
    }
    v
}
pub fn noise(len: usize, stream: u32, seed: u64) -> Vec<f32> {
    let mut v = Vec::with_capacity(len);
    for i in 0..len.div_ceil(4) {
        let p = philox(i as u64, stream, seed);
        for pair in p.chunks_exact(2) {
            let u = ((pair[0] >> 9) as f32 + 0.5) / 8388608.;
            let theta = (pair[1] >> 8) as f32 / 16777216. * std::f32::consts::TAU;
            let r = (-2. * u.ln()).sqrt();
            v.extend([r * theta.cos(), r * theta.sin()]);
        }
    }
    v.truncate(len);
    v
}
#[cfg(test)]
mod sampling_tests {
    use super::*;
    #[test]
    fn independent_streams() {
        assert_eq!(
            philox(0, 0, 0),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        let a = noise(27, 0, 42);
        assert_eq!(a.len(), 27);
        assert_eq!(a, noise(27, 0, 42));
        assert_ne!(a, noise(27, 1, 42));
        assert_ne!(a, noise(27, 0, (1 << 32) + 42));
    }
    #[test]
    fn czx_preserves_the_studio_ladder() {
        let grid = czx_grid();
        assert_eq!(grid.map(|s| s.video), CZX_KNOTS[..15]);
        assert_eq!(grid.map(|s| s.next), CZX_KNOTS[1..]);
        assert!(grid.iter().all(|s| s.video > s.next && s.audio > 0. && s.audio <= s.video && s.audio_scale == 4.));
        assert_ne!(grid[1].video, euler_grid(15, 12., 3.).unwrap()[1].video);
    }
    #[test]
    fn pika_lcm_coefficients_and_streams_match_tela() {
        // C++ oracle from Tela 5ace00d: shift_sigma, step_coeffs, philox.
        let bits = [
            [0x3f800000, 0x3f800000, 0x3cdd67c0, 0x3f7914c2],
            [0x3f7914c2, 0x3f666665, 0x3d9d89d0, 0x3f6c4ec6],
            [0x3f6c4ec6, 0x3f400001, 0x3e4ccccc, 0x3f4ccccd],
            [0x3f4ccccd, 0x3f000001, 0x3edb6da8, 0x3f12492c],
            [0x3f12492c, 0x3e80000c, 0x3f2aaab0, 0x3eaaaa9f],
            [0x3eaaaa9f, 0x3de38e24, 0x3f800000, 0],
        ];
        let words = [
            0x12cb024f, 0xf2d7f425, 0x3adbadbc, 0xe6f940bb, 0x5027ce0f, 0x3e8da264, 0xd5876e05,
            0xba571d4e, 0x728ea021, 0xbf729870,
        ];
        for (i, s) in pika_grid().iter().enumerate() {
            assert_eq!(
                [s.video, s.audio, 1. - s.next, s.next].map(f32::to_bits),
                bits[i]
            );
            assert_eq!(s.audio_scale, 4.);
            if i < 5 {
                let streams = pika_noise_streams(i).unwrap();
                assert_eq!(
                    streams.map(|id| philox(0, id, 12345)[0]),
                    words[i * 2..i * 2 + 2]
                );
            } else {
                assert_eq!(pika_noise_streams(i), None);
            }
        }
        assert_eq!(pika_noise_streams(usize::MAX), None);
    }
    #[test]
    fn independent_shifts() {
        let g = euler_grid(8, 6., 3.).unwrap();
        assert_eq!(g[0].video, 1.);
        assert_eq!(g[0].audio, 1.);
        assert!((g[4].video - 6. / 7.).abs() < 1e-6);
        assert!((g[4].audio - 0.75).abs() < 1e-6);
        assert_eq!(g[7].next, 0.);
        assert_eq!(g[1].audio_scale, 2.);
        assert!(euler_grid(0, 1., 1.).is_err());
        assert!(euler_grid(25, 6., 0.).is_err());
        assert_eq!(euler_grid(25, 6., 3.).unwrap().len(), 25);
    }
}
