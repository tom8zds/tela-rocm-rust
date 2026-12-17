//! GPU-only H3 video VAE encoder. Read at most 17 RGB frames at a time,
//! retain the original tiles for blending, and return DiT-ready patch rows.
use crate::{
    hip_error,
    vae_gpu::{f16_bits, split_tiles, TilePlan},
    DeviceBuffer as Buf,
};
use std::{ffi::c_void, io::Read, ptr::null};
use tela_core::{
    video_encoder::{self, Clip, Layer, Op},
    Dtype, MappedSafeTensors,
};

type Result<T> = std::result::Result<T, String>;
type In = *const c_void;
type Out = *mut c_void;
extern "C" {
    fn tela_ve_input(
        rgb: In,
        dst: Out,
        valid: i32,
        depth: i32,
        h: i32,
        w: i32,
        y: i32,
        x: i32,
        th: i32,
        tw: i32,
    ) -> i32;
    fn tela_ve_filter(raw: In, packed: Out, cin: i32, cout: i32, kernel: i32) -> i32;
    fn tela_ve_group(x: In, w: In, b: In, y: Out, pixels: i32, cols: i32, depth: i32) -> i32;
    fn tela_ve_conv(
        x: In,
        w: In,
        b: In,
        skip: In,
        out: Out,
        depth: i32,
        h: i32,
        width: i32,
        cin: i32,
        cout: i32,
        kernel: i32,
        ts: i32,
        stride: i32,
    ) -> i32;
    fn tela_ve_stitch(
        raw: In,
        params: In,
        rows: Out,
        tile: i32,
        nx: i32,
        depth: i32,
        keep: i32,
        th: i32,
        tw: i32,
        w: i32,
        h: i32,
        y: i32,
        x: i32,
        oy: i32,
        ox: i32,
        kh: i32,
        kw: i32,
    ) -> i32;
}
fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(hip_error(rc))
    }
}
fn floats(st: &MappedSafeTensors, key: &str) -> Result<Vec<f32>> {
    let v = st.f32_any(key).map_err(|e| e.to_string())?;
    if !v.iter().all(|x| x.is_finite()) {
        return Err(format!("non-finite {key}"));
    }
    Ok(v)
}
fn load_weight(st: &MappedSafeTensors, key: &str) -> Result<Buf> {
    if st.meta(key).map_err(|e| e.to_string())?.dtype == Dtype::F16 {
        Buf::upload(st.bytes(key).map_err(|e| e.to_string())?)
    } else {
        let raw: Vec<_> = floats(st, key)?.into_iter().map(f16_bits).collect();
        Buf::upload(&raw)
    }
}
struct Conv {
    layer: Layer,
    packed: Buf,
    bias: Buf,
    norm: Option<(Buf, Buf)>,
}
impl Conv {
    fn load(st: &MappedSafeTensors, l: Layer) -> Result<Self> {
        let raw = load_weight(st, &format!("{}.weight", l.name))?;
        let packed = Buf::new(2 * l.output * l.input.max(16) * l.kernel().pow(3))?;
        check(unsafe {
            tela_ve_filter(
                raw.ptr,
                packed.ptr,
                l.input as i32,
                l.output as i32,
                l.kernel() as i32,
            )
        })?;
        let bias = Buf::upload(&floats(st, &format!("{}.bias", l.name))?)?;
        let norm = if let Some(p) = &l.norm {
            Some((
                Buf::upload(&floats(st, &format!("{p}.weight"))?)?,
                Buf::upload(&floats(st, &format!("{p}.bias"))?)?,
            ))
        } else {
            None
        };
        Ok(Self {
            layer: l,
            packed,
            bias,
            norm,
        })
    }
    fn run(&self, work: &Work, shape: &mut Shape, tile: usize) -> Result<()> {
        // Main always holds the residual. A downsample reads main and writes
        // branch; the caller exchanges them after the launch. Conv2 can add
        // its skip in place because a single lane owns each output element.
        let (src, dst, skip) = match self.layer.op {
            Op::Input => (&work.branch, &work.main, None),
            Op::First | Op::Down { .. } | Op::Output => (&work.main, &work.branch, None),
            Op::Shortcut => (&work.main, &work.short, None),
            Op::Second { projected } => (
                &work.branch,
                &work.main,
                Some(if projected { &work.short } else { &work.main }),
            ),
            Op::Moments => (&work.branch, &work.raw, None),
        };
        let (ts, stride) = match self.layer.op {
            Op::Down { time_stride } => (time_stride, 2),
            _ => (1, 1),
        };
        let (cin, cout) = (self.layer.input.max(16), self.layer.output);
        let input = shape.len(cin);
        let out = Shape {
            d: shape.d.div_ceil(ts),
            h: shape.h / stride,
            w: shape.w / stride,
        };
        let size = out.len(cout);
        let offset = if self.layer.op == Op::Moments {
            tile * size
        } else {
            0
        };
        if src.bytes < input
            || work.normalized.bytes < input
            || dst.bytes < offset + size
            || skip.is_some_and(|s| s.bytes < size)
        {
            return Err(format!("short buffer at {}", self.layer.name));
        }
        let src = if let Some((weight, bias)) = &self.norm {
            check(unsafe {
                tela_ve_group(
                    src.ptr,
                    weight.ptr,
                    bias.ptr,
                    work.normalized.ptr,
                    (shape.h * shape.w) as i32,
                    cin as i32,
                    shape.d as i32,
                )
            })?;
            &work.normalized
        } else {
            src
        };
        check(unsafe {
            tela_ve_conv(
                src.ptr,
                self.packed.ptr,
                self.bias.ptr,
                skip.map_or(null(), |s| s.ptr),
                dst.ptr.byte_add(offset),
                shape.d as i32,
                shape.h as i32,
                shape.w as i32,
                cin as i32,
                cout as i32,
                self.layer.kernel() as i32,
                ts as i32,
                stride as i32,
            )
        })?;
        *shape = out;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Shape {
    d: usize,
    h: usize,
    w: usize,
}
impl Shape {
    fn len(self, c: usize) -> usize {
        self.d * self.h * self.w * c * 2
    }
}
struct Plan {
    clip: Clip,
    x: TilePlan,
    y: TilePlan,
    input: Shape,
    output: Shape,
}
impl Plan {
    fn new(clip: Clip) -> Self {
        let (w, h) = clip.size();
        let (x, y) = (split_tiles(w, 64, 256, 16), split_tiles(h, 64, 256, 16));
        let input = Shape {
            d: clip.depth(),
            h: y.len,
            w: x.len,
        };
        let output = Shape {
            d: input.d.div_ceil(4),
            h: input.h / 16,
            w: input.w / 16,
        };
        Self {
            clip,
            x,
            y,
            input,
            output,
        }
    }
    fn tiles(&self) -> usize {
        self.x.starts.len() * self.y.starts.len()
    }
    fn rgb_bytes(&self) -> usize {
        self.clip.frame_bytes() * self.input.d.min(self.clip.frames())
    }
    fn row_floats(&self) -> usize {
        self.clip.rows() * 96 / self.clip.latent_frames()
    }
    fn raw_bytes(&self) -> usize {
        self.tiles() * self.output.len(48)
    }
    fn out_bytes(&self) -> usize {
        self.row_floats() * self.output.d * 4
    }
    fn workspace_bytes(&self) -> usize {
        self.rgb_bytes()
            + self.input.len(128) * 3
            + self.input.len(64)
            + self.raw_bytes()
            + self.out_bytes()
    }
}
struct Work {
    rgb: Buf,
    main: Buf,
    branch: Buf,
    normalized: Buf,
    short: Buf,
    raw: Buf,
    rows: Buf,
}
impl Work {
    fn new(p: &Plan) -> Result<Self> {
        let full = p.input.len(128);
        Ok(Self {
            rgb: Buf::new(p.rgb_bytes())?,
            main: Buf::new(full)?,
            branch: Buf::new(full)?,
            normalized: Buf::new(full)?,
            short: Buf::new(full / 2)?,
            raw: Buf::new(p.raw_bytes())?,
            rows: Buf::new(p.out_bytes())?,
        })
    }
}

pub struct Encoder {
    layers: Vec<Conv>,
    params: Buf,
}
impl Encoder {
    pub fn load(st: &MappedSafeTensors) -> Result<Self> {
        if env!("TELA_COMPILED_ARCH") != "gfx1100" {
            return Err("video encoder requires gfx1100".into());
        }
        let graph = video_encoder::inspect(st)?;
        let mut params = floats(st, "latents_mean")?;
        for v in floats(st, "latents_std")? {
            if v <= 0. || !v.recip().is_finite() {
                return Err("invalid latents_std".into());
            }
            params.push(v.recip());
        }
        let layers = graph
            .into_iter()
            .map(|l| Conv::load(st, l))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            params: Buf::upload(&params)?,
        })
    }
    pub fn weight_bytes(&self) -> usize {
        self.params.bytes
            + self
                .layers
                .iter()
                .map(|c| {
                    c.packed.bytes
                        + c.bias.bytes
                        + c.norm.as_ref().map_or(0, |(w, b)| w.bytes + b.bytes)
                })
                .sum::<usize>()
    }
    pub fn workspace_bytes(clip: Clip) -> usize {
        Plan::new(clip).workspace_bytes()
    }
    /// The source supplies exactly the requested prefix of packed RGB24 frames.
    /// Padding repeats only within a group. No implicit extension of the source.
    pub fn encode(
        &self,
        clip: Clip,
        mut source: impl Read,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Vec<f32>> {
        let p = Plan::new(clip);
        let mut work = Work::new(&p)?;
        let mut rgb = vec![0u8; p.rgb_bytes()];
        let mut rows = vec![0f32; clip.rows() * 96];
        for group in 0..clip.groups() {
            let valid = (clip.frames() - group * 17).min(17);
            let bytes = valid * clip.frame_bytes();
            source.read_exact(&mut rgb[..bytes]).map_err(|e| {
                format!(
                    "incomplete RGB clip at group {} (need {} frames total): {e}",
                    group + 1,
                    clip.frames()
                )
            })?;
            work.rgb.write_at(0, &rgb[..bytes])?;
            let first = group * 5;
            let keep = p.output.d.min(clip.latent_frames() - first);
            for tile in 0..p.tiles() {
                self.tile(&p, &mut work, tile, valid, keep)?;
            }
            let dst = &mut rows[first * p.row_floats()..(first + keep) * p.row_floats()];
            work.rows.download(dst)?;
            if !dst.iter().all(|v| v.is_finite()) {
                return Err(format!("non-finite VAE output at group {}", group + 1));
            }
            progress(group + 1, clip.groups());
        }
        Ok(rows)
    }
    fn tile(
        &self,
        p: &Plan,
        work: &mut Work,
        tile: usize,
        valid: usize,
        keep: usize,
    ) -> Result<()> {
        let (w, h) = p.clip.size();
        let nx = p.x.starts.len();
        let (i, j) = (tile / nx, tile % nx);
        let (y, x) = (p.y.starts[i], p.x.starts[j]);
        let mut shape = p.input;
        // Causal stride-2 twice: output t depends only on input 0..=4*t.
        // This is valid because normalization also never crosses frames.
        shape.d = 1 + 4 * (keep - 1);
        check(unsafe {
            tela_ve_input(
                work.rgb.ptr,
                work.branch.ptr,
                valid as i32,
                shape.d as i32,
                h as i32,
                w as i32,
                y as i32,
                x as i32,
                shape.h as i32,
                shape.w as i32,
            )
        })?;
        for conv in &self.layers {
            conv.run(work, &mut shape, tile)
                .map_err(|e| format!("{}: {e}", conv.layer.name))?;
            if matches!(conv.layer.op, Op::Down { .. }) {
                std::mem::swap(&mut work.main, &mut work.branch);
            }
        }
        let overlap = |axis: &TilePlan, k: usize| axis.overlap.get(k).copied().unwrap_or(0) / 16;
        let oy = overlap(&p.y, i.wrapping_sub(1));
        let ox = overlap(&p.x, j.wrapping_sub(1));
        let kh = shape.h - overlap(&p.y, i);
        let kw = shape.w - overlap(&p.x, j);
        check(unsafe {
            tela_ve_stitch(
                work.raw.ptr,
                self.params.ptr,
                work.rows.ptr,
                tile as i32,
                nx as i32,
                shape.d as i32,
                keep as i32,
                shape.h as i32,
                shape.w as i32,
                (w / 16) as i32,
                (h / 16) as i32,
                (y / 16) as i32,
                (x / 16) as i32,
                oy as i32,
                ox as i32,
                kh as i32,
                kw as i32,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae_gpu::f16_to_f32;

    #[test]
    fn bounded_workspace_and_exact_tile_coverage() {
        for (w, h) in [(32, 32), (288, 320), (736, 1312), (1312, 736), (4096, 64)] {
            let p = Plan::new(Clip::new(w, h, 124).unwrap());
            assert_eq!(
                p.workspace_bytes(),
                Encoder::workspace_bytes(Clip::new(w, h, 22).unwrap())
            );
            assert!(p.workspace_bytes() < 1050 << 20);
            for (axis, len) in [(&p.x, w), (&p.y, h)] {
                let mut end = 0;
                for (i, &start) in axis.starts.iter().enumerate() {
                    assert_eq!(start, end);
                    assert_eq!(start % 16, 0);
                    end += axis.len - axis.overlap.get(i).copied().unwrap_or(0);
                }
                assert_eq!(end, len);
            }
            assert_eq!(p.output.d, 5);
            assert_eq!(p.row_floats() * 37, p.clip.rows() * 96);
            eprintln!(
                "{w}x{h} tiles={} workspace={}",
                p.tiles(),
                p.workspace_bytes()
            );
        }
    }
    #[test]
    #[ignore = "requires an idle gfx1100"]
    fn wmma_causal_impulses() -> Result<()> {
        crate::select_device(0)?;
        // One nonzero filter coefficient per output. Exercise all 27 taps,
        // front zeros, spatial reflection, both strides, tail rows/columns,
        // multi-panel channels, and the 3 -> 16 padded RGB stem.
        for (cin, cout, k, ts, stride) in [
            (3usize, 128usize, 3usize, 1usize, 1usize),
            (128, 128, 3, 2, 2),
            (64, 48, 3, 1, 1),
            (48, 48, 1, 1, 1),
        ] {
            let (d, h, w) = (5usize, 8usize, 10usize);
            let pitch = cin.max(16);
            let x: Vec<_> = (0..d * h * w * pitch)
                .map(|i| f16_bits((i % 233) as f32))
                .collect();
            let taps = k * k * k;
            let mut filter = vec![0u16; cin * cout * taps];
            for c in 0..cout {
                filter[(c * cin + (c * 7) % cin) * taps + c % taps] = f16_bits(1.);
            }
            let bias: Vec<_> = (0..cout).map(|i| i as f32).collect();
            let raw = Buf::upload(&filter)?;
            let weights = Buf::new(pitch * cout * taps * 2)?;
            let src = Buf::upload(&x)?;
            let b = Buf::upload(&bias)?;
            let mut y = vec![f16_bits(2.); d.div_ceil(ts) * (h / stride) * (w / stride) * cout];
            let dst = Buf::upload(&y)?;
            unsafe {
                check(tela_ve_filter(
                    raw.ptr,
                    weights.ptr,
                    cin as i32,
                    cout as i32,
                    k as i32,
                ))?;
                check(tela_ve_conv(
                    src.ptr,
                    weights.ptr,
                    b.ptr,
                    dst.ptr,
                    dst.ptr,
                    d as i32,
                    h as i32,
                    w as i32,
                    pitch as i32,
                    cout as i32,
                    k as i32,
                    ts as i32,
                    stride as i32,
                ))?;
            }
            dst.download(&mut y)?;
            let coord = |v: usize, offset: usize, limit: usize| {
                let u =
                    (v * stride + offset) as isize - if stride == 1 { (k / 2) as isize } else { 0 };
                if u >= limit as isize {
                    2 * limit - 2 - u as usize
                } else {
                    u.unsigned_abs()
                }
            };
            for (i, &v) in y.iter().enumerate() {
                let c = i % cout;
                let r = i / cout;
                let t = r / (w / stride) / (h / stride) * ts + c % taps / (k * k);
                let y = coord(r / (w / stride) % (h / stride), c / k % k, h);
                let col = coord(r % (w / stride), c % k, w);
                let tap = if t + 1 < k {
                    0.
                } else {
                    f16_to_f32(x[(((t + 1 - k) * h + y) * w + col) * pitch + (c * 7) % cin])
                };
                assert_eq!(f16_to_f32(v), tap + bias[c] + 2., "cin={cin} i={i}");
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires an idle gfx1100"]
    fn stitched_mean_patches() -> Result<()> {
        crate::select_device(0)?;
        // Four 4x4 latent tiles with two rows/cols of overlap. Read raw
        // neighbours, not the already blended canvas, at the intersection.
        let sample = |tile: usize, t: usize, y: usize, x: usize, c: usize| -> f32 {
            (tile * 256 + t * 128 + y * 16 + x * 4 + c) as f32
        };
        let mut raw = Vec::new();
        for tile in 0..4 {
            for t in 0..2 {
                for y in 0..4 {
                    for x in 0..4 {
                        for c in 0..48 {
                            raw.push(f16_bits(if c < 24 {
                                sample(tile, t, y, x, c)
                            } else {
                                f32::NAN
                            }));
                        }
                    }
                }
            }
        }
        let raw = Buf::upload(&raw)?;
        let mut params = Vec::from_iter((0..24).map(|c| c as f32));
        params.extend([0.5f32; 24]);
        let params = Buf::upload(&params)?;
        let mut values = vec![f32::NAN; 2 * 6 * 6 * 24];
        let dst = Buf::upload(&values)?;
        for tile in 0..4 {
            let (y, x) = (tile / 2 * 2, tile % 2 * 2);
            check(unsafe {
                tela_ve_stitch(
                    raw.ptr,
                    params.ptr,
                    dst.ptr,
                    tile,
                    2,
                    2,
                    2,
                    4,
                    4,
                    6,
                    6,
                    y,
                    x,
                    y,
                    x,
                    2 + y,
                    2 + x,
                )
            })?;
        }
        dst.download(&mut values)?;
        for (row, patch) in values.chunks_exact(96).enumerate() {
            let t = row / 9;
            for (d, &value) in patch.iter().enumerate() {
                let (c, y, x) = (d / 4, row / 3 % 3 * 2 + d / 2 % 2, row % 3 * 2 + d % 2);
                let (ty, tx) = (usize::from(y >= 2), usize::from(x >= 2));
                let (ly, lx) = (y - 2 * ty, x - 2 * tx);
                let tile = ty * 2 + tx;
                let mut v = sample(tile, t, ly, lx, c);
                if ty == 1 && ly < 2 {
                    let alpha = ly as f32 / 2.;
                    v = alpha * v + (1. - alpha) * sample(tile - 2, t, ly + 2, lx, c);
                }
                if tx == 1 && lx < 2 {
                    let alpha = lx as f32 / 2.;
                    v = alpha * v + (1. - alpha) * sample(tile - 1, t, ly, lx + 2, c);
                }
                assert_eq!(value, (v - c as f32) * 0.5, "row={row} d={d}");
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires an idle gfx1100 and TELA_VIDEO_VAE"]
    fn real_causal_clip() -> Result<()> {
        crate::select_device(0)?;
        let path = std::env::var_os("TELA_VIDEO_VAE").ok_or("missing TELA_VIDEO_VAE")?;
        let st = MappedSafeTensors::open(path).map_err(|e| e.to_string())?;
        let encoder = Encoder::load(&st)?;
        let clip = Clip::new(64, 64, 22)?;
        let rgb: Vec<_> = (0..clip.frames() * clip.frame_bytes())
            .map(|i| ((i * 37 + i / 333) % 253) as u8)
            .collect();
        let single = Clip::new(64, 64, 1)?;
        let first = encoder.encode(single, &rgb[..], |_, _| {})?;
        assert_ne!(
            first.iter().copied().reduce(f32::min),
            first.iter().copied().reduce(f32::max)
        );
        let all = encoder.encode(clip, &rgb[..], |_, _| {})?;
        // The first group executes with all 17 frames. A standalone five-frame
        // clip uses the shorter causal prefix. Future inputs cannot affect it.
        let prefix = encoder.encode(Clip::new(64, 64, 5)?, &rgb[..], |_, _| {})?;
        assert_eq!(prefix, &all[..2 * first.len()]);
        assert_eq!(all.len(), 7 * first.len());
        assert_eq!(&all[..first.len()], first);
        let last = encoder.encode(single, &rgb[17 * clip.frame_bytes()..], |_, _| {})?;
        assert_eq!(&all[5 * first.len()..6 * first.len()], last);
        assert_ne!(first, last);
        assert!(encoder
            .encode(single, &rgb[..clip.frame_bytes() - 1], |_, _| {})
            .is_err());
        let tiled = Clip::new(288, 320, 1)?;
        let mut pixels = rgb;
        pixels.resize(tiled.frame_bytes(), 127);
        let a = encoder.encode(tiled, &pixels[..], |_, _| {})?;
        assert_eq!(a.len(), tiled.rows() * 96);
        assert_eq!(a, encoder.encode(tiled, &pixels[..], |_, _| {})?);
        Ok(())
    }
}
