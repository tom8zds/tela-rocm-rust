//! Native reference encoding. Rust owns the model and all allocations. HIP
//! runs the 27-layer Qwen vision transformer and the single-frame H3 encoder.
use super::{check, float_weights, Buffer, MappedSafeTensors, Matrix, Result};
use crate::vae_gpu::{hip_vae_gemm, split_tiles};
use std::{ffi::c_void, ptr::null, sync::Arc};
use tela_core::{
    vae::{DEFAULT_LATENTS_MEAN, DEFAULT_LATENTS_STD},
    Dtype,
};

type In = *const c_void;
type Out = *mut c_void;
extern "C" {
    fn hip_ref_vision_input(rgb: In, second: In, out: Out, w: i32, h: i32) -> i32;
    fn hip_ref_position(x: Out, pos: In, gw: i32, gh: i32) -> i32;
    fn hip_ref_norm(x: In, w: In, b: In, y: Out, m: i32, k: i32) -> i32;
    fn hip_ref_gelu(x: Out, n: i32, exact: i32) -> i32;
    fn hip_ref_vision_attention(qkv: Out, out: Out, gw: i32, gh: i32) -> i32;
    fn hip_ref_vae_input(rgb: In, x: Out, full_w: i32, top: i32, left: i32, w: i32, h: i32) -> i32;
    fn hip_ref_group(x: In, w: In, b: In, y: Out, pixels: i32, cols: i32) -> i32;
    fn hip_ref_filter(w: In, packed: Out, cin: i32, cout: i32, size: i32, time: i32) -> i32;
    fn hip_ref_unfold(
        src: In,
        packed: Out,
        h: i32,
        w: i32,
        cin: i32,
        size: i32,
        stride: i32,
        start: i32,
        count: i32,
    ) -> i32;
    fn hip_ref_conv_finish(acc: In, b: In, skip: In, y: Out, n: i32, cols: i32) -> i32;
    fn hip_ref_stitch(
        tile: In,
        above: In,
        left: In,
        canvas: Out,
        th: i32,
        tw: i32,
        full_w: i32,
        top: i32,
        x0: i32,
        oy: i32,
        ox: i32,
        keep_h: i32,
        keep_w: i32,
    ) -> i32;
    fn hip_ref_posterior(moments: In, params: In, z: Out, pixels: i32) -> i32;
}

pub struct PictureFeatures {
    pub grid: [usize; 2],
    pub merged: Arc<Vec<f32>>,
    pub deep: [Arc<Vec<f32>>; 3],
    pub latent_shape: [usize; 2],
    pub latent: Vec<f32>,
}
impl PictureFeatures {
    pub fn bytes(&self) -> usize {
        4 * (self.latent.len()
            + self.merged.len()
            + self.deep.iter().map(|x| x.len()).sum::<usize>())
    }
    pub fn validate(&self) -> Result<()> {
        let [h, w] = self.grid;
        let [vh, vw] = self.latent_shape;
        if [h, w, vh, vw].iter().any(|d| *d == 0 || *d > 256)
            || vh % 2 != 0
            || vw % 2 != 0
            || h * w > 1024
            || self.merged.len() != h * w * 5120
            || self.latent.len() != 24 * vh * vw
            || self.deep.iter().any(|d| d.len() != self.merged.len())
        {
            return Err("invalid reference feature dimensions".into());
        }
        if self
            .merged
            .iter()
            .chain(&self.latent)
            .chain(self.deep.iter().flat_map(|d| d.iter()))
            .any(|x| !x.is_finite())
        {
            return Err("nonfinite GPU reference features".into());
        }
        Ok(())
    }
}

impl Matrix {
    fn layer_norm(&self, st: &MappedSafeTensors, name: &str) -> Result<Self> {
        let w = float_weights(st, &format!("{name}.weight"), self.k)?;
        let b = float_weights(st, &format!("{name}.bias"), self.k)?;
        let y = Self::new(self.m, self.k)?;
        check(unsafe {
            hip_ref_norm(
                self.data.ptr,
                w.ptr,
                b.ptr,
                y.data.ptr,
                self.m as i32,
                self.k as i32,
            )
        })?;
        Ok(y)
    }
    fn gelu(self, exact: bool) -> Result<Self> {
        check(unsafe { hip_ref_gelu(self.data.ptr, (self.m * self.k) as i32, exact as i32) })?;
        Ok(self)
    }
    fn merger(
        &self,
        st: &MappedSafeTensors,
        name: &str,
        post_shuffle: bool,
    ) -> Result<Arc<Vec<f32>>> {
        // The final merger normalizes individual patches. DeepStack normalizes
        // groups of four patches as a single vector with 4608 channels.
        let k = if post_shuffle { 4608 } else { 1152 };
        let m = self.m * self.k / k;
        let w = float_weights(st, &format!("{name}.norm.weight"), k)?;
        let b = float_weights(st, &format!("{name}.norm.bias"), k)?;
        let norm = Self::new(self.m / 4, 4608)?;
        check(unsafe {
            hip_ref_norm(
                self.data.ptr,
                w.ptr,
                b.ptr,
                norm.data.ptr,
                m as i32,
                k as i32,
            )
        })?;
        let x = norm
            .dense(st, &format!("{name}.linear_fc1"), 4608)?
            .gelu(true)?;
        Ok(Arc::new(
            x.dense(st, &format!("{name}.linear_fc2"), 5120)?
                .download()?,
        ))
    }
}

/// Qwen3-VL output only. A video reference has its own causal VAE and
/// must not invoke the image VAE or fabricate a still-image latent.
#[derive(Clone)]
pub struct VisionFeatures {
    pub grid: [usize; 2],
    pub merged: Arc<Vec<f32>>,
    pub deep: [Arc<Vec<f32>>; 3],
}

pub fn encode_visual(
    rgb: &[u8],
    h: usize,
    w: usize,
    te: &MappedSafeTensors,
) -> Result<VisionFeatures> {
    if [h, w]
        .iter()
        .any(|d| !(32..=4096).contains(d) || d % 32 != 0)
        || (w / 32) * (h / 32) > 1024
        || rgb.len() != h * w * 3
    {
        return Err("invalid video vision grid".into());
    }
    visual(&Buffer::upload(rgb)?, None, h, w, te)
}
pub fn encode_visual_pair(
    first: &[u8],
    second: &[u8],
    h: usize,
    w: usize,
    te: &MappedSafeTensors,
) -> Result<VisionFeatures> {
    if [h, w]
        .iter()
        .any(|d| !(32..=4096).contains(d) || d % 32 != 0)
        || w * h / 1024 > 1024
        || first.len() != w * h * 3
        || second.len() != first.len()
    {
        return Err("invalid paired video patches".into());
    }
    visual(
        &Buffer::upload(first)?,
        Some(&Buffer::upload(second)?),
        h,
        w,
        te,
    )
}
fn visual(
    rgb: &Buffer,
    second: Option<&Buffer>,
    h: usize,
    w: usize,
    st: &MappedSafeTensors,
) -> Result<VisionFeatures> {
    let root = if st.has("visual.patch_embed.proj.weight") {
        "visual"
    } else {
        "model.visual"
    };
    let (gh, gw) = (h / 16, w / 16);
    let patches = Matrix::new(gh * gw, 1536)?;
    check(unsafe {
        hip_ref_vision_input(
            rgb.ptr,
            second.unwrap_or(rgb).ptr,
            patches.data.ptr,
            w as i32,
            h as i32,
        )
    })?;
    let mut x = patches.dense(st, &format!("{root}.patch_embed.proj"), 1152)?;
    let pos_name = format!("{root}.pos_embed.weight");
    let meta = st.meta(&pos_name).map_err(|e| e.to_string())?;
    if meta.dtype != Dtype::BF16 || meta.shape != [2304, 1152] {
        return Err(format!("unexpected {pos_name} shape or precision"));
    }
    let pos = Buffer::upload(st.bytes(&pos_name).map_err(|e| e.to_string())?)?;
    check(unsafe { hip_ref_position(x.data.ptr, pos.ptr, gw as i32, gh as i32) })?;
    let mut deep = Vec::new();
    for layer in 0..27 {
        let p = format!("{root}.blocks.{layer}");
        let qkv =
            x.layer_norm(st, &format!("{p}.norm1"))?
                .dense(st, &format!("{p}.attn.qkv"), 3456)?;
        let attn = Matrix::new(gh * gw, 1152)?;
        check(unsafe {
            hip_ref_vision_attention(qkv.data.ptr, attn.data.ptr, gw as i32, gh as i32)
        })?;
        x.accumulate(&attn.dense(st, &format!("{p}.attn.proj"), 1152)?, 1)?;
        let hidden = x
            .layer_norm(st, &format!("{p}.norm2"))?
            .dense(st, &format!("{p}.mlp.linear_fc1"), 4304)?
            .gelu(false)?;
        x.accumulate(&hidden.dense(st, &format!("{p}.mlp.linear_fc2"), 1152)?, 1)?;
        if matches!(layer, 8 | 16 | 24) {
            let name = format!("{root}.deepstack_merger_list.{}", deep.len());
            deep.push(x.merger(st, &name, true)?);
        }
    }
    let features = VisionFeatures {
        grid: [gh / 2, gw / 2],
        merged: x.merger(st, &format!("{root}.merger"), false)?,
        deep: deep.try_into().map_err(|_| "missing DeepStack features")?,
    };
    if features
        .merged
        .iter()
        .chain(features.deep.iter().flat_map(|x| x.iter()))
        .any(|x| !x.is_finite())
    {
        return Err("nonfinite vision features".into());
    }
    Ok(features)
}

struct Affine {
    weight: Buffer,
    bias: Buffer,
    channels: usize,
}
impl Affine {
    fn load(st: &MappedSafeTensors, p: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            weight: float_weights(st, &format!("{p}.weight"), channels)?,
            bias: float_weights(st, &format!("{p}.bias"), channels)?,
            channels,
        })
    }
    fn apply(&self, x: &Buffer, pixels: usize) -> Result<Buffer> {
        let y = Buffer::new(pixels * self.channels * 2)?;
        check(unsafe {
            hip_ref_group(
                x.ptr,
                self.weight.ptr,
                self.bias.ptr,
                y.ptr,
                pixels as i32,
                self.channels as i32,
            )
        })?;
        Ok(y)
    }
}

struct Conv {
    weight: Buffer,
    bias: Buffer,
    cin: usize,
    cout: usize,
    size: usize,
    stride: usize,
}
impl Conv {
    fn load(
        st: &MappedSafeTensors,
        name: &str,
        cin: usize,
        cout: usize,
        size: usize,
        stride: usize,
    ) -> Result<Self> {
        let key = format!("{name}.weight");
        let meta = st.meta(&key).map_err(|e| e.to_string())?;
        if meta.dtype != Dtype::F16 || meta.shape != [cout, cin, size, size, size] {
            return Err(format!(
                "unexpected {key} {:?} {:?}",
                meta.dtype, meta.shape
            ));
        }
        let raw = Buffer::upload(st.bytes(&key).map_err(|e| e.to_string())?)?;
        let weight = Buffer::new(cin * cout * size * size * 2)?;
        check(unsafe {
            hip_ref_filter(
                raw.ptr,
                weight.ptr,
                cin as i32,
                cout as i32,
                size as i32,
                size as i32,
            )
        })?;
        let bias = float_weights(st, &format!("{name}.bias"), cout)?;
        Ok(Self {
            weight,
            bias,
            cin,
            cout,
            size,
            stride,
        })
    }
    fn apply(&self, x: &Buffer, h: usize, w: usize, skip: Option<&Buffer>) -> Result<Buffer> {
        let rows = h * w / (self.stride * self.stride);
        let k = self.cin * self.size * self.size;
        let batch = rows.min(4096);
        let output = Buffer::new(rows * self.cout * 2)?;
        let packed = Buffer::new(batch * k * 2)?;
        let acc = Buffer::new(batch * self.cout * 4)?;
        if x.bytes < h * w * self.cin * 2 || skip.is_some_and(|s| s.bytes < output.bytes) {
            return Err("invalid convolution buffers".into());
        }
        for start in (0..rows).step_by(batch) {
            let count = (rows - start).min(batch);
            let off = start * self.cout * 2;
            unsafe {
                check(hip_ref_unfold(
                    x.ptr,
                    packed.ptr,
                    h as i32,
                    w as i32,
                    self.cin as i32,
                    self.size as i32,
                    self.stride as i32,
                    start as i32,
                    count as i32,
                ))?;
                check(hip_vae_gemm(
                    packed.ptr,
                    self.weight.ptr,
                    acc.ptr.cast(),
                    count as i32,
                    self.cout as i32,
                    k as i32,
                ))?;
                check(hip_ref_conv_finish(
                    acc.ptr,
                    self.bias.ptr,
                    skip.map_or(null(), |r| r.ptr.byte_add(off)),
                    output.ptr.byte_add(off),
                    (count * self.cout) as i32,
                    self.cout as i32,
                ))?;
            }
        }
        Ok(output)
    }
}

struct Residual {
    pre: Affine,
    first: Conv,
    post: Affine,
    second: Conv,
    skip: Option<Conv>,
}
struct Encoder {
    input: Conv,
    levels: Vec<(Vec<Residual>, Option<Conv>)>,
    norm: Affine,
    output: Conv,
    quant: Conv,
    params: Buffer,
}
impl Encoder {
    fn load(st: &MappedSafeTensors) -> Result<Self> {
        let input = Conv::load(st, "encoder.conv_in", 3, 128, 3, 1)?;
        let mut levels = Vec::new();
        let mut cin = 128;
        for (i, cout) in [128, 256, 256, 512, 512, 1024].into_iter().enumerate() {
            let mut blocks = Vec::new();
            for j in 0..2 {
                let p = format!("encoder.down.{i}.block.{j}");
                blocks.push(Residual {
                    pre: Affine::load(st, &format!("{p}.norm1"), cin)?,
                    first: Conv::load(st, &format!("{p}.conv1"), cin, cout, 3, 1)?,
                    post: Affine::load(st, &format!("{p}.norm2"), cout)?,
                    second: Conv::load(st, &format!("{p}.conv2"), cout, cout, 3, 1)?,
                    skip: if cin != cout {
                        Some(Conv::load(
                            st,
                            &format!("{p}.nin_shortcut"),
                            cin,
                            cout,
                            1,
                            1,
                        )?)
                    } else {
                        None
                    },
                });
                cin = cout;
            }
            let down = if i < 4 {
                Some(Conv::load(
                    st,
                    &format!("encoder.down.{i}.downsample.conv"),
                    cout,
                    cout,
                    3,
                    2,
                )?)
            } else {
                None
            };
            levels.push((blocks, down));
        }
        let mut params = Vec::new();
        for (name, defaults) in [
            ("latents_mean", DEFAULT_LATENTS_MEAN),
            ("latents_std", DEFAULT_LATENTS_STD),
        ] {
            let values = if st.has(name) {
                st.f32_any(name).map_err(|e| e.to_string())?
            } else {
                defaults.to_vec()
            };
            if values.len() != 24 {
                return Err(format!("expected 24 {name}"));
            }
            params.extend(values);
        }
        Ok(Self {
            input,
            levels,
            norm: Affine::load(st, "encoder.norm_out", 1024)?,
            output: Conv::load(st, "encoder.conv_out", 1024, 48, 3, 1)?,
            quant: Conv::load(st, "quant_conv", 48, 48, 1, 1)?,
            params: Buffer::upload(&params)?,
        })
    }
    fn tile(
        &self,
        src: &Buffer,
        full_w: usize,
        top: usize,
        left: usize,
        mut h: usize,
        mut w: usize,
    ) -> Result<Buffer> {
        let rgb = Buffer::new(h * w * 3 * 2)?;
        check(unsafe {
            hip_ref_vae_input(
                src.ptr,
                rgb.ptr,
                full_w as i32,
                top as i32,
                left as i32,
                w as i32,
                h as i32,
            )
        })?;
        let mut x = self.input.apply(&rgb, h, w, None)?;
        for (blocks, down) in &self.levels {
            for block in blocks {
                let first = block
                    .first
                    .apply(&block.pre.apply(&x, h * w)?, h, w, None)?;
                let skip = match &block.skip {
                    Some(conv) => conv.apply(&x, h, w, None)?,
                    None => x,
                };
                x = block
                    .second
                    .apply(&block.post.apply(&first, h * w)?, h, w, Some(&skip))?;
            }
            if let Some(conv) = down {
                x = conv.apply(&x, h, w, None)?;
                h /= 2;
                w /= 2;
            }
        }
        let x = self
            .output
            .apply(&self.norm.apply(&x, h * w)?, h, w, None)?;
        self.quant.apply(&x, h, w, None)
    }
    fn encode(&self, src: &Buffer, h: usize, w: usize) -> Result<Vec<f32>> {
        let ys = split_tiles(h, 64, 256, 16);
        let xs = split_tiles(w, 64, 256, 16);
        let (th, tw) = (ys.len / 16, xs.len / 16);
        let pixels = h * w / 256;
        let canvas = Buffer::new(pixels * 48 * 2)?;
        let mut above: Vec<Buffer> = Vec::new();
        for (i, &top) in ys.starts.iter().enumerate() {
            let mut row: Vec<Buffer> = Vec::new();
            for (j, &left) in xs.starts.iter().enumerate() {
                let tile = self.tile(src, w, top, left, ys.len, xs.len)?;
                let oy = if i > 0 { ys.overlap[i - 1] / 16 } else { 0 };
                let ox = if j > 0 { xs.overlap[j - 1] / 16 } else { 0 };
                let keep_h = th - ys.overlap.get(i).copied().unwrap_or(0) / 16;
                let keep_w = tw - xs.overlap.get(j).copied().unwrap_or(0) / 16;
                check(unsafe {
                    hip_ref_stitch(
                        tile.ptr,
                        above.get(j).map_or(null(), |t| t.ptr),
                        row.last().map_or(null(), |t| t.ptr),
                        canvas.ptr,
                        th as i32,
                        tw as i32,
                        (w / 16) as i32,
                        (top / 16) as i32,
                        (left / 16) as i32,
                        oy as i32,
                        ox as i32,
                        keep_h as i32,
                        keep_w as i32,
                    )
                })?;
                row.push(tile);
            }
            above = row;
        }
        let z = Matrix::new(24, pixels)?;
        check(unsafe {
            hip_ref_posterior(canvas.ptr, self.params.ptr, z.data.ptr, pixels as i32)
        })?;
        z.download()
    }
}

/// Load a still directly into the two GPU encoders. The causal CNN is freed
/// before the transformer starts reading its BF16 weights.
pub fn encode_reference(
    rgb: &[u8],
    h: usize,
    w: usize,
    vae: &MappedSafeTensors,
    te: &MappedSafeTensors,
) -> Result<PictureFeatures> {
    if [h, w]
        .iter()
        .any(|d| !(64..=4096).contains(d) || d % 32 != 0)
        || (w / 32) * (h / 32) > 1024
        || rgb.len() != h * w * 3
    {
        return Err("expected RGB8 at a 32-pixel grid in 64..4096, at most 1024 patches".into());
    }
    let pixels = Buffer::upload(rgb)?;
    let start = std::time::Instant::now();
    let latent = crate::measure::timed(
        |c| &mut c.reference_vae,
        || Encoder::load(vae)?.encode(&pixels, h, w),
    )?;
    let vae_time = start.elapsed();
    let features = crate::measure::timed(|c| &mut c.vision, || visual(&pixels, None, h, w, te))?;
    let result = PictureFeatures {
        grid: features.grid,
        merged: features.merged,
        deep: features.deep,
        latent_shape: [h / 16, w / 16],
        latent,
    };
    result.validate()?;
    eprintln!(
        "HIP reference {w}x{h}: VAE {vae_time:.2?}, Qwen vision {:.2?}, {} rows",
        start.elapsed() - vae_time,
        result.grid[0] * result.grid[1]
    );
    Ok(result)
}

/// Encode a target canvas at its actual generation size. Only the tiled VAE
/// is needed here. Optional reference pictures use the separate vision tower.
pub fn encode_canvas(rgb: &[u8], h: usize, w: usize, vae: &MappedSafeTensors) -> Result<Vec<f32>> {
    crate::dev_block::ImagePlan::validate_canvas(w, h)?;
    if rgb.len() != h * w * 3 {
        return Err("invalid H3 canvas dimensions".into());
    }
    let pixels = Buffer::upload(rgb)?;
    let z = Encoder::load(vae)?.encode(&pixels, h, w)?;
    if !z.iter().all(|v| v.is_finite()) {
        return Err("nonfinite canvas latent".into());
    }
    Ok(z)
}
