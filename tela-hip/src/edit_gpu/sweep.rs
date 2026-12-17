//! Request-local device inputs and outputs for H3 Image. Only compact latent
//! patches cross the host boundary on each step. The CPU scheduler is unchanged.
use super::{
    check, float_weights, hip_edit_head, hip_edit_linear, Buffer, MappedSafeTensors, Result,
};
use crate::dev_block::{BlockModulation, DevBlockScratch, HIDDEN};
use std::ffi::c_void;
use tela_core::{
    image_model::{ImageModelWeights, ImageStep, PDD_STEPS},
    model::{patchify, unpatchify, VIDEO_PATCH_DIM as P},
    reference::ImageLayout,
    to_bf16,
};
const SLOT: usize = 6 * HIDDEN;
const MOD: usize = 3 * SLOT;
const HEAD: usize = P * HIDDEN;
type In = *const c_void;
type Out = *mut c_void;
extern "C" {
    fn hip_image_embed(x: In, w: In, b: In, hidden: Out, rows: i32) -> i32;
    fn hip_image_head_norm(x: In, norm: In, affine: In, dst: Out, rows: i32, eps: f32) -> i32;
    fn tela_video_final_modulation(curve: *const f32, w: In, b: In, out: Out) -> i32;
}

#[derive(Clone, Copy, Debug)]
pub struct SweepShape {
    prefix: usize,
    h: usize,
    w: usize,
    blocks: usize,
    compact: bool,
}
impl SweepShape {
    pub fn new(prefix: usize, h: usize, w: usize, blocks: usize) -> Result<Self> {
        if !(1..=50).contains(&blocks)
            || !(1..=2560).contains(&prefix)
            || [h, w]
                .iter()
                .any(|d| !(2..=65536).contains(d) || d % 2 != 0)
            || prefix + h * w / 4 > 65535
        {
            return Err("invalid resident image sweep geometry".into());
        }
        Ok(Self {
            prefix,
            h,
            w,
            blocks,
            compact: false,
        })
    }
    pub fn supports_compact(self, st: &MappedSafeTensors) -> bool {
        use tela_core::Dtype;
        (0..self.blocks).all(|i| {
            let base = format!("blocks.{i}.adaln_proj.linear");
            st.meta(&format!("{base}.weight")).is_ok_and(|m| {
                m.dtype == Dtype::F16 && m.shape == [MOD, 8] && m.end - m.start == MOD * 16
            }) && st.meta(&format!("{base}.bias")).is_ok_and(|m| {
                m.dtype == Dtype::BF16 && m.shape == [MOD] && m.end - m.start == MOD * 2
            })
        })
    }
    pub fn compact(mut self) -> Self {
        self.compact = true;
        self
    }
    pub fn mode(self) -> &'static str {
        if self.compact {
            "compact"
        } else {
            "full"
        }
    }
    fn target(self) -> usize {
        self.h * self.w / 4
    }
    fn rows(self) -> usize {
        self.target() + self.prefix
    }
    /// Additional live payload only. The hidden state and DiT workspace were
    /// already charged. QKV holds the temporary normalized output tile.
    pub fn extra_bytes(self) -> usize {
        let modulation = if self.compact {
            // Two sets of 16-bit weights/biases plus one conversion table.
            self.blocks * SLOT * 9 + 65536
        } else {
            self.blocks * MOD * 9
        } + 4 * SLOT;
        let final_head =
            HIDDEN + 2 * HIDDEN * 9 + 2 * HIDDEN + (PDD_STEPS + 1) * (HEAD + P) + PDD_STEPS;
        let embedding = HEAD + HIDDEN;
        self.prefix * HIDDEN * 2 + 4 * (modulation + final_head + embedding + self.target() * P)
    }
}

pub struct ImageSweep {
    shape: SweepShape,
    prefix: Buffer,
    patches: Buffer,
    patch_w: Buffer,
    patch_b: Buffer,
    adaln: Vec<(Buffer, Buffer)>,
    mods: BlockModulation,
    half_lut: Option<Buffer>,
    norm: Buffer,
    final_w: Buffer,
    final_b: Buffer,
    affine: Buffer,
    bank_w: Buffer,
    bank_b: Buffer,
    head_w: Buffer,
    head_b: Buffer,
    factors: Buffer,
    pinned: bool,
}
fn ptr(buf: &Buffer, offset: usize, count: usize) -> Result<Out> {
    if offset > buf.bytes || count > buf.bytes - offset {
        return Err("resident image row range overflow".into());
    }
    Ok(unsafe { buf.ptr.cast::<u8>().add(offset).cast() })
}
impl ImageSweep {
    pub fn upload(
        shape: SweepShape,
        st: &MappedSafeTensors,
        weights: &ImageModelWeights,
        text: &[f32],
        layout: &ImageLayout,
    ) -> Result<Self> {
        if text.len() + layout.context.len() != shape.prefix * HIDDEN
            || layout.target_start != shape.prefix
            || layout.positions.len() != shape.rows()
            || layout.mod_index.len() != shape.rows()
            || layout.mod_index.iter().any(|&v| !matches!(v, 0 | 1 | 3))
            || weights.final_norm.len() != HIDDEN
            || weights.final_adaln_w.len() != 2 * HIDDEN * 8
            || weights.final_adaln_b.len() != 2 * HIDDEN
            || weights.video_out_w.len() != PDD_STEPS * HEAD
            || weights.video_out_b.len() != PDD_STEPS * P
        {
            return Err("resident image sweep layout or head mismatch".into());
        }
        let words: Vec<u16> = text
            .iter()
            .chain(&layout.context)
            .map(|&x| (to_bf16(x).to_bits() >> 16) as u16)
            .collect();
        let mut adaln = Vec::with_capacity(shape.blocks);
        for i in 0..shape.blocks {
            let base = format!("blocks.{i}.adaln_proj.linear");
            if shape.compact {
                use tela_core::Dtype;
                let load = |suffix: &str, dtype: Dtype, dim: &[usize]| -> Result<Buffer> {
                    let name = format!("{base}.{suffix}");
                    let meta = st.meta(&name).map_err(|e| e.to_string())?;
                    let data = st.bytes(&name).map_err(|e| e.to_string())?;
                    let count = dim.iter().product::<usize>();
                    if meta.dtype != dtype || meta.shape != dim || data.len() != count * 2 {
                        return Err(format!(
                            "compact image sweep expects {name} {dtype:?} {dim:?}"
                        ));
                    }
                    Buffer::upload(&data[..count / 3 * 2 * 2])
                };
                adaln.push((
                    load("weight", Dtype::F16, &[MOD, 8])?,
                    load("bias", Dtype::BF16, &[MOD])?,
                ));
            } else {
                adaln.push((
                    float_weights(st, &format!("{base}.weight"), 8 * MOD)?,
                    float_weights(st, &format!("{base}.bias"), MOD)?,
                ));
            }
        }
        let half_lut = if shape.compact {
            let values: Vec<_> = (0..=u16::MAX)
                .map(tela_core::safetensors::f16_to_f32)
                .collect();
            Some(Buffer::upload(&values)?)
        } else {
            None
        };
        Ok(Self {
            shape,
            prefix: Buffer::upload(&words)?,
            patches: Buffer::new(shape.target() * P * 4)?,
            patch_w: float_weights(st, "video_patch_proj.weight", HEAD)?,
            patch_b: float_weights(st, "video_patch_proj.bias", HIDDEN)?,
            adaln,
            half_lut,
            mods: BlockModulation::video()?,
            norm: Buffer::upload(&weights.final_norm)?,
            final_w: Buffer::upload(&weights.final_adaln_w)?,
            final_b: Buffer::upload(&weights.final_adaln_b)?,
            affine: Buffer::new(2 * HIDDEN * 4)?,
            bank_w: Buffer::upload(&weights.video_out_w)?,
            bank_b: Buffer::upload(&weights.video_out_b)?,
            head_w: Buffer::new(HEAD * 4)?,
            head_b: Buffer::new(P * 4)?,
            factors: Buffer::new(PDD_STEPS * 4)?,
            pinned: layout.pin_target || !layout.context.is_empty(),
        })
    }
    fn embed(&self, latent: &[f32], hidden: &mut Buffer) -> Result<()> {
        let s = self.shape;
        if latent.len() != s.target() * P {
            return Err("resident image latent length mismatch".into());
        }
        let dest = ptr(hidden, self.prefix.bytes, s.target() * HIDDEN * 2)?;
        self.patches.write_slice(0, &patchify(latent, s.h, s.w))?;
        crate::device_copy(&self.prefix, hidden, s.prefix * HIDDEN)?;
        check(unsafe {
            hip_image_embed(
                self.patches.ptr,
                self.patch_w.ptr,
                self.patch_b.ptr,
                dest,
                s.target() as i32,
            )
        })
    }
    fn head(
        &self,
        step: &ImageStep,
        hidden: &Buffer,
        scratch: &mut DevBlockScratch,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let s = self.shape;
        if step.factors.len() != PDD_STEPS {
            return Err("invalid PDD factors".into());
        }
        self.factors.write_slice(0, &step.factors)?;
        check(unsafe {
            tela_video_final_modulation(
                step.curve.as_ptr(),
                self.final_w.ptr,
                self.final_b.ptr,
                self.affine.ptr,
            )
        })?;
        for (src, dst, n) in [
            (&self.bank_w, &self.head_w, HEAD),
            (&self.bank_b, &self.head_b, P),
        ] {
            check(unsafe { hip_edit_head(src.ptr, self.factors.ptr, dst.ptr, n as i32) })?;
        }
        let (work, _) = scratch.stream_temp();
        let tile = (work.bytes / (HIDDEN * 4)).min(4096);
        if tile == 0 {
            return Err("short output norm tile".into());
        }
        for first in (0..s.target()).step_by(tile) {
            let m = (s.target() - first).min(tile);
            let input = ptr(hidden, (s.prefix + first) * HIDDEN * 2, m * HIDDEN * 2)?;
            let out = ptr(&self.patches, first * P * 4, m * P * 4)?;
            check(unsafe {
                hip_image_head_norm(
                    input,
                    self.norm.ptr,
                    self.affine.ptr,
                    work.ptr,
                    m as i32,
                    eps,
                )
            })?;
            check(unsafe {
                hip_edit_linear(
                    work.ptr,
                    self.head_w.ptr,
                    self.head_b.ptr,
                    out,
                    m as i32,
                    P as i32,
                    HIDDEN as i32,
                )
            })?;
        }
        let mut velocity = vec![0f32; s.target() * P];
        self.patches.download(&mut velocity)?;
        Ok(unpatchify(&velocity, s.h, s.w)
            .into_iter()
            .map(|x| -x)
            .collect())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        latent: &[f32],
        table: &[f32],
        sigma: f32,
        last_head: usize,
        hidden: &mut Buffer,
        scratch: &mut DevBlockScratch,
        eps: f32,
        mut run: impl FnMut(&mut Buffer, &mut DevBlockScratch, usize, &BlockModulation),
    ) -> Result<Vec<f32>> {
        if scratch.rows != self.shape.rows()
            || table.len() != 1025 * 8
            || !(0.0..=1.).contains(&sigma)
            || last_head >= PDD_STEPS
        {
            return Err("invalid device sweep step".into());
        }
        let step = ImageStep::new(table, sigma, last_head, self.pinned);
        self.embed(latent, hidden)?;
        for (i, (w, b)) in self.adaln.iter().enumerate() {
            // Slots 0/1 use the common image time. Slot 2 is unused; slot 3
            // uses the same visual weights as slot 0 at the near-clean time.
            if let Some(lut) = &self.half_lut {
                self.mods.project_image(&step, w, b, lut)?;
            } else {
                self.mods
                    .project_video(&step.curve, &step.curve, step.reference.as_ref(), w, b)?;
            }
            run(hidden, scratch, i, &self.mods);
        }
        self.head(&step, hidden, scratch, eps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resident_payload_includes_full_prefix_and_all_modulations() {
        let s = SweepShape::new(1912, 340, 192, 50).unwrap();
        assert_eq!((s.target(), s.rows()), (16320, 18232));
        assert_eq!(s.extra_bytes(), 218_514_072);
        assert_eq!(
            s.extra_bytes() - s.compact().extra_bytes(),
            50 * 2 * SLOT * 9 * 4 - 65536 * 4
        );
        assert_eq!(
            s.extra_bytes() - SweepShape::new(146, 340, 192, 49).unwrap().extra_bytes(),
            (1912 - 146) * HIDDEN * 2 + MOD * 9 * 4
        );
        for args in [
            (0, 2, 2, 1),
            (1, 3, 2, 1),
            (1, 2, 2, 51),
            (2561, 2, 2, 50),
            (1, 512, 512, 1),
            (1, usize::MAX, 2, 1),
        ] {
            assert!(SweepShape::new(args.0, args.1, args.2, args.3).is_err());
        }
    }
    #[test]
    #[ignore = "requires idle gfx1100 and TELA_IMAGE_DIT, no user inputs"]
    fn image_device_sweep_parity() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crate::{
            dev_block::ImagePlan,
            edit_gpu::{patch_projection, OutputOps},
        };
        use tela_core::{
            image_model::{pdd_sigma, OutputDevice},
            noise::Noise,
            reference::RefLatent,
        };
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_IMAGE_DIT")?)?;
        let weights = ImageModelWeights {
            video_patch_proj: patch_projection(&st)?,
            blocks: vec![],
            block_adaln: vec![],
            final_norm: st.f32_any("final_layer.norm.weight")?,
            final_adaln_w: st.f32_any("final_layer.adaln_proj.linear.weight")?,
            final_adaln_b: st.f32_any("final_layer.adaln_proj.linear.bias")?,
            video_out_w: st.f32_any("final_layer.video_out.weight")?,
            video_out_b: st.f32_any("final_layer.video_out.bias")?,
            curve_table: st.f32_any("adaln_t_table")?,
            inv_freq: vec![],
        };
        let mut scratch_data = Vec::new();
        for i in 0..50 {
            let root = format!("blocks.{i}.adaln_proj.linear");
            scratch_data.push((
                st.f32_any(&format!("{root}.weight"))?,
                st.f32_any(&format!("{root}.bias"))?,
            ));
        }
        for compact in [false, true] {
            for (h, w, prefix, ref_grid, canvas) in [
                (6, 10, 7, None, false),
                (16, 34, 8, None, true),
                (18, 22, 86, Some((12, 20)), false),
                (340, 192, 969, Some((46, 82)), false),
            ] {
                let references = ref_grid
                    .map(|(rh, rw)| RefLatent {
                        height: rh,
                        width: rw,
                        values: Noise::Gaussian(31).generate(rh * rw * 24),
                    })
                    .into_iter()
                    .collect::<Vec<_>>();
                let mut layout = ImageLayout::new(
                    &vec![1; prefix],
                    &references,
                    h,
                    w,
                    &weights.video_patch_proj,
                )?;
                layout.pin_target = canvas;
                let text = Noise::Gaussian(32).generate(prefix * HIDDEN);
                let shape = SweepShape::new(layout.target_start, h, w, 50)?;
                let shape = if compact { shape.compact() } else { shape };
                let rows = shape.rows();
                let mut device = ImageSweep::upload(shape, &st, &weights, &text, &layout)?;
                let mut work =
                    DevBlockScratch::for_image(ImagePlan::new(rows, true)?.chunk("auto")?)?;
                let mut hidden = Buffer::new(rows * HIDDEN * 2)?;
                let input = Noise::Gaussian(33).generate(shape.target() * P);
                device.embed(&input, &mut hidden)?;
                let projected = weights
                    .video_patch_proj
                    .try_forward(&patchify(&input, h, w), shape.target())?;
                let mut raw = vec![0u16; rows * HIDDEN];
                hidden.download(&mut raw)?;
                for (i, (got, v)) in raw
                    .iter()
                    .zip(text.iter().chain(&layout.context).chain(&projected))
                    .enumerate()
                {
                    if *got != (to_bf16(*v).to_bits() >> 16) as u16 {
                        return Err(format!("image embed differs at {i} of {rows}").into());
                    }
                }
                // Perturb the prefix and target between evaluations: each step
                // must rebuild both before the first block sees its input.
                let steps = if rows > 4096 { 1 } else { 6 };
                for index in 0..steps {
                    let sigma = if canvas && index == 0 {
                        0.7
                    } else {
                        pdd_sigma(index)
                    };
                    let head = if canvas && index == 0 { 3 } else { index };
                    let step = ImageStep::new(
                        &weights.curve_table,
                        sigma,
                        head,
                        canvas || ref_grid.is_some(),
                    );
                    hidden.write_slice(0, &[0x7fc1u16])?;
                    hidden.write_slice(shape.prefix * HIDDEN * 2, &[0x7fc1u16])?;
                    let output = device.evaluate(
                        &input,
                        &weights.curve_table,
                        sigma,
                        head,
                        &mut hidden,
                        &mut work,
                        1e-5,
                        |buf, _, i, mods| {
                            if i == 0 {
                                let mut first = [0u16];
                                buf.download(&mut first).unwrap();
                                assert_eq!(first[0], raw[0]);
                                buf.download_at(shape.prefix * HIDDEN * 2, &mut first)
                                    .unwrap();
                                assert_eq!(first[0], raw[shape.prefix * HIDDEN]);
                            }
                            if ref_grid == Some((12, 20)) || i == 0 || i == 49 {
                                let (w, b) = &scratch_data[i];
                                let mut expected = OutputOps.project(&step.curve, w, b).unwrap();
                                if let Some(r) = &step.reference {
                                    expected.extend(
                                        OutputOps.project(r, &w[..SLOT * 8], &b[..SLOT]).unwrap(),
                                    );
                                }
                                mods.assert_same_image(
                                    &BlockModulation::new(&expected).unwrap(),
                                    step.reference.is_some(),
                                )
                                .unwrap();
                            }
                        },
                    )?;
                    let affine = OutputOps.project(
                        &step.curve,
                        &weights.final_adaln_w,
                        &weights.final_adaln_b,
                    )?;
                    let old = OutputOps.output(
                        &projected,
                        &weights.final_norm,
                        &affine,
                        &weights.video_out_w,
                        &weights.video_out_b,
                        &step.factors,
                        1e-5,
                    )?;
                    assert_eq!(old.len(), output.len());
                    let expect = unpatchify(&old, h, w);
                    if let Some(at) = expect
                        .iter()
                        .zip(&output)
                        .position(|(a, b)| !b.is_finite() || (-*a).to_bits() != b.to_bits())
                    {
                        return Err(format!(
                            "resident output differs at {at} rows={rows} step={index}"
                        )
                        .into());
                    }
                }
                eprintln!("GPU sweep boundaries compact={compact} rows={rows} layers=50 steps={steps} canvas={canvas} prefix={} extra_bytes={} exact=true",shape.prefix,shape.extra_bytes());
            }
        }
        Ok(())
    }
}
