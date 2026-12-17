//! H3 joint text, audio and video transformer blocks for grouped INT4 models.
use crate::{
    dev_block::{
        self, BlockBody, BlockModulation, BlockNorms, DevBlockScratch, DevBlockWeights, HIDDEN,
    },
    video_int4::VideoLinear,
    DeviceBuffer,
};
use tela_core::{
    adaln::sample_curve,
    video::{Geometry, VideoDit, LINEARS},
    MappedSafeTensors,
};

type Result<T> = std::result::Result<T, String>;
fn floats(st: &MappedSafeTensors, model: &VideoDit, key: &str, n: usize) -> Result<Vec<f32>> {
    let values = st
        .f32_any(&model.tensor_name(st, key)?)
        .map_err(|e| e.to_string())?;
    if values.len() != n {
        return Err(format!("{key} expected {n} elements"));
    }
    Ok(values)
}
fn bf(v: f32) -> u16 {
    (tela_core::to_bf16(v).to_bits() >> 16) as u16
}

/// Dub layout: text (1), target audio (2), then fixed target video in slot 3.
/// Slot 3 reuses video weights with the clean-reference curve and no extra
/// reference patch rows.
pub(crate) fn dub_layout(g: &Geometry, text_rows: usize) -> Result<(Vec<i32>, Vec<[f32; 3]>)> {
    let geo = Geometry::new(g.width, g.height, g.frames)?;
    if (geo.video_rows, geo.audio_ticks, geo.latent_frames)
        != (g.video_rows, g.audio_ticks, g.latent_frames)
    {
        return Err("invalid dub geometry".into());
    }
    let rows = text_rows
        .checked_add(g.target_rows())
        .ok_or("too many rows")?;
    if text_rows == 0 || rows > 65535 {
        return Err("invalid dub joint sequence length".into());
    }
    let mut slots = vec![1i32; text_rows];
    slots.resize(text_rows + 2 * g.audio_ticks, 2);
    slots.resize(rows, 3);
    let positions: Vec<_> = (0..text_rows)
        .map(|i| [i as f32, 0., 0.])
        .chain(g.positions(text_rows as f64))
        .collect();
    if positions.len() != rows {
        return Err("invalid dub positions".into());
    }
    Ok((slots, positions))
}

/// Engine order: text, target audio, target video, optional keyframes, guide,
/// sheets, then optional audio reference rows.
pub struct JointLayout {
    rows: usize,
    slots: DeviceBuffer,
    cos: DeviceBuffer,
    sin: DeviceBuffer,
    curves: Vec<f32>,
    references: bool,
    visual_reference_rows: usize,
    audio_reference_rows: usize,
}
impl JointLayout {
    pub fn new(
        st: &MappedSafeTensors,
        model: &VideoDit,
        g: &Geometry,
        text_rows: usize,
    ) -> Result<Self> {
        let rows = text_rows
            .checked_add(g.target_rows())
            .ok_or("too many rows")?;
        if text_rows == 0 || rows > 65535 {
            return Err("invalid joint sequence length".into());
        }
        let mut slots = vec![1i32; text_rows];
        slots.resize(text_rows + 2 * g.audio_ticks, 2);
        slots.resize(rows, 0);
        let positions: Vec<_> = (0..text_rows)
            .map(|i| [i as f32, 0., 0.])
            .chain(g.positions(text_rows as f64))
            .collect();
        Self::upload(st, model, slots, positions, false, 0, 0)
    }
    pub(crate) fn pictures(
        st: &MappedSafeTensors,
        model: &VideoDit,
        plan: &tela_core::video_condition::Pictures,
        tags: &[i32],
    ) -> Result<Self> {
        let (slots, positions) = plan.layout(tags)?;
        Self::upload(st, model, slots, positions, true, plan.rows(), 0)
    }
    pub(crate) fn remake(
        st: &MappedSafeTensors,
        model: &VideoDit,
        plan: &tela_core::remake::Remake,
    ) -> Result<Self> {
        Self::remake_layout(st, model, plan, true)
    }
    /// Video-conditioned dub: text rows use the video schedule, target audio
    /// rows use the audio schedule, and the fixed clean-video rows sit in
    /// slot 3 with the native H3 pin curve and video weights.
    pub(crate) fn dub(
        st: &MappedSafeTensors,
        model: &VideoDit,
        g: &Geometry,
        text_rows: usize,
    ) -> Result<Self> {
        let (slots, positions) = dub_layout(g, text_rows)?;
        Self::upload(st, model, slots, positions, true, 0, 0)
    }
    pub(crate) fn remake_layout(
        st: &MappedSafeTensors,
        model: &VideoDit,
        plan: &tela_core::remake::Remake,
        include_keyframes: bool,
    ) -> Result<Self> {
        let (slots, positions) = plan.layout(include_keyframes);
        let fixed = slots.len() - plan.text() - plan.target().target_rows();
        Self::upload(st, model, slots, positions, true, fixed, 0)
    }
    pub(crate) fn ref2va(
        st: &MappedSafeTensors,
        model: &VideoDit,
        plan: &tela_core::ref2va::Ref2va,
        tags: &[i32],
    ) -> Result<Self> {
        let (slots, positions) = plan.layout(tags)?;
        let fixed = slots.len() - plan.text() - plan.target().target_rows();
        if fixed != plan.visual_reference_rows() + plan.audio_reference_rows() {
            return Err("invalid Ref2VA reference row layout".into());
        }
        Self::upload(
            st,
            model,
            slots,
            positions,
            true,
            plan.visual_reference_rows(),
            plan.audio_reference_rows(),
        )
    }
    pub(crate) fn extend(
        st: &MappedSafeTensors,
        model: &VideoDit,
        plan: &tela_core::video_extend::ExtendPlan,
        tags: &[i32],
    ) -> Result<Self> {
        let (slots, positions) = plan.layout(tags)?;
        let fixed = slots.len() - tags.len() - plan.timing().grid().target_rows();
        if fixed != plan.fixed_rows() {
            return Err("invalid extend reference row layout".into());
        }
        Self::upload(
            st,
            model,
            slots,
            positions,
            true,
            plan.visual_reference_rows(),
            plan.audio_reference_rows(),
        )
    }
    fn upload(
        st: &MappedSafeTensors,
        model: &VideoDit,
        slots: Vec<i32>,
        positions: Vec<[f32; 3]>,
        references: bool,
        visual_reference_rows: usize,
        audio_reference_rows: usize,
    ) -> Result<Self> {
        let rows = slots.len();
        if rows != positions.len() || rows > 65535 {
            return Err("invalid video positions".into());
        }
        let freq = floats(st, model, "rope.inv_freq", 16)?;
        let angles = tela_core::block::rope_angles(&positions, &freq);
        let cos: Vec<_> = angles.iter().map(|a| tela_core::to_bf16(a.cos())).collect();
        let sin: Vec<_> = angles.iter().map(|a| tela_core::to_bf16(a.sin())).collect();
        Ok(Self {
            rows,
            references,
            visual_reference_rows,
            audio_reference_rows,
            slots: DeviceBuffer::upload(&slots)?,
            cos: DeviceBuffer::upload(&cos)?,
            sin: DeviceBuffer::upload(&sin)?,
            curves: floats(st, model, "adaln_t_table", 1025 * 8)?,
        })
    }
    pub(crate) fn visual_reference_rows(&self) -> usize {
        self.visual_reference_rows
    }
    pub(crate) fn audio_reference_rows(&self) -> usize {
        self.audio_reference_rows
    }
    pub(crate) fn curve(&self, sigma: f32) -> [f32; 8] {
        sample_curve(&self.curves, 1. - sigma.max(1e-6))
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
}

pub struct VideoBlock {
    weights: DevBlockWeights,
    adaln: DeviceBuffer,
    bias: DeviceBuffer,
}
impl VideoBlock {
    pub fn upload(st: &MappedSafeTensors, model: &VideoDit, index: usize) -> Result<Self> {
        Self::upload_with(
            st,
            model,
            index,
            crate::video_execution::VideoExecution::from_env()?,
        )
    }
    pub(crate) fn upload_with(
        st: &MappedSafeTensors,
        model: &VideoDit,
        index: usize,
        execution: crate::video_execution::VideoExecution,
    ) -> Result<Self> {
        Self::upload_staged(st, model, index, execution, None, None)
    }
    pub(crate) fn upload_staged(
        st: &MappedSafeTensors,
        model: &VideoDit,
        index: usize,
        execution: crate::video_execution::VideoExecution,
        staged: Option<&crate::video_preload::Staged<'_>>,
        mut scratch: Option<&mut DeviceBuffer>,
    ) -> Result<Self> {
        if index >= tela_core::video::BLOCKS {
            return Err("video block index out of range".into());
        }
        let mut load = |i: usize| {
            let p = model
                .layers
                .get(index * 4 + i)
                .ok_or("incomplete projection set")?;
            if (p.n, p.k) != (LINEARS[i].1, LINEARS[i].2) {
                return Err("unexpected video projection shape".into());
            }
            let mut linear = VideoLinear::upload_staged(
                st,
                p,
                execution.kernel,
                staged,
                scratch.as_deref_mut(),
            )?;
            if execution.is_accelerated() {
                linear.smooth_down()?;
                linear.pack_scales(true)?;
            }
            Ok::<_, String>(linear)
        };
        let get = |suffix: &str, n: usize| -> Result<Vec<f32>> {
            let key = format!("blocks.{index}.{suffix}");
            if let Some(slot) = staged {
                let name = model.tensor_name(st, &key)?;
                let data = st
                    .f32_from_bytes(&name, slot.get(&name)?)
                    .map_err(|e| e.to_string())?;
                if data.len() != n {
                    return Err("unexpected video float tensor".into());
                }
                Ok(data)
            } else {
                floats(st, model, &key, n)
            }
        };
        let norm = |name: &str, n| {
            DeviceBuffer::upload(&get(name, n)?.into_iter().map(bf).collect::<Vec<_>>())
        };
        let norms = BlockNorms {
            norm1: norm("norm1.weight", HIDDEN)?,
            norm2: norm("norm2.weight", HIDDEN)?,
            q_norm: norm("attn.q_norm.weight", 128)?,
            k_norm: norm("attn.k_norm.weight", 128)?,
        };
        let body = BlockBody::Video(Box::new([load(0)?, load(1)?, load(2)?, load(3)?]));
        Ok(Self {
            weights: DevBlockWeights { body, norms },
            adaln: DeviceBuffer::upload(&get("adaln_proj.linear.weight", 96768 * 8)?)?,
            bias: DeviceBuffer::upload(&get("adaln_proj.linear.bias", 96768)?)?,
        })
    }
    // Consume the slot so a failed refresh can never be forwarded with a
    // mixture of old and new tensors. Synchronous H2D copies serialize with
    // prior readers on the same default stream, including the QKV scratch.
    pub(crate) fn refill_fast(
        mut self,
        st: &MappedSafeTensors,
        model: &VideoDit,
        index: usize,
        adapter: Option<&crate::video_lora::Adapter>,
        scratch: &mut DeviceBuffer,
    ) -> Result<Self> {
        if index >= tela_core::video::BLOCKS {
            return Err("invalid stream layer".into());
        }
        let BlockBody::Video(layers) = &mut self.weights.body else {
            return Err("expected video stream slot".into());
        };
        let projections = model
            .layers
            .get(index * 4..index * 4 + 4)
            .ok_or("missing stream projections")?;
        let norms = &self.weights.norms;
        for (suffix, dst) in [
            ("norm1.weight", &norms.norm1),
            ("norm2.weight", &norms.norm2),
            ("attn.q_norm.weight", &norms.q_norm),
            ("attn.k_norm.weight", &norms.k_norm),
        ] {
            let values = floats(
                st,
                model,
                &format!("blocks.{index}.{suffix}"),
                dst.bytes / 2,
            )?;
            dst.write_slice(0, &values.into_iter().map(bf).collect::<Vec<_>>())?;
        }
        for (layer, p) in layers.iter_mut().zip(projections) {
            layer.refill_fast(st, p, scratch)?;
        }
        for (suffix, dst) in [("weight", &self.adaln), ("bias", &self.bias)] {
            dst.write_slice(
                0,
                &floats(
                    st,
                    model,
                    &format!("blocks.{index}.adaln_proj.linear.{suffix}"),
                    dst.bytes / 4,
                )?,
            )?;
        }
        if let Some(adapter) = adapter {
            let branches = adapter
                .packed_block(index)?
                .refill(layers[0].branch.as_ref().ok_or("missing stream adapter")?)?;
            for (layer, branch) in layers.iter_mut().zip(branches) {
                layer.branch = Some(branch);
            }
        } else if layers.iter().any(|l| l.branch.is_some()) {
            return Err("unexpected adapter in base stream slot".into());
        }
        Ok(self)
    }
    pub(crate) fn attach_packed(
        &mut self,
        src: &crate::video_lora::PackedBlock<'_>,
        kernel: crate::video_lora::BranchKernel,
        staged: Option<&[u8]>,
    ) -> Result<()> {
        let BlockBody::Video(layers) = &mut self.weights.body else {
            return Err("expected H3 video block".into());
        };
        for (layer, branch) in layers.iter_mut().zip(src.upload(kernel, staged)?) {
            layer.branch = Some(branch);
        }
        Ok(())
    }
    pub(crate) fn attach_lora(
        &mut self,
        adapter: &crate::video_lora::Adapter,
        index: usize,
        kernel: crate::video_lora::BranchKernel,
    ) -> Result<()> {
        let BlockBody::Video(layers) = &mut self.weights.body else {
            return Err("expected H3 video block".into());
        };
        for (i, layer) in layers.iter_mut().enumerate() {
            let mut branch = adapter.upload(false, index, i)?;
            branch.kernel = kernel;
            layer.branch = Some(branch);
        }
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn compact_probe(&mut self, compact: bool) {
        let BlockBody::Video(layers) = &mut self.weights.body else {
            panic!("expected video projections")
        };
        for linear in layers.iter_mut() {
            linear.compact_probe(compact);
        }
    }
    #[cfg(test)]
    pub(crate) fn set_branch_probe(
        &mut self,
        probe: crate::video_lora::BranchKernel,
    ) -> Result<()> {
        let BlockBody::Video(layers) = &mut self.weights.body else {
            return Err("expected video projections".into());
        };
        for layer in layers.iter_mut() {
            layer
                .branch
                .as_mut()
                .ok_or("missing LightX2V branch")?
                .kernel = probe;
        }
        Ok(())
    }
    /// The caller supplies the two scheduler sigmas after the stream-specific shift.
    pub fn forward(
        &self,
        h: &mut DeviceBuffer,
        layout: &JointLayout,
        scratch: &mut DevBlockScratch,
        sigma_video: f32,
        sigma_audio: f32,
    ) -> Result<()> {
        if h.bytes < layout.rows * HIDDEN * 2
            || scratch.rows != layout.rows
            || ![sigma_video, sigma_audio]
                .iter()
                .all(|x| (0.0..=1.0).contains(x))
        {
            return Err("invalid video block inputs".into());
        }
        // Keep a single set of outputs per scratch. Consecutive kernels on
        // the same stream consume all six vectors before the next overwrite.
        let mut mods = match scratch.video_mods.take() {
            Some(mods) => mods,
            None => BlockModulation::video()?,
        };
        let reference = layout.references.then(|| {
            sample_curve(
                &layout.curves,
                (1. - sigma_video.max(1e-6)).max(tela_core::remake::VISUAL_AUG),
            )
        });
        // Forced Swap audio pins the exact t=1 endpoint (H3 k_audio_pin).
        // Scheduled streams retain their existing lower bound on sigma.
        let audio = if sigma_audio == 0. {
            sample_curve(&layout.curves, 1.)
        } else {
            layout.curve(sigma_audio)
        };
        mods.project_video(
            &layout.curve(sigma_video),
            &audio,
            reference.as_ref(),
            &self.adaln,
            &self.bias,
        )?;
        // The grouped INT4 path generates Walsh coefficients on device and
        // ignores the separate image ConvRot basis argument.
        let result = dev_block::dev_block_forward(
            h,
            &self.weights,
            None,
            scratch,
            &mods,
            &layout.slots,
            &layout.cos,
            &layout.sin,
            None,
            None,
            1e-5,
        );
        scratch.video_mods = Some(mods);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires an idle ROCm GPU and TELA_VIDEO_DIT"]
    fn resident_modulation() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crate::edit_gpu::OutputOps;
        use tela_core::image_model::OutputDevice;
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let table = floats(&st, &model, "adaln_t_table", 1025 * 8)?;
        let mut actual = BlockModulation::video()?;
        for i in [0, 49] {
            let base = format!("blocks.{i}.adaln_proj.linear");
            let weights = floats(&st, &model, &format!("{base}.weight"), 96768 * 8)?;
            let bias = floats(&st, &model, &format!("{base}.bias"), 96768)?;
            let w = DeviceBuffer::upload(&weights)?;
            let b = DeviceBuffer::upload(&bias)?;
            for (sv, sa) in [(1., 1.), (0.75, 0.60), (0.155, 0.065), (0., 0.)] {
                let cv = sample_curve(&table, 1. - sv);
                let ca = sample_curve(&table, 1. - sa);
                let mut expected = OutputOps.project(&cv, &weights, &bias)?;
                let start = 2 * 6 * HIDDEN;
                let audio = OutputOps.project(&ca, &weights[start * 8..], &bias[start..])?;
                expected[start..].copy_from_slice(&audio);
                let old = BlockModulation::new(&expected)?;
                actual.project_video(&cv, &ca, None, &w, &b)?;
                actual.assert_same_video(&old)?;
                let cr = sample_curve(&table, (1. - sv).max(tela_core::remake::VISUAL_AUG));
                expected.extend(OutputOps.project(
                    &cr,
                    &weights[..6 * HIDDEN * 8],
                    &bias[..6 * HIDDEN],
                )?);
                let old = BlockModulation::new(&expected)?;
                actual.project_video(&cv, &ca, Some(&cr), &w, &b)?;
                actual.assert_same_video(&old)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an idle gfx1100 GPU and TELA_VIDEO_DIT"]
    fn tiled_projection_parity() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let block = VideoBlock::upload(&st, &model, 0)?;
        let geometry = Geometry::new(64, 64, 5)?;
        let capacity = 193;
        let full = dev_block::VideoPlan::new(capacity, 0)?;
        let mut baseline = DevBlockScratch::with_plan(capacity, full)?;
        for (mode, reuse, prefetch) in [
            ("bf16", false, false),
            ("int8", true, false),
            ("bf16-wmma", false, false),
            ("bf16-wmma", true, false),
            ("bf16-wmma", true, true),
        ] {
            let mut plan = dev_block::VideoPlan::new(capacity, 64)?;
            if reuse {
                plan = plan.reuse_packed_v();
            }
            let mut tiled = DevBlockScratch::with_plan(capacity, plan)?;
            tiled.video_prefetch = prefetch;
            assert!(tiled.set_video_rows(plan.rows + 1).is_err());
            for rows in [193, 63, 64, 65, 128, 129, 193] {
                let layout =
                    JointLayout::new(&st, &model, &geometry, rows - geometry.target_rows())?;
                let data: Vec<_> = (0..rows * HIDDEN)
                    .map(|i| bf(((i * 79 % 1999) as f32 - 999.) / 1024.))
                    .collect();
                let run = |scratch: &mut DevBlockScratch| -> Result<Vec<u16>> {
                    scratch.set_video_rows(rows)?;
                    scratch.kernels.attention = mode.parse()?;
                    let mut h = DeviceBuffer::upload(&data)?;
                    block.forward(&mut h, &layout, scratch, 0.75, 0.6)?;
                    let mut out = vec![0u16; data.len()];
                    h.download(&mut out)?;
                    assert!(out.iter().all(|v| v & 0x7f80 != 0x7f80));
                    Ok(out)
                };
                let expected = run(&mut baseline)?;
                let actual = run(&mut tiled)?;
                if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                    return Err(format!(
                        "{mode} reuse={reuse} prefetch={prefetch} rows={rows} differs at {at}"
                    )
                    .into());
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an idle ROCm GPU and TELA_VIDEO_DIT"]
    fn joint_video_block() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(std::env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let geometry = Geometry::new(64, 64, 5)?;
        let text = 3;
        let layout = JointLayout::new(&st, &model, &geometry, text)?;
        assert_eq!(layout.rows(), 27);
        let mut scratch = DevBlockScratch::new(layout.rows())?;
        scratch.kernels.attention = dev_block::Attention::Bf16;
        let block = VideoBlock::upload(&st, &model, 0)?;
        let data: Vec<_> = (0..layout.rows() * HIDDEN)
            .map(|i| bf(((i * 71 % 1999) as f32 - 999.) / 1024.))
            .collect();
        let mut run = |sigma_a| -> Result<Vec<u16>> {
            let mut h = DeviceBuffer::upload(&data)?;
            block.forward(&mut h, &layout, &mut scratch, 0.75, sigma_a)?;
            let mut values = vec![0u16; data.len()];
            h.download(&mut values)?;
            assert!(values.iter().all(|v| v & 0x7f80 != 0x7f80));
            Ok(values)
        };
        let first = run(0.6)?;
        assert_eq!(first, run(0.6)?, "non-deterministic joint block");
        let second = run(0.75)?;
        let mut compact = DevBlockScratch::video(layout.rows() + 64)?;
        compact.set_video_rows(layout.rows())?;
        compact.kernels.attention = dev_block::Attention::Bf16;
        let mut h = DeviceBuffer::upload(&data)?;
        block.forward(&mut h, &layout, &mut compact, 0.75, 0.6)?;
        let mut values = vec![0u16; data.len()];
        h.download(&mut values)?;
        assert_eq!(
            first, values,
            "compact video block changed the reference output"
        );
        let audio_end = text + geometry.audio_ticks * 2;
        for (kind, lo, hi) in [
            ("text", 0, text),
            ("audio", text, audio_end),
            ("video", audio_end, layout.rows()),
        ] {
            let range = lo * HIDDEN..hi * HIDDEN;
            let changed = range.clone().filter(|&i| first[i] != data[i]).count();
            let coupled = range.filter(|&i| first[i] != second[i]).count();
            eprintln!(
                "joint block 0 {kind} rows={} changed={changed} audio_sigma_sensitive={coupled}",
                hi - lo
            );
            assert!(changed > 0 && coupled > 0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod perf {
    use super::*;
    use crate::video_int4::Kernel;
    use std::{env, time::Instant};
    use tela_core::safetensors::bf16_to_f32;

    /// Compare one block at the 1 MP/5 s target. Extra rows model the
    /// sequence cost only, with no reference conditioning or media output.
    #[test]
    #[ignore = "requires an idle gfx1100 GPU and TELA_VIDEO_DIT"]
    fn five_second_profile() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let execution = crate::video_execution::VideoExecution::from_env()?;
        let upload = |kernel| {
            VideoBlock::upload_with(
                &st,
                &model,
                0,
                crate::video_execution::VideoExecution {
                    kernel,
                    ..execution
                },
            )
        };
        let block = upload(Kernel::Wmma)?;
        let pipeline_block = upload(Kernel::Pipeline)?;
        let g = Geometry::new(1312, 736, 120)?;
        let repeats = env::var("TELA_BENCH_REPEATS")
            .unwrap_or_else(|_| "3".into())
            .parse::<usize>()?;
        assert!((1..=21).contains(&repeats) && repeats % 2 == 1);
        let extra = env::var("TELA_BENCH_EXTRA_ROWS")
            .unwrap_or_else(|_| "0".into())
            .parse::<usize>()?;
        if extra > 65535 - g.target_rows() - 8 {
            return Err("too many synthetic rows".into());
        }
        let layout = JointLayout::new(&st, &model, &g, 8 + extra)?;
        let m = layout.rows();
        let base = dev_block::VideoPlan::new(m, 0)?;
        let tiled = dev_block::VideoPlan::new(m, 4096)?.reuse_packed_v();
        if base.bytes() + 4 * m * HIDDEN + (2 << 30) > crate::vram_info().0 as usize {
            return Err("insufficient free VRAM for full workspace comparison".into());
        }
        let data: Vec<_> = (0..m * HIDDEN)
            .map(|i| bf(((i * 71 % 1999) as f32 - 999.) / 1024.))
            .collect();
        let input = DeviceBuffer::upload(&data)?;
        drop(data);
        let mut h = DeviceBuffer::new(input.bytes)?;
        let mut expected = Vec::new();
        eprintln!(
            "shape only: 1312x736 120 frames padded={} target_rows={} extra={extra} rows={m} int8",
            g.frames,
            g.target_rows()
        );
        let traced = env::var_os("TELA_BLOCK_TRACE").is_some();
        for (plan, pipeline, staged) in [
            (base, false, false),
            (tiled, false, false),
            (tiled, true, false),
            (tiled, true, true),
        ] {
            let block = if pipeline { &pipeline_block } else { &block };
            let mut scratch = DevBlockScratch::with_plan(m, plan)?;
            scratch.kernels.attention = dev_block::Attention::Int8;
            scratch.staged_scales = staged;
            let mut elapsed = Vec::new();
            for rep in 0..=repeats {
                crate::device_copy(&input, &mut h, m * HIDDEN)?;
                crate::try_device_wait()?;
                let start = Instant::now();
                block.forward(&mut h, &layout, &mut scratch, 0.75, 0.6)?;
                crate::try_device_wait()?;
                if rep > 0 {
                    elapsed.push(start.elapsed().as_secs_f64() * 1000.);
                } else if traced {
                    dev_block::block_trace_reset();
                }
            }
            let mut out = vec![0u16; m * HIDDEN];
            h.download(&mut out)?;
            assert!(out.iter().all(|v| v & 0x7f80 != 0x7f80));
            if expected.is_empty() {
                expected = out;
            } else if let Some(at) = out.iter().zip(&expected).position(|(a, b)| a != b) {
                return Err(format!(
                    "tile={} pipeline={pipeline} staged={staged} differs at {at}",
                    plan.tile
                )
                .into());
            }
            elapsed.sort_by(f64::total_cmp);
            eprintln!("tile={} pipeline={pipeline} staged={staged} scratch_MiB={:.2} median_ms={:.3} runs_ms={elapsed:.3?} matches_baseline=true",plan.tile,plan.bytes() as f64/1048576.,elapsed[repeats/2]);
            if traced {
                dev_block::block_trace_dump(repeats as u64);
            }
        }
        Ok(())
    }

    /// Synchronized diagnosis only. Keep phase fences out of the Event runs.
    #[test]
    #[ignore = "requires idle gfx1100, TELA_BLOCK_TRACE=1 and TELA_VIDEO_DIT"]
    fn walking_cat_trace() -> std::result::Result<(), Box<dyn std::error::Error>> {
        if env::var("TELA_BLOCK_TRACE").as_deref() != Ok("1") {
            return Err("set TELA_BLOCK_TRACE=1 for phases".into());
        }
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let execution = crate::video_execution::VideoExecution::from_env()?;
        let block = VideoBlock::upload_with(&st, &model, 0, execution)?;
        {
            let (w, h, frames) = (1312, 736, 120);
            let g = Geometry::new(w, h, frames)?;
            let layout = JointLayout::new(&st, &model, &g, 32)?;
            let rows = layout.rows();
            let plan = dev_block::VideoPlan::new(rows, 4096)?;
            if plan.bytes() + 4 * rows * HIDDEN + (2 << 30) > crate::vram_info().0 as usize {
                return Err("insufficient idle VRAM for video trace".into());
            }
            let mut scratch = DevBlockScratch::with_plan(rows, plan)?;
            scratch.kernels.attention = dev_block::Attention::Bf16Wmma;
            scratch.video_prefetch = execution.attn_prefetch;
            let input = DeviceBuffer::upload(
                &(0..rows * HIDDEN)
                    .map(|i| bf(((i * 71 % 1999) as f32 - 999.) / 1024.))
                    .collect::<Vec<_>>(),
            )?;
            let mut buf = DeviceBuffer::new(input.bytes)?;
            for rep in 0..4 {
                crate::device_copy(&input, &mut buf, rows * HIDDEN)?;
                crate::try_device_wait()?;
                block.forward(&mut buf, &layout, &mut scratch, 0.75, 0.6)?;
                crate::try_device_wait()?;
                if rep == 0 {
                    dev_block::block_trace_reset();
                }
            }
            eprintln!(
                "TPES_VIDEO_TRACE rows={rows} tile={} attention=bf16-wmma kernel={:?} prefetch={} repeats=3",
                plan.tile, execution.kernel, execution.attn_prefetch
            );
            dev_block::block_trace_dump(3);
        }
        Ok(())
    }

    /// Pair kernels at the 35,337-row production shape. Use the same input for all
    /// kernels, alternating order and comparing the complete BF16 result.
    #[test]
    #[ignore = "requires idle gfx1100 and TELA_VIDEO_DIT, no images or text tower"]
    fn walking_cat_blocks() -> std::result::Result<(), Box<dyn std::error::Error>> {
        compare_blocks(
            [
                ("wmma", Kernel::Wmma),
                ("pipeline", Kernel::Pipeline),
                ("wide", Kernel::Wide),
            ],
            false,
        )
    }

    #[test]
    #[ignore = "requires idle gfx1100 and TELA_VIDEO_DIT"]
    fn vector_blocks() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let policy = crate::video_execution::VideoExecution::from_env()?;
        compare_blocks(
            [("wide", Kernel::Wide), ("vector", Kernel::Vector)],
            policy.attn_prefetch,
        )
    }

    #[test]
    #[ignore = "requires idle gfx1100 and TELA_VIDEO_DIT"]
    fn rank_blocks() -> std::result::Result<(), Box<dyn std::error::Error>> {
        compare_blocks(
            [("vector", Kernel::Vector), ("rank4x4", Kernel::Rank4x4)],
            true,
        )
    }

    #[test]
    #[ignore = "requires idle gfx1100 and TELA_VIDEO_DIT"]
    fn panel_blocks() -> std::result::Result<(), Box<dyn std::error::Error>> {
        compare_blocks(
            [
                ("vector", Kernel::Vector),
                ("rank4x4", Kernel::Rank4x4),
                ("panels", Kernel::Panels),
            ],
            true,
        )
    }

    #[test]
    #[ignore = "requires idle gfx1100 and TELA_VIDEO_DIT"]
    fn activation_blocks() -> std::result::Result<(), Box<dyn std::error::Error>> {
        compare_blocks(
            [
                ("panels", Kernel::Panels),
                ("panels-q", Kernel::PanelsQ),
                ("panels-qs", Kernel::PanelsQS),
            ],
            true,
        )
    }

    fn compare_blocks<const N: usize>(
        modes: [(&str, Kernel); N],
        prefetch: bool,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crate::{
            dev_block::{Attention, VideoPlan},
            events::{stats, Events},
        };
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let execution = crate::video_execution::VideoExecution::from_env()?;
        let blocks = modes
            .iter()
            .map(|&(_, kernel)| {
                VideoBlock::upload_with(
                    &st,
                    &model,
                    0,
                    crate::video_execution::VideoExecution {
                        kernel,
                        ..execution
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if env::var_os("TELA_BLOCK_TRACE").is_some() {
            return Err("unset TELA_BLOCK_TRACE for event measurements".into());
        }
        let timer = Events::<2>::new()?;
        let runs = env::var("TPES_VIDEO_RUNS")
            .unwrap_or_else(|_| "20".into())
            .parse::<usize>()?;
        if !(3..=40).contains(&runs) {
            return Err("TPES_VIDEO_RUNS must be 3..40".into());
        }
        {
            let (w, h, frames) = (1312, 736, 120);
            let g = Geometry::new(w, h, frames)?;
            let layout = JointLayout::new(&st, &model, &g, 32)?;
            let rows = layout.rows();
            let plan = VideoPlan::new(rows, 4096)?;
            if plan.bytes() + 4 * rows * HIDDEN + (2 << 30) > crate::vram_info().0 as usize {
                return Err("insufficient idle VRAM for video block".into());
            }
            let mut scratch = DevBlockScratch::with_plan(rows, plan)?;
            scratch.kernels.attention = Attention::Bf16Wmma;
            scratch.video_prefetch = prefetch;
            let data: Vec<_> = (0..rows * HIDDEN)
                .map(|i| bf(((i * 71 % 1999) as f32 - 999.) / 1024.))
                .collect();
            let input = DeviceBuffer::upload(&data)?;
            let mut hbuf = DeviceBuffer::new(input.bytes)?;
            drop(data);
            let mut expected = Vec::new();
            let mut times: [Vec<f64>; N] = std::array::from_fn(|_| Vec::new());
            for rep in 0..runs + 5 {
                for j in 0..N {
                    let i = (rep + j) % N;
                    let block = &blocks[i];
                    crate::device_copy(&input, &mut hbuf, rows * HIDDEN)?;
                    timer.mark(0)?;
                    block.forward(&mut hbuf, &layout, &mut scratch, 0.75, 0.6)?;
                    timer.mark(1)?;
                    timer.finish()?;
                    if rep >= 5 {
                        let ms = timer.ms(0, 1)?;
                        if ms <= 0. {
                            return Err("unresolved block time".into());
                        }
                        times[i].push(ms);
                    }
                    if rep == 0 || rep == runs + 4 {
                        let mut out = vec![0u16; rows * HIDDEN];
                        hbuf.download(&mut out)?;
                        if out.iter().any(|x| x & 0x7f80 == 0x7f80) {
                            return Err("nonfinite video block".into());
                        }
                        if expected.is_empty() {
                            expected = out;
                        } else if let Some(at) = out.iter().zip(&expected).position(|(a, b)| a != b)
                        {
                            return Err(format!(
                                "mode={} mismatch at {at}, rows={rows}",
                                modes[i].0
                            )
                            .into());
                        }
                    }
                }
            }
            for ((mode, _), ms) in modes.iter().zip(&times) {
                eprintln!(
                    "TPES_VIDEO_BLOCK {}",
                    serde_json::json!({"shape":[w,h,frames],"padded":g.frames,"rows":rows,"text_rows":32,"attention":"bf16-wmma","kernel":mode,"prefetch":prefetch,"warmup":5,"runs":runs,"hip_ms":stats(ms),"exact":true,"synthetic_input":true})
                );
            }
        }
        Ok(())
    }

    /// Isolate one resident DiT block using real weights and deterministic
    /// synthetic hidden rows. No VAE, prompt tower or file I/O inside timing.
    #[test]
    #[ignore = "requires an idle gfx1100 GPU and TELA_VIDEO_DIT"]
    fn video_720p_profile() -> std::result::Result<(), Box<dyn std::error::Error>> {
        crate::select_device(0)?;
        let st = MappedSafeTensors::open(env::var("TELA_VIDEO_DIT")?)?;
        let model = VideoDit::inspect(&st)?;
        let block = VideoBlock::upload(&st, &model, 0)?;
        let frames = env::var("TELA_BENCH_FRAMES").unwrap_or_else(|_| "5,22,24".into());
        let repeats = env::var("TELA_BENCH_REPEATS")
            .unwrap_or_else(|_| "3".into())
            .parse::<usize>()?;
        assert!((1..=20).contains(&repeats));
        let traced = env::var_os("TELA_BLOCK_TRACE").is_some();
        for count in frames.split(',') {
            let g = Geometry::new(1280, 736, count.trim().parse()?)?;
            let layout = JointLayout::new(&st, &model, &g, 8)?;
            let m = layout.rows();
            let execution = crate::video_execution::VideoExecution::from_env()?;
            let plan = dev_block::VideoPlan::new(m, execution.diagnostic_chunk())?;
            let bytes = plan.bytes();
            if bytes + 4 * m * HIDDEN + (2 << 30) > crate::vram_info().0 as usize {
                return Err("not enough free VRAM to profile this shape".into());
            }
            let mut scratch = DevBlockScratch::with_plan(m, plan)?;
            scratch.staged_scales = execution.staged_scales;
            let mut rng = 12345u32;
            let x: Vec<u16> = (0..m * HIDDEN)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 17;
                    rng ^= rng << 5;
                    bf(((rng >> 16) as f32 - 32768.) / 16384.)
                })
                .collect();
            let input = DeviceBuffer::upload(&x)?;
            let mut h = DeviceBuffer::new(x.len() * 2)?;
            drop(x);
            eprintln!("720p frames={count} padded={} text=8 rows={m} scratch_MiB={:.1} block_MiB={:.1} trace={traced}",g.frames,bytes as f64/1048576.,(block.weights.device_bytes()+block.adaln.bytes+block.bias.bytes+2*(2*HIDDEN+256)) as f64/1048576.);
            let mut reference = Vec::new();
            for mode in ["bf16", "bf16-wmma", "int8"] {
                scratch.kernels.attention = mode.parse()?;
                let mut elapsed = vec![];
                for rep in 0..=repeats {
                    crate::device_copy(&input, &mut h, m * HIDDEN)?;
                    crate::try_device_wait()?;
                    let start = Instant::now();
                    block.forward(&mut h, &layout, &mut scratch, 0.75, 0.6)?;
                    crate::try_device_wait()?;
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    if rep == 0 {
                        if traced {
                            dev_block::block_trace_reset();
                        }
                    } else {
                        elapsed.push(ms);
                    }
                }
                elapsed.sort_by(f64::total_cmp);
                eprintln!(
                    "rows={m} attention={mode} median_ms={:.3} runs_ms={elapsed:.3?}",
                    elapsed[repeats / 2]
                );
                if traced {
                    dev_block::block_trace_dump(repeats as u64);
                }
                let mut out = vec![0u16; m * HIDDEN];
                h.download(&mut out)?;
                assert!(out.iter().all(|v| v & 0x7f80 != 0x7f80));
                if mode == "bf16" {
                    reference = out;
                    continue;
                }
                let (mut err, mut norm) = (0f64, 0f64);
                for (&a, &b) in out.iter().zip(&reference) {
                    let target = bf16_to_f32(b) as f64;
                    err += (bf16_to_f32(a) as f64 - target).powi(2);
                    norm += target * target;
                }
                let rel = (err / norm).sqrt();
                eprintln!("single_block_output_rel_l2={rel:.6e}");
                assert!(rel < 0.03, "unexpected block error for {mode}: {rel}");
            }
        }
        Ok(())
    }
}
