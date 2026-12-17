//! Classic Ref2VA conditioning: text, target audio/video, full reference
//! guide/sheets and reference audio rows. Prompt order is Qwen sheets then
//! guide vision; engine row order follows upstream layout::regroup.
use crate::{
    model::frame_grid,
    remake::{ForcedSchedule, VISUAL_AUG},
    video::{audio_sigma, noise, Geometry, VideoStep},
    video_condition::MAX_PREFIX,
    video_encoder::Clip,
};

pub use crate::remake::{REF2VA_KNOTS, REF2VA_SCHEDULE};
const AUDIO_RATE: usize = 32000;
const AUDIO_STEP: usize = 800;
const AUDIO_CHANNELS: usize = 32;
const AUDIO_STREAMS: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct Ref2vaTiming {
    grid: Geometry,
    frames: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ref2vaAudioGeometry {
    /// Source audio frames retained after the target-duration cut at source rate.
    pub cut: usize,
    /// 32 kHz stereo frames after upstream polyphase resampling of the cut.
    pub wave_samples: usize,
    /// Reference crop latent steps (`wave_samples / 800`).
    pub reference_t: usize,
    /// Midpoint stereo sample offset inside the partial final encoder step.
    pub reference_offset: usize,
}
impl Ref2vaTiming {
    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self, String> {
        if frames < 2 {
            return Err("Ref2VA video timing needs at least 2 requested frames".into());
        }
        let grid = Geometry::new(width, height, frames)?;
        if width.min(height) < 64 || width.max(height) > 4096 || grid.target_rows() > 65023 {
            return Err("invalid Ref2VA grid or duration".into());
        }
        Ok(Self { grid, frames })
    }
    pub fn grid(self) -> Geometry {
        self.grid
    }
    pub fn frames(self) -> usize {
        self.frames
    }
    fn samples_at(self, rate: usize, frames: usize, what: &str) -> Result<usize, String> {
        if rate == 0 || rate > 1_000_000 || frames > i32::MAX as usize {
            return Err(format!("invalid Ref2VA {what} sample rate or length"));
        }
        let value = (frames as f64 / 24.0 * rate as f64).round_ties_even();
        if !value.is_finite() || value < 0.0 || value > usize::MAX as f64 {
            return Err(format!("Ref2VA {what} sample count overflow"));
        }
        Ok(value as usize)
    }
    /// Source-rate cut bound for the internal sampling frames:
    /// `nearbyint(grid.frames / 24 * rate)` (geometry.cpp compute_audio).
    pub fn source_cut_limit(self, rate: usize) -> Result<usize, String> {
        self.samples_at(rate, self.grid.frames, "cut")
    }
    /// Source-rate frames covering the requested (delivered) video frames.
    pub fn requested_source_samples(self, rate: usize) -> Result<usize, String> {
        self.samples_at(rate, self.frames, "requested")
    }
    /// Requested video duration in 32 kHz stereo frames.
    pub fn requested_samples(self) -> usize {
        ((self.frames as u64 * AUDIO_RATE as u64 + 12) / 24) as usize
    }
    /// Upstream geometry.cpp compute_audio cut bound from internal frames,
    /// expressed at 32 kHz.
    pub fn target_audio_samples(self) -> usize {
        ((self.grid.frames as u64 * AUDIO_RATE as u64 + 12) / 24) as usize
    }
    /// Source decode bound covering both crops plus filter lookahead.
    pub fn decode_samples(self) -> Result<usize, String> {
        self.target_audio_samples()
            .max(self.grid.audio_ticks * AUDIO_STEP)
            .checked_add(8)
            .ok_or_else(|| "Ref2VA audio decode bound overflow".into())
    }
    /// Upstream compute_audio for the non-remake path. `samples` is the
    /// decoded source length per channel at `rate`; `cut` clips it to the
    /// internal target duration, then `samples_32k` is the ceil-resampled
    /// 32 kHz count used for reference_crop.
    pub fn source_audio(
        self,
        samples: usize,
        rate: usize,
        channels: usize,
    ) -> Result<Ref2vaAudioGeometry, String> {
        if rate == 0 || rate > 1_000_000 || !(1..=2).contains(&channels) {
            return Err("invalid Ref2VA guide audio rate or channels".into());
        }
        let cut = samples.min(self.source_cut_limit(rate)?);
        let wave = (cut as u128 * AUDIO_RATE as u128)
            .checked_add(rate as u128 - 1)
            .ok_or("Ref2VA audio resample count overflow")?
            / rate as u128;
        let wave_samples =
            usize::try_from(wave).map_err(|_| "Ref2VA audio resample count overflow")?;
        let reference_t = wave_samples / AUDIO_STEP;
        if reference_t == 0 {
            return Err(
                "Ref2VA forced audio needs at least 800 stereo samples (25 ms) at 32 kHz from the guide soundtrack"
                    .into(),
            );
        }
        if reference_t > self.grid.audio_ticks {
            return Err("Ref2VA reference audio exceeds target audio ticks".into());
        }
        Ok(Ref2vaAudioGeometry {
            cut,
            wave_samples,
            reference_t,
            reference_offset: (wave_samples % AUDIO_STEP) / 2,
        })
    }
    /// Upstream compute_audio + reference_crop for a 32 kHz stereo PCM input.
    pub fn audio(self, pcm: &[f32]) -> Result<Ref2vaAudioGeometry, String> {
        if !pcm.len().is_multiple_of(2) || !pcm.iter().all(|v| v.is_finite()) {
            return Err("expected finite interleaved stereo Ref2VA guide PCM".into());
        }
        self.source_audio(pcm.len() / 2, AUDIO_RATE, 2)
    }
    /// Deliver the original 32 kHz PCM trimmed to min(cut, requested duration).
    pub fn delivery_pcm(self, mut pcm: Vec<f32>) -> Result<Vec<f32>, String> {
        let geometry = self.validate_pcm(&pcm)?;
        pcm.truncate(2 * geometry.cut.min(self.requested_samples()));
        Ok(pcm)
    }
    /// Reject nonfinite or silent delivered audio, matching forced-audio
    /// preflight for the other Remake routes.
    pub fn validate_pcm(self, pcm: &[f32]) -> Result<Ref2vaAudioGeometry, String> {
        let geometry = self.audio(pcm)?;
        let delivered = geometry.cut.min(self.requested_source_samples(AUDIO_RATE)?);
        if !pcm[..delivered * 2].iter().any(|&v| v != 0.) {
            return Err("silent Ref2VA guide audio".into());
        }
        Ok(geometry)
    }
}

/// Reference audio latent layout `[32, 2, steps]` (feature, stream, time)
/// transposed to packed rows `[2 * steps, 32]`.
pub fn reference_audio_rows(latent: &[f32], steps: usize) -> Result<Vec<f32>, String> {
    if steps == 0
        || latent.len() != AUDIO_CHANNELS * AUDIO_STREAMS * steps
        || !latent.iter().all(|v| v.is_finite())
    {
        return Err("invalid Ref2VA reference audio latent".into());
    }
    let mut rows = vec![0f32; AUDIO_STREAMS * steps * AUDIO_CHANNELS];
    for c in 0..AUDIO_CHANNELS {
        for s in 0..AUDIO_STREAMS {
            for k in 0..steps {
                rows[(s * steps + k) * AUDIO_CHANNELS + c] =
                    latent[(c * AUDIO_STREAMS + s) * steps + k];
            }
        }
    }
    Ok(rows)
}

#[derive(Clone, Debug)]
pub struct Ref2va {
    target: Geometry,
    text: usize,
    guide: Clip,
    sheets: Vec<Clip>,
    ref_audio_t: usize,
    rows: usize,
}
impl Ref2va {
    /// `text` is the complete Qwen multimodal prefix row count from
    /// `ref2va_prompt_rows` (picture/guide labels, vision tokens and the
    /// separately bounded instruction), limited to `MAX_PREFIX`.
    pub fn new(
        target: Geometry,
        text: usize,
        guide: Clip,
        sheets: Vec<Clip>,
        ref_audio_t: usize,
    ) -> Result<Self, String> {
        let g = Geometry::new(target.width, target.height, target.frames)?;
        if (g.frames, g.video_rows, g.audio_ticks, g.latent_frames)
            != (
                target.frames,
                target.video_rows,
                target.audio_ticks,
                target.latent_frames,
            )
            || g.width.min(g.height) < 64
            || g.width.max(g.height) > 4096
            || g.target_rows() > 65023
            || g.frames < 5
        {
            return Err("invalid Ref2VA grid or target frames".into());
        }
        if !(1..=MAX_PREFIX).contains(&text) {
            return Err(format!(
                "invalid Ref2VA text prefix, expected 1..{MAX_PREFIX}"
            ));
        }
        if guide.frames() < 5
            || (guide.frames() - 5) % 17 != 0
            || guide.frames() > g.frames
            || guide.size().0.min(guide.size().1) < 32
        {
            return Err("Ref2VA guide must be a 5+17n frame clip no longer than the target".into());
        }
        if sheets.is_empty() || sheets.len() > 9 || sheets.iter().any(|s| s.frames() != 1) {
            return Err("Ref2VA requires 1..9 single-frame reference sheets".into());
        }
        if ref_audio_t == 0 || ref_audio_t > g.audio_ticks {
            return Err("Ref2VA reference audio steps must be in 1..=audio_ticks".into());
        }
        let visual_rows = guide.rows() + sheets.iter().map(|s| s.rows()).sum::<usize>();
        let rows = text + g.target_rows() + visual_rows + 2 * ref_audio_t;
        if rows > 65535 {
            return Err(format!(
                "Ref2VA needs {rows} joint rows, limit is 65535; reduce references, guide area or duration"
            ));
        }
        Ok(Self {
            target: g,
            text,
            guide,
            sheets,
            ref_audio_t,
            rows,
        })
    }
    pub fn target(&self) -> Geometry {
        self.target
    }
    pub fn text(&self) -> usize {
        self.text
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn guide(&self) -> Clip {
        self.guide
    }
    pub fn sheets(&self) -> &[Clip] {
        &self.sheets
    }
    pub fn ref_audio_t(&self) -> usize {
        self.ref_audio_t
    }
    pub fn visual_reference_rows(&self) -> usize {
        self.guide.rows() + self.sheets.iter().map(|s| s.rows()).sum::<usize>()
    }
    pub fn audio_reference_rows(&self) -> usize {
        2 * self.ref_audio_t
    }
    pub fn guide_cursor(&self) -> f64 {
        self.text as f64 + self.sheets.len() as f64
    }
    pub fn target_cursor(&self) -> f64 {
        let guide_span = self.guide.frames() as f64 * (5. / 3.);
        self.guide_cursor() + (self.ref_audio_t as f64).max(guide_span)
    }
    pub fn positions(&self) -> Vec<[f32; 3]> {
        let origin = self.text as f64;
        let guide_cursor = self.guide_cursor();
        let target_cursor = self.target_cursor();
        let mut pos = Vec::with_capacity(self.rows);
        pos.extend((0..self.text).map(|i| [i as f32, 0., 0.]));
        pos.extend(self.target.positions(target_cursor));
        let (w, h) = self.guide.size();
        let (ys, xs) = frame_grid(h / 16, w / 16);
        for frame in 0..self.guide.latent_frames() {
            let time = (guide_cursor + crate::video::latent_start(frame) as f64 * (5. / 3.)) as f32;
            for &y in &ys {
                for &x in &xs {
                    pos.push([time, y as f32, x as f32]);
                }
            }
        }
        for (i, sheet) in self.sheets.iter().enumerate() {
            let (w, h) = sheet.size();
            let (ys, xs) = frame_grid(h / 16, w / 16);
            for &y in &ys {
                for &x in &xs {
                    pos.push([(origin + i as f64) as f32, y as f32, x as f32]);
                }
            }
        }
        let (x_low, x_high) = (xs[0], xs[xs.len() - 1]);
        for x in [x_low, x_high] {
            for k in 0..self.ref_audio_t {
                pos.push([(guide_cursor + k as f64) as f32, 0., x as f32]);
            }
        }
        debug_assert_eq!(pos.len(), self.rows);
        pos
    }
    /// Engine slots: prompt tags (1 text, 0 vision/placeholder), target
    /// audio, target video, visual references (guide then sheets), reference
    /// audio. Positions use the same order.
    pub fn layout(&self, tags: &[i32]) -> Result<(Vec<i32>, Vec<[f32; 3]>), String> {
        if tags.len() != self.text || tags.iter().any(|&t| !matches!(t, 0 | 1)) {
            return Err("Ref2VA prompt tags must be 0 or 1 with one per text row".into());
        }
        let positions = self.positions();
        let mut slots = tags.to_vec();
        slots.resize(self.text + 2 * self.target.audio_ticks, 2);
        slots.resize(self.text + self.target.target_rows(), 0);
        slots.resize(
            self.text + self.target.target_rows() + self.visual_reference_rows(),
            3,
        );
        slots.resize(self.rows, 2);
        debug_assert_eq!(slots.len(), positions.len());
        Ok((slots, positions))
    }
    /// Ordering is guide first then sheets in engine reference row order.
    pub fn condition(
        self,
        guide_latent: Vec<f32>,
        sheet_latents: Vec<Vec<f32>>,
        ref_audio_latent: &[f32],
        target_audio: Vec<f32>,
        seed: u64,
    ) -> Result<Ref2vaCondition, String> {
        if sheet_latents.len() != self.sheets.len() {
            return Err("missing or extra Ref2VA reference sheets".into());
        }
        let mut patches = Vec::with_capacity(self.visual_reference_rows() * 96);
        let mut push = |clip: Clip, values: Vec<f32>| -> Result<(), String> {
            if values.len() != clip.rows() * 96 || !values.iter().all(|v| v.is_finite()) {
                return Err("invalid Ref2VA visual reference rows".into());
            }
            let random = noise(values.len(), 2, seed);
            patches.extend(
                values
                    .into_iter()
                    .zip(random)
                    .map(|(v, n)| VISUAL_AUG * v + (1. - VISUAL_AUG) * n),
            );
            Ok(())
        };
        push(self.guide, guide_latent)?;
        for (clip, values) in self.sheets.iter().copied().zip(sheet_latents) {
            push(clip, values)?;
        }
        let audio_patches = reference_audio_rows(ref_audio_latent, self.ref_audio_t)?;
        if target_audio.len() != self.target.audio_ticks * AUDIO_CHANNELS * AUDIO_STREAMS
            || !target_audio.iter().all(|v| v.is_finite())
        {
            return Err("invalid Ref2VA forced target audio latent".into());
        }
        Ok(Ref2vaCondition {
            plan: self,
            patches,
            audio_patches,
            target_audio,
            schedule: REF2VA_SCHEDULE,
        })
    }
}

pub struct Ref2vaCondition {
    plan: Ref2va,
    patches: Vec<f32>,
    audio_patches: Vec<f32>,
    target_audio: Vec<f32>,
    schedule: ForcedSchedule,
}
pub struct Ref2vaStep {
    /// Masked [32, 2, ticks] input before BF16 packing with carry sigma_a/sigma_v.
    pub audio: Vec<f32>,
    pub sigma: VideoStep,
}
impl Ref2vaCondition {
    pub fn plan(&self) -> &Ref2va {
        &self.plan
    }
    pub fn patches(&self) -> &[f32] {
        &self.patches
    }
    pub fn audio_patches(&self) -> &[f32] {
        &self.audio_patches
    }
    pub fn target_audio(&self) -> &[f32] {
        &self.target_audio
    }
    pub fn schedule(&self) -> ForcedSchedule {
        self.schedule
    }
    pub fn steps(&self) -> impl ExactSizeIterator<Item = Ref2vaStep> + '_ {
        let [sv, sa] = self.schedule.shift;
        let audio_scale = sv / sa;
        self.schedule.knots.windows(2).map(move |pair| {
            let video = pair[0];
            let audio = audio_sigma(video, sv, sa);
            let factor = (video / audio) / audio_scale;
            Ref2vaStep {
                audio: self
                    .target_audio
                    .iter()
                    .map(|x| (x * audio_scale) * factor)
                    .collect(),
                sigma: VideoStep {
                    video,
                    audio,
                    next: pair[1],
                    audio_scale,
                },
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{remake::RemakeSampler, video::PIKA_KNOTS, video_condition::MAX_PREFIX};
    type Result<T> = std::result::Result<T, String>;

    fn plan() -> Ref2va {
        let g = Geometry::new(64, 64, 22).unwrap();
        Ref2va::new(
            g,
            5,
            Clip::new(64, 64, 22).unwrap(),
            vec![Clip::new(32, 32, 1).unwrap(), Clip::new(64, 32, 1).unwrap()],
            12,
        )
        .unwrap()
    }
    #[test]
    fn ref2va_timing_matches_cut_crop_and_delivery() -> Result<()> {
        let t = Ref2vaTiming::new(64, 64, 22)?;
        assert_eq!(t.grid().frames, 22);
        assert_eq!(t.target_audio_samples(), 29333);
        assert_eq!(t.requested_samples(), 29333);
        let long = vec![0.25f32; 40000 * 2];
        let a = t.audio(&long)?;
        assert_eq!(
            (a.cut, a.wave_samples, a.reference_t, a.reference_offset),
            (29333, 29333, 36, (29333 % 800) / 2)
        );
        assert_eq!(t.delivery_pcm(long)?.len(), 29333 * 2);
        // Upstream non-remake compute_audio cuts at the source rate, then
        // resamples the retained source samples to 32 kHz with ceil count.
        for (frames, rate) in [(5usize, 48000usize), (22, 48000), (39, 44100)] {
            let timing = Ref2vaTiming::new(64, 64, frames)?;
            assert_eq!(
                timing.source_cut_limit(rate)?,
                (timing.grid().frames as f64 / 24.0 * rate as f64).round_ties_even() as usize
            );
            assert_eq!(
                timing.target_audio_samples(),
                timing.source_cut_limit(32000)?
            );
        }
        let s48 = t.source_audio(100000, 48000, 2)?;
        assert_eq!(
            (
                s48.cut,
                s48.wave_samples,
                s48.reference_t,
                s48.reference_offset
            ),
            (44000, 29334, 36, 267)
        );
        let short48 = t.source_audio(2000, 48000, 1)?;
        assert_eq!(
            (
                short48.cut,
                short48.wave_samples,
                short48.reference_t,
                short48.reference_offset
            ),
            (2000, 1334, 1, 267)
        );
        assert!(t.source_audio(1000, 48000, 2).is_err());
        let cd = t.source_audio(12345, 44100, 2)?;
        assert_eq!(
            (cd.cut, cd.wave_samples, cd.reference_t, cd.reference_offset),
            (12345, 8958, 11, 79)
        );
        assert_eq!(t.requested_source_samples(48000)?, 44000);
        let padded_t = Ref2vaTiming::new(64, 64, 24)?;
        assert_eq!(padded_t.requested_source_samples(44100)?, 44100);
        assert_eq!(padded_t.source_cut_limit(44100)?, 71662);
        for bad in [
            (1000, 0, 2),
            (1000, 32000, 0),
            (1000, 32000, 3),
            (1000, 2_000_000, 2),
        ] {
            assert!(t.source_audio(bad.0, bad.1, bad.2).is_err());
        }
        let short = vec![0.1f32; 1000 * 2];
        assert_eq!(
            t.audio(&short)?,
            Ref2vaAudioGeometry {
                cut: 1000,
                wave_samples: 1000,
                reference_t: 1,
                reference_offset: 100
            }
        );
        assert_eq!(t.delivery_pcm(short)?.len(), 2000);
        assert!(t.audio(&vec![0.; 799 * 2]).is_err());
        assert!(t.audio(&vec![f32::NAN; 2000]).is_err());
        assert_eq!(t.validate_pcm(&vec![0.25; 2000]).unwrap().cut, 1000);
        assert!(t
            .validate_pcm(&vec![0.; 2000])
            .unwrap_err()
            .contains("silent Ref2VA guide audio"));
        assert!(t.delivery_pcm(vec![0.; 2000]).is_err());
        let padded = Ref2vaTiming::new(64, 64, 24)?;
        assert_eq!(padded.grid().frames, 39);
        assert_eq!(padded.target_audio_samples(), 52000);
        assert_eq!(padded.requested_samples(), 32000);
        assert_eq!(padded.delivery_pcm(vec![0.1; 60000 * 2])?.len(), 32000 * 2);
        assert_eq!(padded.decode_samples()?, 52008);
        Ok(())
    }
    #[test]
    fn ref2va_reference_audio_rows_transpose_exactly() -> Result<()> {
        let steps = 2;
        let latent: Vec<f32> = (0..32 * 2 * steps).map(|i| i as f32).collect();
        let rows = reference_audio_rows(&latent, steps)?;
        assert_eq!(rows.len(), 2 * steps * 32);
        for c in 0..32 {
            for s in 0..2 {
                for k in 0..steps {
                    assert_eq!(
                        rows[(s * steps + k) * 32 + c],
                        latent[(c * 2 + s) * steps + k]
                    );
                }
            }
        }
        assert!(reference_audio_rows(&latent, 0).is_err());
        let mut bad = latent;
        bad[5] = f32::NAN;
        assert!(reference_audio_rows(&bad, steps).is_err());
        Ok(())
    }
    #[test]
    fn ref2va_layout_orders_engine_rows_and_positions() -> Result<()> {
        let p = plan();
        let g = p.target();
        let tags = [1, 0, 0, 0, 1];
        let (slots, pos) = p.layout(&tags)?;
        assert!(p.layout(&[1, 0]).is_err());
        assert!(p.layout(&[1, 0, 2, 1, 1]).is_err());
        let text = 5;
        let target_start = text;
        let visual = target_start + g.target_rows();
        let audio_ref = visual + p.visual_reference_rows();
        assert_eq!(p.rows(), audio_ref + 2 * 12);
        assert_eq!(slots.len(), p.rows());
        assert_eq!(&slots[..text], &tags);
        assert!(slots[target_start..target_start + 2 * g.audio_ticks]
            .iter()
            .all(|&s| s == 2));
        assert!(slots[target_start + 2 * g.audio_ticks..visual]
            .iter()
            .all(|&s| s == 0));
        assert!(slots[visual..audio_ref].iter().all(|&s| s == 3));
        assert!(slots[audio_ref..].iter().all(|&s| s == 2));

        let guide_cursor = p.guide_cursor();
        assert_eq!(guide_cursor, 7.);
        assert_eq!(p.target_cursor(), 7. + 22. * (5. / 3.));
        let close = |a: f32, b: f64| assert!((a as f64 - b).abs() < 1e-4, "{a} != {b}");
        close(pos[target_start + 2 * g.audio_ticks][0], p.target_cursor());
        close(pos[visual][0], guide_cursor);
        close(pos[visual + 20][0], guide_cursor + 17. * 5. / 3.);
        let sheet_start = visual + p.guide().rows();
        assert_eq!(pos[sheet_start][0], 5.);
        assert_eq!(pos[sheet_start + 1][0], 6.);
        assert_eq!(pos[sheet_start + 2][0], 6.);
        let (_, gx) = frame_grid(4, 4);
        for (k, x) in [gx[0], gx[gx.len() - 1]].into_iter().enumerate() {
            for j in 0..12 {
                let row = &pos[audio_ref + k * 12 + j];
                assert_eq!(row[0] as f64, guide_cursor + j as f64);
                assert_eq!(row[1], 0.);
                assert_eq!(row[2], x as f32);
            }
        }
        Ok(())
    }
    #[test]
    fn ref2va_condition_augments_visual_only_and_forces_audio() -> Result<()> {
        let p = plan();
        let g = p.target();
        let guide = vec![1.; p.guide().rows() * 96];
        let sheets = p
            .sheets()
            .iter()
            .map(|s| vec![0.5; s.rows() * 96])
            .collect::<Vec<_>>();
        let ref_audio = vec![0.25; 32 * 2 * p.ref_audio_t()];
        let target_audio = vec![0.75; g.audio_ticks * 64];
        let guide_rows = p.guide().rows() * 96;
        let c = p.clone().condition(
            guide.clone(),
            sheets.clone(),
            &ref_audio,
            target_audio.clone(),
            9,
        )?;
        assert_eq!(c.patches().len(), p.visual_reference_rows() * 96);
        assert_eq!(c.audio_patches().len(), 2 * p.ref_audio_t() * 32);
        let aug = |v: f32, i: usize, seed: u64| {
            let n = noise(guide_rows, 2, seed)[i];
            VISUAL_AUG * v + (1. - VISUAL_AUG) * n
        };
        assert_eq!(c.patches()[0].to_bits(), aug(1., 0, 9).to_bits());
        let sheet_off = guide_rows;
        let sheet_noise = noise(p.sheets()[0].rows() * 96, 2, 9);
        assert_eq!(
            c.patches()[sheet_off].to_bits(),
            (VISUAL_AUG * 0.5 + (1. - VISUAL_AUG) * sheet_noise[0]).to_bits()
        );
        // Audio reference rows are not augmented.
        let ref_t = p.ref_audio_t();
        for s in 0..2 {
            for k in 0..ref_t {
                for ch in 0..32 {
                    assert_eq!(
                        c.audio_patches()[(s * ref_t + k) * 32 + ch],
                        ref_audio[(ch * 2 + s) * ref_t + k]
                    );
                }
            }
        }
        let steps: Vec<_> = c.steps().collect();
        assert_eq!(steps.len(), 6);
        assert_eq!(c.schedule().knots, PIKA_KNOTS);
        assert_eq!(c.schedule().sampler, RemakeSampler::Lcm);
        for (i, s) in steps.iter().enumerate() {
            assert_eq!(s.sigma.video, PIKA_KNOTS[i]);
            assert_eq!(s.sigma.next, PIKA_KNOTS[i + 1]);
            assert_eq!(s.sigma.audio_scale, 4.);
            let factor = s.sigma.video / s.sigma.audio / 4.;
            for (got, raw) in s.audio.iter().zip(&target_audio) {
                assert!((*got - raw * 4. * factor).abs() < 1e-6);
            }
        }
        assert!(p
            .clone()
            .condition(
                vec![0.; 3],
                sheets.clone(),
                &ref_audio,
                target_audio.clone(),
                1
            )
            .is_err());
        assert!(p
            .clone()
            .condition(
                guide,
                sheets.clone(),
                &ref_audio[..3],
                target_audio.clone(),
                1
            )
            .is_err());
        assert!(p
            .clone()
            .condition(
                vec![0.; guide_rows],
                vec![vec![0.; p.sheets()[0].rows() * 96]],
                &ref_audio,
                target_audio.clone(),
                1
            )
            .is_err());
        let mut bad = target_audio;
        bad[0] = f32::NAN;
        assert!(p
            .condition(vec![0.; guide_rows], sheets, &ref_audio, bad, 1)
            .is_err());
        Ok(())
    }
    #[test]
    fn ref2va_rejects_invalid_shapes_before_encoding() {
        let g = Geometry::new(64, 64, 22).unwrap();
        let guide = Clip::new(64, 64, 22).unwrap();
        let sheet = Clip::new(32, 32, 1).unwrap();
        assert!(Ref2va::new(g, 4, Clip::new(64, 64, 21).unwrap(), vec![sheet], 12).is_err());
        assert!(Ref2va::new(g, 4, guide, vec![], 12).is_err());
        assert!(Ref2va::new(g, 4, guide, vec![sheet; 10], 12).is_err());
        assert!(Ref2va::new(g, 4, guide, vec![sheet], 0).is_err());
        assert!(Ref2va::new(g, 0, guide, vec![sheet], 12).is_err());
        assert!(Ref2va::new(g, 1537, guide, vec![sheet], 12).is_err());
        let big = Geometry::new(4096, 4096, 5).unwrap();
        assert!(Ref2va::new(
            big,
            4,
            Clip::new(4096, 4096, 5).unwrap(),
            vec![Clip::new(4096, 4096, 1).unwrap()],
            1
        )
        .is_err());
    }
    #[test]
    fn ref2va_accepts_total_prefix_up_to_max_prefix() {
        let g = Geometry::new(64, 64, 22).unwrap();
        let guide = Clip::new(64, 64, 22).unwrap();
        let sheet = Clip::new(32, 32, 1).unwrap();
        let fixed = g.target_rows() + guide.rows() + sheet.rows() + 2 * 12;
        assert_eq!(fixed, 155);
        for text in [1, 512, 513, MAX_PREFIX] {
            let plan = Ref2va::new(g, text, guide, vec![sheet], 12).unwrap();
            assert_eq!(plan.text(), text);
            assert_eq!(plan.rows(), text + fixed);
        }
        for text in [0, MAX_PREFIX + 1, MAX_PREFIX + 2] {
            assert!(
                Ref2va::new(g, text, guide, vec![sheet], 12).is_err(),
                "{text}"
            );
        }
    }
    #[test]
    fn ref2va_joint_row_limit_accepts_65535_and_rejects_overflow() {
        let g = Geometry::new(4096, 4096, 5).unwrap();
        let guide = Clip::new(4064, 4064, 5).unwrap();
        let sheet = Clip::new(32, 32, 1).unwrap();
        let base = g.target_rows() + guide.rows() + sheet.rows() + 2;
        assert_eq!(base, 65045);
        let text = 65535 - base;
        assert!((1..=MAX_PREFIX).contains(&text));
        let plan = Ref2va::new(g, text, guide, vec![sheet], 1).unwrap();
        assert_eq!(plan.rows(), 65535);
        let error = Ref2va::new(g, text + 1, guide, vec![sheet], 1).unwrap_err();
        assert_eq!(
            error,
            "Ref2VA needs 65536 joint rows, limit is 65535; reduce references, guide area or duration"
        );
    }
}
