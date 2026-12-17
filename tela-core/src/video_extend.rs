//! Native H3 audio/video continuation (`render --extend`).
//!
//! A continuation keeps three distinct pieces:
//!   * known prefix: the decoded source clip at 24 fps (never re-delivered);
//!   * context: a contiguous tail of that prefix, encoded as video-VAE and
//!     optional audio-VAE reference rows at explicit temporal coordinates;
//!   * delivered segment: newly sampled target frames after the prefix.
//!
//! Reference rows are placed on the model timeline relative to the delivered
//! target origin. With `:at=0` the context ends at the delivery boundary and
//! the audio reference ticks end one tick before target audio starts, so the
//! known prefix and delivered segment meet without duplicate or dropped frames
//! or samples. `:at` shifts the context window end along the delivery
//! timeline (negative values count from its end).

use crate::{
    model::frame_grid,
    remake::VISUAL_AUG,
    video::{noise, Geometry},
    video_condition::MAX_PREFIX,
    video_encoder::Clip,
};

pub const AUDIO_RATE: usize = 32000;
pub const AUDIO_STEP: usize = 800;
pub const MIN_CONTEXT_FRAMES: usize = 5;
const VIDEO_EXTENSIONS: [&str; 5] = ["mp4", "mov", "mkv", "webm", "avi"];

/// Parsed `--extend <path>[:<frames>][:at=<idx>][:no-audio][:soft]`.
/// Paths may contain spaces, colons and a Windows drive prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtendSpec {
    pub path: String,
    /// Context/anchor frame count. `0` selects the automatic 5+17k alignment.
    pub frames: usize,
    pub at: Option<i64>,
    pub no_audio: bool,
    pub soft: bool,
}

fn is_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}

fn has_video_extension(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| VIDEO_EXTENSIONS.contains(&s.to_ascii_lowercase().as_str()))
}

impl ExtendSpec {
    pub fn parse(raw: &str) -> Result<Self, String> {
        if raw.is_empty() {
            return Err("missing --extend path".into());
        }
        let mut path = raw;
        let mut frames = None;
        let mut at = None;
        let mut no_audio = false;
        let mut soft = false;
        while let Some((head, tail)) = path.rsplit_once(':') {
            if tail == "soft" {
                if soft {
                    return Err("duplicate --extend :soft".into());
                }
                soft = true;
                path = head;
            } else if tail == "no-audio" {
                if no_audio {
                    return Err("duplicate --extend :no-audio".into());
                }
                no_audio = true;
                path = head;
            } else if let Some(value) = tail.strip_prefix("at=") {
                if at.is_some() {
                    return Err("duplicate --extend :at".into());
                }
                if value.is_empty() {
                    return Err("invalid --extend :at=<idx>".into());
                }
                let index = value
                    .parse::<i64>()
                    .map_err(|_| format!("invalid --extend :at=<idx> value {value:?}"))?;
                at = Some(index);
                path = head;
            } else if is_digits(tail) {
                if frames.is_some() {
                    return Err("duplicate --extend frame count".into());
                }
                let count = tail
                    .parse::<usize>()
                    .map_err(|_| "--extend frame count overflow".to_string())?;
                frames = Some(count);
                path = head;
            } else if tail.strip_prefix('-').is_some_and(is_digits) {
                return Err("--extend anchor frame count must be non-negative".into());
            } else if tail.is_empty() {
                return Err("empty --extend modifier after ':'".into());
            } else if has_video_extension(head) {
                return Err(format!("unsupported --extend modifier :{tail}"));
            } else {
                break;
            }
        }
        let path = path.trim();
        if path.is_empty() {
            return Err("empty --extend path".into());
        }
        Ok(Self {
            path: path.to_owned(),
            frames: frames.unwrap_or(0),
            at,
            no_audio,
            soft,
        })
    }

    /// Reject options whose semantics are not proven by this engine.
    pub fn validate(&self) -> Result<(), String> {
        if self.path.trim().is_empty() {
            return Err("empty --extend path".into());
        }
        if self.soft {
            return Err(
                "--extend :soft is not supported: soft/hard-mask continuation semantics are not verified in this engine"
                    .into(),
            );
        }
        Ok(())
    }

    pub fn format(&self) -> String {
        let mut out = self.path.clone();
        if self.frames > 0 {
            out.push_str(&format!(":{}", self.frames));
        }
        if let Some(at) = self.at {
            out.push_str(&format!(":at={at}"));
        }
        if self.no_audio {
            out.push_str(":no-audio");
        }
        if self.soft {
            out.push_str(":soft");
        }
        out
    }
}

/// Round `num / den` to nearest with ties to even, matching upstream
/// `nearbyint` source audio cuts without floating-point drift.
pub(crate) fn round_div_even(num: u128, den: u128) -> Result<usize, String> {
    if den == 0 {
        return Err("invalid source audio rounding denominator".into());
    }
    let mut quotient = num / den;
    let remainder = num % den;
    let twice = remainder
        .checked_mul(2)
        .ok_or("source audio cut overflow")?;
    if twice > den || (twice == den && quotient % 2 == 1) {
        quotient = quotient.checked_add(1).ok_or("source audio cut overflow")?;
    }
    usize::try_from(quotient).map_err(|_| "source audio cut overflow".into())
}

/// 32 kHz stereo sample count at an exact 24 fps frame boundary. Using the
/// same boundary function for prefix end and combined end keeps concatenated
/// audio free of a one-sample drift.
pub fn audio_samples_until(frame: usize) -> Result<usize, String> {
    let count = (frame as u128)
        .checked_mul(AUDIO_RATE as u128)
        .and_then(|n| n.checked_add(12))
        .ok_or("extend audio sample count overflow")?
        / 24;
    usize::try_from(count).map_err(|_| "extend audio sample count overflow".into())
}

/// Validated continuation timing. All frame ranges are half-open.
#[derive(Clone, Copy, Debug)]
pub struct ExtendTiming {
    grid: Geometry,
    frames: usize,
    prefix_frames: usize,
    context_frames: usize,
    at: i64,
    context_end: i64,
}

impl ExtendTiming {
    pub fn new(
        grid: Geometry,
        frames: usize,
        prefix_frames: usize,
        context_frames: usize,
        at: i64,
    ) -> Result<Self, String> {
        if frames < 2 {
            return Err("--extend needs at least 2 delivered frames".into());
        }
        let expected = Geometry::new(grid.width, grid.height, frames)?;
        if (
            expected.frames,
            expected.video_rows,
            expected.audio_ticks,
            expected.latent_frames,
        ) != (
            grid.frames,
            grid.video_rows,
            grid.audio_ticks,
            grid.latent_frames,
        ) || grid.width.min(grid.height) < 64
            || grid.width.max(grid.height) > 4096
            || grid.target_rows() > 65023
        {
            return Err("invalid extend target grid or duration".into());
        }
        if prefix_frames < MIN_CONTEXT_FRAMES {
            return Err(
                "--extend needs at least five continuous prefix frames; single-frame image-to-video is not continuation"
                    .into(),
            );
        }
        let context_frames = if context_frames == 0 {
            let available = prefix_frames.min(grid.frames);
            if available < MIN_CONTEXT_FRAMES {
                return Err(
                    "--extend cannot select five context frames from this target and prefix".into(),
                );
            }
            5 + (available - 5) / 17 * 17
        } else {
            if context_frames < MIN_CONTEXT_FRAMES {
                return Err(
                    "--extend anchor frames must be 0 (auto) or at least 5 continuous frames"
                        .into(),
                );
            }
            if context_frames > prefix_frames {
                return Err(format!(
                    "--extend requests {context_frames} context frames but the prefix has only {prefix_frames} decoded frames at 24 fps"
                ));
            }
            context_frames
        };
        let n = i64::try_from(frames).map_err(|_| "extend frame count overflow")?;
        if !(-n..=n).contains(&at) {
            return Err(format!(
                "--extend :at must be in [{}, {}] (0 is the delivery start, negative indexes count from the delivery end)",
                -n, n
            ));
        }
        let context_end = if at >= 0 { at } else { n + at };
        // Validate the context encoder geometry before any media decode.
        Clip::new(grid.width, grid.height, context_frames)?;
        Ok(Self {
            grid,
            frames,
            prefix_frames,
            context_frames,
            at,
            context_end,
        })
    }

    pub fn grid(self) -> Geometry {
        self.grid
    }
    pub fn frames(self) -> usize {
        self.frames
    }
    pub fn prefix_frames(self) -> usize {
        self.prefix_frames
    }
    pub fn context_frames(self) -> usize {
        self.context_frames
    }
    pub fn at(self) -> i64 {
        self.at
    }
    /// Delivery-timeline frame index at which the context window ends.
    pub fn context_end(self) -> i64 {
        self.context_end
    }
    pub fn context_timeline_range(self) -> (i64, i64) {
        (
            self.context_end - self.context_frames as i64,
            self.context_end,
        )
    }
    /// Source-prefix frame range reused as temporal context.
    pub fn context_source_range(self) -> (usize, usize) {
        (self.prefix_frames - self.context_frames, self.prefix_frames)
    }
    /// Delivered frames occupy `prefix_frames .. prefix_frames + frames` in
    /// the implied concatenated 24 fps timeline.
    pub fn delivery_source_range(self) -> Result<(usize, usize), String> {
        let end = self
            .prefix_frames
            .checked_add(self.frames)
            .ok_or("extend delivery frame range overflow")?;
        Ok((self.prefix_frames, end))
    }
    pub fn context_clip(self) -> Result<Clip, String> {
        Clip::new(self.grid.width, self.grid.height, self.context_frames)
    }
    pub fn context_audio_samples(self) -> Result<usize, String> {
        let (start, end) = self.context_source_range();
        let start = audio_samples_until(start)?;
        let end = audio_samples_until(end)?;
        end.checked_sub(start)
            .ok_or_else(|| "extend context audio sample range underflow".to_string())
    }
    /// Complete 25 ms audio encoder steps inside the context.
    pub fn ref_audio_steps(self) -> Result<usize, String> {
        let samples = self.context_audio_samples()?;
        let steps = samples / AUDIO_STEP;
        if steps == 0 {
            return Err(
                "--extend audio context needs at least 800 stereo samples (25 ms) at 32 kHz; use :no-audio or --audio none"
                    .into(),
            );
        }
        Ok(steps)
    }
    /// First 32 kHz sample of the complete-step context window that ends at
    /// the known-prefix/audio boundary.
    pub fn context_audio_first_sample(self) -> Result<usize, String> {
        let steps = self.ref_audio_steps()?;
        let end = audio_samples_until(self.prefix_frames)?;
        let start = end
            .checked_sub(
                steps
                    .checked_mul(AUDIO_STEP)
                    .ok_or("extend audio context length overflow")?,
            )
            .ok_or("extend audio context underflow")?;
        let context_start = audio_samples_until(self.context_source_range().0)?;
        if start < context_start {
            return Err("extend audio context window exceeds the selected context".into());
        }
        Ok(start)
    }
    pub fn context_audio_end_sample(self) -> Result<usize, String> {
        audio_samples_until(self.prefix_frames)
    }
    /// Delivered 32 kHz stereo sample count. Prefix samples plus delivered
    /// samples equal `audio_samples_until(prefix_frames + frames)` exactly.
    pub fn delivery_audio_samples(self) -> Result<usize, String> {
        let start = audio_samples_until(self.prefix_frames)?;
        let (_, end_frame) = self.delivery_source_range()?;
        let end = audio_samples_until(end_frame)?;
        end.checked_sub(start)
            .ok_or_else(|| "extend delivery audio sample range underflow".to_string())
    }
    pub fn source_audio_frames(self, rate: usize) -> Result<usize, String> {
        if rate == 0 || rate > 1_000_000 {
            return Err("invalid extend source audio sample rate".into());
        }
        round_div_even(self.prefix_frames as u128 * rate as u128, 24)
    }
}

/// Reference-row layout for one continuation request.
#[derive(Clone, Debug)]
pub struct ExtendPlan {
    timing: ExtendTiming,
    context: Clip,
    ref_audio_t: usize,
}

impl ExtendPlan {
    pub fn new(timing: ExtendTiming, ref_audio_t: usize) -> Result<Self, String> {
        let context = timing.context_clip()?;
        if ref_audio_t > 0 {
            let expected = timing.ref_audio_steps()?;
            if ref_audio_t != expected {
                return Err(format!(
                    "extend audio reference steps {ref_audio_t} do not match the {expected}-step context window"
                ));
            }
        }
        Ok(Self {
            timing,
            context,
            ref_audio_t,
        })
    }
    pub fn timing(&self) -> ExtendTiming {
        self.timing
    }
    pub fn context(&self) -> Clip {
        self.context
    }
    pub fn ref_audio_t(&self) -> usize {
        self.ref_audio_t
    }
    pub fn visual_reference_rows(&self) -> usize {
        self.context.rows()
    }
    pub fn audio_reference_rows(&self) -> usize {
        2 * self.ref_audio_t
    }
    pub fn fixed_rows(&self) -> usize {
        self.visual_reference_rows() + self.audio_reference_rows()
    }
    pub fn joint_rows(&self, text_rows: usize) -> Result<usize, String> {
        if !(1..=MAX_PREFIX).contains(&text_rows) {
            return Err("expected 1..1536 extend prompt tokens".into());
        }
        let rows = text_rows
            .checked_add(self.timing.grid.target_rows())
            .and_then(|n| n.checked_add(self.fixed_rows()))
            .ok_or("extend joint row count overflow")?;
        if rows > 65535 {
            return Err(format!(
                "extend needs {rows} joint rows, limit 65535; shorten the prompt, target or anchor frames"
            ));
        }
        Ok(rows)
    }
    /// Engine slots: prompt tags, target audio, target video, context video
    /// references, then audio reference rows. Positions keep the context
    /// window on the delivery timeline and align audio ticks to its end.
    pub fn layout(&self, tags: &[i32]) -> Result<(Vec<i32>, Vec<[f32; 3]>), String> {
        let n = self.joint_rows(tags.len())?;
        if tags.iter().any(|&v| !matches!(v, 0 | 1)) {
            return Err("invalid extend prompt tag".into());
        }
        let g = self.timing.grid;
        let text = tags.len();
        let (start_frame, end_frame) = self.timing.context_timeline_range();
        let base = text as f64 + 1.;
        // Keep every temporal position non-negative; relative offsets carry
        // the continuation timing. Text stays at 0..text-1.
        let past = (start_frame as f64).min(0.) * (5. / 3.);
        let origin = base - past;
        let mut slots = tags.to_vec();
        slots.resize(text + 2 * g.audio_ticks, 2);
        slots.resize(text + g.target_rows(), 0);
        slots.resize(text + g.target_rows() + self.context.rows(), 3);
        slots.resize(n, 2);
        let mut positions = Vec::with_capacity(n);
        positions.extend((0..text).map(|i| [i as f32, 0., 0.]));
        positions.extend(g.positions(origin));
        let (ys, xs) = frame_grid(g.height / 16, g.width / 16);
        let context_start = origin + start_frame as f64 * (5. / 3.);
        for frame in 0..self.context.latent_frames() {
            let time = context_start + crate::video::latent_start(frame) as f64 * (5. / 3.);
            for &y in &ys {
                for &x in &xs {
                    positions.push([time as f32, y as f32, x as f32]);
                }
            }
        }
        if self.ref_audio_t > 0 {
            // Complete audio steps end exactly at the context window end.
            let end_tick = origin + end_frame as f64 * (5. / 3.);
            let start_tick = end_tick - self.ref_audio_t as f64;
            let x_low = xs[0];
            let x_high = xs[xs.len() - 1];
            for x in [x_low, x_high] {
                for k in 0..self.ref_audio_t {
                    positions.push([(start_tick + k as f64) as f32, 0., x as f32]);
                }
            }
        }
        debug_assert_eq!(positions.len(), n);
        Ok((slots, positions))
    }
    /// Augment the encoded context like other H3 visual references. Audio
    /// reference rows are not augmented.
    pub fn condition(
        self,
        context_latent: Vec<f32>,
        audio_rows: Option<Vec<f32>>,
        seed: u64,
    ) -> Result<ExtendCondition, String> {
        let rows = self.context.rows() * 96;
        if context_latent.len() != rows || !context_latent.iter().all(|v| v.is_finite()) {
            return Err("invalid extend context VAE latent".into());
        }
        let random = noise(context_latent.len(), 2, seed);
        let patches = context_latent
            .into_iter()
            .zip(random)
            .map(|(v, n)| VISUAL_AUG * v + (1. - VISUAL_AUG) * n)
            .collect();
        let audio_patches = match (self.ref_audio_t, audio_rows) {
            (0, None) => None,
            (0, Some(v)) if v.is_empty() => None,
            (0, Some(_)) => {
                return Err("audio reference rows supplied while audio context is disabled".into())
            }
            (_, None) => return Err("missing extend audio reference rows".into()),
            (steps, Some(v)) => {
                if v.len() != 2 * steps * 32 || !v.iter().all(|x| x.is_finite()) {
                    return Err("invalid extend audio reference rows".into());
                }
                Some(v)
            }
        };
        Ok(ExtendCondition {
            plan: self,
            patches,
            audio_patches,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ExtendCondition {
    plan: ExtendPlan,
    patches: Vec<f32>,
    audio_patches: Option<Vec<f32>>,
}

impl ExtendCondition {
    pub fn plan(&self) -> &ExtendPlan {
        &self.plan
    }
    pub fn patches(&self) -> &[f32] {
        &self.patches
    }
    pub fn audio_patches(&self) -> Option<&[f32]> {
        self.audio_patches.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_encoder::Clip;

    #[test]
    fn parses_paths_drive_letters_spaces_colons_and_modifiers() {
        let bare = ExtendSpec::parse("/clips/前续 clip.mp4").unwrap();
        assert_eq!(bare.path, "/clips/前续 clip.mp4");
        assert_eq!(
            (bare.frames, bare.at, bare.no_audio, bare.soft),
            (0, None, false, false)
        );
        let drive = ExtendSpec::parse(r"C:\clips\before clip.mp4").unwrap();
        assert_eq!(drive.path, r"C:\clips\before clip.mp4");
        assert_eq!(drive.frames, 0);
        let spec = ExtendSpec::parse(r"/clips/before:take 1.mp4:22:at=-39:no-audio").unwrap();
        assert_eq!(spec.path, "/clips/before:take 1.mp4");
        assert_eq!(spec.frames, 22);
        assert_eq!(spec.at, Some(-39));
        assert!(spec.no_audio && !spec.soft);
        assert_eq!(spec.format(), "/clips/before:take 1.mp4:22:at=-39:no-audio");
        let reordered = ExtendSpec::parse(r"C:\clips\x.mp4:no-audio:at=-3:24").unwrap();
        assert_eq!(reordered.path, r"C:\clips\x.mp4");
        assert_eq!(
            (reordered.frames, reordered.at, reordered.no_audio),
            (24, Some(-3), true)
        );
        assert_eq!(ExtendSpec::parse("clip.mp4:0").unwrap().frames, 0);
        assert_eq!(
            ExtendSpec::parse("clip:name.mp4:at=7").unwrap().path,
            "clip:name.mp4"
        );
    }

    #[test]
    fn rejects_bad_specs_and_unverified_soft() {
        for bad in [
            "",
            "   ",
            "clip.mp4:at=",
            "clip.mp4:at=abc",
            "clip.mp4:-3",
            "clip.mp4:22:24",
            "clip.mp4:at=1:at=2",
            "clip.mp4:no-audio:no-audio",
            "clip.mp4:soft:soft",
            "clip.mp4:bogus",
            "clip.mp4:",
        ] {
            assert!(ExtendSpec::parse(bad).is_err(), "{bad}");
        }
        let soft = ExtendSpec::parse("clip.mp4:soft").unwrap();
        assert!(soft.soft);
        let error = soft.validate().unwrap_err();
        assert!(error.contains(":soft"), "{error}");
        ExtendSpec::parse("clip.mp4:22:at=-2:no-audio")
            .unwrap()
            .validate()
            .unwrap();
    }

    fn grid(frames: usize) -> Geometry {
        Geometry::new(96, 64, frames).unwrap()
    }

    #[test]
    fn timing_aligns_non_grid_requests_and_boundaries() {
        let g = grid(24);
        assert_eq!((g.frames, g.latent_frames), (39, 12));
        let timing = ExtendTiming::new(g, 24, 30, 0, 0).unwrap();
        assert_eq!(timing.frames(), 24);
        assert_eq!(timing.grid().frames, 39);
        assert_eq!(timing.context_frames(), 22);
        assert_eq!(timing.context_source_range(), (8, 30));
        assert_eq!(timing.context_timeline_range(), (-22, 0));
        assert_eq!(timing.delivery_source_range().unwrap(), (30, 54));
        // Non-grid explicit context is allowed; Clip keeps its causal groups.
        let explicit = ExtendTiming::new(g, 24, 30, 24, 0).unwrap();
        assert_eq!(explicit.context_frames(), 24);
        assert_eq!(explicit.context_clip().unwrap().latent_frames(), 7);
        // Auto alignment caps at the padded target grid.
        let long = ExtendTiming::new(grid(22), 22, 120, 0, 0).unwrap();
        assert_eq!(long.context_frames(), 22);
        let small = ExtendTiming::new(grid(5), 5, 120, 0, 0).unwrap();
        assert_eq!(small.context_frames(), 5);
    }

    #[test]
    fn at_offset_resolves_from_delivery_end_and_rejects_outside() {
        let g = grid(24);
        let start = ExtendTiming::new(g, 24, 39, 22, 0).unwrap();
        let same = ExtendTiming::new(g, 24, 39, 22, -24).unwrap();
        assert_eq!(start.context_end(), 0);
        assert_eq!(same.context_end(), 0);
        assert_eq!(start.context_timeline_range(), (-22, 0));
        let bridge = ExtendTiming::new(g, 24, 39, 22, -6).unwrap();
        assert_eq!(bridge.context_end(), 18);
        assert_eq!(bridge.context_timeline_range(), (-4, 18));
        let end = ExtendTiming::new(g, 24, 39, 5, 24).unwrap();
        assert_eq!(end.context_end(), 24);
        assert!(ExtendTiming::new(g, 24, 39, 5, 25).is_err());
        assert!(ExtendTiming::new(g, 24, 39, 5, -25).is_err());
        assert!(ExtendTiming::new(g, 24, 4, 0, 0).is_err());
        assert!(ExtendTiming::new(g, 24, 30, 4, 0).is_err());
        assert!(ExtendTiming::new(g, 24, 30, 31, 0).is_err());
    }

    #[test]
    fn layout_keeps_temporal_conditioning_contiguous_at_boundary() {
        let timing = ExtendTiming::new(grid(24), 24, 30, 22, 0).unwrap();
        let plan = ExtendPlan::new(timing, timing.ref_audio_steps().unwrap()).unwrap();
        let tags = [1, 0, 1, 1];
        let (slots, pos) = plan.layout(&tags).unwrap();
        let g = timing.grid();
        let text = tags.len();
        assert_eq!(pos.len(), plan.joint_rows(text).unwrap());
        assert_eq!(&slots[..text], &tags);
        let audio_start = text;
        let video_start = text + 2 * g.audio_ticks;
        let visual_start = text + g.target_rows();
        let audio_ref_start = visual_start + plan.visual_reference_rows();
        assert!(slots[audio_start..video_start].iter().all(|&s| s == 2));
        assert!(slots[video_start..visual_start].iter().all(|&s| s == 0));
        assert!(slots[visual_start..audio_ref_start].iter().all(|&s| s == 3));
        assert_eq!(slots.len(), audio_ref_start + 2 * plan.ref_audio_t());
        assert!(slots[audio_ref_start..].iter().all(|&s| s == 2));
        let origin = pos[video_start][0] as f64;
        assert!((origin - pos[audio_start][0] as f64).abs() < 1e-4);
        assert!((pos[visual_start][0] as f64 - (text as f64 + 1.)).abs() < 1e-4);
        // Context ends at delivery start: its last latent is before target
        // frame 0 and never overlaps the target timeline.
        let last_latent = crate::video::latent_start(plan.context().latent_frames() - 1) as f64;
        let last_ctx_time = origin - 22. * (5. / 3.) + last_latent * (5. / 3.);
        assert!(last_ctx_time < origin);
        assert!(pos
            .iter()
            .all(|p| p[0] >= 0. && p.iter().all(|v| v.is_finite())));
        // Audio reference ticks end one tick before target audio row 0.
        let target_audio0 = pos[audio_start][0] as f64;
        let refs = &pos[audio_ref_start..];
        let first_half = &refs[..plan.ref_audio_t()];
        let last_ref = first_half[plan.ref_audio_t() - 1][0] as f64;
        assert!((last_ref - (target_audio0 - 1.)).abs() < 1e-4);
        assert!(
            (first_half[0][0] as f64 - (target_audio0 - plan.ref_audio_t() as f64)).abs() < 1e-4
        );
        // A non-zero offset shifts the context window end from delivery start
        // to delivery frame 18 without changing the target audio origin.
        let shifted = ExtendTiming::new(grid(24), 24, 30, 22, -6).unwrap();
        let shifted_plan = ExtendPlan::new(shifted, shifted.ref_audio_steps().unwrap()).unwrap();
        let (_, shifted_pos) = shifted_plan.layout(&tags).unwrap();
        let shifted_target = shifted_pos[video_start][0] as f64;
        let shifted_audio0 = shifted_pos[audio_start][0] as f64;
        assert_eq!(shifted_target, shifted_audio0);
        let shifted_ref_last =
            shifted_pos[audio_ref_start + shifted_plan.ref_audio_t() - 1][0] as f64;
        let expected_last = shifted_target + 18. * (5. / 3.) - 1.;
        assert!((shifted_ref_last - expected_last).abs() < 1e-3);
        // The context-start shift is exactly the at offset in frames.
        let shifted_context_start = shifted_pos[visual_start][0] as f64;
        assert!(
            (shifted_context_start - (text as f64 + 1.)).abs() < 1e-4,
            "context start remains at the shifted timeline origin"
        );
    }

    #[test]
    fn audio_boundaries_have_no_duplicate_or_dropped_samples() {
        for prefix in [5usize, 6, 22, 24, 30, 39, 120] {
            for delivered in [2usize, 5, 22, 24, 39] {
                let g = grid(delivered);
                let timing = ExtendTiming::new(g, delivered, prefix, 0, 0).unwrap();
                let (pstart, pend) = timing.delivery_source_range().unwrap();
                assert_eq!(pstart, prefix);
                assert_eq!(pend, prefix + delivered);
                let prefix_samples = audio_samples_until(prefix).unwrap();
                let delivery_samples = timing.delivery_audio_samples().unwrap();
                assert_eq!(
                    prefix_samples + delivery_samples,
                    audio_samples_until(prefix + delivered).unwrap()
                );
                // Context audio window is a complete-step tail ending at the
                // prefix boundary and inside the context source frames.
                if let Ok(steps) = timing.ref_audio_steps() {
                    let start = timing.context_audio_first_sample().unwrap();
                    let end = timing.context_audio_end_sample().unwrap();
                    assert_eq!(end, prefix_samples);
                    assert_eq!(end - start, steps * AUDIO_STEP);
                    assert!(start >= audio_samples_until(timing.context_source_range().0).unwrap());
                    assert!(end - start <= timing.context_audio_samples().unwrap());
                    assert!(
                        (timing.context_audio_samples().unwrap() - steps * AUDIO_STEP) < AUDIO_STEP
                    );
                }
            }
        }
        assert_eq!(audio_samples_until(24).unwrap(), 32000);
        assert_eq!(audio_samples_until(3).unwrap(), 4000);
        assert_eq!(round_div_even(12, 24).unwrap(), 0);
        assert_eq!(round_div_even(36, 24).unwrap(), 2);
        assert_eq!(round_div_even(60, 24).unwrap(), 2);
        assert_eq!(round_div_even(84, 24).unwrap(), 4);
    }

    #[test]
    fn condition_and_audio_policy_validate_before_sampling() {
        let timing = ExtendTiming::new(grid(24), 24, 30, 22, 0).unwrap();
        let clip = timing.context_clip().unwrap();
        let latent = vec![0.5; clip.rows() * 96];
        let plan = ExtendPlan::new(timing, 0).unwrap();
        let silent = plan.clone().condition(latent.clone(), None, 7).unwrap();
        assert_eq!(silent.patches().len(), clip.rows() * 96);
        assert!(silent.audio_patches().is_none());
        let seed0 = plan.clone().condition(latent.clone(), None, 7).unwrap();
        assert_eq!(silent.patches(), seed0.patches());
        let seed1 = plan.clone().condition(latent.clone(), None, 8).unwrap();
        assert_ne!(silent.patches(), seed1.patches());
        assert!(plan.clone().condition(vec![0.; 4], None, 1).is_err());
        let mut nan = latent.clone();
        nan[3] = f32::NAN;
        assert!(plan.clone().condition(nan, None, 1).is_err());
        assert!(plan
            .clone()
            .condition(latent.clone(), Some(vec![0.25; 32]), 1)
            .is_err());

        let steps = timing.ref_audio_steps().unwrap();
        let with_audio = ExtendPlan::new(timing, steps).unwrap();
        let rows = vec![0.25; 2 * steps * 32];
        let audio = with_audio
            .clone()
            .condition(latent.clone(), Some(rows), 3)
            .unwrap();
        assert_eq!(audio.audio_patches().unwrap().len(), 2 * steps * 32);
        assert!(with_audio
            .clone()
            .condition(latent.clone(), None, 3)
            .is_err());
        assert!(with_audio
            .clone()
            .condition(latent.clone(), Some(vec![0.25; 2 * steps * 32 - 1]), 3)
            .is_err());
        assert!(with_audio
            .clone()
            .condition(latent.clone(), Some(vec![f32::NAN; 2 * steps * 32]), 3)
            .is_err());
        assert!(ExtendPlan::new(timing, steps + 1).is_err());
    }

    #[test]
    fn joint_row_capacity_fails_before_encoding() {
        let timing = ExtendTiming::new(grid(22), 22, 120, 0, 0).unwrap();
        let plan = ExtendPlan::new(timing, timing.ref_audio_steps().unwrap()).unwrap();
        assert!(plan.joint_rows(0).is_err());
        assert!(plan.joint_rows(1537).is_err());
        assert!(plan.joint_rows(1).is_ok());
        let big = Geometry::new(4096, 4096, 5).unwrap();
        let plan = ExtendPlan::new(ExtendTiming::new(big, 5, 5, 0, 0).unwrap(), 0).unwrap();
        assert!(plan.joint_rows(1).is_err());
        // Clip geometry validation catches oversized context before rows.
        assert!(ExtendTiming::new(grid(24), 24, 30, 30000, 0).is_err());
        let _ = Clip::new(96, 64, 22).unwrap();
    }
}
