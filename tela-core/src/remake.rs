//! Dense Remake reference layout. Engine order is text, target audio,
//! target video, guide, sheets. Chronological RoPE order differs.
use crate::{
    video::{noise, Geometry},
    video_encoder::Clip,
};

pub const VISUAL_AUG: f32 = 0.999;

/// Explicit routes layered on the shared H3 joint engine. The CLI default
/// remains Viggle Swap for compatibility with the measured Swap path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemakeEngine {
    ViggleSwap,
    ViggleEdit,
    Ref2va,
}
impl RemakeEngine {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "viggle_swap" => Ok(Self::ViggleSwap),
            "viggle_edit" => Ok(Self::ViggleEdit),
            "ref2va" => Ok(Self::Ref2va),
            _ => Err(format!(
                "unknown --swap-engine {value}; expected viggle_swap, viggle_edit or ref2va"
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::ViggleSwap => "viggle_swap",
            Self::ViggleEdit => "viggle_edit",
            Self::Ref2va => "ref2va",
        }
    }
    pub fn checkpoint(self) -> &'static str {
        match self {
            Self::ViggleSwap => "viggle-remake-swap-int4.safetensors",
            Self::ViggleEdit => "viggle-remake-edit-int4.safetensors",
            Self::Ref2va => "minimax-h3-ref2va-int4.safetensors",
        }
    }
    /// The official basename selects the role. Do not rename or accept a
    /// different checkpoint as a substitute for the selected route.
    pub fn check_checkpoint(self, path: &std::path::Path) -> Result<(), String> {
        let expected = self.checkpoint();
        if !path
            .file_name()
            .and_then(|v| v.to_str())
            .is_some_and(|v| v.eq_ignore_ascii_case(expected))
        {
            return Err(format!("{} requires --checkpoint {expected}", self.name()));
        }
        Ok(())
    }
    pub fn schedule(self) -> ForcedSchedule {
        match self {
            Self::ViggleSwap => SWAP_SCHEDULE,
            Self::ViggleEdit => EDIT_SCHEDULE,
            Self::Ref2va => REF2VA_SCHEDULE,
        }
    }
    /// Stable parameter and capability contract for CLI reports and doctor.
    pub fn contract(self) -> serde_json::Value {
        use serde_json::json;
        let s = self.schedule();
        let (prompt, references, keyframes, lora, timing, guide_fit) = match self {
            Self::ViggleSwap => (
                "text-only remake prefix: `<Video 1>: ` 2 fps time tags + `<Picture i>: ` + instruction",
                json!({
                    "guide": "exactly 1 video, 5+17n internal frames covering the requested target",
                    "images": "1..16 ordered sheets, short edge matched to target, no upscale/crop",
                    "guide_size": "full target by default or --guide-mp area, exact aspect or --fit cover"
                }),
                json!({"pins": false, "keyframe_until": false, "prompt": "unavailable on viggle_swap"}),
                json!({"required": false, "name": null, "recipe": "none"}),
                true,
                true,
            ),
            Self::ViggleEdit => (
                "text-only remake prefix: `<Video 1>: ` 2 fps time tags + `<Picture i>: ` + instruction",
                json!({
                    "guide": "exactly 1 video, 5+17n internal frames covering the requested target",
                    "images": "1..16 ordered sheets, short edge matched to target; pinned images remain sheets",
                    "keyframe": "pinned image additionally VAE-encoded as a 1-frame full-target fit_cover keyframe",
                    "guide_size": "full target by default or --guide-mp area, exact aspect or --fit cover"
                }),
                json!({
                    "pins": true,
                    "pin_entry": "one per raw --ref image; none/off/-/x leaves it unpinned; at least one pinned",
                    "pin_range": "[0, sampling_frames) internal frames; duplicates rejected",
                    "keyframe_until": {"default": 0.9, "range": [0.0, 1.0], "semantics": "drop keyframes on steps with sigma < keyframe_until"}
                }),
                json!({"required": false, "name": null, "recipe": "none"}),
                false,
                true,
            ),
            Self::Ref2va => (
                "Qwen3-VL full reference: `<Picture i>: ` sheets, optional `<Audio 1>: ` tag and `<Video 1>: ` 2 fps paired frame vision features + instruction",
                json!({
                    "guide": "exactly 1 driving video with soundtrack; visual guide clipped to 5+17n frames",
                    "images": "1..9 ordered full-reference images, area matched to target without upscaling",
                    "guide_size": "reference canvas fitted to --guide-mp area, default 0.23 MP",
                    "audio_reference": "guide soundtrack reference rows + forced target audio latent"
                }),
                json!({"pins": false, "keyframe_until": false, "prompt": "unavailable on ref2va"}),
                json!({
                    "required": true,
                    "name": "pika_h3_flex_ref2va_v1_bf16.safetensors",
                    "recipe": "pika-flex-ref2va-v1-6step",
                    "strength": "explicit positive finite :strength, default 1.0; :branch suffix accepted",
                    "note": "base 25-step Ref2VA is not enabled"
                }),
                false,
                false,
            ),
        };
        json!({
            "engine": self.name(),
            "checkpoint": self.checkpoint(),
            "attention": {
                "default": "bf16",
                "allowed": ["bf16", "bf16-wmma", "int8", "ck-int8-tiled (gfx1100 only)"],
                "rejected": ["ck-sol", "ck-sol-tiled", "ck-int8", "bf16-compensated", "auto"]
            },
            "sampler": match s.sampler {
                RemakeSampler::Euler => "euler",
                RemakeSampler::Lcm => "lcm",
            },
            "steps": s.knots.len() - 1,
            "cfg": 1.0,
            "shift": s.shift,
            "knots": s.knots,
            "forced_audio": true,
            "audio_requirement": match self {
                Self::Ref2va => "synchronized mono/stereo driving soundtrack starting with the video; source-rate cut and polyphase 32 kHz resample feed reference audio rows and the forced target audio latent; original source PCM delivered at its source sample rate (mono duplicated to stereo), trimmed to the requested duration",
                _ => "synchronized mono/stereo guide soundtrack starting with the video; VAE forced target audio latent; original PCM delivered",
            },
            "duration": {
                "fps": 24,
                "requested_frames": "positive, delivered; sampling grid padded to 5+17n internal frames",
                "guide_frames": match self {
                    Self::Ref2va => "at least 5 decoded frames, clipped down to 5+17n; a shorter guide contributes fewer reference frames while the target keeps the requested duration",
                    _ => "must cover the internal sampling grid (5+17n) with actual decoded frames",
                },
                "audio_encoder_steps_limit": 15872
            },
            "prompt": prompt,
            "references": references,
            "keyframes": keyframes,
            "lora": lora,
            "capabilities": {
                "presets": false,
                "step_cache": false,
                "negative_prompt": false,
                "cfg_override": false,
                "fit": guide_fit,
                "guide_mp": true,
                "pins": self == Self::ViggleEdit,
                "keyframe_until": self == Self::ViggleEdit,
                "lora": self == Self::Ref2va,
                "timing": timing,
                "stages": if timing { json!(["check", "render", "timing"]) } else { json!(["check", "render"]) },
                "video_render": false,
                "evaluations": 0
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemakeSampler {
    Euler,
    Lcm,
}
impl RemakeSampler {
    pub fn name(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::Lcm => "lcm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForcedSchedule {
    pub knots: &'static [f32],
    pub shift: [f32; 2],
    pub sampler: RemakeSampler,
}
/// Viggle Remake Swap, tela README (samplers) and native/tests/cpu/engine_pack.cpp.
/// The six Euler intervals are already in video sigma space.
pub const SWAP_KNOTS: [f32; 7] = [1., 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.];
pub const SWAP_SHIFT: [f32; 2] = [12., 3.];
pub const SWAP_SCHEDULE: ForcedSchedule = ForcedSchedule {
    knots: &SWAP_KNOTS,
    shift: SWAP_SHIFT,
    sampler: RemakeSampler::Euler,
};
/// Viggle Remake Edit six-step ladder (reference/tela README v2v-edit).
pub const EDIT_KNOTS: [f32; 7] = [1., 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.];
pub const EDIT_SHIFT: [f32; 2] = [12., 3.];
pub const EDIT_SCHEDULE: ForcedSchedule = ForcedSchedule {
    knots: &EDIT_KNOTS,
    shift: EDIT_SHIFT,
    sampler: RemakeSampler::Euler,
};
/// Ref2VA classic uses the Pika Flex six-step LCM ladder, shift 12/3.
pub const REF2VA_KNOTS: [f32; 7] = crate::video::PIKA_KNOTS;
pub const REF2VA_SHIFT: [f32; 2] = crate::video::PIKA_SHIFT;
pub const REF2VA_SCHEDULE: ForcedSchedule = ForcedSchedule {
    knots: &REF2VA_KNOTS,
    shift: REF2VA_SHIFT,
    sampler: RemakeSampler::Lcm,
};
pub const KEYFRAME_UNTIL_DEFAULT: f32 = 0.9;
/// One pinned reference image. The original image is still a sheet; its
/// keyframe copy is encoded at the full target canvas as a single frame.
#[derive(Clone, Copy, Debug)]
pub struct Keyframe {
    pub frame: usize,
    pub image: usize,
    pub clip: Clip,
}
#[derive(Debug)]
pub struct Remake {
    target: Geometry,
    text: usize,
    guide: Clip,
    sheets: Vec<Clip>,
    keyframes: Vec<Keyframe>,
    rows: usize,
}

fn side(n: f64) -> usize {
    ((n / 32.).round_ties_even().max(1.) * 32.) as usize
}

/// Parse `--pins`: one entry per raw `--ref` image. `none`/`off`/`-`/`x`
/// leave that image unpinned. An empty value, `none` or `off` alone means no
/// pins, matching upstream options.cpp.
pub fn parse_pins(value: &str, refs: usize, frames: usize) -> Result<Vec<Option<usize>>, String> {
    let low = value.trim().to_ascii_lowercase();
    if low.is_empty() || low == "none" || low == "off" {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in low.split([',', ' ', '\t', '\n', '\r']) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        match t {
            "none" | "off" | "-" | "x" => out.push(None),
            _ => {
                let pin: i64 = t.parse().map_err(|_| format!("invalid --pins entry {t}"))?;
                if pin < 0 {
                    return Err(
                        "pin frame indices must be 0 or more, or none to leave that reference unpinned"
                            .into(),
                    );
                }
                if pin as usize >= frames {
                    return Err(format!("pin {pin} must be in [0, {frames}) or none"));
                }
                out.push(Some(pin as usize));
            }
        }
    }
    if out.len() != refs {
        return Err(format!(
            "--pins must specify one frame index per reference image ({} pins for {refs} refs)",
            out.len()
        ));
    }
    if out.iter().all(Option::is_none) {
        return Err("--pins leaves every reference image unpinned; omit --pins instead".into());
    }
    let mut seen = Vec::new();
    for &pin in out.iter().flatten() {
        if seen.contains(&pin) {
            return Err(format!("duplicate keyframe index {pin} in --pins"));
        }
        seen.push(pin);
    }
    Ok(out)
}

impl Remake {
    /// Construct a plan before starting media decoders or loading weights.
    /// `None` means full-size guide. Never silently reduce the guide or output.
    pub fn plan(
        target: Geometry,
        text: usize,
        guide_mp: Option<f64>,
        images: &[(usize, usize)],
    ) -> Result<Self, String> {
        Self::plan_pinned(target, text, guide_mp, images, &[])
    }
    /// Same plan with optional keyframe pins (one entry per ordered image).
    pub fn plan_pinned(
        target: Geometry,
        text: usize,
        guide_mp: Option<f64>,
        images: &[(usize, usize)],
        pins: &[Option<usize>],
    ) -> Result<Self, String> {
        let g = Geometry::new(target.width, target.height, target.frames)?;
        if (g.frames, g.video_rows, g.audio_ticks, g.latent_frames)
            != (
                target.frames,
                target.video_rows,
                target.audio_ticks,
                target.latent_frames,
            )
            || g.width.max(g.height) > 4096
            || g.target_rows() > 65023
            || !(1..=512).contains(&text)
        {
            return Err("invalid Remake grid or text length".into());
        }
        if images.is_empty() || images.len() > 16 {
            return Err("expected 1..16 ordered Remake reference images".into());
        }
        if g.frames < 5 && !pins.is_empty() {
            return Err("--pins requires video generation (--frames >= 5)".into());
        }
        if !pins.is_empty() && pins.len() != images.len() {
            return Err(format!(
                "--pins must specify one frame index per reference image ({} pins for {} refs)",
                pins.len(),
                images.len()
            ));
        }
        let scale = match guide_mp {
            None => 1.,
            Some(mp) if mp.is_finite() && mp > 0. => {
                (mp * 1024. * 1024. / (g.width * g.height) as f64).sqrt()
            }
            _ => return Err("expected positive finite guide megapixels".into()),
        };
        let guide = Clip::new(
            side(g.width as f64 * scale),
            side(g.height as f64 * scale),
            g.frames,
        )?;
        let mut sheets = Vec::with_capacity(images.len());
        for &(w, h) in images {
            if w.min(h) == 0 {
                return Err("invalid reference image dimensions".into());
            }
            let ratio = g.width.min(g.height) as f64 / w.min(h) as f64;
            sheets.push(Clip::new(
                side(w as f64 * ratio),
                side(h as f64 * ratio),
                1,
            )?);
        }
        let mut keyframes = Vec::new();
        if !pins.is_empty() {
            let mut seen = Vec::new();
            for (image, &pin) in pins.iter().enumerate() {
                let Some(pin) = pin else { continue };
                if pin >= g.frames {
                    return Err(format!("pin {pin} must be in [0, {}) or none", g.frames));
                }
                if seen.contains(&pin) {
                    return Err(format!("duplicate keyframe index {pin} in --pins"));
                }
                seen.push(pin);
                keyframes.push(Keyframe {
                    frame: pin,
                    image,
                    clip: Clip::new(g.width, g.height, 1)?,
                });
            }
            if keyframes.is_empty() {
                return Err(
                    "--pins leaves every reference image unpinned; omit --pins instead".into(),
                );
            }
        }
        let keyframe_rows: usize = keyframes.iter().map(|k| k.clip.rows()).sum();
        let rows = text
            + g.target_rows()
            + keyframe_rows
            + guide.rows()
            + sheets.iter().map(|s| s.rows()).sum::<usize>();
        if rows > 65535 {
            return Err(format!("Remake needs {rows} joint rows, limit is 65535; specify a smaller --guide-mp, canvas or duration"));
        }
        Ok(Self {
            target: g,
            text,
            guide,
            sheets,
            keyframes,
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
    pub fn reference_rows(&self) -> usize {
        self.rows - self.text - self.target.target_rows()
    }
    pub fn keyframes(&self) -> &[Keyframe] {
        &self.keyframes
    }
    pub fn keyframe_rows(&self) -> usize {
        self.keyframes.iter().map(|k| k.clip.rows()).sum()
    }
    /// Joint rows after keyframes are released (full layout if none pinned).
    pub fn rows_without_keyframes(&self) -> usize {
        self.rows - self.keyframe_rows()
    }
    pub fn guide(&self) -> Clip {
        self.guide
    }
    pub fn sheets(&self) -> &[Clip] {
        &self.sheets
    }
    /// Fixed input clips in engine row order: keyframes, guide, sheets.
    pub fn inputs(&self) -> impl Iterator<Item = Clip> + '_ {
        self.keyframes
            .iter()
            .map(|k| k.clip)
            .chain(std::iter::once(self.guide))
            .chain(self.sheets.iter().copied())
    }
    fn positions_for(&self, include_keyframes: bool) -> Vec<[f32; 3]> {
        let mut pos = Vec::with_capacity(if include_keyframes {
            self.rows
        } else {
            self.rows_without_keyframes()
        });
        let origin = self.text as f64;
        let end = origin + self.target.frames as f64 * (5. / 3.);
        let target_cursor = end + self.sheets.len() as f64;
        pos.extend((0..self.text).map(|i| [i as f32, 0., 0.]));
        pos.extend(self.target.positions(target_cursor));
        if include_keyframes {
            let (ys, xs) =
                crate::model::frame_grid(self.target.height / 16, self.target.width / 16);
            for kf in &self.keyframes {
                let time = (target_cursor + kf.frame as f64 * (5. / 3.)) as f32;
                for _ in 0..kf.clip.latent_frames() {
                    for &y in &ys {
                        for &x in &xs {
                            pos.push([time, y as f32, x as f32]);
                        }
                    }
                }
            }
        }
        for (i, clip) in std::iter::once(self.guide)
            .chain(self.sheets.iter().copied())
            .enumerate()
        {
            let (w, h) = clip.size();
            let (ys, xs) = crate::model::frame_grid(h / 16, w / 16);
            let mut time = if i == 0 { origin } else { end + (i - 1) as f64 };
            for t in 0..clip.latent_frames() {
                for &y in &ys {
                    for &x in &xs {
                        pos.push([time as f32, y as f32, x as f32]);
                    }
                }
                time += if t % 5 == 0 { 5. / 3. } else { 20. / 3. };
            }
        }
        pos
    }
    pub fn positions(&self) -> Vec<[f32; 3]> {
        let pos = self.positions_for(true);
        debug_assert_eq!(pos.len(), self.rows);
        pos
    }
    pub fn positions_without_keyframes(&self) -> Vec<[f32; 3]> {
        let pos = self.positions_for(false);
        debug_assert_eq!(pos.len(), self.rows_without_keyframes());
        pos
    }
    /// Engine slots and regrouped RoPE positions for the full or released
    /// layout. Engine order is text, target audio, target video, keyframes,
    /// guide, sheets.
    pub fn layout(&self, include_keyframes: bool) -> (Vec<i32>, Vec<[f32; 3]>) {
        let positions = if include_keyframes {
            self.positions()
        } else {
            self.positions_without_keyframes()
        };
        let mut slots = vec![1; self.text];
        slots.resize(self.text + 2 * self.target.audio_ticks, 2);
        slots.resize(self.text + self.target.target_rows(), 0);
        slots.resize(
            self.text + self.target.target_rows() + self.reference_rows(),
            3,
        );
        if !include_keyframes {
            slots.truncate(
                self.text + self.target.target_rows() + self.reference_rows()
                    - self.keyframe_rows(),
            );
        }
        debug_assert_eq!(slots.len(), positions.len());
        (slots, positions)
    }
    /// Each reference starts Philox stream 2 from the same seed, not at an
    /// offset into one concatenated noise tensor. Inputs are already patched,
    /// ordered keyframes (if any), guide, then sheets.
    pub fn condition(
        self,
        mut inputs: Vec<Vec<f32>>,
        seed: u64,
    ) -> Result<VisualCondition, String> {
        if inputs.len() != self.inputs().count() {
            return Err("missing or extra Remake references".into());
        }
        let mut data = Vec::with_capacity(self.reference_rows() * 96);
        for (clip, values) in self.inputs().zip(&mut inputs) {
            if values.len() != clip.rows() * 96 || !values.iter().all(|v| v.is_finite()) {
                return Err("invalid video reference rows".into());
            }
            let random = noise(values.len(), 2, seed);
            data.extend(
                values
                    .iter()
                    .zip(random)
                    .map(|(v, n)| VISUAL_AUG * v + (1. - VISUAL_AUG) * n),
            );
        }
        Ok(VisualCondition { plan: self, data })
    }
}

pub struct VisualCondition {
    plan: Remake,
    data: Vec<f32>,
}
impl VisualCondition {
    pub fn plan(&self) -> &Remake {
        &self.plan
    }
    pub fn patches(&self) -> &[f32] {
        &self.data
    }
}

/// The guide covers the full causal grid. Only the requested prefix of the
/// decoded video and original stereo waveform is delivered.
#[derive(Clone, Copy, Debug)]
pub struct SwapTiming {
    grid: Geometry,
    frames: usize,
}
impl SwapTiming {
    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self, String> {
        let grid = Geometry::new(width, height, frames)?;
        if width.min(height) < 64 || width.max(height) > 4096 || grid.target_rows() > 65023 {
            return Err("invalid Swap grid or duration".into());
        }
        Ok(Self { grid, frames })
    }
    pub fn grid(self) -> Geometry {
        self.grid
    }
    pub fn frames(self) -> usize {
        self.frames
    }
    /// Counts below are per channel at 32 kHz.
    pub fn guide_samples(self) -> usize {
        (self.grid.frames * 32000 + 12) / 24
    }
    pub fn output_samples(self) -> usize {
        (self.frames * 32000 + 12) / 24
    }
    pub fn validate_pcm(self, pcm: &[f32]) -> Result<(), String> {
        if pcm.len() != self.guide_samples() * 2 || !pcm.iter().all(|x| x.is_finite()) {
            return Err(format!(
                "Swap needs {} finite stereo sample pairs at 32 kHz for {} guide frames",
                self.guide_samples(),
                self.grid.frames
            ));
        }
        if !pcm[..self.output_samples() * 2].iter().any(|&x| x != 0.) {
            return Err("silent Swap guide audio".into());
        }
        Ok(())
    }
    /// geometry.cpp:398-404. One extra frame of *encoder context*, rounded
    /// to the nearest sample and then up to a whole 800-sample block. At
    /// 32 kHz / 24 fps no half-sample ties are possible. The DiT clock
    /// instead rounds the internal frame duration to the nearest 40 Hz tick.
    pub fn encoder_steps(self) -> usize {
        let target_32k = ((self.grid.frames + 1) * 32000 + 12) / 24;
        target_32k.div_ceil(800)
    }
    /// Move the original guide PCM into the muxer after the encoder has
    /// borrowed it. No VAE filtering or context padding reaches this track.
    pub fn delivery_pcm(self, mut pcm: Vec<f32>) -> Result<Vec<f32>, String> {
        self.validate_pcm(&pcm)?;
        pcm.truncate(2 * self.output_samples());
        Ok(pcm)
    }
    /// codecs.cpp::remake_prefix_segments. Tokenize segments separately.
    pub fn prefix(self, pictures: usize) -> Vec<String> {
        let mut segments = vec!["<Video 1>: ".into()];
        let frames = self.grid.frames.div_ceil(12);
        for i in (0..frames).step_by(2) {
            let decimal = if i + 1 < frames { 2 } else { 0 };
            segments.push(format!("<{}.{decimal} seconds>", i / 2));
        }
        for i in 1..=pictures {
            segments.push(format!("<Picture {i}>: "));
        }
        segments
    }
}

/// No mutable target audio or reference rows. The all-zero audio mask in
/// upstream pack.cpp selects clean * audio_factor on every evaluation. The
/// pack_audio carry cancels that factor and the initial shift ratio only in
/// exact arithmetic. Keep both multiplies because packing rounds to BF16.
pub struct SwapCondition {
    visual: VisualCondition,
    audio: Vec<f32>,
    schedule: ForcedSchedule,
}
pub struct SwapStep<'a> {
    pub visual: &'a VisualCondition,
    /// Masked [32, 2, ticks] input before BF16 packing with carry sigma_a/sigma_v.
    pub audio: Vec<f32>,
    pub sigma: crate::video::VideoStep,
}
impl SwapCondition {
    pub fn new(visual: VisualCondition, audio: Vec<f32>) -> Result<Self, String> {
        Self::with_schedule(visual, audio, SWAP_SCHEDULE)
    }
    /// Schedule selected by the explicit route. The forced-audio math is
    /// shared; only the six sigma intervals and their shift change.
    pub fn with_schedule(
        visual: VisualCondition,
        audio: Vec<f32>,
        schedule: ForcedSchedule,
    ) -> Result<Self, String> {
        let [sv, sa] = schedule.shift;
        if schedule.knots.len() < 2
            || !schedule.knots.iter().all(|s| s.is_finite())
            || !(sv.is_finite() && sa.is_finite() && sv > 0. && sa > 0.)
            || schedule.knots.windows(2).any(|p| !(p[1] < p[0]))
            || audio.len() != visual.plan.target.audio_ticks * 64
            || !audio.iter().all(|x| (x * (sv / sa)).is_finite())
        {
            return Err("invalid forced Remake audio latents or schedule".into());
        }
        Ok(Self {
            visual,
            audio,
            schedule,
        })
    }
    pub fn visual(&self) -> &VisualCondition {
        &self.visual
    }
    pub fn schedule(&self) -> ForcedSchedule {
        self.schedule
    }
    pub fn steps(&self) -> impl ExactSizeIterator<Item = SwapStep<'_>> {
        // H3 config.h and dit_sampler.cpp::mask_input_at. The shifted audio
        // clock controls input scaling only. Modulation is pinned at t=1.
        let [sv, sa] = self.schedule.shift;
        let audio_scale = sv / sa;
        self.schedule.knots.windows(2).map(move |pair| {
            let video = pair[0];
            let audio = crate::video::audio_sigma(video, sv, sa);
            let factor = (video / audio) / audio_scale;
            SwapStep {
                visual: &self.visual,
                audio: self
                    .audio
                    .iter()
                    .map(|x| (x * audio_scale) * factor)
                    .collect(),
                sigma: crate::video::VideoStep {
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
    #[test]
    fn full_guide_hits_joint_limit_before_gpu_load() {
        let g = Geometry::new(1312, 736, 120).unwrap();
        let images = [(640, 640), (640, 640)];
        assert!(Remake::plan(g, 8, None, &images)
            .unwrap_err()
            .contains("71262"));
        let p = Remake::plan(g, 8, Some(0.28), &images).unwrap();
        eprintln!("guide {:?}, {} joint rows", p.guide.size(), p.rows());
        assert_eq!(p.guide.size(), (736, 416));
        assert_eq!(p.guide.frames(), 124);
        assert_eq!(p.sheets[0].size(), (736, 736));
        assert_eq!(p.rows(), 47434);
        assert!(Remake::plan(g, 8, Some(f64::NAN), &images).is_err());
        assert!(Remake::plan(g, 8, None, &[]).is_err());
    }
    #[test]
    fn target_follows_guide_and_ordered_sheets_in_time_not_memory() {
        let g = Geometry::new(64, 64, 22).unwrap();
        let setup = || Remake::plan(g, 3, None, &[(2, 1), (1, 2)]).unwrap();
        let p = setup();
        let pos = p.positions();
        let guide = 3 + g.target_rows();
        let sheet = guide + p.guide.rows();
        assert_eq!(pos[guide][0], 3.);
        assert_eq!(pos[guide + 20][0], (3. + 17. * 5. / 3.) as f32);
        assert_eq!(pos[sheet][0], (3. + 22. * 5. / 3.) as f32);
        assert_eq!(pos[sheet + 8][0], (4. + 22. * 5. / 3.) as f32);
        assert_eq!(pos[3][0], (5. + 22. * 5. / 3.) as f32);
        assert_eq!(pos[3][0], pos[3 + 2 * g.audio_ticks][0]);
        let inputs: Vec<_> = p.inputs().map(|c| vec![1.; c.rows() * 96]).collect();
        assert!(setup().condition(vec![], 1).is_err());
        let mut bad = inputs.clone();
        bad[0][0] = f32::NAN;
        assert!(setup().condition(bad, 1).is_err());
        let c = setup().condition(inputs.clone(), 9).unwrap();
        let a = c.patches();
        assert_eq!(a.len(), p.reference_rows() * 96);
        assert_eq!(a[0], a[p.guide.rows() * 96]);
        assert_ne!(a, setup().condition(inputs, 10).unwrap().patches());
    }
    #[test]
    fn swap_keeps_delivery_separate_from_guide_and_encoder() {
        let t = SwapTiming::new(1312, 736, 120).unwrap();
        assert_eq!(
            (t.frames(), t.grid().frames, t.grid().audio_ticks),
            (120, 124, 207)
        );
        assert_eq!((t.output_samples(), t.guide_samples()), (160000, 165333));
        let mut pcm = vec![0.25; t.guide_samples() * 2];
        assert!(t.validate_pcm(&pcm[..320000]).is_err());
        assert!(t.validate_pcm(&pcm[..pcm.len() - 1]).is_err());
        pcm[0] = f32::NAN;
        assert!(t.validate_pcm(&pcm).is_err());
        pcm[..320000].fill(0.);
        assert!(t.validate_pcm(&pcm).is_err());
        for (w, h, n) in [
            (1280, 720, 120),
            (64, 32, 22),
            (64, 64, 1),
            (4096, 4096, 120),
        ] {
            assert!(SwapTiming::new(w, h, n).is_err());
        }
    }
    #[test]
    fn swap_remake_audio_uses_full_encoder_crop_before_per_channel_trim() {
        // requested, internal, source samples, encoder steps, DiT ticks, delivered samples
        for (requested, internal, source, steps, ticks, delivered) in [
            (5, 5, 6667, 10, 8, 6667),
            (6, 22, 29333, 39, 37, 8000),
            (22, 22, 29333, 39, 37, 29333),
            (39, 39, 52000, 67, 65, 52000),
            (120, 124, 165333, 209, 207, 160000),
            (124, 124, 165333, 209, 207, 165333),
        ] {
            let timing = SwapTiming::new(64, 64, requested).unwrap();
            assert_eq!(timing.grid().frames, internal);
            assert_eq!(timing.guide_samples(), source);
            assert_eq!(timing.output_samples(), delivered);
            assert_eq!(timing.encoder_steps(), steps);
            assert_eq!(timing.grid().audio_ticks, ticks);
            let mut pcm = vec![0.; 2 * source];
            pcm[0] = 0.25;
            pcm[2 * source - 2..].copy_from_slice(&[-0.625, 0.5]);
            // Use different final pairs at the delivery and guide boundaries.
            // A real silent last pair must survive, even when the encoder
            // context is longer and the previous pair has a loud impulse.
            pcm[2 * delivered - 4..2 * delivered].copy_from_slice(&[1., -0.5, 0., 0.]);
            timing.validate_pcm(&pcm).unwrap();
            assert!(timing.validate_pcm(&pcm[..2 * (source - 1)]).is_err());
            let mut padded = pcm.clone();
            padded.resize(2 * steps * 800, 0.);
            assert!(timing.delivery_pcm(padded).is_err());
            let expected = pcm[..delivered * 2].to_vec();
            assert_eq!(timing.delivery_pcm(pcm).unwrap(), expected);
        }
    }
    #[test]
    fn remake_routes_distinguish_requested_and_sampling_grid_frames() {
        for (requested, sampling) in [(39, 39), (107, 107), (120, 124), (124, 124)] {
            let swap = SwapTiming::new(64, 64, requested).unwrap();
            assert_eq!((swap.frames(), swap.grid().frames), (requested, sampling));
            let ref2va = crate::ref2va::Ref2vaTiming::new(64, 64, requested).unwrap();
            assert_eq!(
                (ref2va.frames(), ref2va.grid().frames),
                (requested, sampling)
            );
            assert_eq!(swap.output_samples(), ref2va.requested_samples());
            assert_eq!(swap.guide_samples(), ref2va.target_audio_samples());
        }
        let swap = SwapTiming::new(64, 64, 120).unwrap();
        let pcm = vec![0.25; swap.guide_samples() * 2];
        assert_eq!(swap.delivery_pcm(pcm.clone()).unwrap().len(), 320_000);
        let ref2va = crate::ref2va::Ref2vaTiming::new(64, 64, 120).unwrap();
        assert_eq!(ref2va.delivery_pcm(pcm).unwrap().len(), 320_000);
    }
    #[test]
    fn swap_prefix_uses_paired_two_fps_text_tags() {
        let t = SwapTiming::new(64, 64, 120).unwrap();
        assert_eq!(
            t.prefix(2),
            [
                "<Video 1>: ",
                "<0.2 seconds>",
                "<1.2 seconds>",
                "<2.2 seconds>",
                "<3.2 seconds>",
                "<4.2 seconds>",
                "<5.0 seconds>",
                "<Picture 1>: ",
                "<Picture 2>: "
            ]
        );
    }
    #[test]
    fn swap_condition_preserves_order_and_checks_forced_audio() {
        let g = Geometry::new(64, 64, 22).unwrap();
        let visual = |a, b| {
            let plan = Remake::plan(g, 3, None, &[(64, 64); 2]).unwrap();
            let inputs = plan
                .inputs()
                .zip([1., a, b])
                .map(|(c, v)| vec![v; c.rows() * 96])
                .collect();
            plan.condition(inputs, 42).unwrap()
        };
        let audio = vec![0.25; 64 * g.audio_ticks];
        for bad in [
            vec![],
            vec![0.; audio.len() - 1],
            vec![f32::INFINITY; audio.len()],
        ] {
            assert!(SwapCondition::new(visual(2., 3.), bad).is_err());
        }
        let a = SwapCondition::new(visual(2., 3.), audio.clone()).unwrap();
        let b = SwapCondition::new(visual(3., 2.), audio.clone()).unwrap();
        let guide = g.video_rows * 96;
        let first = guide + 4 * 96;
        assert_eq!(
            &a.visual().patches()[..guide],
            &b.visual().patches()[..guide]
        );
        assert_eq!(
            &a.visual().patches()[guide..first],
            &b.visual().patches()[first..]
        );
        assert_ne!(a.visual().patches(), b.visual().patches());
        assert_eq!(a.steps().next().unwrap().audio, audio);
    }
    #[test]
    fn swap_six_euler_intervals_reinject_clean_audio_and_fixed_visual_rows() {
        let g = Geometry::new(64, 64, 22).unwrap();
        let fixed = |value| {
            let plan = Remake::plan(g, 3, None, &[(64, 64)]).unwrap();
            let inputs = plan.inputs().map(|c| vec![0.5; c.rows() * 96]).collect();
            let mut z = vec![0.; g.audio_ticks * 64];
            z[g.audio_ticks + 3] = value;
            SwapCondition::new(plan.condition(inputs, 17).unwrap(), z).unwrap()
        };
        let a = fixed(0.375);
        let b = fixed(-0.25);
        let patches = a.visual().patches().to_vec();
        assert_eq!(a.steps().len(), 6);
        let knots = [1., 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.];
        let mut x = 1.0f64;
        for (i, (mut step, other)) in a.steps().zip(b.steps()).enumerate() {
            let s = step.sigma;
            assert_eq!((s.video, s.next), (knots[i], knots[i + 1]));
            assert!((s.audio - s.video / (4. - 3. * s.video)).abs() < 1e-6);
            assert_eq!(s.audio_scale, 4.);
            assert!(std::ptr::eq(step.visual, a.visual()));
            assert_eq!(step.visual.patches(), patches);
            assert_eq!(step.visual.patches(), other.visual.patches());
            let index = g.audio_ticks + 3;
            assert!((step.audio[index] - 0.375 * (4. - 3. * s.video)).abs() < 1e-6);
            assert_ne!(step.audio[index], other.audio[index]);
            assert_eq!(step.audio[index - 1], 0.);
            step.audio.fill(f32::NAN);
            x *= s.next as f64 / s.video as f64;
            assert!((x - knots[i + 1] as f64).abs() < 1e-7);
        }
        assert_eq!(x, 0.);
    }
    #[test]
    fn route_contracts_keep_models_schedules_and_capabilities_separate() {
        assert_eq!(
            RemakeEngine::parse("viggle_swap").unwrap(),
            RemakeEngine::ViggleSwap
        );
        assert_eq!(
            RemakeEngine::parse("viggle_edit").unwrap(),
            RemakeEngine::ViggleEdit
        );
        assert_eq!(RemakeEngine::parse("ref2va").unwrap(), RemakeEngine::Ref2va);
        for bad in ["swap", "edit", "Ref2VA", ""] {
            assert!(RemakeEngine::parse(bad).is_err());
        }
        let swap = RemakeEngine::ViggleSwap;
        let edit = RemakeEngine::ViggleEdit;
        let ref2va = RemakeEngine::Ref2va;
        assert_eq!(swap.checkpoint(), "viggle-remake-swap-int4.safetensors");
        assert_eq!(edit.checkpoint(), "viggle-remake-edit-int4.safetensors");
        assert_eq!(ref2va.checkpoint(), "minimax-h3-ref2va-int4.safetensors");
        for (engine, ok, wrong) in [
            (
                swap,
                "dit/viggle-remake-swap-int4.safetensors",
                "viggle-remake-edit-int4.safetensors",
            ),
            (
                edit,
                "dit/viggle-remake-edit-int4.safetensors",
                "viggle-remake-swap-int4.safetensors",
            ),
            (
                ref2va,
                "dit/minimax-h3-ref2va-int4.safetensors",
                "minimax-h3-ref2va-int8.safetensors",
            ),
        ] {
            assert!(engine.check_checkpoint(std::path::Path::new(ok)).is_ok());
            let err = engine
                .check_checkpoint(std::path::Path::new(wrong))
                .unwrap_err();
            assert!(err.contains(engine.checkpoint()));
            assert!(engine
                .check_checkpoint(std::path::Path::new("auto"))
                .is_err());
        }
        assert_eq!(swap.schedule(), SWAP_SCHEDULE);
        assert_eq!(edit.schedule(), EDIT_SCHEDULE);
        assert_eq!(ref2va.schedule(), REF2VA_SCHEDULE);
        assert_eq!(
            EDIT_KNOTS,
            [1., 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.]
        );
        assert_eq!(REF2VA_KNOTS, crate::video::PIKA_KNOTS);
        assert_eq!(EDIT_SCHEDULE.sampler.name(), "euler");
        assert_eq!(REF2VA_SCHEDULE.sampler.name(), "lcm");
        let s = swap.contract();
        let e = edit.contract();
        let r = ref2va.contract();
        assert_eq!(s["engine"], "viggle_swap");
        assert_eq!(s["checkpoint"], "viggle-remake-swap-int4.safetensors");
        assert_eq!(s["capabilities"]["pins"], false);
        assert_eq!(s["capabilities"]["timing"], true);
        assert_eq!(s["knots"], serde_json::json!(SWAP_KNOTS));
        assert_eq!(e["engine"], "viggle_edit");
        assert_eq!(e["checkpoint"], "viggle-remake-edit-int4.safetensors");
        assert_eq!(e["knots"], serde_json::json!(EDIT_KNOTS));
        assert_eq!(e["capabilities"]["pins"], true);
        assert_eq!(e["capabilities"]["keyframe_until"], true);
        assert_eq!(e["capabilities"]["timing"], false);
        assert_eq!(e["keyframes"]["keyframe_until"]["default"], 0.9);
        assert_eq!(r["engine"], "ref2va");
        assert_eq!(r["checkpoint"], "minimax-h3-ref2va-int4.safetensors");
        assert_eq!(r["sampler"], "lcm");
        assert_eq!(r["knots"], serde_json::json!(REF2VA_KNOTS));
        assert_eq!(r["lora"]["required"], true);
        assert_eq!(r["lora"]["name"], "pika_h3_flex_ref2va_v1_bf16.safetensors");
        assert_eq!(r["capabilities"]["pins"], false);
        assert_eq!(r["capabilities"]["timing"], false);
        assert_eq!(r["forced_audio"], true);
        for engine in [swap, edit, ref2va] {
            let c = engine.contract();
            assert_eq!(c["steps"], 6);
            assert_eq!(c["cfg"], 1.0);
            assert_eq!(c["shift"], serde_json::json!([12.0, 3.0]));
            assert_eq!(c["attention"]["default"], "bf16");
            assert_eq!(c["forced_audio"], true);
        }
    }

    #[test]
    fn pins_parse_like_upstream_and_reject_ambiguous_entries() {
        assert_eq!(
            parse_pins("none", 3, 22).unwrap(),
            Vec::<Option<usize>>::new()
        );
        assert_eq!(
            parse_pins("off", 3, 22).unwrap(),
            Vec::<Option<usize>>::new()
        );
        assert_eq!(parse_pins("", 3, 22).unwrap(), Vec::<Option<usize>>::new());
        assert_eq!(
            parse_pins("none, 0, X", 3, 22).unwrap(),
            vec![None, Some(0), None]
        );
        assert_eq!(
            parse_pins("-1", 1, 22),
            Err::<Vec<_>, String>(
                "pin frame indices must be 0 or more, or none to leave that reference unpinned"
                    .into()
            )
        );
        assert_eq!(
            parse_pins("none,0", 1, 22).unwrap_err(),
            "--pins must specify one frame index per reference image (2 pins for 1 refs)"
        );
        assert_eq!(
            parse_pins("none,x", 2, 22).unwrap_err(),
            "--pins leaves every reference image unpinned; omit --pins instead"
        );
        assert_eq!(
            parse_pins("12,12", 2, 22).unwrap_err(),
            "duplicate keyframe index 12 in --pins"
        );
        assert_eq!(
            parse_pins("22", 1, 22).unwrap_err(),
            "pin 22 must be in [0, 22) or none"
        );
        assert_eq!(parse_pins("1,2,", 2, 22).unwrap(), vec![Some(1), Some(2)]);
        assert!(parse_pins("abc", 1, 22).is_err());
    }

    #[test]
    fn edit_keyframes_are_full_canvas_rows_between_target_and_guide() {
        let g = Geometry::new(64, 96, 39).unwrap();
        let images = [(128, 64), (64, 64)];
        let pins = parse_pins("none,17", 2, g.frames).unwrap();
        let p = Remake::plan_pinned(g, 5, None, &images, &pins).unwrap();
        assert_eq!(p.keyframes().len(), 1);
        assert_eq!(p.keyframes()[0].frame, 17);
        assert_eq!(p.keyframes()[0].image, 1);
        assert_eq!(p.keyframes()[0].clip.size(), (64, 96));
        assert_eq!(p.keyframes()[0].clip.frames(), 1);
        let kf_rows = (64 / 32) * (96 / 32);
        assert_eq!(p.keyframe_rows(), kf_rows);
        assert_eq!(p.rows_without_keyframes(), p.rows() - kf_rows);
        let (full_slots, full_pos) = p.layout(true);
        let (base_slots, base_pos) = p.layout(false);
        assert_eq!(full_slots.len(), p.rows());
        assert_eq!(base_slots.len(), p.rows_without_keyframes());
        assert_eq!(base_pos.len(), base_slots.len());
        let target_start = 5;
        let guide_start = target_start + g.target_rows() + kf_rows;
        assert_eq!(&full_slots[..5], &[1; 5]);
        assert!(full_slots[5..target_start + 2 * g.audio_ticks]
            .iter()
            .all(|&s| s == 2));
        assert!(
            full_slots[target_start + 2 * g.audio_ticks..target_start + g.target_rows()]
                .iter()
                .all(|&s| s == 0)
        );
        assert!(full_slots[target_start + g.target_rows()..guide_start]
            .iter()
            .all(|&s| s == 3));
        assert!(full_slots[guide_start..].iter().all(|&s| s == 3));
        assert!(base_slots[target_start + g.target_rows()..]
            .iter()
            .all(|&s| s == 3));
        assert_eq!(
            &full_slots[..target_start + g.target_rows()],
            &base_slots[..target_start + g.target_rows()]
        );
        assert_eq!(
            &full_pos[guide_start..],
            &base_pos[target_start + g.target_rows()..]
        );
        // Target and guide/sheet positions are unchanged by the extra rows.
        assert_eq!(
            &full_pos[..target_start + g.target_rows()],
            &base_pos[..target_start + g.target_rows()]
        );
        let target_cursor = 5. + g.frames as f64 * 5. / 3. + 2.;
        assert_eq!(
            full_pos[target_start + g.target_rows()][0],
            (target_cursor + 17. * 5. / 3.) as f32
        );
        let kf_rows_start = target_start + g.target_rows();
        assert!(full_pos[kf_rows_start..guide_start]
            .iter()
            .all(|row| row[0] == (target_cursor + 17. * 5. / 3.) as f32));
        assert_eq!(
            full_pos[kf_rows_start][1..],
            full_pos[target_start + 2 * g.audio_ticks][1..]
        );
        assert_eq!(full_pos[guide_start][0], 5.);
        // Inputs are keyframe, guide, sheets and conditioning augments each.
        assert_eq!(p.inputs().count(), 4);
        let inputs: Vec<_> = p.inputs().map(|c| vec![0.5; c.rows() * 96]).collect();
        let c = Remake::plan_pinned(g, 5, None, &images, &pins)
            .unwrap()
            .condition(inputs, 11)
            .unwrap();
        assert_eq!(c.patches().len(), p.reference_rows() * 96);
        // Keyframe rows appear first in engine tail order.
        let kf_len = kf_rows * 96;
        let guide_len = p.guide().rows() * 96;
        assert_ne!(
            &c.patches()[..kf_len],
            &c.patches()[kf_len..kf_len + guide_len]
        );
        assert_eq!(
            kf_len + guide_len + p.sheets().iter().map(|s| s.rows() * 96).sum::<usize>(),
            c.patches().len()
        );
        // Rejections: duplicate, out of range, wrong count, all unpinned.
        assert!(Remake::plan_pinned(g, 5, None, &images, &[Some(1), Some(1)]).is_err());
        assert!(Remake::plan_pinned(g, 5, None, &images, &[Some(g.frames), None]).is_err());
        assert!(Remake::plan_pinned(g, 5, None, &images, &[Some(1)]).is_err());
        assert!(Remake::plan_pinned(g, 5, None, &images, &[None, None]).is_err());
        // Small geometry still works for 5-frame target.
        let g5 = Geometry::new(64, 64, 5).unwrap();
        let p5 = Remake::plan_pinned(g5, 2, None, &images, &[Some(4), None]).unwrap();
        assert_eq!(p5.keyframes()[0].frame, 4);
    }

    #[test]
    fn edit_schedule_uses_edit_knots_with_pinned_audio_clamp() {
        let g = Geometry::new(64, 64, 22).unwrap();
        let fixed = |value| {
            let plan = Remake::plan(g, 3, None, &[(64, 64)]).unwrap();
            let inputs = plan.inputs().map(|c| vec![0.5; c.rows() * 96]).collect();
            let mut z = vec![0.; g.audio_ticks * 64];
            z[g.audio_ticks + 3] = value;
            SwapCondition::with_schedule(plan.condition(inputs, 17).unwrap(), z, EDIT_SCHEDULE)
                .unwrap()
        };
        let a = fixed(0.375);
        let b = fixed(-0.25);
        assert_eq!(a.steps().len(), 6);
        let mut x = 1.0f64;
        for (i, (mut step, other)) in a.steps().zip(b.steps()).enumerate() {
            let s = step.sigma;
            assert_eq!((s.video, s.next), (EDIT_KNOTS[i], EDIT_KNOTS[i + 1]));
            assert!((s.audio - s.video / (4. - 3. * s.video)).abs() < 1e-6);
            let index = g.audio_ticks + 3;
            assert!((step.audio[index] - 0.375 * (4. - 3. * s.video)).abs() < 1e-6);
            assert_ne!(step.audio[index], other.audio[index]);
            step.audio.fill(f32::NAN);
            x *= s.next as f64 / s.video as f64;
            assert!((x - EDIT_KNOTS[i + 1] as f64).abs() < 1e-7);
        }
        assert_eq!(x, 0.);
        assert_eq!(SWAP_SCHEDULE.knots, &SWAP_KNOTS);
        assert_eq!(EDIT_SCHEDULE.knots, &EDIT_KNOTS);
        assert_eq!(REF2VA_SCHEDULE.knots, &REF2VA_KNOTS);
    }
}
