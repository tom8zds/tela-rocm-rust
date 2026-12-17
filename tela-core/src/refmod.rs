//! Reusable Reference Latent Modules (RefMod): CPU-side format, weakening math,
//! spec parsing and safetensors v4/v5 load/save.
//!
//! Ported from the reference implementation in
//! `reference/tela/native/src/models/h3/refmod.cpp`. The visual RefMod path is
//! the supported first version; audio items are parsed and filtered but audio
//! building/rendering is intentionally not exposed here.

use crate::safetensors::{f16_to_f32, Dtype, SafeTensors};
use crate::video::latent_start;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAX_BUNDLE_MEMBERS: usize = 256;
pub const MAX_COPIES: usize = 10;
pub const DEFAULT_BLUR_FACTOR: usize = 8;
pub const DEFAULT_SAMPLE_RATE: usize = 32000;
pub const META_KEY: &str = "refmod_meta";
pub const AUDIO_META_KEY: &str = "audio_refmod_meta";
pub const LATENT_CHANNELS: usize = 24;
pub const AUDIO_IN: usize = 32;
pub const AUDIO_STREAMS: usize = 2;
pub const PATCH: usize = 2;

fn fail(msg: impl AsRef<str>) -> String {
    format!("refmod: {}", msg.as_ref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
    Audio,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Image => "image",
            Kind::Video => "video",
            Kind::Audio => "audio",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentFilter {
    All,
    Visual,
    Audio,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveDirection {
    Constant,
    ConceptAtStart,
    ConceptAtMiddle,
    ConceptAtEnd,
    ConceptAtEnds,
}

impl CurveDirection {
    pub fn name(self) -> &'static str {
        match self {
            CurveDirection::Constant => "constant",
            CurveDirection::ConceptAtStart => "concept_at_start",
            CurveDirection::ConceptAtMiddle => "concept_at_middle",
            CurveDirection::ConceptAtEnd => "concept_at_end",
            CurveDirection::ConceptAtEnds => "concept_at_ends",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveShape {
    Linear,
    Ease,
    Sigmoid,
    Tanh,
    Quadratic,
    Cubic,
    Exponential,
    Stair,
    Elastic,
    Bump,
    Dip,
}

impl CurveShape {
    pub fn name(self) -> &'static str {
        match self {
            CurveShape::Linear => "linear",
            CurveShape::Ease => "ease",
            CurveShape::Sigmoid => "sigmoid",
            CurveShape::Tanh => "tanh",
            CurveShape::Quadratic => "quadratic",
            CurveShape::Cubic => "cubic",
            CurveShape::Exponential => "exponential",
            CurveShape::Stair => "stair",
            CurveShape::Elastic => "elastic",
            CurveShape::Bump => "bump",
            CurveShape::Dip => "dip",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveSpec {
    pub direction: CurveDirection,
    pub shape: CurveShape,
    pub value: f32,
    pub active: bool,
}

impl Default for CurveSpec {
    fn default() -> Self {
        Self {
            direction: CurveDirection::Constant,
            shape: CurveShape::Linear,
            value: 1.0,
            active: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Item {
    pub kind: Kind,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub sample_rate: usize,
    pub latent: Vec<f32>,
    pub name: String,
    pub mode: String,
    pub source: String,
    pub source_shape: String,
    pub pool: String,
    pub optimize_steps: i64,
    pub tags: Vec<String>,
    pub description: String,
    pub concept_type: String,
    pub retention: f32,
    pub frame_curve: CurveSpec,
    pub step_curve: CurveSpec,
}

impl Default for Item {
    fn default() -> Self {
        Self {
            kind: Kind::Image,
            t: 1,
            h: 0,
            w: 0,
            sample_rate: DEFAULT_SAMPLE_RATE,
            latent: Vec::new(),
            name: String::new(),
            mode: "encode".into(),
            source: String::new(),
            source_shape: String::new(),
            pool: String::new(),
            optimize_steps: 0,
            tags: Vec::new(),
            description: String::new(),
            concept_type: "generic".into(),
            retention: 1.0,
            frame_curve: CurveSpec::default(),
            step_curve: CurveSpec::default(),
        }
    }
}

impl Item {
    pub fn token_count(&self) -> usize {
        if self.kind == Kind::Audio {
            AUDIO_STREAMS.saturating_mul(self.t)
        } else {
            self.t
                .saturating_mul(self.h / PATCH)
                .saturating_mul(self.w / PATCH)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub path: PathBuf,
    pub strength: f32,
    pub copies: usize,
    pub filter: ComponentFilter,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            strength: 1.0,
            copies: 1,
            filter: ComponentFilter::All,
        }
    }
}

fn expected_floats(kind: Kind, t: usize, h: usize, w: usize) -> Option<usize> {
    if kind == Kind::Audio {
        AUDIO_IN.checked_mul(AUDIO_STREAMS)?.checked_mul(t)
    } else {
        LATENT_CHANNELS
            .checked_mul(t)?
            .checked_mul(h)?
            .checked_mul(w)
    }
}

pub fn validate_item(item: &Item, who: &str) -> Result<(), String> {
    if item.kind == Kind::Audio {
        if item.t < 1 {
            return Err(fail(format!("{who}: audio latent_t must be >= 1")));
        }
        if expected_floats(item.kind, item.t, 0, 0) != Some(item.latent.len()) {
            return Err(fail(format!("{who}: audio latent float count mismatch")));
        }
        return Ok(());
    }
    if item.t < 1 || item.h == 0 || item.w == 0 {
        return Err(fail(format!(
            "{who}: visual latent dimensions must be positive"
        )));
    }
    if item.kind == Kind::Image && item.t != 1 {
        return Err(fail(format!("{who}: image latent_t must be 1")));
    }
    if !item.h.is_multiple_of(PATCH) || !item.w.is_multiple_of(PATCH) {
        return Err(fail(format!("{who}: visual latent h/w must be even")));
    }
    if expected_floats(item.kind, item.t, item.h, item.w) != Some(item.latent.len()) {
        return Err(fail(format!("{who}: visual latent float count mismatch")));
    }
    Ok(())
}

fn passes_filter(kind: Kind, filter: ComponentFilter) -> bool {
    match filter {
        ComponentFilter::All => true,
        ComponentFilter::Audio => kind == Kind::Audio,
        ComponentFilter::Visual => kind != Kind::Audio,
    }
}

fn apply_direction(dir: CurveDirection, y: f64) -> f64 {
    match dir {
        CurveDirection::Constant => y,
        CurveDirection::ConceptAtEnd => y,
        CurveDirection::ConceptAtStart => 1.0 - y,
        CurveDirection::ConceptAtMiddle => 1.0 - (2.0 * y - 1.0).abs(),
        CurveDirection::ConceptAtEnds => (2.0 * y - 1.0).abs(),
    }
}

pub fn parse_retention_preset(text: &str) -> Option<f32> {
    match text.to_ascii_lowercase().as_str() {
        "fully_preserved" => Some(1.0),
        "partially_preserved" => Some(0.7),
        "attribute_transfer" => Some(0.4),
        "weak_reference" => Some(0.15),
        _ => None,
    }
}

pub fn parse_curve_direction(text: &str) -> Option<CurveDirection> {
    match text.to_ascii_lowercase().as_str() {
        "decrease" | "concept_at_start" => Some(CurveDirection::ConceptAtStart),
        "increase" | "concept_at_end" => Some(CurveDirection::ConceptAtEnd),
        "constant" => Some(CurveDirection::Constant),
        "concept_at_middle" => Some(CurveDirection::ConceptAtMiddle),
        "concept_at_ends" => Some(CurveDirection::ConceptAtEnds),
        _ => None,
    }
}

pub fn parse_curve_shape(text: &str) -> Option<CurveShape> {
    Some(match text.to_ascii_lowercase().as_str() {
        "linear" => CurveShape::Linear,
        "ease" => CurveShape::Ease,
        "sigmoid" => CurveShape::Sigmoid,
        "tanh" => CurveShape::Tanh,
        "quadratic" => CurveShape::Quadratic,
        "cubic" => CurveShape::Cubic,
        "exponential" => CurveShape::Exponential,
        "stair" => CurveShape::Stair,
        "elastic" => CurveShape::Elastic,
        "bump" => CurveShape::Bump,
        "dip" => CurveShape::Dip,
        _ => return None,
    })
}

pub fn parse_legacy_curve(text: &str) -> Option<CurveSpec> {
    let active = |direction, shape, value| CurveSpec {
        direction,
        shape,
        value,
        active: true,
    };
    Some(match text.to_ascii_lowercase().as_str() {
        "flat" => active(CurveDirection::Constant, CurveShape::Linear, 1.0),
        "fade_in" => active(CurveDirection::ConceptAtEnd, CurveShape::Linear, 1.0),
        "fade_out" => active(CurveDirection::ConceptAtStart, CurveShape::Linear, 1.0),
        "bump" => active(CurveDirection::ConceptAtEnd, CurveShape::Bump, 1.0),
        "dip" => active(CurveDirection::Constant, CurveShape::Dip, 1.0),
        _ => return None,
    })
}

pub fn ease(shape: CurveShape, x: f64) -> f64 {
    use std::f64::consts::PI;
    match shape {
        CurveShape::Linear => x,
        CurveShape::Ease => x * x * (3.0 - 2.0 * x),
        CurveShape::Sigmoid => 1.0 / (1.0 + (-12.0 * (x - 0.5)).exp()),
        CurveShape::Tanh => 0.5 * ((8.0 * (x - 0.5)).tanh() + 1.0),
        CurveShape::Quadratic => x * x,
        CurveShape::Cubic => x * x * x,
        CurveShape::Exponential => x.exp2() - 1.0,
        CurveShape::Stair => 1.0f64.min((x * 4.0).floor() / 3.0),
        CurveShape::Elastic => {
            if x <= 0.0 {
                return 0.0;
            }
            if x >= 1.0 {
                return 1.0;
            }
            (-10.0 * x).exp2() * ((x * 10.0 - 0.75) * (2.0 * PI / 3.0)).sin() + 1.0
        }
        CurveShape::Bump => 1.0 - (2.0 * x - 1.0).abs(),
        CurveShape::Dip => (2.0 * x - 1.0).abs(),
    }
}

pub fn curve_value_at(spec: &CurveSpec, x: f64) -> f32 {
    if !spec.active {
        return 1.0;
    }
    let v = spec.value as f64;
    let value = if spec.direction == CurveDirection::Constant {
        if spec.shape == CurveShape::Linear {
            v
        } else {
            v * ease(spec.shape, x)
        }
    } else {
        let y = ease(spec.shape, x);
        v * apply_direction(spec.direction, y)
    };
    value.clamp(0.0, 1.0) as f32
}

pub fn curve_strengths(spec: &CurveSpec, t: usize) -> Vec<f32> {
    if !spec.active || t <= 1 {
        return Vec::new();
    }
    if spec.direction == CurveDirection::Constant && spec.shape == CurveShape::Linear {
        if spec.value >= 1.0 {
            return Vec::new();
        }
        return vec![spec.value.clamp(0.0, 1.0); t];
    }
    (0..t)
        .map(|i| curve_value_at(spec, i as f64 / (t - 1) as f64))
        .collect()
}

fn upsample_1d_linear(src: &[f32], dst: &mut [f32]) {
    let in_n = src.len();
    let out_n = dst.len();
    if in_n == 1 {
        dst.fill(src[0]);
        return;
    }
    let scale = in_n as f32 / out_n as f32;
    for (i, out) in dst.iter_mut().enumerate() {
        let coord = ((i as f32 + 0.5) * scale - 0.5).clamp(0.0, (in_n - 1) as f32);
        let i0 = coord.floor() as usize;
        let i1 = (i0 + 1).min(in_n - 1);
        let w = coord - i0 as f32;
        *out = (1.0 - w) * src[i0] + w * src[i1];
    }
}

#[allow(clippy::too_many_arguments)]
fn blur_plane_2d(
    src: &[f32],
    dst: &mut [f32],
    h: usize,
    w: usize,
    sh: usize,
    sw: usize,
    pooled: &mut Vec<f32>,
    row_buf: &mut Vec<f32>,
) {
    pooled.resize(sh * sw, 0.0);
    for oy in 0..sh {
        let y0 = (oy * h) / sh;
        let y1 = ((oy + 1) * h).div_ceil(sh);
        for ox in 0..sw {
            let x0 = (ox * w) / sw;
            let x1 = ((ox + 1) * w).div_ceil(sw);
            let mut sum = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += src[y * w + x] as f64;
                }
            }
            pooled[oy * sw + ox] = (sum / ((y1 - y0) * (x1 - x0)) as f64) as f32;
        }
    }
    row_buf.resize(sh * w, 0.0);
    for oy in 0..sh {
        let (before, rest) = row_buf.split_at_mut(oy * w);
        let _ = before;
        upsample_1d_linear(&pooled[oy * sw..(oy + 1) * sw], &mut rest[..w]);
    }
    if sh == 1 {
        for y in 0..h {
            dst[y * w..(y + 1) * w].copy_from_slice(&row_buf[..w]);
        }
        return;
    }
    let scale_y = sh as f32 / h as f32;
    for y in 0..h {
        let cy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = cy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = cy - y0 as f32;
        let r0 = &row_buf[y0 * w..(y0 + 1) * w];
        let r1 = &row_buf[y1 * w..(y1 + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            out[x] = (1.0 - wy) * r0[x] + wy * r1[x];
        }
    }
}

pub fn blur_visual(
    latent: &[f32],
    t: usize,
    h: usize,
    w: usize,
    factor: usize,
) -> Result<Vec<f32>, String> {
    let total = expected_floats(Kind::Video, t, h, w)
        .ok_or_else(|| fail("blur_visual: invalid dimensions or latent size"))?;
    if latent.len() != total || t < 1 || h < 1 || w < 1 || factor < 1 {
        return Err(fail("blur_visual: invalid dimensions or latent size"));
    }
    let sh = (h / factor).max(1);
    let sw = (w / factor).max(1);
    let mut out = vec![0.0f32; total];
    let plane = h * w;
    let planes = LATENT_CHANNELS * t;
    let mut pooled = Vec::new();
    let mut row_buf = Vec::new();
    for p in 0..planes {
        blur_plane_2d(
            &latent[p * plane..(p + 1) * plane],
            &mut out[p * plane..(p + 1) * plane],
            h,
            w,
            sh,
            sw,
            &mut pooled,
            &mut row_buf,
        );
    }
    Ok(out)
}

pub fn blur_audio(latent: &[f32], t: usize, factor: usize) -> Result<Vec<f32>, String> {
    let total = expected_floats(Kind::Audio, t, 0, 0)
        .ok_or_else(|| fail("blur_audio: invalid dimensions or latent size"))?;
    if latent.len() != total || t < 1 || factor < 1 {
        return Err(fail("blur_audio: invalid dimensions or latent size"));
    }
    if t <= 1 {
        return Ok(latent.to_vec());
    }
    let st = (t / factor).max(1);
    let mut out = vec![0.0f32; total];
    let mut pooled = vec![0.0f32; st];
    let rows = AUDIO_IN * AUDIO_STREAMS;
    for r in 0..rows {
        let src = &latent[r * t..(r + 1) * t];
        for (o, p) in pooled.iter_mut().enumerate() {
            let t0 = (o * t) / st;
            let t1 = ((o + 1) * t).div_ceil(st);
            let mut sum = 0.0f64;
            for v in &src[t0..t1] {
                sum += *v as f64;
            }
            *p = (sum / (t1 - t0) as f64) as f32;
        }
        upsample_1d_linear(&pooled, &mut out[r * t..(r + 1) * t]);
    }
    Ok(out)
}

pub fn weaken(
    item: &Item,
    strength: f32,
    curve_override: Option<&CurveSpec>,
) -> Result<Option<Vec<f32>>, String> {
    validate_item(
        item,
        if item.name.is_empty() {
            "item"
        } else {
            &item.name
        },
    )?;
    let mut eff = (strength * item.retention).clamp(0.0, 1.0);
    if eff <= 0.0 {
        return Ok(None);
    }
    let curve = curve_override.unwrap_or(&item.frame_curve);
    if item.t <= 1 && curve.active && curve.direction != CurveDirection::Constant {
        eff = eff.min(curve.value.clamp(0.0, 1.0));
    }
    if eff <= 0.0 {
        return Ok(None);
    }
    let frame_w = if item.t > 1 && curve.active {
        curve_strengths(curve, item.t)
    } else {
        Vec::new()
    };
    if !frame_w.is_empty() {
        let weights: Vec<f32> = frame_w.iter().map(|w| (eff * *w).clamp(0.0, 1.0)).collect();
        if weights.iter().all(|w| *w >= 1.0) {
            return Ok(Some(item.latent.clone()));
        }
        let blurred = if item.kind == Kind::Audio {
            blur_audio(&item.latent, item.t, DEFAULT_BLUR_FACTOR)?
        } else {
            blur_visual(&item.latent, item.t, item.h, item.w, DEFAULT_BLUR_FACTOR)?
        };
        let mut out = vec![0.0f32; item.latent.len()];
        if item.kind == Kind::Audio {
            let rows = AUDIO_IN * AUDIO_STREAMS;
            for r in 0..rows {
                let base = r * item.t;
                for (k, &w) in weights.iter().enumerate() {
                    out[base + k] = w * item.latent[base + k] + (1.0 - w) * blurred[base + k];
                }
            }
        } else {
            let hw = item.h * item.w;
            for c in 0..LATENT_CHANNELS {
                for (k, &w) in weights.iter().enumerate() {
                    let base = (c * item.t + k) * hw;
                    for p in 0..hw {
                        out[base + p] = w * item.latent[base + p] + (1.0 - w) * blurred[base + p];
                    }
                }
            }
        }
        return Ok(Some(out));
    }
    if eff >= 1.0 {
        return Ok(Some(item.latent.clone()));
    }
    let blurred = if item.kind == Kind::Audio {
        blur_audio(&item.latent, item.t, DEFAULT_BLUR_FACTOR)?
    } else {
        blur_visual(&item.latent, item.t, item.h, item.w, DEFAULT_BLUR_FACTOR)?
    };
    Ok(Some(
        item.latent
            .iter()
            .zip(&blurred)
            .map(|(&v, &b)| eff * v + (1.0 - eff) * b)
            .collect(),
    ))
}

pub fn apply_mask(
    item: &mut Item,
    rgb_mask: &[u8],
    mask_w: usize,
    mask_h: usize,
    bg_retention: f32,
) -> Result<(), String> {
    if item.kind == Kind::Audio {
        return Err(fail(
            "apply_mask: audio RefMod does not accept a spatial mask",
        ));
    }
    validate_item(item, "apply_mask")?;
    if mask_w == 0
        || mask_h == 0
        || mask_w.checked_mul(mask_h).and_then(|n| n.checked_mul(3)) != Some(rgb_mask.len())
    {
        return Err(fail("apply_mask: invalid RGB mask dimensions"));
    }
    let bg = bg_retention.clamp(0.0, 1.0);
    let mut m_grid = vec![0.0f32; item.h * item.w];
    for oy in 0..item.h {
        let y0 = (oy * mask_h) / item.h;
        let y1 = ((oy + 1) * mask_h).div_ceil(item.h).max(y0 + 1);
        for ox in 0..item.w {
            let x0 = (ox * mask_w) / item.w;
            let x1 = ((ox + 1) * mask_w).div_ceil(item.w).max(x0 + 1);
            let mut sum = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = (y * mask_w + x) * 3;
                    sum += (0.299 * rgb_mask[idx] as f64
                        + 0.587 * rgb_mask[idx + 1] as f64
                        + 0.114 * rgb_mask[idx + 2] as f64)
                        / 255.0;
                }
            }
            let avg = (sum / ((y1 - y0) * (x1 - x0)) as f64) as f32;
            m_grid[oy * item.w + ox] = (bg + (1.0 - bg) * avg).clamp(0.0, 1.0);
        }
    }
    let blurred = blur_visual(&item.latent, item.t, item.h, item.w, DEFAULT_BLUR_FACTOR)?;
    let hw = item.h * item.w;
    let planes = LATENT_CHANNELS * item.t;
    for pl in 0..planes {
        let base = pl * hw;
        for p in 0..hw {
            item.latent[base + p] =
                m_grid[p] * item.latent[base + p] + (1.0 - m_grid[p]) * blurred[base + p];
        }
    }
    Ok(())
}

pub fn parse_spec(text: &str) -> Result<Spec, String> {
    if text.is_empty() {
        return Err(format!("refmod={text}: is empty"));
    }
    let sep = text.rfind(['/', '\\']);
    let base_start = sep.map(|i| i + 1).unwrap_or(0);
    let tail: Vec<&str> = text[base_start..].split(':').collect();
    if tail[0].is_empty() || tail.len() > 3 {
        return Err(format!(
            "refmod={text}: wanted <name|path>[:strength[:copies]]"
        ));
    }
    let path_end = base_start + tail[0].len();
    let mut spec = Spec {
        path: PathBuf::from(&text[..path_end]),
        ..Spec::default()
    };
    if tail.len() > 1 && !tail[1].is_empty() {
        let strength: f32 = tail[1]
            .parse()
            .map_err(|_| format!("refmod={text}: '{}' is not a number", tail[1]))?;
        if !strength.is_finite() {
            return Err(format!("refmod={text}: '{}' is not finite", tail[1]));
        }
        if !(0.0..=1.0).contains(&strength) {
            return Err(format!("refmod={text}: strength must be in [0, 1]"));
        }
        spec.strength = strength;
    }
    if tail.len() > 2 && !tail[2].is_empty() {
        let copies: i64 = tail[2]
            .parse()
            .map_err(|_| format!("refmod={text}: '{}' is not a whole number", tail[2]))?;
        if copies < 1 || copies > MAX_COPIES as i64 {
            return Err(format!("refmod={text}: copies must be in 1..10"));
        }
        spec.copies = copies as usize;
    }
    Ok(spec)
}

fn ensure_safetensors_ext(name: &str) -> String {
    if name.to_ascii_lowercase().ends_with(".safetensors") {
        name.to_string()
    } else {
        format!("{name}.safetensors")
    }
}

fn is_bare_filename(spec: &str) -> bool {
    if spec.is_empty() || spec == "." || spec == ".." {
        return false;
    }
    let p = Path::new(spec);
    if p.is_absolute() || p.parent().is_some_and(|q| !q.as_os_str().is_empty()) {
        return false;
    }
    if spec.contains('\\') || has_drive_prefix(spec) {
        return false;
    }
    true
}

fn has_drive_prefix(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

pub fn resolve_path(spec: &str, roots: &[PathBuf], emit_log: bool) -> Result<PathBuf, String> {
    if spec.is_empty() {
        return Err(fail("refmod path is empty"));
    }
    if spec == "." || spec == ".." {
        return Err(fail(format!("invalid refmod path '{spec}'")));
    }
    let p = PathBuf::from(spec);
    if !is_bare_filename(spec) {
        if emit_log {
            eprintln!("model refmod={} [path]", p.display());
        }
        return Ok(p);
    }
    let leaf = ensure_safetensors_ext(spec);
    let mut tried = Vec::new();
    for root in roots {
        let cand = root.join("refmods").join(&leaf);
        if cand.is_file() {
            if emit_log {
                eprintln!("model refmod={} [refmods]", cand.display());
            }
            return Ok(cand);
        }
        tried.push(format!("{}", cand.display()));
    }
    Err(format!(
        "refmod '{spec}' not found{}",
        if tried.is_empty() {
            " (set TELA_MODELS or pass --models)".to_string()
        } else {
            format!(" (searched: {})", tried.join(", "))
        }
    ))
}

pub fn resolve_save_path(
    out_spec: &str,
    explicit_models_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    if out_spec.is_empty() {
        return Err(fail("output path or name is empty"));
    }
    let p = PathBuf::from(out_spec);
    let drive_rel = has_drive_prefix(out_spec)
        && (out_spec.len() == 2 || !matches!(out_spec.as_bytes()[2], b'/' | b'\\'));
    if out_spec == "." || out_spec == ".." || drive_rel {
        return Err(fail(format!("invalid output path '{out_spec}'")));
    }
    if is_bare_filename(out_spec) {
        let dir = match explicit_models_dir {
            Some(dir) if !dir.as_os_str().is_empty() => dir.to_path_buf(),
            _ => match std::env::var_os("TELA_MODELS").filter(|v| !v.is_empty()) {
                Some(v) => PathBuf::from(v),
                None => match std::env::var_os("HOME").filter(|v| !v.is_empty()) {
                    Some(home) => PathBuf::from(home).join(".tela").join("models"),
                    None => {
                        return Err(fail(format!(
                            "cannot resolve $TELA_MODELS/refmods/ for bare name '{out_spec}'"
                        )))
                    }
                },
            },
        };
        return Ok(dir.join("refmods").join(ensure_safetensors_ext(out_spec)));
    }
    if p.extension().is_some() {
        Ok(p)
    } else {
        Ok(PathBuf::from(ensure_safetensors_ext(out_spec)))
    }
}

fn normalize_mode(mode: &str) -> String {
    match mode {
        "full" | "Full Reference" => "encode".into(),
        "pooled" | "Compressed Reference" => "training".into(),
        "" => "encode".into(),
        other => other.into(),
    }
}

fn parse_curve_json(entry: &Value) -> Option<CurveSpec> {
    if let Some(s) = entry.as_str() {
        return parse_legacy_curve(s);
    }
    let arr = entry.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let direction = parse_curve_direction(arr[0].as_str()?)?;
    let shape = parse_curve_shape(arr[1].as_str()?)?;
    let val = arr[2].as_f64()? as f32;
    if !val.is_finite() {
        return None;
    }
    Some(CurveSpec {
        direction,
        shape,
        value: val.clamp(0.0, 1.0),
        active: true,
    })
}

fn parse_config_into(item: &mut Item, meta: &Map<String, Value>) {
    let Some(value) = meta.get("refmod_config") else {
        return;
    };
    let cfg = match value {
        Value::String(s) => serde_json::from_str::<Value>(s).ok(),
        Value::Object(_) => Some(value.clone()),
        _ => None,
    };
    let Some(Value::Object(cfg)) = cfg else {
        return;
    };
    if let Some(r) = cfg.get("retention") {
        if let Some(v) = r.as_f64() {
            let v = v as f32;
            if v.is_finite() {
                item.retention = v.clamp(0.0, 1.0);
            }
        } else if let Some(s) = r.as_str() {
            if let Some(preset) = parse_retention_preset(s) {
                item.retention = preset;
            }
        }
    }
    if let Some(c) = cfg.get("curve") {
        if let Some(parsed) = parse_curve_json(c) {
            item.frame_curve = parsed;
        }
    }
    if let Some(c) = cfg.get("step_curve") {
        if let Some(parsed) = parse_curve_json(c) {
            item.step_curve = parsed;
        }
    }
}

fn str_or(obj: &Map<String, Value>, key: &str, fallback: &str) -> String {
    obj.get(key)
        .and_then(Value::as_str)
        .unwrap_or(fallback)
        .to_string()
}

fn int_or(obj: &Map<String, Value>, key: &str, fallback: i64) -> i64 {
    obj.get(key)
        .filter(|v| v.is_i64() || v.is_u64())
        .and_then(Value::as_i64)
        .unwrap_or(fallback)
}

fn item_metadata_json(item: &Item) -> Value {
    let mut meta = Map::new();
    meta.insert("name".into(), Value::String(item.name.clone()));
    meta.insert("kind".into(), Value::String(item.kind.name().into()));
    meta.insert("latent_h".into(), Value::from(item.h as u64));
    meta.insert("latent_w".into(), Value::from(item.w as u64));
    meta.insert("latent_t".into(), Value::from(item.t as u64));
    meta.insert(
        "mode".into(),
        Value::String(if item.mode.is_empty() {
            "encode".into()
        } else {
            item.mode.clone()
        }),
    );
    meta.insert("source".into(), Value::String(item.source.clone()));
    meta.insert(
        "source_shape".into(),
        Value::String(item.source_shape.clone()),
    );
    meta.insert("pool".into(), Value::String(item.pool.clone()));
    meta.insert("optimize_steps".into(), Value::from(item.optimize_steps));
    meta.insert(
        "tags".into(),
        Value::Array(item.tags.iter().cloned().map(Value::String).collect()),
    );
    meta.insert(
        "description".into(),
        Value::String(item.description.clone()),
    );
    meta.insert(
        "concept_type".into(),
        Value::String(if item.concept_type.is_empty() {
            "generic".into()
        } else {
            item.concept_type.clone()
        }),
    );
    meta.insert("_format_version".into(), Value::from(4));
    meta.insert(
        "sample_rate".into(),
        Value::from(if item.sample_rate > 0 {
            item.sample_rate as u64
        } else {
            DEFAULT_SAMPLE_RATE as u64
        }),
    );
    let mut cfg = Map::new();
    if item.retention < 0.9999 {
        cfg.insert("retention".into(), Value::from(item.retention as f64));
    }
    let curve_json = |c: &CurveSpec| {
        Value::Array(vec![
            Value::String(c.direction.name().into()),
            Value::String(c.shape.name().into()),
            Value::from(c.value as f64),
        ])
    };
    if item.frame_curve.active {
        cfg.insert("curve".into(), curve_json(&item.frame_curve));
    }
    if item.step_curve.active {
        cfg.insert("step_curve".into(), curve_json(&item.step_curve));
    }
    if !cfg.is_empty() {
        meta.insert(
            "refmod_config".into(),
            Value::String(serde_json::to_string(&Value::Object(cfg)).unwrap()),
        );
    }
    Value::Object(meta)
}

fn tensor_shape(st: &SafeTensors, name: &str, path: &Path) -> Result<Vec<usize>, String> {
    st.meta(name)
        .map(|m| m.shape.clone())
        .map_err(|e| fail(format!("{}: {e}", path.display())))
}

fn infer_kind(meta: &Map<String, Value>, shape: &[usize]) -> Result<Kind, String> {
    match str_or(meta, "kind", "").as_str() {
        "audio" => return Ok(Kind::Audio),
        "image" => return Ok(Kind::Image),
        "video" => return Ok(Kind::Video),
        _ => {}
    }
    match shape.len() {
        4 => Ok(Kind::Audio),
        5 => Ok(if shape[2] == 1 {
            Kind::Image
        } else {
            Kind::Video
        }),
        _ => Err(fail(
            "cannot infer RefMod kind from metadata or tensor shape",
        )),
    }
}

fn read_tensor(
    st: &SafeTensors,
    name: &str,
    path: &Path,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let meta = st
        .meta(name)
        .map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let bytes = st
        .bytes(name)
        .map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let expected = meta
        .numel()
        .checked_mul(meta.dtype.size())
        .ok_or_else(|| fail(format!("{}: {name}: tensor size overflow", path.display())))?;
    if bytes.len() != expected {
        return Err(fail(format!(
            "{}: {name}: tensor bytes {} disagree with shape {:?} and dtype {:?}",
            path.display(),
            bytes.len(),
            meta.shape,
            meta.dtype
        )));
    }
    let data = st
        .f32_any(name)
        .map_err(|e| fail(format!("{}: {e}", path.display())))?;
    Ok((data, meta.shape.clone()))
}

fn parse_item(
    meta: &Map<String, Value>,
    st: &SafeTensors,
    path: &Path,
    tensor_name: &str,
    fallback_name: &str,
) -> Result<Item, String> {
    let (latent, shape) = read_tensor(st, tensor_name, path)?;
    let kind = infer_kind(meta, &shape)?;
    let mut item = Item {
        kind,
        latent,
        ..Item::default()
    };
    if kind == Kind::Audio {
        if shape.len() != 4
            || shape[0] != 1
            || shape[1] != AUDIO_IN
            || shape[2] != AUDIO_STREAMS
            || shape[3] < 1
        {
            return Err(fail(format!(
                "{tensor_name}: expected audio tensor [1,32,2,T]"
            )));
        }
        item.t = shape[3];
        item.h = 0;
        item.w = 0;
    } else {
        if shape.len() != 5
            || shape[0] != 1
            || shape[1] != LATENT_CHANNELS
            || shape[2] < 1
            || shape[3] < 1
            || shape[4] < 1
            || shape[3] % PATCH != 0
            || shape[4] % PATCH != 0
        {
            return Err(fail(format!(
                "{tensor_name}: expected visual tensor [1,24,T,H,W] with even H/W"
            )));
        }
        if kind == Kind::Image && shape[2] != 1 {
            return Err(fail(format!(
                "{tensor_name}: image RefMod must have T == 1"
            )));
        }
        item.t = shape[2];
        item.h = shape[3];
        item.w = shape[4];
    }
    item.name = str_or(meta, "name", fallback_name);
    item.mode = normalize_mode(&str_or(meta, "mode", "encode"));
    item.source = str_or(meta, "source", "");
    item.source_shape = str_or(meta, "source_shape", "");
    item.pool = str_or(meta, "pool", "");
    item.optimize_steps = int_or(meta, "optimize_steps", 0);
    item.description = str_or(meta, "description", "");
    item.concept_type = str_or(
        meta,
        "concept_type",
        if kind == Kind::Audio {
            "voice"
        } else {
            "generic"
        },
    );
    item.sample_rate = int_or(meta, "sample_rate", DEFAULT_SAMPLE_RATE as i64).max(0) as usize;
    if let Some(tags) = meta.get("tags").and_then(Value::as_array) {
        item.tags = tags
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
    }
    parse_config_into(&mut item, meta);
    validate_item(&item, tensor_name)?;
    Ok(item)
}

fn read_meta_json(st: &SafeTensors, path: &Path) -> Result<Value, String> {
    if let Some(Value::Object(hdr)) = st
        .metadata()
        .map_err(|e| fail(format!("{}: {e}", path.display())))?
    {
        for key in [META_KEY, AUDIO_META_KEY] {
            if let Some(value) = hdr.get(key) {
                let text = value.as_str().ok_or_else(|| {
                    fail(format!(
                        "{}: malformed JSON in metadata key '{key}'",
                        path.display()
                    ))
                })?;
                let parsed: Value = serde_json::from_str(text).map_err(|_| {
                    fail(format!(
                        "{}: malformed JSON in metadata key '{key}'",
                        path.display()
                    ))
                })?;
                if !parsed.is_object() {
                    return Err(fail(format!(
                        "{}: malformed JSON in metadata key '{key}'",
                        path.display()
                    )));
                }
                return Ok(parsed);
            }
        }
    }
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let sidecar = parent.join(format!("{stem}.json"));
    if sidecar.is_file() {
        if let Ok(text) = std::fs::read_to_string(&sidecar) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
                if parsed.is_object() {
                    return Ok(parsed);
                }
            }
        }
    }
    Err(fail(format!(
        "{}: missing RefMod metadata (header '{META_KEY}' or sidecar .json)",
        path.display()
    )))
}

pub fn load(path: &Path, filter: ComponentFilter) -> Result<Vec<Item>, String> {
    let st = SafeTensors::open(path)
        .map_err(|e| fail(format!("cannot load {}: {e}", path.display())))?;
    let meta_val = read_meta_json(&st, path)?;
    let meta = meta_val.as_object().ok_or_else(|| {
        fail(format!(
            "{}: RefMod metadata must be an object",
            path.display()
        ))
    })?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();
    if str_or(meta, "kind", "") == "bundle" {
        if int_or(meta, "_format_version", 0) != 5 {
            return Err(fail(format!(
                "{}: unsupported RefMod bundle _format_version (expected 5)",
                path.display()
            )));
        }
        let members = meta
            .get("members")
            .and_then(Value::as_array)
            .filter(|m| !m.is_empty() && m.len() <= MAX_BUNDLE_MEMBERS)
            .ok_or_else(|| {
                fail(format!(
                    "{}: RefMod bundle must contain 1..256 members",
                    path.display()
                ))
            })?;
        let mut items = Vec::new();
        for (i, member) in members.iter().enumerate() {
            let member = member
                .as_object()
                .ok_or_else(|| fail(format!("{}: malformed bundle member {i}", path.display())))?;
            let tname = format!("ref_{i}");
            let shape = tensor_shape(&st, &tname, path)?;
            let kind = infer_kind(member, &shape)?;
            if !passes_filter(kind, filter) {
                continue;
            }
            let fallback = format!("{fallback_name}_{i}");
            items.push(parse_item(member, &st, path, &tname, &fallback)?);
        }
        return Ok(items);
    }
    let shape = tensor_shape(&st, "latent", path)?;
    let kind = infer_kind(meta, &shape)?;
    if !passes_filter(kind, filter) {
        return Ok(Vec::new());
    }
    Ok(vec![parse_item(meta, &st, path, "latent", &fallback_name)?])
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_raw = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp_raw == 0xff {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7c00 | ((mant >> 13) as u16).max(1)
        };
    }
    let exp = exp_raw - 127 + 15;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let man = mant | 0x800000;
        let shift = (14 - exp) as u32;
        let half = man >> shift;
        let rem = man & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let mut h = half as u16;
        if rem > halfway || (rem == halfway && (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut h = ((exp as u32) << 10 | (mant >> 13)) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h = h.wrapping_add(1);
    }
    sign | h
}

fn f32_to_bf16(x: f32) -> u16 {
    if x.is_nan() {
        return ((x.to_bits() >> 16) as u16) | 1;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

fn dtype_str(dtype: Dtype) -> Result<&'static str, String> {
    match dtype {
        Dtype::F32 => Ok("F32"),
        Dtype::F16 => Ok("F16"),
        Dtype::BF16 => Ok("BF16"),
        _ => Err(fail(
            "unsupported RefMod save dtype (must be F32, F16, or BF16)",
        )),
    }
}

fn encode_floats(src: &[f32], dtype: Dtype) -> Result<Vec<u8>, String> {
    match dtype {
        Dtype::F32 => {
            let mut out = Vec::with_capacity(src.len() * 4);
            for v in src {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for v in src {
                out.extend_from_slice(&f32_to_f16(*v).to_le_bytes());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for v in src {
                out.extend_from_slice(&f32_to_bf16(*v).to_le_bytes());
            }
            Ok(out)
        }
        _ => Err(fail(
            "unsupported RefMod save dtype (must be F32, F16, or BF16)",
        )),
    }
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TensorSpec {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: usize,
}

pub fn save(path: &Path, items: &[Item], bundle_name: &str, dtype: Dtype) -> Result<(), String> {
    if items.is_empty() || items.len() > MAX_BUNDLE_MEMBERS {
        return Err(fail("save requires 1..256 items"));
    }
    dtype_str(dtype)?;
    for (i, item) in items.iter().enumerate() {
        validate_item(item, &format!("item {i}"))?;
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();
    let mut specs = Vec::with_capacity(items.len());
    let meta = if items.len() == 1 {
        let item = &items[0];
        let shape = if item.kind == Kind::Audio {
            vec![1, AUDIO_IN, AUDIO_STREAMS, item.t]
        } else {
            vec![1, LATENT_CHANNELS, item.t, item.h, item.w]
        };
        specs.push(TensorSpec {
            name: "latent".into(),
            dtype,
            shape,
            bytes: item.latent.len() * dtype.size(),
        });
        let mut m = item_metadata_json(item);
        if let Value::Object(obj) = &mut m {
            if str_or(obj, "name", "").is_empty() {
                obj.insert("name".into(), Value::String(stem));
            }
        }
        m
    } else {
        let mut members = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let tname = format!("ref_{i}");
            let shape = if item.kind == Kind::Audio {
                vec![1, AUDIO_IN, AUDIO_STREAMS, item.t]
            } else {
                vec![1, LATENT_CHANNELS, item.t, item.h, item.w]
            };
            specs.push(TensorSpec {
                name: tname.clone(),
                dtype,
                shape,
                bytes: item.latent.len() * dtype.size(),
            });
            let mut m = item_metadata_json(item);
            if let Value::Object(obj) = &mut m {
                if str_or(obj, "name", "").is_empty() {
                    obj.insert("name".into(), Value::String(tname));
                }
            }
            members.push(m);
        }
        let mut m = Map::new();
        m.insert("_format_version".into(), Value::from(5));
        m.insert("kind".into(), Value::String("bundle".into()));
        m.insert(
            "name".into(),
            Value::String(if bundle_name.is_empty() {
                stem
            } else {
                bundle_name.to_string()
            }),
        );
        m.insert("members".into(), Value::Array(members));
        Value::Object(m)
    };
    let meta_text = serde_json::to_string(&meta)
        .map_err(|e| fail(format!("cannot serialize RefMod metadata: {e}")))?;
    let mut header = String::from("{\"__metadata__\":{");
    header.push_str(&serde_json::to_string(META_KEY).unwrap());
    header.push(':');
    header.push_str(&serde_json::to_string(&meta_text).unwrap());
    header.push('}');
    let mut offset = 0usize;
    for spec in &specs {
        header.push(',');
        header.push_str(&serde_json::to_string(&spec.name).unwrap());
        header.push_str(&format!(
            ":{{\"dtype\":\"{}\",\"shape\":[",
            dtype_str(spec.dtype)?
        ));
        for (i, d) in spec.shape.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&d.to_string());
        }
        header.push_str(&format!(
            "],\"data_offsets\":[{},{}]}}",
            offset,
            offset + spec.bytes
        ));
        offset += spec.bytes;
    }
    header.push('}');
    let padded = header.len().div_ceil(8) * 8;
    header.extend(std::iter::repeat_n(' ', padded - header.len()));

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| fail(format!("cannot create {}: {e}", parent.display())))?;
    }
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}.{}", std::process::id(), seq));
    let tmp = PathBuf::from(tmp_os);
    let write_result = (|| -> Result<(), String> {
        use std::io::Write;
        let file = std::fs::File::create(&tmp)
            .map_err(|e| fail(format!("cannot open {} for write: {e}", tmp.display())))?;
        let mut writer = std::io::BufWriter::new(file);
        writer
            .write_all(&(padded as u64).to_le_bytes())
            .and_then(|_| writer.write_all(header.as_bytes()))
            .map_err(|_| fail(format!("failed writing {}", tmp.display())))?;
        for item in items {
            let bytes = encode_floats(&item.latent, dtype)?;
            writer
                .write_all(&bytes)
                .map_err(|_| fail(format!("failed writing {}", tmp.display())))?;
        }
        writer
            .flush()
            .map_err(|_| fail(format!("failed writing {}", tmp.display())))?;
        writer
            .get_ref()
            .sync_all()
            .map_err(|_| fail(format!("failed syncing {}", tmp.display())))?;
        Ok(())
    })();
    if let Err(e) = write_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(fail(format!("cannot replace {}: {e}", path.display())));
    }
    Ok(())
}

/// Visual RefMod time span in H3 frame units (image=1, video=sum of frame spans).
pub fn visual_time_span(item: &Item) -> f64 {
    if item.kind == Kind::Image {
        1.0
    } else {
        latent_start(item.t) as f64 * (5.0 / 3.0)
    }
}

pub fn round_up_frames(frames: usize) -> usize {
    let rem = (5 + 17 - frames % 17) % 17;
    frames.saturating_add(rem)
}

/// Short-edge megapixel equivalent used for `:max` reference sizing.
pub fn ref_short_edge_megapixels(width: usize, height: usize, max_short_edge: usize) -> f64 {
    if width == 0 || height == 0 || max_short_edge == 0 {
        return 0.0;
    }
    let short = width.min(height);
    if short <= max_short_edge {
        return (width as f64 * height as f64) / (1024.0 * 1024.0);
    }
    let scale = max_short_edge as f64 / short as f64;
    (width as f64 * scale * height as f64 * scale) / (1024.0 * 1024.0)
}

/// Re-export of f16->f32 for tests and callers that verify stored dtypes.
pub fn decode_f16(h: u16) -> f32 {
    f16_to_f32(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::bf16_to_f32;
    use std::sync::atomic::AtomicUsize;

    static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn test_dir(name: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("tmp")
            .join("refmod-tests")
            .join(format!("{name}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn image_item(name: &str) -> Item {
        Item {
            kind: Kind::Image,
            t: 1,
            h: 2,
            w: 2,
            latent: (0..96).map(|i| i as f32 * 0.25 - 4.0).collect(),
            name: name.into(),
            ..Item::default()
        }
    }

    fn video_item(name: &str, t: usize) -> Item {
        Item {
            kind: Kind::Video,
            t,
            h: 2,
            w: 2,
            latent: (0..24 * t * 4).map(|i| i as f32 * 0.125 - 2.0).collect(),
            name: name.into(),
            ..Item::default()
        }
    }

    fn audio_item(name: &str, t: usize) -> Item {
        Item {
            kind: Kind::Audio,
            t,
            h: 0,
            w: 0,
            latent: (0..64 * t).map(|i| i as f32 * 0.01).collect(),
            name: name.into(),
            ..Item::default()
        }
    }

    #[test]
    fn curve_math_matches_reference_formulas() {
        use CurveShape::*;
        assert_eq!(ease(Linear, 0.25), 0.25);
        assert_eq!(ease(Ease, 0.25), 0.15625);
        assert!((ease(Sigmoid, 0.5) - 0.5).abs() < 1e-12);
        assert!((ease(Tanh, 0.5) - 0.5).abs() < 1e-12);
        assert_eq!(ease(Quadratic, 0.25), 0.0625);
        assert_eq!(ease(Cubic, 0.25), 0.015625);
        assert!((ease(Exponential, 1.0) - 1.0).abs() < 1e-12);
        assert_eq!(ease(Stair, 0.24), 0.0);
        assert!((ease(Stair, 0.25) - 1.0 / 3.0).abs() < 1e-12);
        assert!((ease(Stair, 0.5) - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(ease(Stair, 0.75), 1.0);
        assert_eq!(ease(Elastic, 0.0), 0.0);
        assert_eq!(ease(Elastic, 1.0), 1.0);
        assert!(ease(Elastic, 0.2) > 0.0 && ease(Elastic, 0.2) < 2.0);
        assert_eq!(ease(Bump, 0.0), 0.0);
        assert_eq!(ease(Bump, 0.5), 1.0);
        assert_eq!(ease(Dip, 0.0), 1.0);
        assert_eq!(ease(Dip, 0.5), 0.0);
        for (text, dir) in [
            ("constant", CurveDirection::Constant),
            ("concept_at_start", CurveDirection::ConceptAtStart),
            ("decrease", CurveDirection::ConceptAtStart),
            ("concept_at_middle", CurveDirection::ConceptAtMiddle),
            ("concept_at_end", CurveDirection::ConceptAtEnd),
            ("increase", CurveDirection::ConceptAtEnd),
            ("concept_at_ends", CurveDirection::ConceptAtEnds),
            ("DECREASE", CurveDirection::ConceptAtStart),
        ] {
            assert_eq!(parse_curve_direction(text), Some(dir), "{text}");
        }
        assert_eq!(parse_curve_direction("bogus"), None);
        assert_eq!(parse_curve_shape("SIGMOID"), Some(Sigmoid));
        assert_eq!(parse_curve_shape("bogus"), None);
        for (text, value) in [
            ("fully_preserved", 1.0),
            ("partially_preserved", 0.7),
            ("attribute_transfer", 0.4),
            ("weak_reference", 0.15),
        ] {
            assert_eq!(parse_retention_preset(text), Some(value));
        }
        assert_eq!(parse_retention_preset("other"), None);
        let c = CurveSpec {
            direction: CurveDirection::ConceptAtEnd,
            shape: Linear,
            value: 0.8,
            active: true,
        };
        assert!((curve_value_at(&c, 0.25) - 0.2).abs() < 1e-6);
        let c = CurveSpec {
            direction: CurveDirection::ConceptAtStart,
            ..c
        };
        assert!((curve_value_at(&c, 0.25) - 0.6).abs() < 1e-6);
        let c = CurveSpec {
            direction: CurveDirection::ConceptAtMiddle,
            ..c
        };
        assert!((curve_value_at(&c, 0.25) - 0.4).abs() < 1e-6);
        let c = CurveSpec {
            direction: CurveDirection::ConceptAtEnds,
            ..c
        };
        assert!((curve_value_at(&c, 0.25) - 0.4).abs() < 1e-6);
        let c = CurveSpec {
            direction: CurveDirection::Constant,
            shape: Linear,
            value: 0.3,
            active: true,
        };
        assert_eq!(curve_value_at(&c, 0.9), 0.3);
        let inactive = CurveSpec { active: false, ..c };
        assert_eq!(curve_value_at(&inactive, 0.9), 1.0);
        let const_curve = CurveSpec {
            direction: CurveDirection::Constant,
            shape: Linear,
            value: 0.5,
            active: true,
        };
        assert_eq!(curve_strengths(&const_curve, 4), vec![0.5; 4]);
        let full = CurveSpec {
            value: 1.0,
            ..const_curve
        };
        assert!(curve_strengths(&full, 4).is_empty());
        let ramp = CurveSpec {
            direction: CurveDirection::ConceptAtEnd,
            shape: CurveShape::Linear,
            value: 1.0,
            active: true,
        };
        assert_eq!(curve_strengths(&ramp, 3), vec![0.0, 0.5, 1.0]);
        assert!(curve_strengths(&ramp, 1).is_empty());
        assert!(curve_strengths(&inactive, 4).is_empty());
        assert!(parse_legacy_curve("flat").unwrap().active);
        assert_eq!(
            parse_legacy_curve("fade_in").unwrap().direction,
            CurveDirection::ConceptAtEnd
        );
        assert_eq!(
            parse_legacy_curve("fade_out").unwrap().direction,
            CurveDirection::ConceptAtStart
        );
        assert_eq!(parse_legacy_curve("bump").unwrap().shape, CurveShape::Bump);
        assert_eq!(parse_legacy_curve("dip").unwrap().shape, CurveShape::Dip);
        assert!(parse_legacy_curve("nope").is_none());
    }

    #[test]
    fn blur_matches_reference_area_pool_and_linear_upsample() {
        let t = 1;
        let (h, w) = (4usize, 4usize);
        let pattern = [
            0.0f32, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0, 8.0, 8.0, 12.0, 12.0, 8.0, 8.0, 12.0, 12.0,
        ];
        let mut latent = vec![0.0f32; 24 * h * w];
        latent[h * w..2 * h * w].copy_from_slice(&pattern);
        let out = blur_visual(&latent, t, h, w, 2).unwrap();
        let expected = [
            0.0f32, 1.0, 3.0, 4.0, 2.0, 3.0, 5.0, 6.0, 6.0, 7.0, 9.0, 10.0, 8.0, 9.0, 11.0, 12.0,
        ];
        assert_eq!(&out[h * w..2 * h * w], &expected);
        assert!(out[..h * w].iter().all(|&v| v == 0.0));
        assert!(out[2 * h * w..].iter().all(|&v| v == 0.0));

        // factor=8 on 2x2 averages the whole plane to a constant.
        let mut latent = vec![0.0f32; 24 * 4];
        latent[4..8].copy_from_slice(&[0.0, 1.0, 2.0, 3.0]);
        let out = blur_visual(&latent, 1, 2, 2, 8).unwrap();
        assert_eq!(&out[4..8], &[1.5, 1.5, 1.5, 1.5]);
        assert_eq!(&out[0..4], &[0.0; 4]);
        // factor=1 is identity.
        let mut latent: Vec<f32> = (0..24 * 4).map(|i| i as f32).collect();
        let out = blur_visual(&latent, 1, 2, 2, 1).unwrap();
        assert_eq!(out, latent);
        // t planes are handled independently in channel-major order.
        latent[24 * 4 - 4..].copy_from_slice(&[4.0, 4.0, 4.0, 4.0]);
        let out = blur_visual(&latent, 1, 2, 2, 1).unwrap();
        assert_eq!(out, latent);
        assert!(blur_visual(&latent[..10], 1, 2, 2, 8).is_err());
        assert!(blur_visual(&latent, 1, 2, 2, 0).is_err());
    }

    #[test]
    fn audio_blur_and_weaken_match_reference() {
        // t=8, factor=8 -> one pooled step per row, replicated to 8 steps.
        let mut item = audio_item("voice", 8);
        item.latent = (0..64 * 8).map(|i| (i % 8) as f32).collect();
        let blurred = blur_audio(&item.latent, 8, 8).unwrap();
        for r in 0..64 {
            let base = r * 8;
            for k in 0..8 {
                assert!((blurred[base + k] - 3.5).abs() < 1e-6);
            }
        }
        let one = audio_item("one", 1);
        assert_eq!(blur_audio(&one.latent, 1, 8).unwrap(), one.latent);
        assert!(blur_audio(&one.latent[..3], 1, 8).is_err());

        // weaken blends frame-wise with curve weights.
        let mut item = video_item("v", 4);
        item.frame_curve = CurveSpec {
            direction: CurveDirection::ConceptAtEnd,
            shape: CurveShape::Linear,
            value: 1.0,
            active: true,
        };
        let out = weaken(&item, 0.5, None).unwrap().unwrap();
        let blurred = blur_visual(&item.latent, 4, 2, 2, 8).unwrap();
        let weights = [0.0f32, 1.0 / 6.0, 1.0 / 3.0, 0.5];
        for c in 0..24 {
            for (k, w) in weights.iter().enumerate() {
                let base = (c * 4 + k) * 4;
                for p in 0..4 {
                    let expected = w * item.latent[base + p] + (1.0 - w) * blurred[base + p];
                    assert!((out[base + p] - expected).abs() < 1e-5, "c={c} k={k} p={p}");
                }
            }
        }
        // strength 0 and retention 0 disable the block.
        assert!(weaken(&item, 0.0, None).unwrap().is_none());
        let mut zero_ret = item.clone();
        zero_ret.retention = 0.0;
        assert!(weaken(&zero_ret, 1.0, None).unwrap().is_none());
        // strength 1 retention 1 with no weakening curve returns the original.
        let plain = video_item("plain", 2);
        assert_eq!(weaken(&plain, 1.0, None).unwrap().unwrap(), plain.latent);
        // global blend for a plain image at half strength.
        let img = image_item("img");
        let out = weaken(&img, 0.5, None).unwrap().unwrap();
        let blurred = blur_visual(&img.latent, 1, 2, 2, 8).unwrap();
        for i in 0..img.latent.len() {
            let expected = 0.5 * img.latent[i] + 0.5 * blurred[i];
            assert!((out[i] - expected).abs() < 1e-6);
        }
        // Image curve with non-constant direction caps effective strength.
        let mut curve_img = img.clone();
        curve_img.frame_curve = CurveSpec {
            direction: CurveDirection::ConceptAtStart,
            shape: CurveShape::Linear,
            value: 0.25,
            active: true,
        };
        let out = weaken(&curve_img, 1.0, None).unwrap().unwrap();
        for i in 0..curve_img.latent.len() {
            let expected = 0.25 * curve_img.latent[i] + 0.75 * blurred[i];
            assert!((out[i] - expected).abs() < 1e-6);
        }
        curve_img.frame_curve.value = 0.0;
        assert!(weaken(&curve_img, 1.0, None).unwrap().is_none());
        // Override curve takes precedence over the item's curve.
        let override_curve = CurveSpec {
            direction: CurveDirection::ConceptAtEnd,
            shape: CurveShape::Linear,
            value: 1.0,
            active: true,
        };
        let mut plain_ret = plain.clone();
        plain_ret.retention = 0.5;
        let out = weaken(&plain_ret, 1.0, Some(&override_curve))
            .unwrap()
            .unwrap();
        let blurred = blur_visual(&plain.latent, 2, 2, 2, 8).unwrap();
        let weights = [0.0f32, 0.5];
        for c in 0..24 {
            for (k, w) in weights.iter().enumerate() {
                let base = (c * 2 + k) * 4;
                for p in 0..4 {
                    let expected = w * plain.latent[base + p] + (1.0 - w) * blurred[base + p];
                    assert!((out[base + p] - expected).abs() < 1e-6);
                }
            }
        }
        // All weights reached 1 -> unmodified latent.
        let mut flat = video_item("flat", 2);
        flat.frame_curve = CurveSpec {
            direction: CurveDirection::ConceptAtEnds,
            shape: CurveShape::Linear,
            value: 1.0,
            active: true,
        };
        flat.retention = 1.0;
        assert_eq!(weaken(&flat, 1.0, None).unwrap().unwrap(), flat.latent);
    }

    #[test]
    fn mask_uses_rgb_luma_area_pool_and_blends_with_blur() {
        let item = image_item("masked");
        let blurred = blur_visual(&item.latent, 1, 2, 2, 8).unwrap();
        // All-white mask keeps the latent untouched.
        let white = vec![255u8; 3];
        let mut white_item = item.clone();
        apply_mask(&mut white_item, &white, 1, 1, 0.0).unwrap();
        assert_eq!(white_item.latent, item.latent);
        for i in 0..item.latent.len() {
            assert!((white_item.latent[i] - item.latent[i]).abs() < 1e-6);
        }
        // All-black mask with bg=0 leaves only the blurred latent.
        let black = vec![0u8; 3];
        let mut black_item = item.clone();
        apply_mask(&mut black_item, &black, 1, 1, 0.0).unwrap();
        assert_eq!(black_item.latent, blurred);
        // All-black mask with bg=1 keeps the original.
        let mut black_bg = item.clone();
        apply_mask(&mut black_bg, &black, 1, 1, 1.0).unwrap();
        assert_eq!(black_bg.latent, item.latent);
        // Red luma is 0.299.
        let red = vec![255u8, 0, 0];
        let mut red_item = item.clone();
        apply_mask(&mut red_item, &red, 1, 1, 0.0).unwrap();
        let m = 0.299f32;
        for i in 0..item.latent.len() {
            let expected = m * item.latent[i] + (1.0 - m) * blurred[i];
            assert!((red_item.latent[i] - expected).abs() < 1e-5, "i={i}");
        }
        // Background retention mixes with the mask coverage.
        let mut red_bg = item.clone();
        apply_mask(&mut red_bg, &red, 1, 1, 0.2).unwrap();
        let m = 0.2 + 0.8 * 0.299;
        for i in 0..item.latent.len() {
            let expected = m * item.latent[i] + (1.0 - m) * blurred[i];
            assert!((red_bg.latent[i] - expected).abs() < 1e-5);
        }
        // 2x2 mask aligns cell-wise with the 2x2 latent.
        let mask: Vec<u8> = vec![255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 255, 255];
        let mut split = item.clone();
        apply_mask(&mut split, &mask, 2, 2, 0.0).unwrap();
        let hw = 4usize;
        for c in 0..24 {
            let base = c * hw;
            let bg_mean = blurred[base];
            for p in 0..4 {
                let mm = if p == 0 || p == 3 { 1.0 } else { 0.0 };
                let expected = mm * item.latent[base + p] + (1.0 - mm) * bg_mean;
                assert!((split.latent[base + p] - expected).abs() < 1e-5);
            }
        }
        // Audio and wrong mask sizes are rejected.
        let mut audio = audio_item("a", 2);
        assert!(apply_mask(&mut audio, &white, 1, 1, 0.0).is_err());
        let mut bad = item.clone();
        assert!(apply_mask(&mut bad, &[0u8; 5], 1, 1, 0.0).is_err());
        assert!(apply_mask(&mut bad, &white, 0, 1, 0.0).is_err());
    }

    #[test]
    fn spec_parsing_handles_paths_spaces_and_rejects_bad_values() {
        let s = parse_spec("my folder/ref clip.safetensors:0.5:3").unwrap();
        assert_eq!(s.path, PathBuf::from("my folder/ref clip.safetensors"));
        assert_eq!(s.strength, 0.5);
        assert_eq!(s.copies, 3);
        assert_eq!(s.filter, ComponentFilter::All);
        let s = parse_spec("hero").unwrap();
        assert_eq!(s.path, PathBuf::from("hero"));
        assert_eq!(s.strength, 1.0);
        assert_eq!(s.copies, 1);
        let s = parse_spec("dir/hero:0.25").unwrap();
        assert_eq!(s.path, PathBuf::from("dir/hero"));
        assert_eq!(s.strength, 0.25);
        assert_eq!(s.copies, 1);
        let s = parse_spec("dir/hero::4").unwrap();
        assert_eq!(s.strength, 1.0);
        assert_eq!(s.copies, 4);
        let s = parse_spec("dir/hero:0.1:").unwrap();
        assert_eq!(s.strength, 0.1);
        assert_eq!(s.copies, 1);
        let s = parse_spec(r"C:\clips\a b.safetensors:0.75:2").unwrap();
        assert_eq!(s.path, PathBuf::from(r"C:\clips\a b.safetensors"));
        for bad in [
            "",
            ":0.5",
            "a:0.5:2:1",
            "a:-0.1",
            "a:1.01",
            "a:NaN",
            "a:inf",
            "a:abc",
            "a:0.5:0",
            "a:0.5:11",
            "a:0.5:x",
            "a:0.5:1.5",
        ] {
            assert!(parse_spec(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn path_resolution_follows_refmods_folder_and_models_dir() {
        let dir = test_dir("resolve");
        let models = dir.join("models");
        let refmods = models.join("refmods");
        std::fs::create_dir_all(&refmods).unwrap();
        let file = refmods.join("hero.safetensors");
        std::fs::write(&file, b"x").unwrap();
        let roots = vec![models.clone()];
        assert_eq!(resolve_path("hero", &roots, false).unwrap(), file.clone());
        assert_eq!(
            resolve_path("hero.safetensors", &roots, false).unwrap(),
            file
        );
        let err = resolve_path("missing", &roots, false).unwrap_err();
        assert!(
            err.contains("not found") && err.contains("refmods"),
            "{err}"
        );
        let explicit = dir.join("explicit path.safetensors");
        assert_eq!(
            resolve_path(explicit.to_str().unwrap(), &roots, false).unwrap(),
            explicit
        );
        assert!(resolve_path(".", &roots, false).is_err());
        assert!(resolve_path("..", &roots, false).is_err());
        assert!(resolve_path("", &roots, false).is_err());

        assert_eq!(
            resolve_save_path("hero", Some(&models)).unwrap(),
            models.join("refmods").join("hero.safetensors")
        );
        assert_eq!(
            resolve_save_path("hero.SAFETENSORS", Some(&models)).unwrap(),
            models.join("refmods").join("hero.SAFETENSORS")
        );
        assert_eq!(
            resolve_save_path("out/clip", Some(&models)).unwrap(),
            PathBuf::from("out/clip.safetensors")
        );
        assert_eq!(
            resolve_save_path("out/clip.bin", Some(&models)).unwrap(),
            PathBuf::from("out/clip.bin")
        );
        assert!(resolve_save_path("", Some(&models)).is_err());
        assert!(resolve_save_path(".", Some(&models)).is_err());
        assert!(resolve_save_path("..", Some(&models)).is_err());
    }

    #[test]
    fn v4_save_load_roundtrips_metadata_tensor_and_dtypes() {
        let dir = test_dir("v4");
        let path = dir.join("hero image.safetensors");
        let mut item = image_item("hero image");
        item.description = "a red fox".into();
        item.tags = vec!["fox".into(), "red".into()];
        item.concept_type = "character".into();
        item.source = "image".into();
        item.source_shape = "1x8x8".into();
        item.pool = "mean".into();
        item.optimize_steps = 12;
        item.retention = 0.7;
        item.frame_curve = CurveSpec {
            direction: CurveDirection::ConceptAtStart,
            shape: CurveShape::Ease,
            value: 0.8,
            active: true,
        };
        item.step_curve = CurveSpec {
            direction: CurveDirection::Constant,
            shape: CurveShape::Sigmoid,
            value: 0.5,
            active: true,
        };
        save(&path, &[item.clone()], "", Dtype::F32).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let md = st.metadata().unwrap().unwrap();
        let meta_text = md.get(META_KEY).unwrap().as_str().unwrap();
        let meta: Value = serde_json::from_str(meta_text).unwrap();
        assert_eq!(meta["_format_version"], 4);
        assert_eq!(meta["name"], "hero image");
        assert_eq!(meta["kind"], "image");
        assert_eq!(meta["latent_h"], 2);
        assert_eq!(meta["latent_w"], 2);
        assert_eq!(meta["latent_t"], 1);
        assert_eq!(meta["mode"], "encode");
        assert_eq!(meta["source"], "image");
        assert_eq!(meta["source_shape"], "1x8x8");
        assert_eq!(meta["pool"], "mean");
        assert_eq!(meta["optimize_steps"], 12);
        assert_eq!(meta["description"], "a red fox");
        assert_eq!(meta["concept_type"], "character");
        assert_eq!(meta["sample_rate"], 32000);
        let cfg: Value = serde_json::from_str(meta["refmod_config"].as_str().unwrap()).unwrap();
        assert!((cfg["retention"].as_f64().unwrap() - 0.7).abs() < 1e-6);
        assert_eq!(
            cfg["curve"],
            serde_json::json!(["concept_at_start", "ease", 0.8f32 as f64])
        );
        assert_eq!(
            cfg["step_curve"],
            serde_json::json!(["constant", "sigmoid", 0.5f32 as f64])
        );
        let tmeta = st.meta("latent").unwrap();
        assert_eq!(tmeta.dtype, Dtype::F32);
        assert_eq!(tmeta.shape, vec![1, 24, 1, 2, 2]);
        let loaded = load(&path, ComponentFilter::All).unwrap();
        assert_eq!(loaded.len(), 1);
        let got = &loaded[0];
        assert_eq!(got.kind, Kind::Image);
        assert_eq!((got.t, got.h, got.w), (1, 2, 2));
        assert_eq!(got.latent, item.latent);
        assert_eq!(got.name, "hero image");
        assert_eq!(got.description, "a red fox");
        assert_eq!(got.tags, vec!["fox".to_string(), "red".to_string()]);
        assert_eq!(got.concept_type, "character");
        assert_eq!(got.retention, 0.7);
        assert_eq!(got.frame_curve, item.frame_curve);
        assert_eq!(got.step_curve, item.step_curve);
        assert_eq!(load(&path, ComponentFilter::Visual).unwrap().len(), 1);
        assert!(load(&path, ComponentFilter::Audio).unwrap().is_empty());

        // Empty name takes the output file stem.
        let fallback = dir.join("fallback_name.safetensors");
        let mut unnamed = image_item("");
        unnamed.frame_curve = CurveSpec::default();
        unnamed.step_curve = CurveSpec::default();
        unnamed.retention = 1.0;
        save(&fallback, &[unnamed.clone()], "", Dtype::F32).unwrap();
        let loaded = load(&fallback, ComponentFilter::All).unwrap();
        assert_eq!(loaded[0].name, "fallback_name");
        assert_eq!(
            load(&fallback, ComponentFilter::All).unwrap()[0].latent,
            unnamed.latent
        );
        let md = SafeTensors::open(&fallback)
            .unwrap()
            .metadata()
            .unwrap()
            .unwrap();
        let meta: Value =
            serde_json::from_str(md.get(META_KEY).unwrap().as_str().unwrap()).unwrap();
        assert_eq!(meta["name"], "fallback_name");
        assert!(meta.get("refmod_config").is_none());

        // Overwrite atomically replaces the old payload.
        let mut second = unnamed;
        second.latent = vec![42.0; 96];
        save(&fallback, &[second], "", Dtype::F32).unwrap();
        assert!(load(&fallback, ComponentFilter::All).unwrap()[0]
            .latent
            .iter()
            .all(|&v| v == 42.0));
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn half_and_bf16_storage_roundtrip() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f32_to_f16(1e30), 0x7c00);
        // Round-to-nearest-even ties.
        let one = 1.0f32.to_bits();
        let halfway_even = f32::from_bits(one + (1 << 12)); // 1 + 2^-11
        assert_eq!(f32_to_f16(halfway_even), 0x3c00);
        let halfway_odd = f32::from_bits(one + (1 << 13) + (1 << 12));
        assert_eq!(f32_to_f16(halfway_odd), 0x3c02 - 0x0);
        // Subnormal roundtrip.
        for h in [0x0001u16, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff] {
            let f = f16_to_f32(h);
            assert!(f.is_finite());
        }
        assert!(f32_to_f16(f32::NAN) & 0x7c00 == 0x7c00);
        assert!(f32_to_f16(f32::NAN) & 0x03ff != 0);

        // bf16 ties to even.
        let one = 1.0f32.to_bits();
        let bf_half_even = f32::from_bits(one + 0x8000);
        assert_eq!(f32_to_bf16(bf_half_even), 0x3f80);
        let bf_half_odd = f32::from_bits(one + 0x10000 + 0x8000);
        assert_eq!(f32_to_bf16(bf_half_odd), 0x3f82);
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0078125)), 1.0078125);

        let dir = test_dir("dtypes");
        let values: Vec<f32> = (0..96)
            .map(|i| match i % 8 {
                0 => 0.0,
                1 => 0.5,
                2 => -1.25,
                3 => 2.0,
                4 => -0.125,
                5 => 3.5,
                6 => -4.0,
                _ => 0.75,
            })
            .collect();
        let mut item = image_item("dtype");
        item.latent = values.clone();
        for (dtype, name, tol) in [(Dtype::F16, "F16", 1e-3f32), (Dtype::BF16, "BF16", 1e-2f32)] {
            let path = dir.join(format!("{name}.safetensors"));
            save(&path, &[item.clone()], "", dtype).unwrap();
            let st = SafeTensors::open(&path).unwrap();
            assert_eq!(st.meta("latent").unwrap().dtype, dtype);
            let md = st.metadata().unwrap().unwrap();
            let meta: Value =
                serde_json::from_str(md.get(META_KEY).unwrap().as_str().unwrap()).unwrap();
            assert_eq!(meta["_format_version"], 4);
            let loaded = load(&path, ComponentFilter::All).unwrap();
            assert_eq!(loaded[0].latent.len(), values.len());
            for (a, b) in loaded[0].latent.iter().zip(&values) {
                assert!((a - b).abs() <= tol, "{name}: {a} vs {b}");
            }
        }
        let path = dir.join("bad.safetensors");
        assert!(save(&path, &[item.clone()], "", Dtype::I8).is_err());
    }

    #[test]
    fn v5_bundle_roundtrips_and_filters_components() {
        let dir = test_dir("v5");
        let path = dir.join("bundle.safetensors");
        let img = image_item("first");
        let mut vid = video_item("", 2);
        vid.retention = 0.4;
        let aud = audio_item("", 4);
        let items = vec![img.clone(), vid.clone(), aud.clone()];
        save(&path, &items, "my bundle", Dtype::BF16).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let md = st.metadata().unwrap().unwrap();
        let meta: Value =
            serde_json::from_str(md.get(META_KEY).unwrap().as_str().unwrap()).unwrap();
        assert_eq!(meta["_format_version"], 5);
        assert_eq!(meta["kind"], "bundle");
        assert_eq!(meta["name"], "my bundle");
        let members = meta["members"].as_array().unwrap();
        assert_eq!(members.len(), 3);
        assert_eq!(members[0]["name"], "first");
        assert_eq!(members[1]["name"], "ref_1");
        assert_eq!(members[2]["name"], "ref_2");
        assert_eq!(st.meta("ref_0").unwrap().shape, vec![1, 24, 1, 2, 2]);
        assert_eq!(st.meta("ref_1").unwrap().shape, vec![1, 24, 2, 2, 2]);
        assert_eq!(st.meta("ref_2").unwrap().shape, vec![1, 32, 2, 4]);
        assert_eq!(st.meta("ref_0").unwrap().dtype, Dtype::BF16);

        let all = load(&path, ComponentFilter::All).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].kind, Kind::Image);
        assert_eq!(all[1].kind, Kind::Video);
        assert_eq!(all[2].kind, Kind::Audio);
        assert_eq!(all[0].name, "first");
        assert_eq!(all[1].name, "ref_1");
        assert_eq!(all[2].name, "ref_2");
        assert_eq!(all[1].latent.len(), vid.latent.len());
        assert!((all[1].retention - 0.4).abs() < 1e-6);
        assert_eq!(all[1].latent, vid.latent);
        // Values are representable in bf16 except latent sequence; compare with
        // the same rounding helper.
        let expected_audio: Vec<f32> = aud
            .latent
            .iter()
            .map(|&v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        assert_eq!(all[2].latent, expected_audio);

        let visual = load(&path, ComponentFilter::Visual).unwrap();
        assert_eq!(visual.len(), 2);
        assert_eq!(visual[0].kind, Kind::Image);
        assert_eq!(visual[1].kind, Kind::Video);
        let audio = load(&path, ComponentFilter::Audio).unwrap();
        assert_eq!(audio.len(), 1);
        assert_eq!(audio[0].kind, Kind::Audio);

        // Bundle name defaults to the output stem.
        let path2 = dir.join("stem_bundle.safetensors");
        save(&path2, &items, "", Dtype::F32).unwrap();
        let md = SafeTensors::open(&path2)
            .unwrap()
            .metadata()
            .unwrap()
            .unwrap();
        let meta: Value =
            serde_json::from_str(md.get(META_KEY).unwrap().as_str().unwrap()).unwrap();
        assert_eq!(meta["name"], "stem_bundle");
        let members = meta["members"].as_array().unwrap();
        assert_eq!(members[0]["latent_t"], 1);
        assert_eq!(members[1]["latent_t"], 2);
        assert_eq!(members[2]["latent_t"], 4);
        // Unsorted save order is preserved as ref_0/ref_1.
        let path3 = dir.join("reversed.safetensors");
        save(&path3, &[vid, img], "", Dtype::F32).unwrap();
        let loaded = load(&path3, ComponentFilter::Visual).unwrap();
        assert_eq!(loaded[0].kind, Kind::Video);
        assert_eq!(loaded[1].kind, Kind::Image);
    }

    #[test]
    fn load_rejects_malformed_formats_with_readable_errors() {
        let dir = test_dir("errors");
        let path = dir.join("x.safetensors");
        // Empty / missing file.
        let err = load(&dir.join("missing.safetensors"), ComponentFilter::All).unwrap_err();
        assert!(err.contains("refmod:"), "{err}");
        std::fs::write(&path, b"not safetensors").unwrap();
        assert!(load(&path, ComponentFilter::All).is_err());

        // Helper to write a custom safetensors file with a metadata map and tensor.
        fn write_raw(path: &Path, meta: Option<&str>, dtype: &str, shape: &[usize], raw: &[u8]) {
            let mut header = String::from("{");
            if let Some(m) = meta {
                header.push_str(&format!(
                    "\"__metadata__\":{{\"refmod_meta\":{}}},",
                    serde_json::to_string(m).unwrap()
                ));
            }
            header.push_str(&format!(
                "\"latent\":{{\"dtype\":\"{dtype}\",\"shape\":{:?},\"data_offsets\":[0,{}]}}",
                shape,
                raw.len()
            ));
            header.push('}');
            let padded = header.len().div_ceil(8) * 8;
            header.extend(std::iter::repeat_n(' ', padded - header.len()));
            let mut data = Vec::new();
            data.extend_from_slice(&(padded as u64).to_le_bytes());
            data.extend_from_slice(header.as_bytes());
            data.extend_from_slice(raw);
            std::fs::write(path, data).unwrap();
        }
        let visual_meta = |overrides: &str| {
            format!(
                "{{\"_format_version\":4,\"kind\":\"image\",\"name\":\"n\",\"latent_h\":2,\"latent_w\":2,\"latent_t\":1{overrides}}}"
            )
        };
        let raw_f32 = vec![0u8; 96 * 4];

        // Missing metadata.
        write_raw(&path, None, "F32", &[1, 24, 1, 2, 2], &raw_f32);
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("missing RefMod metadata"), "{err}");

        // Malformed metadata JSON.
        write_raw(&path, Some("{bad"), "F32", &[1, 24, 1, 2, 2], &raw_f32);
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("malformed JSON"), "{err}");

        // Wrong version bundle.
        let bad_bundle = "{\"_format_version\":4,\"kind\":\"bundle\",\"members\":[]}";
        write_raw(&path, Some(bad_bundle), "F32", &[1, 24, 1, 2, 2], &raw_f32);
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(
            err.contains("unsupported RefMod bundle _format_version"),
            "{err}"
        );

        // Bundle members empty or too many.
        let empty_bundle = "{\"_format_version\":5,\"kind\":\"bundle\",\"members\":[]}";
        write_raw(
            &path,
            Some(empty_bundle),
            "F32",
            &[1, 24, 1, 2, 2],
            &raw_f32,
        );
        assert!(load(&path, ComponentFilter::All)
            .unwrap_err()
            .contains("1..256 members"));

        // Missing tensor in bundle.
        let missing_member =
            "{\"_format_version\":5,\"kind\":\"bundle\",\"members\":[{\"kind\":\"image\"}]}";
        write_raw(
            &path,
            Some(missing_member),
            "F32",
            &[1, 24, 1, 2, 2],
            &raw_f32,
        );
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("ref_0") || err.contains("not found"), "{err}");

        // Non-float tensor dtype.
        write_raw(
            &path,
            Some(&visual_meta("")),
            "I32",
            &[1, 24, 1, 2, 2],
            &vec![0u8; 96 * 4],
        );
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("not a float dtype"), "{err}");

        // Odd visual latent H/W.
        write_raw(
            &path,
            Some("{\"kind\":\"image\",\"latent_h\":3,\"latent_w\":2,\"latent_t\":1}"),
            "F32",
            &[1, 24, 1, 3, 2],
            &vec![0u8; 144 * 4],
        );
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("with even H/W"), "{err}");

        // Image with T != 1.
        write_raw(
            &path,
            Some("{\"kind\":\"image\",\"latent_h\":2,\"latent_w\":2,\"latent_t\":2}"),
            "F32",
            &[1, 24, 2, 2, 2],
            &vec![0u8; 192 * 4],
        );
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("image RefMod must have T == 1"), "{err}");

        // Tensor bytes disagree with shape + dtype (header payload truncated).
        let mut header = String::from(
            "{\"__metadata__\":{\"refmod_meta\":\"{\\\"kind\\\":\\\"image\\\",\\\"latent_h\\\":2,\\\"latent_w\\\":2,\\\"latent_t\\\":1}\"},\"latent\":{\"dtype\":\"F32\",\"shape\":[1,24,1,2,2],\"data_offsets\":[0,8]}}",
        );
        let padded = header.len().div_ceil(8) * 8;
        header.extend(std::iter::repeat_n(' ', padded - header.len()));
        let mut data = Vec::new();
        data.extend_from_slice(&(padded as u64).to_le_bytes());
        data.extend_from_slice(header.as_bytes());
        data.extend_from_slice(&[0u8; 8]);
        std::fs::write(&path, data).unwrap();
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("disagree with shape"), "{err}");

        // Audio shape validation.
        write_raw(
            &path,
            Some("{\"kind\":\"audio\",\"latent_t\":1}"),
            "F32",
            &[1, 31, 2, 1],
            &vec![0u8; 62 * 4],
        );
        let err = load(&path, ComponentFilter::All).unwrap_err();
        assert!(err.contains("expected audio tensor [1,32,2,T]"), "{err}");

        // Sidecar JSON fallback works when header metadata is absent.
        let sidecar_path = dir.join("sidecar.safetensors");
        write_raw(&sidecar_path, None, "F32", &[1, 24, 1, 2, 2], &raw_f32);
        let sidecar_meta = serde_json::json!({
            "name": "from-sidecar",
            "kind": "image",
            "latent_h": 2,
            "latent_w": 2,
            "latent_t": 1,
            "mode": "Full Reference",
            "refmod_config": {
                "retention": "partially_preserved",
                "curve": "fade_in",
                "step_curve": ["constant", "linear", 0.5]
            }
        });
        std::fs::write(
            dir.join("sidecar.json"),
            serde_json::to_string(&sidecar_meta).unwrap(),
        )
        .unwrap();
        let loaded = load(&sidecar_path, ComponentFilter::All).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "from-sidecar");
        assert_eq!(loaded[0].mode, "encode");
        assert!((loaded[0].retention - 0.7).abs() < 1e-6);
        assert_eq!(
            loaded[0].frame_curve.direction,
            CurveDirection::ConceptAtEnd
        );
        assert_eq!(loaded[0].step_curve.shape, CurveShape::Linear);
        assert_eq!(loaded[0].step_curve.value, 0.5);

        // Audio-only file filtered out by the visual filter.
        write_raw(
            &path,
            Some("{\"kind\":\"audio\",\"name\":\"v\"}"),
            "F32",
            &[1, 32, 2, 1],
            &vec![0u8; 64 * 4],
        );
        let loaded = load(&path, ComponentFilter::Visual).unwrap();
        assert!(loaded.is_empty());
        assert_eq!(load(&path, ComponentFilter::Audio).unwrap().len(), 1);

        // Save argument validation.
        assert!(save(&path, &[], "", Dtype::F32).is_err());
        let bad = Item {
            kind: Kind::Image,
            t: 2,
            h: 2,
            w: 2,
            latent: vec![0.0; 192],
            ..Item::default()
        };
        assert!(save(&path, &[bad], "", Dtype::F32)
            .unwrap_err()
            .contains("image latent_t must be 1"));
        let mut many = Vec::new();
        for _ in 0..=MAX_BUNDLE_MEMBERS {
            many.push(image_item(""));
        }
        assert!(save(&path, &many, "", Dtype::F32)
            .unwrap_err()
            .contains("1..256 items"));
    }

    #[test]
    fn visual_span_and_short_edge_helpers_match_reference() {
        let img = image_item("i");
        assert_eq!(visual_time_span(&img), 1.0);
        let video = video_item("v", 2);
        assert!((visual_time_span(&video) - 25.0 / 3.0).abs() < 1e-9);
        let video7 = video_item("v7", 7);
        assert!((visual_time_span(&video7) - 22.0 * 5.0 / 3.0).abs() < 1e-9);
        assert!((ref_short_edge_megapixels(1024, 512, 2048) - 0.5).abs() < 1e-9);
        assert!((ref_short_edge_megapixels(2048, 1024, 1024) - 2.0).abs() < 1e-9);
        let mp = ref_short_edge_megapixels(4096, 2048, 1024);
        assert!((mp - 2.0).abs() < 1e-9);
        assert_eq!(round_up_frames(5), 5);
        assert_eq!(round_up_frames(22), 22);
        assert_eq!(round_up_frames(6), 22);
        assert_eq!(round_up_frames(23), 39);
    }
}
