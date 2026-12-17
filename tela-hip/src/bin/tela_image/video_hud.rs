//! Original Tela-style terminal HUD and real linear latent preview for video.
//!
//! The five information lines follow `native/apps/tela/preview.cpp`:
//! title/model, stage+bar+timing, VRAM+residency, compute, and delivery.
//! Only confirmed sampler steps advance the progress bar and percentage;
//! block callbacks are queue activity from the host thread and never claim
//! GPU completion. Preview pixels come from the positive prediction's middle
//! latent frame and use the original linear latent-to-RGB calibration.
use super::{thumbnail, Mode};
use std::{
    fmt::Write as _,
    io::Write as _,
    sync::{
        atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use tela_hip::video_forward::ProgressEvent;

pub(crate) const SMOKE700: &str = "\x1b[38;2;57;52;49m";
pub(crate) const SMOKE600: &str = "\x1b[38;2;89;84;80m";
pub(crate) const SMOKE500: &str = "\x1b[38;2;132;127;122m";
pub(crate) const SMOKE300: &str = "\x1b[38;2;200;195;189m";
pub(crate) const BONE100: &str = "\x1b[38;2;244;239;231m";
pub(crate) const BONE_BOLD: &str = "\x1b[1;38;2;244;239;231m";
pub(crate) const RESET: &str = "\x1b[0m";
pub(crate) const SFUMATO_MARK: &str = "\x1b[38;2;132;127;122m░\x1b[38;2;163;157;152m▒\x1b[38;2;200;195;189m▓\x1b[38;2;244;239;231m█\x1b[0m";
pub(crate) const SFUMATO_GLYPHS: [&str; 5] =
    ["\u{00b7}", "\u{2591}", "\u{2592}", "\u{2593}", "\u{2588}"];

pub(crate) const HUD_ANIMATION: Duration = Duration::from_millis(80);
pub(crate) const HUD_SAMPLE_REFRESH: Duration = Duration::from_millis(1000);
pub(crate) const HUD_WORKER_WAIT: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HudPhase {
    Encode,
    Sample,
    Decode,
    Done,
}

#[derive(Clone, Debug)]
pub(crate) struct HudSnapshot {
    pub phase: HudPhase,
    pub output_name: String,
    pub gpu_name: String,
    pub arch: String,
    pub quant: String,
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    /// Confirmed completed sampling steps (0..=steps). Never advanced by a
    /// block-submission callback.
    pub step: usize,
    pub steps: usize,
    /// Last block index reported as queued by the host; diagnostics only.
    pub submitted_block: usize,
    pub blocks: usize,
    pub packed_rows: usize,
    pub resident_blocks: usize,
    pub total_blocks: usize,
    pub is_spark: bool,
    pub spark_topk: f32,
    pub vram_used_bytes: usize,
    pub vram_total_bytes: usize,
    pub vram_budget_bytes: usize,
    pub stream_bytes: usize,
    pub elapsed_s: f64,
    pub stage_elapsed_s: f64,
    pub last_step_ms: f64,
    /// Tera-ops per step (estimate from dense shapes) when positive.
    pub step_tflops: f64,
    pub tops_estimated: bool,
    pub encode_ms: f64,
    pub dit_ms: f64,
    pub decode_ms: f64,
}

impl Default for HudSnapshot {
    fn default() -> Self {
        Self {
            phase: HudPhase::Encode,
            output_name: "out.mp4".into(),
            gpu_name: "--".into(),
            arch: "--".into(),
            quant: "--".into(),
            frames: 0,
            width: 0,
            height: 0,
            step: 0,
            steps: 6,
            submitted_block: 0,
            blocks: 50,
            packed_rows: 0,
            resident_blocks: 0,
            total_blocks: 50,
            is_spark: false,
            spark_topk: 0.2,
            vram_used_bytes: 0,
            vram_total_bytes: 0,
            vram_budget_bytes: 0,
            stream_bytes: 0,
            elapsed_s: 0.0,
            stage_elapsed_s: 0.0,
            last_step_ms: 0.0,
            step_tflops: 0.0,
            tops_estimated: true,
            encode_ms: -1.0,
            dit_ms: -1.0,
            decode_ms: -1.0,
        }
    }
}

/// Latent-only preview grid matching `PreviewGrid` from the original client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreviewGrid {
    pub rows: i32,
    pub cols: i32,
}
impl PreviewGrid {
    pub fn px_h(self) -> i32 {
        self.rows * 2
    }
    pub fn px_w(self) -> i32 {
        self.cols
    }
}

pub(crate) fn fit_preview_grid(
    video_w: i32,
    video_h: i32,
    term_cols: i32,
    term_rows: i32,
    scale: f32,
) -> PreviewGrid {
    let scaled = |cells: i32| (cells as f32 * scale).round() as i32;
    let wide_term = term_cols >= 92 && (term_rows == 0 || term_rows >= 28);
    let min_rows = scaled(12)
        .clamp(9, 12)
        .min(if term_rows > 0 { term_rows } else { 12 });
    let mut max_rows = min_rows.max(scaled(if wide_term { 20 } else { 15 }));
    if term_rows > 0 {
        max_rows = (term_rows - 10).clamp(min_rows, max_rows);
    }
    let mut max_cols = scaled(if wide_term { 44 } else { 40 });
    if term_cols > 0 {
        let avail = term_cols - 58;
        max_cols = max_cols.min(if avail >= 12 {
            avail
        } else {
            (term_cols / 3).max(1)
        });
    }
    let mut rows = max_rows;
    let mut cols = scaled(17).min(max_cols);
    if video_w > 0 && video_h > 0 {
        let aspect = video_w as f64 / video_h as f64;
        let mut raw_cols = rows as f64 * 2.0 * aspect;
        if raw_cols > max_cols as f64 {
            rows = ((max_cols as f64) / (2.0 * aspect)).round() as i32;
            rows = rows.clamp(min_rows, max_rows);
            raw_cols = rows as f64 * 2.0 * aspect;
        }
        cols = (raw_cols.round() as i32).clamp(16.min(scaled(16)).min(max_cols), max_cols);
    }
    PreviewGrid { rows, cols }
}

pub(crate) fn make_placeholder_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let hi = (x + y) & 1 != 0;
            let off = (y * w + x) * 3;
            rgb[off] = if hi { 31 } else { 21 };
            rgb[off + 1] = if hi { 27 } else { 18 };
            rgb[off + 2] = if hi { 24 } else { 16 };
        }
    }
    rgb
}

// Original linear latent-to-RGB calibration from native/apps/tela/preview.h.
#[allow(clippy::excessive_precision)]
const LATENT_TO_RGB: [[f32; 24]; 3] = [
    [
        -1.835213, -3.177103, 52.738117, 19.085371, 12.508756, 15.373006, 3.237653, 4.915442,
        0.801089, 27.720369, -8.543862, -5.024215, 1.531772, -1.665910, -0.918495, 0.659245,
        -1.217809, -6.498866, -2.112811, 8.887897, -0.429358, -2.619431, -1.846158, -0.011538,
    ],
    [
        -18.840019, 7.827467, 38.744621, 4.201261, 20.023781, 12.462806, 1.490300, 4.719649,
        -0.107990, 16.038593, -6.264716, -1.815752, 0.693487, 0.059705, 0.736981, -0.545434,
        -0.192732, -4.962089, -1.655858, 5.800905, -0.073903, -4.411370, 0.367511, 0.352521,
    ],
    [
        -19.955292, -1.122087, 28.098228, -25.810837, -1.179084, -0.111628, -0.177404, -0.554823,
        -0.187241, 12.384982, -0.355648, 3.636992, 3.052049, -0.943235, 1.910877, -1.737679,
        0.455490, -1.625906, -2.284287, 4.641186, 1.770336, -4.545582, 1.884891, 0.421952,
    ],
];
#[allow(clippy::excessive_precision)]
const LATENT_TO_RGB_BIAS: [f32; 3] = [145.880188, 138.969955, 130.376190];

/// Planar `[24, video_h, video_w]` positive prediction to RGB8.
pub(crate) fn project_latent_rgb(z0: &[f32], video_h: usize, video_w: usize, rgb_out: &mut [u8]) {
    let hw = video_h.saturating_mul(video_w);
    if hw == 0 || z0.len() < 24 * hw || rgb_out.len() < hw * 3 {
        return;
    }
    for idx in 0..hw {
        for rgb in 0..3 {
            let mut v = LATENT_TO_RGB_BIAS[rgb];
            for c in 0..24 {
                v += LATENT_TO_RGB[rgb][c] * z0[c * hw + idx];
            }
            rgb_out[idx * 3 + rgb] = (v.clamp(0.0, 255.0) + 0.5) as u8;
        }
    }
}

/// Bilinear resize used by the original latent preview path.
pub(crate) fn resize_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    for dy in 0..dst_h {
        let fy =
            ((dy as f32 + 0.5) * src_h as f32 / dst_h as f32 - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        for dx in 0..dst_w {
            let fx = ((dx as f32 + 0.5) * src_w as f32 / dst_w as f32 - 0.5)
                .clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let p00 = (y0 * src_w + x0) * 3;
            let p01 = (y0 * src_w + x1) * 3;
            let p10 = (y1 * src_w + x0) * 3;
            let p11 = (y1 * src_w + x1) * 3;
            let out = (dy * dst_w + dx) * 3;
            for c in 0..3 {
                let top = src[p00 + c] as f32 * (1.0 - wx) + src[p01 + c] as f32 * wx;
                let bot = src[p10 + c] as f32 * (1.0 - wx) + src[p11 + c] as f32 * wx;
                dst[out + c] = (top * (1.0 - wy) + bot * wy).clamp(0.0, 255.0).round() as u8;
            }
        }
    }
}

#[cfg(test)]
fn srgb_to_linear_lut() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (i, slot) in t.iter_mut().enumerate() {
        let u = i as f32 / 255.0;
        *slot = if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        };
    }
    t
}

#[cfg(test)]
fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Linear-light box filter for decoded RGB frames. Kept alongside the latent
/// path for reference parity and linear resampling tests.
#[cfg(test)]
pub(crate) fn downsample_rgb_box(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    if src_w < dst_w || src_h < dst_h {
        resize_rgb(src, src_w, src_h, dst, dst_w, dst_h);
        return;
    }
    let lut = srgb_to_linear_lut();
    let sx = src_w as f64 / dst_w as f64;
    let sy = src_h as f64 / dst_h as f64;
    for dy in 0..dst_h {
        let y0 = dy as f64 * sy;
        let y1 = (dy + 1) as f64 * sy;
        let iy0 = y0.floor().max(0.0) as usize;
        let iy1 = (y1.ceil() as usize).min(src_h);
        for dx in 0..dst_w {
            let x0 = dx as f64 * sx;
            let x1 = (dx + 1) as f64 * sx;
            let ix0 = x0.floor().max(0.0) as usize;
            let ix1 = (x1.ceil() as usize).min(src_w);
            let (mut ar, mut ag, mut ab, mut ws) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for y in iy0..iy1 {
                let wy = (y as f64 + 1.0).min(y1) - (y as f64).max(y0);
                let row = y * src_w * 3;
                let (mut rr, mut rg, mut rb, mut rw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for x in ix0..ix1 {
                    let wx = (x as f64 + 1.0).min(x1) - (x as f64).max(x0);
                    let px = row + x * 3;
                    rr += wx * lut[src[px] as usize] as f64;
                    rg += wx * lut[src[px + 1] as usize] as f64;
                    rb += wx * lut[src[px + 2] as usize] as f64;
                    rw += wx;
                }
                ar += wy * rr;
                ag += wy * rg;
                ab += wy * rb;
                ws += wy * rw;
            }
            let inv = if ws > 0.0 { 1.0 / ws } else { 0.0 };
            let out = (dy * dst_w + dx) * 3;
            dst[out] = linear_to_srgb_u8((ar * inv) as f32);
            dst[out + 1] = linear_to_srgb_u8((ag * inv) as f32);
            dst[out + 2] = linear_to_srgb_u8((ab * inv) as f32);
        }
    }
}

/// Clip ANSI text to a visible column limit without splitting escape
/// sequences or UTF-8 code points.
pub(crate) fn clip_ansi(text: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 8);
    let mut cols = 0usize;
    let mut i = 0usize;
    let mut clipped = false;
    while i < bytes.len() {
        if bytes[i] == 0x1b && bytes.get(i + 1) == Some(&b'[') {
            let start = i;
            i += 2;
            while i < bytes.len() && !(b'@'..=b'~').contains(&bytes[i]) {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            out.push_str(&text[start..i]);
            continue;
        }
        let lead = bytes[i];
        let len = if lead & 0xE0 == 0xC0 {
            2
        } else if lead & 0xF0 == 0xE0 {
            3
        } else if lead & 0xF8 == 0xF0 {
            4
        } else {
            1
        }
        .min(bytes.len() - i);
        if cols >= max_cols {
            clipped = true;
            break;
        }
        out.push_str(&text[i..i + len]);
        i += len;
        cols += 1;
    }
    if clipped {
        out.push_str(RESET);
    }
    out
}

pub(crate) fn sfumato_levels(fraction: f32, width: usize) -> Vec<u8> {
    let mut lv = vec![0u8; width];
    let f = fraction.clamp(0.0, 1.0);
    if width == 0 || f <= 0.0001 {
        return lv;
    }
    if f >= 0.9999 {
        lv.fill(4);
        return lv;
    }
    let lead = f * width as f32;
    for (i, slot) in lv.iter_mut().enumerate() {
        let d = lead - i as f32 - 0.5;
        *slot = if d > 1.5 {
            4
        } else if d > 0.5 {
            3
        } else if d > -0.5 {
            2
        } else if d > -1.5 {
            1
        } else {
            0
        };
    }
    lv
}

pub(crate) fn sfumato_encode_levels(width: usize, elapsed_s: f64) -> Vec<u8> {
    let mut lv = vec![0u8; width];
    if width == 0 {
        return lv;
    }
    let span = (width - 1).max(1) as f64;
    let phase = (elapsed_s.max(0.0) * 10.0) % (2.0 * span);
    let center = if phase <= span {
        phase
    } else {
        2.0 * span - phase
    };
    for (i, slot) in lv.iter_mut().enumerate() {
        let d = (i as f64 - center).abs();
        *slot = if d < 1.2 {
            4
        } else if d < 2.4 {
            3
        } else if d < 3.6 {
            2
        } else if d < 4.8 {
            1
        } else {
            0
        };
    }
    lv
}

#[cfg(test)]
pub(crate) fn sfumato_glyphs(levels: &[u8]) -> String {
    let mut out = String::new();
    for &lv in levels {
        out.push_str(SFUMATO_GLYPHS[(lv as usize).min(4)]);
    }
    out
}

pub(crate) fn sfumato_bar_from_levels(levels: &[u8]) -> String {
    const TONES: [&str; 5] = [SMOKE700, SMOKE600, SMOKE500, SMOKE300, BONE100];
    let mut out = String::new();
    let mut prev = -1i32;
    for &raw in levels {
        let lv = raw.min(4) as usize;
        if lv as i32 != prev {
            out.push_str(TONES[lv]);
            prev = lv as i32;
        }
        out.push_str(SFUMATO_GLYPHS[lv]);
    }
    out.push_str(RESET);
    out
}

pub(crate) fn sfumato_bar(fraction: f32, width: usize) -> String {
    sfumato_bar_from_levels(&sfumato_levels(fraction, width))
}

#[cfg(test)]
pub(crate) fn weighted_step_fraction(
    step: usize,
    steps: usize,
    block: usize,
    blocks: usize,
    is_spark: bool,
) -> f32 {
    if steps == 0 {
        return 0.0;
    }
    let blk_f = (block as f64 / blocks.max(1) as f64).clamp(0.0, 1.0);
    let mut total = 0.0;
    let mut done = 0.0;
    for st in 0..steps {
        let wt = if is_spark && st < 2 { 1.5 } else { 1.0 };
        total += wt;
        if st < step {
            done += wt;
        } else if st == step {
            done += wt * blk_f;
        }
    }
    (done / total.max(1e-6)).clamp(0.0, 1.0) as f32
}

fn fmt_stage(ms: f64) -> String {
    if ms >= 0.0 {
        format!("{:.1} s", ms / 1000.0)
    } else {
        "--".into()
    }
}

fn dash(value: &str) -> &str {
    if value.is_empty() {
        "--"
    } else {
        value
    }
}

/// Pure text half of the original `format_hud_lines`.
pub(crate) fn format_hud_lines(s: &HudSnapshot) -> [String; 5] {
    let sep = format!(" {SMOKE600}\u{00b7}{RESET} ");
    let mp = if s.width > 0 && s.height > 0 {
        format!("{:.2} MP", (s.width * s.height) as f64 / (1024.0 * 1024.0))
    } else {
        "-- MP".into()
    };
    let frames = if s.frames > 0 {
        format!("{}f", s.frames)
    } else {
        "--".into()
    };
    let gpu = dash(&s.gpu_name);
    let arch = dash(&s.arch);
    let quant = dash(&s.quant);
    let line1 = format!(
        "{} {}tela{}  {}{}{}{}{}{}{}{} ({}){}{}{}{}",
        SFUMATO_MARK,
        BONE_BOLD,
        RESET,
        SMOKE300,
        mp,
        sep,
        SMOKE300,
        frames,
        sep,
        SMOKE300,
        gpu,
        arch,
        sep,
        SMOKE300,
        quant,
        RESET
    );

    let steps = s.steps.max(1);
    let completed = s.step.min(steps);
    let mut timing = format!("{:5.1} s", s.elapsed_s);
    let mut percent_field = String::from("   ");
    let (label, bar) = match s.phase {
        HudPhase::Encode => (
            "encode".to_string(),
            sfumato_bar_from_levels(&sfumato_encode_levels(24, s.stage_elapsed_s)),
        ),
        HudPhase::Sample => {
            let frac = completed as f32 / steps as f32;
            percent_field = format!("{:>2}%", (frac * 100.0).floor() as u32);
            if completed > 0 && completed < steps && s.stage_elapsed_s > 0.1 {
                let dit_est = s.stage_elapsed_s * steps as f64 / completed as f64;
                let left_s = (dit_est - s.stage_elapsed_s).max(0.0);
                // Compact enough for the 56-column right panel of an 80-column
                // terminal after the 24-cell Sfumato bar.
                timing = format!("{timing}/~{left_s:.0}s left");
            }
            (format!("step {completed}/{steps}"), sfumato_bar(frac, 24))
        }
        HudPhase::Decode => {
            let frac = 0.90 + 0.07 * (1.0 - (-s.stage_elapsed_s / 1.5).exp());
            ("decode".to_string(), sfumato_bar(frac as f32, 24))
        }
        HudPhase::Done => (format!("done {steps}/{steps}"), sfumato_bar(1.0, 24)),
    };
    let line2 = format!(
        "{}{:<10}{} {}{} {}",
        BONE100, label, RESET, bar, percent_field, timing
    );

    let gib = 1024.0 * 1024.0 * 1024.0;
    let vram = if s.vram_total_bytes > 0 {
        let cap = if s.vram_budget_bytes > 0 {
            s.vram_budget_bytes
        } else {
            s.vram_total_bytes
        };
        format!(
            "{:.1} / {:.1} GB",
            s.vram_used_bytes as f64 / gib,
            cap as f64 / gib
        )
    } else {
        "-- / -- GB".into()
    };
    let resident = if s.total_blocks > 0 {
        format!("{}/{} res", s.resident_blocks, s.total_blocks)
    } else {
        "--/-- res".into()
    };
    let ring = if s.total_blocks > 0 && s.resident_blocks >= s.total_blocks {
        "ring idle".into()
    } else if s.last_step_ms > 0.0 && s.stream_bytes > 0 {
        format!(
            "ring {:.1} GB/s",
            (s.stream_bytes as f64 / 1e9) / (s.last_step_ms / 1000.0)
        )
    } else {
        "ring active".into()
    };
    let line3 = format!(
        "{}{:<10}{} {}{}{}{}{}{}{}{}{}",
        SMOKE500, "vram", RESET, BONE100, vram, sep, SMOKE300, resident, sep, SMOKE500, ring, RESET
    );

    let active = if s.is_spark && !(s.phase == HudPhase::Sample && s.step < 2) {
        format!("spark {:.0}%", s.spark_topk * 100.0)
    } else {
        "dense".into()
    };
    let sstep = if s.last_step_ms > 0.0 {
        format!("{:.1} s/step", s.last_step_ms / 1000.0)
    } else {
        "-- s/step".into()
    };
    let tops = if s.step_tflops > 0.0 && s.last_step_ms > 0.0 {
        let value = s.step_tflops / (s.last_step_ms / 1000.0);
        if s.tops_estimated {
            format!("~{value:.0} TOPS")
        } else {
            format!("{value:.0} TOPS")
        }
    } else {
        "-- TOPS".into()
    };
    let line4 = format!(
        "{}{:<10}{} {}{}{}{}{}{}{}{}{}",
        SMOKE500,
        "compute",
        RESET,
        BONE100,
        active,
        sep,
        SMOKE300,
        sstep,
        sep,
        BONE100,
        tops,
        RESET
    );

    let live_dit = if s.phase == HudPhase::Sample {
        s.stage_elapsed_s * 1000.0
    } else {
        s.dit_ms
    };
    let arrow = if s.phase == HudPhase::Done {
        "\u{2713}"
    } else {
        "\u{2192}"
    };
    let output = dash(&s.output_name);
    let line5 = format!(
        "{}{} {}{}  {}(enc {} \u{00b7} dit {} \u{00b7} dec {}){}",
        BONE100,
        arrow,
        output,
        RESET,
        SMOKE500,
        fmt_stage(s.encode_ms),
        fmt_stage(live_dit),
        fmt_stage(s.decode_ms),
        RESET
    );
    [line1, line2, line3, line4, line5]
}

pub(crate) fn encode_halfblock_row(rgb: &[u8], w: usize, y0: usize, y1: usize, out: &mut String) {
    let top = &rgb[y0 * w * 3..(y0 + 1) * w * 3];
    let bot = &rgb[y1 * w * 3..(y1 + 1) * w * 3];
    for x in 0..w {
        let i = x * 3;
        let _ = write!(
            out,
            "\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m\u{2580}",
            top[i],
            top[i + 1],
            top[i + 2],
            bot[i],
            bot[i + 1],
            bot[i + 2]
        );
    }
    out.push_str(RESET);
}

/// Full frame from the original HUD: preview half-blocks with the five
/// information lines placed over alternating rows and `CSI K` per row.
pub(crate) fn format_hud(
    s: &HudSnapshot,
    preview_rgb: &[u8],
    preview_rows: usize,
    preview_cols: usize,
    term_cols: usize,
    is_redraw: bool,
) -> String {
    let right = format_hud_lines(s);
    let top_pad = if preview_rows >= 9 {
        (preview_rows - 9) / 2
    } else {
        0
    };
    let max_right = if term_cols > 0 {
        term_cols.saturating_sub(preview_cols + 2)
    } else {
        0
    };
    let mut out = String::with_capacity(preview_rows * (preview_cols * 42 + 128));
    if is_redraw {
        let _ = write!(out, "\x1b[{}A\r", preview_rows);
    } else {
        out.push_str("\x1b[?25l");
    }
    for r in 0..preview_rows {
        if preview_rgb.len() >= (r * 2 + 2) * preview_cols * 3 {
            encode_halfblock_row(preview_rgb, preview_cols, r * 2, r * 2 + 1, &mut out);
        }
        let rel = r as i32 - top_pad as i32;
        if (0..9).contains(&rel) && rel % 2 == 0 && (term_cols == 0 || max_right > 0) {
            out.push_str("  ");
            let line = &right[(rel / 2) as usize];
            if term_cols > 0 {
                out.push_str(&clip_ansi(line, max_right));
            } else {
                out.push_str(line);
            }
        }
        out.push_str("\x1b[K\n");
    }
    out
}

/// Dense H3 DiT per-step operations estimate (projections + attention).
/// Marked as an estimate in the HUD (`~TOPS`) because normalisation, RoPE
/// and modulation kernels are not counted.
pub(crate) fn estimate_dense_tflops_per_step(rows: usize, blocks: usize, branches: usize) -> f64 {
    const LINEAR_WEIGHTS: u64 = 385_351_680; // 4 H3 linears per block
    const INNER: u64 = 7168;
    let rows = rows as u64;
    let blocks = blocks as u64;
    let branches = branches.max(1) as u64;
    let projections = 2u64
        .saturating_mul(rows)
        .saturating_mul(LINEAR_WEIGHTS)
        .saturating_mul(blocks)
        .saturating_mul(branches);
    let attention = 4u64
        .saturating_mul(rows)
        .saturating_mul(rows)
        .saturating_mul(INNER)
        .saturating_mul(blocks)
        .saturating_mul(branches);
    projections.saturating_add(attention) as f64 / 1e12
}

impl HudPlan {
    pub fn from_info(info: tela_hip::video_forward::PlanInfo) -> Self {
        Self {
            rows: info.rows,
            resident_blocks: info.resident_blocks,
            total_blocks: info.total_blocks,
            stream_bytes: info.stream_bytes,
            vram_free_bytes: info.vram_free_bytes,
            vram_total_bytes: info.vram_total_bytes,
            is_spark: info.is_spark,
            spark_topk: info.spark_topk,
            steps: info.steps,
        }
    }
}

pub(crate) fn mode_from_args(args: &[String]) -> Result<Mode, String> {
    super::PreviewOptions::from_args(args)?.mode()
}

pub(crate) fn mode_from_flag(value: Option<&str>) -> Result<Mode, String> {
    super::resolve_mode(
        value.unwrap_or("auto"),
        std::io::IsTerminal::is_terminal(&std::io::stderr()),
        super::live(),
        std::env::var_os("NO_COLOR").is_some(),
    )
}

pub(crate) fn device_identity(device: i32) -> (String, String) {
    tela_hip::visible_devices()
        .ok()
        .and_then(|devices| {
            devices
                .get(device.max(0) as usize)
                .map(|d| (d.name.clone(), d.arch.clone()))
        })
        .unwrap_or_else(|| ("--".into(), "--".into()))
}

pub(crate) fn output_name(path: Option<&std::path::Path>) -> String {
    path.and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("out.mp4")
        .to_string()
}

pub(crate) fn legacy_step_line(
    step: usize,
    steps: usize,
    sigma: f32,
    elapsed: Duration,
    total: Duration,
) -> String {
    let remaining = total.as_secs_f64() * (steps - step) as f64 / step.max(1) as f64;
    format!(
        "  Step {step}/{steps}   sigma {sigma:.4}   {:.2}s   {:.2} steps/s   ETA {remaining:.1}s",
        elapsed.as_secs_f64(),
        step as f64 / total.as_secs_f64().max(1e-6)
    )
}

pub(crate) fn project_preview(
    preview: &[f32],
    latent_w: usize,
    latent_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Option<Vec<u8>> {
    let area = latent_w.saturating_mul(latent_h);
    if area == 0 || preview.len() < 24 * area || dst_w == 0 || dst_h == 0 {
        return None;
    }
    let mut latent_rgb = vec![0u8; area * 3];
    project_latent_rgb(&preview[..24 * area], latent_h, latent_w, &mut latent_rgb);
    let mut out = vec![0u8; dst_w * dst_h * 3];
    resize_rgb(&latent_rgb, latent_w, latent_h, &mut out, dst_w, dst_h);
    Some(out)
}

pub(crate) fn ascii_thumbnail(preview: &[f32], latent_w: usize, latent_h: usize) -> Option<String> {
    let area = latent_w.saturating_mul(latent_h);
    if area == 0 || preview.len() < 24 * area {
        return None;
    }
    let mut rgb = vec![0u8; area * 3];
    project_latent_rgb(&preview[..24 * area], latent_h, latent_w, &mut rgb);
    let (cols, rows) = crossterm::terminal::size().unwrap_or((80, 30));
    Some(thumbnail(
        &rgb,
        latent_w,
        latent_h,
        cols as usize,
        rows as usize,
        Mode::Ascii,
    ))
}

/// Progress fan-out shared by the three remake routes: ANSI HUD when active,
/// otherwise the historical line-oriented step progress (plus ASCII thumbnail
/// in `ascii` mode). `off` and redirected `auto` request no preview pixels.
pub(crate) struct RoutePreview {
    pub hud: Option<VideoHud>,
    pub mode: Mode,
    latent_w: usize,
    latent_h: usize,
    step_time: Duration,
}

impl RoutePreview {
    pub fn new(hud: Option<VideoHud>, mode: Mode, latent_w: usize, latent_h: usize) -> Self {
        Self {
            hud,
            mode,
            latent_w,
            latent_h,
            step_time: Duration::ZERO,
        }
    }
    pub fn want_pixels(&self) -> bool {
        self.mode != Mode::Off
    }
    pub fn event(&mut self, event: ProgressEvent<'_>) {
        match event {
            ProgressEvent::Plan(info) => {
                if let Some(hud) = &self.hud {
                    hud.plan(HudPlan::from_info(info));
                }
            }
            ProgressEvent::Block {
                step,
                steps,
                block,
                blocks,
            } => {
                if let Some(hud) = &self.hud {
                    hud.block_submitted(step, steps, block, blocks);
                }
            }
            ProgressEvent::Step(step) => {
                self.step_time += step.step_ms;
                if let Some(hud) = &self.hud {
                    hud.step_done(
                        step.step,
                        step.steps,
                        step.sigma,
                        step.preview,
                        step.step_ms,
                    );
                } else {
                    eprintln!(
                        "{}",
                        legacy_step_line(
                            step.step,
                            step.steps,
                            step.sigma,
                            step.step_ms,
                            self.step_time
                        )
                    );
                    if self.mode == Mode::Ascii {
                        if let Some(art) =
                            ascii_thumbnail(step.preview, self.latent_w, self.latent_h)
                        {
                            let _ = std::io::stderr().write_all(art.as_bytes());
                        }
                    }
                }
            }
            ProgressEvent::SampleDone { sampling_time } => {
                if let Some(hud) = &self.hud {
                    hud.sample_done(sampling_time);
                }
            }
        }
    }
    pub fn finish_success(&mut self) {
        if let Some(hud) = &mut self.hud {
            hud.finish_success();
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct HudPlan {
    pub rows: usize,
    pub resident_blocks: usize,
    pub total_blocks: usize,
    pub stream_bytes: usize,
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
    pub is_spark: bool,
    pub spark_topk: f32,
    pub steps: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct HudConfig {
    pub output_name: String,
    pub width: usize,
    pub height: usize,
    pub latent_w: usize,
    pub latent_h: usize,
    pub frames: usize,
    pub steps: usize,
    pub total_blocks: usize,
    pub quant: String,
    pub gpu_name: String,
    pub arch: String,
    pub vram_budget_bytes: usize,
    pub is_spark: bool,
    pub term_cols: usize,
    pub term_rows: usize,
    /// Estimated dense TOPS per step; disabled for step-cache runs.
    pub compute_branches: usize,
    pub compute_estimate: bool,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self {
            output_name: "out.mp4".into(),
            width: 0,
            height: 0,
            latent_w: 0,
            latent_h: 0,
            frames: 0,
            steps: 6,
            total_blocks: 50,
            quant: "--".into(),
            gpu_name: "--".into(),
            arch: "--".into(),
            vram_budget_bytes: 0,
            is_spark: false,
            term_cols: 80,
            term_rows: 0,
            compute_branches: 1,
            compute_estimate: false,
        }
    }
}

/// Last complete HUD frame body, used to redraw the HUD after an ordinary
/// stderr log line is forwarded without corrupting it.
pub(crate) struct HudFrame {
    pub rows: usize,
    /// Starts with cursor hide and contains exactly `rows` cleared lines.
    pub body: Vec<u8>,
}

/// One batch of terminal output produced by `HudCore`.
pub(crate) struct HudBatch {
    pub bytes: Vec<u8>,
    pub frame: Option<Arc<HudFrame>>,
    pub status: Option<Vec<u8>>,
}

impl HudBatch {
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty() && self.frame.is_none() && self.status.is_none()
    }
}

/// Deterministic state machine. All timing is supplied by the caller so tests
/// can replay long pauses with a simulated clock.
pub(crate) struct HudCore {
    snap: HudSnapshot,
    grid: PreviewGrid,
    preview_rgb: Vec<u8>,
    latent_w: usize,
    latent_h: usize,
    term_cols: usize,
    term_rows: usize,
    compute_branches: usize,
    compute_estimate: bool,
    output: Vec<u8>,
    boot_status: Option<Vec<u8>>,
    last_frame: Option<Arc<HudFrame>>,
    frame_pending: bool,
    started: bool,
    has_status: bool,
    has_drawn: bool,
    finished: bool,
    render_start: Duration,
    phase_start: Duration,
    last_draw: Option<Duration>,
    dirty: bool,
}

impl HudCore {
    pub fn new(config: HudConfig) -> Self {
        let term_cols = config.term_cols;
        let grid = fit_preview_grid(
            config.latent_w.max(1) as i32,
            config.latent_h.max(1) as i32,
            term_cols as i32,
            config.term_rows as i32,
            1.0,
        );
        let mut snap = HudSnapshot {
            output_name: if config.output_name.is_empty() {
                "out.mp4".into()
            } else {
                config.output_name
            },
            gpu_name: config.gpu_name,
            arch: config.arch,
            quant: config.quant,
            frames: config.frames,
            width: config.width,
            height: config.height,
            steps: config.steps.max(1),
            blocks: config.total_blocks.max(1),
            total_blocks: config.total_blocks,
            vram_budget_bytes: config.vram_budget_bytes,
            is_spark: config.is_spark,
            ..Default::default()
        };
        snap.output_name = if snap.output_name.is_empty() {
            "out.mp4".into()
        } else {
            snap.output_name
        };
        let preview_rgb =
            make_placeholder_rgb(grid.px_w().max(0) as usize, grid.px_h().max(0) as usize);
        Self {
            snap,
            grid,
            preview_rgb,
            latent_w: config.latent_w,
            latent_h: config.latent_h,
            term_cols,
            term_rows: config.term_rows,
            compute_branches: config.compute_branches.max(1),
            compute_estimate: config.compute_estimate,
            output: Vec::new(),
            boot_status: None,
            last_frame: None,
            frame_pending: false,
            started: false,
            has_status: false,
            has_drawn: false,
            finished: false,
            render_start: Duration::ZERO,
            phase_start: Duration::ZERO,
            last_draw: None,
            dirty: true,
        }
    }

    #[cfg(test)]
    pub fn snapshot(&self) -> &HudSnapshot {
        &self.snap
    }

    #[cfg(test)]
    pub fn has_drawn(&self) -> bool {
        self.has_drawn
    }

    #[cfg(test)]
    pub fn finished(&self) -> bool {
        self.finished
    }

    pub fn take_batch(&mut self) -> HudBatch {
        let bytes = std::mem::take(&mut self.output);
        let frame = if std::mem::take(&mut self.frame_pending) {
            self.last_frame.clone()
        } else {
            None
        };
        let status = self.boot_status.take();
        HudBatch {
            bytes,
            frame,
            status,
        }
    }

    #[cfg(test)]
    pub fn take_output(&mut self) -> Vec<u8> {
        self.take_batch().bytes
    }

    fn refresh_times(&mut self, now: Duration) {
        self.snap.elapsed_s = now.saturating_sub(self.render_start).as_secs_f64();
        self.snap.stage_elapsed_s = now.saturating_sub(self.phase_start).as_secs_f64();
    }

    pub fn start(&mut self, now: Duration) {
        if self.started {
            return;
        }
        self.started = true;
        self.render_start = now;
        self.phase_start = now;
        self.refresh_times(now);
        let mut boot = format!(
            "{} {}loading{}    {}starting\u{2026}{}",
            SFUMATO_MARK, BONE100, RESET, SMOKE500, RESET
        );
        if self.term_cols > 0 {
            boot = clip_ansi(&boot, self.term_cols);
        }
        let mut status = Vec::with_capacity(boot.len() + 6);
        status.push(b'\r');
        status.extend_from_slice(boot.as_bytes());
        status.extend_from_slice(b"\x1b[K");
        self.output.extend_from_slice(&status);
        self.boot_status = Some(status);
        self.has_status = true;
        self.dirty = true;
    }

    pub fn plan(&mut self, now: Duration, plan: HudPlan) {
        self.apply_plan(now, plan, true);
    }

    /// Update plan numbers for a second latent-upscaler stage without
    /// resetting the global step progress.
    pub fn replan(&mut self, now: Duration, plan: HudPlan) {
        self.apply_plan(now, plan, false);
    }

    fn apply_plan(&mut self, now: Duration, plan: HudPlan, reset: bool) {
        if !self.started {
            self.start(now);
        }
        self.refresh_times(now);
        if self.snap.phase == HudPhase::Encode {
            self.snap.encode_ms = now.saturating_sub(self.render_start).as_secs_f64() * 1000.0;
            self.snap.phase = HudPhase::Sample;
            self.phase_start = now;
        }
        self.snap.steps = plan.steps.max(1);
        self.snap.packed_rows = plan.rows;
        self.snap.resident_blocks = plan.resident_blocks;
        self.snap.total_blocks = plan.total_blocks.max(1);
        self.snap.blocks = self.snap.total_blocks;
        self.snap.stream_bytes = plan.stream_bytes;
        self.snap.is_spark = plan.is_spark;
        self.snap.spark_topk = plan.spark_topk;
        if plan.vram_total_bytes > 0 {
            self.snap.vram_total_bytes = plan.vram_total_bytes as usize;
            self.snap.vram_used_bytes =
                plan.vram_total_bytes.saturating_sub(plan.vram_free_bytes) as usize;
        }
        if self.compute_estimate && plan.rows > 0 {
            self.snap.step_tflops = estimate_dense_tflops_per_step(
                plan.rows,
                plan.total_blocks.max(1),
                self.compute_branches,
            );
            self.snap.tops_estimated = true;
        }
        if reset {
            self.snap.step = 0;
            self.snap.submitted_block = 0;
        }
        self.dirty = true;
    }

    /// Update the displayed pixel/latent grid for stage 2. Aspect ratio is
    /// preserved, so the terminal preview grid keeps its shape.
    pub fn stage(&mut self, width: usize, height: usize, latent_w: usize, latent_h: usize) {
        if width == 0 || height == 0 || latent_w == 0 || latent_h == 0 {
            return;
        }
        if (width, height, latent_w, latent_h)
            == (
                self.snap.width,
                self.snap.height,
                self.latent_w,
                self.latent_h,
            )
        {
            return;
        }
        let grid = fit_preview_grid(
            latent_w as i32,
            latent_h as i32,
            self.term_cols as i32,
            self.term_rows as i32,
            1.0,
        );
        self.latent_w = latent_w;
        self.latent_h = latent_h;
        self.snap.width = width;
        self.snap.height = height;
        if grid != self.grid {
            self.grid = grid;
            self.preview_rgb = make_placeholder_rgb(
                self.grid.px_w().max(0) as usize,
                self.grid.px_h().max(0) as usize,
            );
        }
        self.dirty = true;
    }

    /// Block submission callback: queue activity only, never completion.
    pub fn block_submitted(
        &mut self,
        now: Duration,
        step: usize,
        steps: usize,
        block: usize,
        blocks: usize,
    ) {
        self.refresh_times(now);
        if steps > 0 {
            self.snap.steps = steps;
        }
        if blocks > 0 {
            self.snap.blocks = blocks;
        }
        let _ = step;
        self.snap.submitted_block = self.snap.submitted_block.max(block);
        // Queue activity only: do not queue a redraw that could look like a
        // completion and do not touch step count, percentage, bar or ETA. The
        // worker's one-second sample refresh keeps a long stall alive.
    }

    /// Confirmed completed step (after the existing Euler readback).
    pub fn step_done(
        &mut self,
        now: Duration,
        step: usize,
        steps: usize,
        _sigma: f32,
        preview: &[f32],
        step_ms: Duration,
    ) {
        if !self.started {
            self.start(now);
        }
        self.refresh_times(now);
        if self.snap.phase == HudPhase::Encode {
            self.snap.encode_ms = now.saturating_sub(self.render_start).as_secs_f64() * 1000.0;
            self.snap.phase = HudPhase::Sample;
            self.phase_start = now;
            self.snap.stage_elapsed_s = 0.0;
        }
        self.snap.steps = steps.max(1);
        self.snap.step = step.min(self.snap.steps);
        self.snap.last_step_ms = step_ms.as_secs_f64() * 1000.0;
        self.update_preview(preview);
        self.dirty = true;
    }

    fn update_preview(&mut self, preview: &[f32]) {
        let area = self.latent_w.saturating_mul(self.latent_h);
        if area == 0 || preview.len() < 24 * area {
            return;
        }
        let px_w = self.grid.px_w().max(0) as usize;
        let px_h = self.grid.px_h().max(0) as usize;
        if px_w == 0 || px_h == 0 {
            return;
        }
        if let Some(display) = project_preview(preview, self.latent_w, self.latent_h, px_w, px_h) {
            self.preview_rgb = display;
        }
    }

    pub fn sample_done(&mut self, now: Duration, sampling_time: Duration) {
        self.refresh_times(now);
        if self.snap.phase == HudPhase::Sample || self.snap.phase == HudPhase::Encode {
            self.snap.dit_ms = sampling_time.as_secs_f64() * 1000.0;
        }
        self.snap.phase = HudPhase::Decode;
        self.phase_start = now;
        self.snap.stage_elapsed_s = 0.0;
        self.dirty = true;
    }

    fn render(&mut self, now: Duration) {
        self.refresh_times(now);
        if self.has_status && !self.has_drawn {
            self.output.extend_from_slice(b"\r\x1b[K");
            self.has_status = false;
        }
        let rows = self.grid.rows.max(0) as usize;
        let is_redraw = self.has_drawn;
        let frame = format_hud(
            &self.snap,
            &self.preview_rgb,
            rows,
            self.grid.cols.max(0) as usize,
            self.term_cols,
            is_redraw,
        );
        let body = if is_redraw {
            let prefix = format!("\x1b[{rows}A\r");
            let rest = frame.strip_prefix(&prefix).unwrap_or(&frame);
            let mut body = Vec::with_capacity(rest.len() + 8);
            body.extend_from_slice(b"\x1b[?25l");
            body.extend_from_slice(rest.as_bytes());
            body
        } else {
            frame.as_bytes().to_vec()
        };
        self.last_frame = Some(Arc::new(HudFrame { rows, body }));
        self.frame_pending = true;
        self.output.extend_from_slice(frame.as_bytes());
        self.has_drawn = true;
        self.last_draw = Some(now);
        self.dirty = false;
    }

    /// Worker tick. Encodes/decodes animate every 80 ms like the original;
    /// sampling refreshes on events and at most once a second during a stall.
    pub fn tick(&mut self, now: Duration) -> bool {
        if self.finished || !self.started {
            return false;
        }
        self.refresh_times(now);
        let draw = match self.snap.phase {
            HudPhase::Encode | HudPhase::Decode => {
                self.dirty
                    || self
                        .last_draw
                        .is_none_or(|last| now >= last + HUD_ANIMATION)
            }
            HudPhase::Sample => {
                let event_due = self.dirty;
                let refresh_due = self
                    .last_draw
                    .is_none_or(|last| now >= last + HUD_SAMPLE_REFRESH);
                event_due || refresh_due
            }
            HudPhase::Done => false,
        };
        if draw {
            self.render(now);
        }
        draw
    }

    /// Commit the final `✓` frame only after the output was muxed/verified.
    pub fn finish_success(&mut self, now: Duration) {
        if self.finished {
            return;
        }
        self.refresh_times(now);
        if self.snap.phase == HudPhase::Decode {
            self.snap.decode_ms = now.saturating_sub(self.phase_start).as_secs_f64() * 1000.0;
        }
        self.snap.phase = HudPhase::Done;
        self.snap.step = self.snap.steps;
        self.render(now);
        self.output.extend_from_slice(b"\x1b[?25h");
        self.finished = true;
        self.dirty = false;
    }

    /// Failure/cancel path: never draws the success frame; restores the
    /// terminal cursor or clears a lone status line.
    pub fn abort(&mut self, now: Duration) {
        if self.finished {
            return;
        }
        self.refresh_times(now);
        if self.has_drawn {
            self.output.extend_from_slice(b"\x1b[?25h");
        } else if self.has_status {
            self.output.extend_from_slice(b"\r\x1b[K");
            self.has_status = false;
        }
        self.finished = true;
        self.dirty = false;
    }
}

// ---- terminal fd handling -------------------------------------------------

#[cfg(unix)]
mod sys {
    use std::os::raw::{c_int, c_ulong, c_void};
    extern "C" {
        pub fn dup(fd: c_int) -> c_int;
        pub fn dup2(old: c_int, new: c_int) -> c_int;
        pub fn close(fd: c_int) -> c_int;
        pub fn pipe(fds: *mut c_int) -> c_int;
        pub fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        pub fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        pub fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
        pub fn signal(sig: c_int, handler: usize) -> usize;
        pub fn _exit(code: c_int) -> !;
    }
    pub const POLLIN: i16 = 0x001;
    pub const SIGINT: c_int = 2;
    pub const SIGTERM: c_int = 15;

    #[repr(C)]
    pub struct PollFd {
        pub fd: c_int,
        pub events: i16,
        pub revents: i16,
    }

    pub fn read_chunk(fd: c_int, buf: &mut [u8]) -> isize {
        unsafe { read(fd, buf.as_mut_ptr().cast(), buf.len()) }
    }

    pub fn poll_read(fd: c_int, timeout_ms: c_int) -> c_int {
        let mut pfd = PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        unsafe { poll(&mut pfd, 1, timeout_ms) }
    }

    pub fn write_all(fd: c_int, mut data: &[u8]) {
        while !data.is_empty() {
            let n = unsafe { write(fd, data.as_ptr().cast(), data.len()) };
            if n <= 0 {
                break;
            }
            data = &data[n as usize..];
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::os::raw::c_int;
    extern "C" {
        #[link_name = "_dup"]
        pub fn dup(fd: c_int) -> c_int;
        #[link_name = "_dup2"]
        pub fn dup2(old: c_int, new: c_int) -> c_int;
        #[link_name = "_close"]
        pub fn close(fd: c_int) -> c_int;
        #[link_name = "_pipe"]
        pub fn pipe(fds: *mut c_int, psize: u32, textmode: c_int) -> c_int;
        #[link_name = "_write"]
        pub fn write(fd: c_int, buf: *const u8, count: u32) -> c_int;
        #[link_name = "_read"]
        pub fn read(fd: c_int, buf: *mut u8, count: u32) -> c_int;
    }
    pub fn read_chunk(fd: c_int, buf: &mut [u8]) -> isize {
        unsafe {
            read(
                fd,
                buf.as_mut_ptr(),
                buf.len().min(i32::MAX as usize) as u32,
            ) as isize
        }
    }
    pub fn write_all(fd: c_int, mut data: &[u8]) {
        while !data.is_empty() {
            let n = unsafe { write(fd, data.as_ptr(), data.len().min(i32::MAX as usize) as u32) };
            if n <= 0 {
                break;
            }
            data = &data[n as usize..];
        }
    }
}

static SIGNAL_FD: AtomicI32 = AtomicI32::new(-1);
#[cfg(unix)]
static PREV_SIGINT: AtomicUsize = AtomicUsize::new(0);
#[cfg(unix)]
static PREV_SIGTERM: AtomicUsize = AtomicUsize::new(0);

#[cfg(unix)]
extern "C" fn hud_signal_handler(sig: std::os::raw::c_int) {
    let fd = SIGNAL_FD.load(Ordering::Relaxed);
    if fd >= 0 {
        let msg = b"\x1b[?25h\n";
        unsafe {
            sys::write(fd, msg.as_ptr().cast(), msg.len());
        }
    }
    unsafe { sys::_exit(128 + sig) }
}

/// Terminal writer shared by the HUD worker and the stderr drain thread.
/// All bytes eventually reach the saved real stderr fd under one lock, so
/// ordinary diagnostics can never be interleaved into a HUD frame.
#[derive(Default)]
struct TermDisplay {
    status: Option<Vec<u8>>,
    frame: Option<Arc<HudFrame>>,
}

struct TermInner {
    fd: i32,
    display: TermDisplay,
}

struct TermWriter {
    inner: Mutex<TermInner>,
}

impl TermWriter {
    fn new(fd: i32) -> Self {
        Self {
            inner: Mutex::new(TermInner {
                fd,
                display: TermDisplay::default(),
            }),
        }
    }

    fn write_batch(&self, batch: &HudBatch) {
        if batch.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if !batch.bytes.is_empty() {
            sys::write_all(inner.fd, &batch.bytes);
        }
        if let Some(status) = &batch.status {
            inner.display.status = Some(status.clone());
            inner.display.frame = None;
        } else if let Some(frame) = &batch.frame {
            inner.display.frame = Some(frame.clone());
            inner.display.status = None;
        }
    }

    fn write_final(&self, bytes: &[u8]) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if !bytes.is_empty() {
            sys::write_all(inner.fd, bytes);
        }
        inner.display = TermDisplay::default();
    }

    /// Forward an ordinary stderr line. If the HUD is currently displayed,
    /// erase it, print the log, then redraw the last frame underneath.
    fn write_log(&self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::with_capacity(bytes.len() + 64);
        if let Some(status) = &inner.display.status {
            out.extend_from_slice(b"\r\x1b[K");
            out.extend_from_slice(bytes);
            if !bytes.ends_with(b"\n") {
                out.push(b'\n');
            }
            out.extend_from_slice(status);
        } else if let Some(frame) = &inner.display.frame {
            out.extend_from_slice(format!("\x1b[{}A\r\x1b[J", frame.rows).as_bytes());
            out.extend_from_slice(bytes);
            if !bytes.ends_with(b"\n") {
                out.push(b'\n');
            }
            out.extend_from_slice(&frame.body);
        } else {
            out.extend_from_slice(bytes);
        }
        sys::write_all(inner.fd, &out);
    }
}

fn forward_log_lines(writer: &TermWriter, pending: &mut Vec<u8>) {
    let mut end = 0usize;
    while let Some(rel) = pending[end..].iter().position(|&b| b == b'\n') {
        end += rel + 1;
    }
    if end > 0 {
        writer.write_log(&pending[..end]);
        pending.drain(..end);
    }
}

#[cfg(unix)]
fn drain_stderr(rfd: i32, writer: &TermWriter, stop: &AtomicBool) {
    let mut pending = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let ready = sys::poll_read(rfd, 20);
        if ready > 0 {
            let n = sys::read_chunk(rfd, &mut buf);
            if n > 0 {
                pending.extend_from_slice(&buf[..n as usize]);
                forward_log_lines(writer, &mut pending);
                continue;
            }
            if n == 0 {
                break;
            }
            if stop.load(Ordering::Relaxed) {
                break;
            }
            continue;
        }
        if ready == 0 {
            if stop.load(Ordering::Relaxed) {
                break;
            }
        } else if stop.load(Ordering::Relaxed) {
            break;
        }
    }
    if !pending.is_empty() {
        writer.write_log(&pending);
    }
    unsafe {
        sys::close(rfd);
    }
}

#[cfg(not(unix))]
fn drain_stderr(rfd: i32, writer: &TermWriter, stop: &AtomicBool) {
    let mut pending = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = sys::read_chunk(rfd, &mut buf);
        if n > 0 {
            pending.extend_from_slice(&buf[..n as usize]);
            forward_log_lines(writer, &mut pending);
            continue;
        }
        break;
    }
    if !pending.is_empty() {
        writer.write_log(&pending);
    }
    let _ = stop;
    unsafe {
        sys::close(rfd);
    }
}

struct HudTerm {
    saved_fd: i32,
    write_fd: i32,
    drain: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    writer: Arc<TermWriter>,
    restore: bool,
}

impl HudTerm {
    fn open() -> Self {
        let saved = unsafe { sys::dup(2) };
        if saved < 0 {
            return Self {
                saved_fd: -1,
                write_fd: -1,
                drain: None,
                stop: Arc::new(AtomicBool::new(false)),
                writer: Arc::new(TermWriter::new(2)),
                restore: false,
            };
        }
        let mut fds = [-1i32; 2];
        #[cfg(unix)]
        let pipe_ok = unsafe { sys::pipe(fds.as_mut_ptr()) } == 0;
        #[cfg(windows)]
        let pipe_ok = unsafe { sys::pipe(fds.as_mut_ptr(), 65536, 0) } == 0;
        let writer = Arc::new(TermWriter::new(saved));
        let stop = Arc::new(AtomicBool::new(false));
        let mut drain = None;
        let mut write_fd = -1;
        if pipe_ok {
            let (rfd, wfd) = (fds[0], fds[1]);
            unsafe {
                sys::dup2(wfd, 2);
            }
            write_fd = wfd;
            let worker_writer = writer.clone();
            let worker_stop = stop.clone();
            match std::thread::Builder::new()
                .name("tela-hud-log-drain".into())
                .spawn(move || drain_stderr(rfd, &worker_writer, &worker_stop))
            {
                Ok(handle) => drain = Some(handle),
                Err(_) => {
                    unsafe {
                        sys::dup2(saved, 2);
                        sys::close(rfd);
                        sys::close(wfd);
                    }
                    write_fd = -1;
                }
            }
        }
        SIGNAL_FD.store(saved, Ordering::Relaxed);
        #[cfg(unix)]
        unsafe {
            PREV_SIGINT.store(
                sys::signal(sys::SIGINT, hud_signal_handler as *const () as usize),
                Ordering::Relaxed,
            );
            PREV_SIGTERM.store(
                sys::signal(sys::SIGTERM, hud_signal_handler as *const () as usize),
                Ordering::Relaxed,
            );
        }
        Self {
            saved_fd: saved,
            write_fd,
            drain,
            stop,
            writer,
            restore: true,
        }
    }

    fn restore(&mut self) {
        if !self.restore {
            return;
        }
        // Restore the process stderr first so no new bytes enter the pipe.
        unsafe {
            sys::dup2(self.saved_fd, 2);
        }
        if self.write_fd >= 0 {
            unsafe {
                sys::close(self.write_fd);
            }
            self.write_fd = -1;
        }
        self.stop.store(true, Ordering::Relaxed);
        SIGNAL_FD.store(-1, Ordering::Relaxed);
        #[cfg(unix)]
        unsafe {
            sys::signal(sys::SIGINT, PREV_SIGINT.load(Ordering::Relaxed));
            sys::signal(sys::SIGTERM, PREV_SIGTERM.load(Ordering::Relaxed));
        }
        if let Some(handle) = self.drain.take() {
            let _ = handle.join();
        }
        unsafe {
            sys::close(self.saved_fd);
        }
        self.saved_fd = -1;
        self.restore = false;
    }
}

impl Drop for HudTerm {
    fn drop(&mut self) {
        self.restore();
    }
}

struct HudShared {
    core: HudCore,
    stop: bool,
}

/// Threaded HUD writer. Owns the terminal redirection and restores the
/// cursor/fd on success, error, cancellation or drop.
pub(crate) struct VideoHud {
    shared: Arc<(Mutex<HudShared>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    term: HudTerm,
    start: Instant,
    finished: bool,
}

impl VideoHud {
    pub fn open(mut config: HudConfig) -> Self {
        if config.term_cols == 0 {
            match crossterm::terminal::size() {
                Ok((cols, rows)) => {
                    config.term_cols = cols as usize;
                    config.term_rows = rows as usize;
                }
                Err(_) => {
                    config.term_cols = 80;
                    config.term_rows = 0;
                }
            }
        }
        let start = Instant::now();
        let mut core = HudCore::new(config);
        let term = HudTerm::open();
        core.start(Duration::ZERO);
        let boot = core.take_batch();
        term.writer.write_batch(&boot);
        let shared = Arc::new((Mutex::new(HudShared { core, stop: false }), Condvar::new()));
        let worker_shared = shared.clone();
        let worker_writer = term.writer.clone();
        let worker = std::thread::Builder::new()
            .name("tela-video-hud".into())
            .spawn(move || loop {
                let batch = {
                    let (lock, cv) = &*worker_shared;
                    let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                    if guard.stop {
                        break;
                    }
                    let now = start.elapsed();
                    let drew = guard.core.tick(now);
                    let batch = guard.core.take_batch();
                    if !drew {
                        let _ = cv.wait_timeout(guard, HUD_WORKER_WAIT);
                    }
                    batch
                };
                if !batch.is_empty() {
                    worker_writer.write_batch(&batch);
                }
            })
            .ok();
        Self {
            shared,
            worker,
            term,
            start,
            finished: false,
        }
    }

    fn update(&self, f: impl FnOnce(&mut HudCore, Duration)) {
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        let now = self.start.elapsed();
        f(&mut guard.core, now);
        cv.notify_all();
    }

    pub fn plan(&self, plan: HudPlan) {
        self.update(|core, now| core.plan(now, plan));
    }

    pub fn replan(&self, plan: HudPlan) {
        self.update(|core, now| core.replan(now, plan));
    }

    pub fn stage(&self, width: usize, height: usize, latent_w: usize, latent_h: usize) {
        self.update(|core, _| core.stage(width, height, latent_w, latent_h));
    }

    pub fn block_submitted(&self, step: usize, steps: usize, block: usize, blocks: usize) {
        self.update(|core, now| core.block_submitted(now, step, steps, block, blocks));
    }

    pub fn step_done(
        &self,
        step: usize,
        steps: usize,
        sigma: f32,
        preview: &[f32],
        step_ms: Duration,
    ) {
        self.update(|core, now| core.step_done(now, step, steps, sigma, preview, step_ms));
    }

    pub fn sample_done(&self, sampling_time: Duration) {
        self.update(|core, now| core.sample_done(now, sampling_time));
    }

    fn stop_worker(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.stop = true;
            cv.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }

    pub fn finish_success(&mut self) {
        if self.finished {
            return;
        }
        self.stop_worker();
        let batch = {
            let (lock, _) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            let now = self.start.elapsed();
            guard.core.finish_success(now);
            guard.core.take_batch()
        };
        self.term.writer.write_final(&batch.bytes);
        self.term.restore();
        self.finished = true;
    }

    pub fn abort(&mut self) {
        if self.finished {
            return;
        }
        self.stop_worker();
        let batch = {
            let (lock, _) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            let now = self.start.elapsed();
            guard.core.abort(now);
            guard.core.take_batch()
        };
        self.term.writer.write_final(&batch.bytes);
        self.term.restore();
        self.finished = true;
    }
}

impl Drop for VideoHud {
    fn drop(&mut self) {
        if !self.finished {
            self.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::resolve_mode;
    use super::*;
    use std::time::Duration;

    fn strip_ansi(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == 0x1b && bytes.get(i + 1) == Some(&b'[') {
                i += 2;
                while i < bytes.len() && !(b'@'..=b'~').contains(&bytes[i]) {
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
                continue;
            }
            let lead = bytes[i];
            let len = if lead & 0xE0 == 0xC0 {
                2
            } else if lead & 0xF0 == 0xE0 {
                3
            } else if lead & 0xF8 == 0xF0 {
                4
            } else {
                1
            }
            .min(bytes.len() - i);
            out.push_str(&text[i..i + len]);
            i += len;
        }
        out
    }

    fn split_lines(text: &str) -> Vec<String> {
        let mut lines = Vec::new();
        let mut start = 0;
        for (i, b) in text.bytes().enumerate() {
            if b == b'\n' {
                lines.push(text[start..i].to_string());
                start = i + 1;
            }
        }
        if start < text.len() {
            lines.push(text[start..].to_string());
        }
        lines
    }

    fn visible_cols(text: &str) -> usize {
        strip_ansi(text).chars().count()
    }

    fn replay_config() -> HudConfig {
        HudConfig {
            output_name: "studio_replay.mp4".into(),
            width: 1280,
            height: 736,
            latent_w: 80,
            latent_h: 46,
            frames: 124,
            steps: 6,
            total_blocks: 50,
            quant: "INT4".into(),
            gpu_name: "Radeon RX 7900 XTX".into(),
            arch: "gfx1100".into(),
            vram_budget_bytes: 0,
            is_spark: false,
            term_cols: 80,
            term_rows: 24,
            compute_branches: 1,
            compute_estimate: true,
        }
    }

    fn replay_plan() -> HudPlan {
        HudPlan {
            rows: 30310,
            resident_blocks: 50,
            total_blocks: 50,
            stream_bytes: 0,
            vram_free_bytes: 18u64 << 30,
            vram_total_bytes: 24u64 << 30,
            is_spark: false,
            spark_topk: 0.2,
            steps: 6,
        }
    }

    fn synthetic_latent(w: usize, h: usize, phase: f32) -> Vec<f32> {
        let area = w * h;
        let mut z = vec![0f32; 24 * area];
        let phase_i = (phase * 17.0) as i32;
        for c in 0..24 {
            for i in 0..area {
                let x = (i % w) as i32;
                let y = (i / w) as i32;
                // Integer-pattern synthetic data keeps the replay fixture
                // byte-stable across libm implementations.
                let v =
                    ((c as i32 * 31 + x * 13 + y * 7 + phase_i).rem_euclid(41) - 20) as f32 / 20.0;
                z[c * area + i] =
                    v * (if c < 3 { 0.4 } else { 0.08 }) + if c == 2 { 0.5 } else { 0.0 };
            }
        }
        z
    }

    #[test]
    fn halfblock_truecolor_encoding_matches_original() {
        let rgb = [10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let mut out = String::new();
        encode_halfblock_row(&rgb, 2, 0, 1, &mut out);
        assert_eq!(
            out,
            "\x1b[38;2;10;20;30m\x1b[48;2;70;80;90m\u{2580}\
             \x1b[38;2;40;50;60m\x1b[48;2;100;110;120m\u{2580}\x1b[0m"
        );
    }

    #[test]
    fn sfumato_and_weighted_progress_match_original() {
        let g0 = sfumato_glyphs(&sfumato_levels(0.0, 24));
        let g50 = sfumato_glyphs(&sfumato_levels(0.5, 24));
        let g100 = sfumato_glyphs(&sfumato_levels(1.0, 24));
        assert_eq!(g0, "\u{00b7}".repeat(24));
        assert_eq!(g50, "\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2593}\u{2592}\u{2591}\u{00b7}\u{00b7}\u{00b7}\u{00b7}\u{00b7}\u{00b7}\u{00b7}\u{00b7}\u{00b7}\u{00b7}\u{00b7}");
        assert_eq!(g100, "\u{2588}".repeat(24));
        let mut prev = -1;
        for t in 0..=60 {
            let lv = sfumato_levels(t as f32 / 60.0, 24);
            assert_eq!(lv.len(), 24);
            let energy: i32 = lv.iter().map(|&v| i32::from(v)).sum();
            assert!(energy >= prev);
            prev = energy;
        }
        let bar = sfumato_bar(0.5, 24);
        assert!(bar.ends_with(RESET));
        assert_eq!(strip_ansi(&bar), g50);
        assert_eq!(weighted_step_fraction(0, 6, 0, 50, false), 0.0);
        assert!((weighted_step_fraction(2, 6, 0, 50, false) - 2.0 / 6.0).abs() < 1e-6);
        assert!((weighted_step_fraction(2, 6, 50, 50, false) - 0.5).abs() < 1e-6);
        assert!((weighted_step_fraction(2, 6, 0, 50, true) - 3.0 / 7.0).abs() < 1e-6);
    }

    #[test]
    fn linear_light_downsample_and_bilinear_resize_match_original() {
        let checker = [0u8, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255];
        let mut dst = [0u8; 3];
        downsample_rgb_box(&checker, 2, 2, &mut dst, 1, 1);
        assert_eq!(dst, [188, 188, 188]);
        let row = [10u8, 20, 30, 200, 100, 50];
        let mut mid = [0u8; 3];
        resize_rgb(&row, 2, 1, &mut mid, 1, 1);
        assert_eq!(mid, [105, 60, 40]);
        let mut up = [0u8; 12];
        resize_rgb(&[9, 8, 7], 1, 1, &mut up, 2, 2);
        assert_eq!(up, [9, 8, 7, 9, 8, 7, 9, 8, 7, 9, 8, 7]);
    }

    #[test]
    fn preview_grid_tight_terminal_never_wraps() {
        let grid = fit_preview_grid(46, 82, 100, 0, 1.0);
        assert_eq!(grid, PreviewGrid { rows: 20, cols: 22 });
        let tight = fit_preview_grid(46, 82, 74, 0, 1.0);
        assert_eq!(tight, PreviewGrid { rows: 14, cols: 16 });
        let mut s = HudSnapshot {
            phase: HudPhase::Sample,
            output_name: "crush.mp4".into(),
            gpu_name: "Radeon RX 7900 XTX".into(),
            arch: "gfx1100".into(),
            quant: "INT4".into(),
            frames: 124,
            width: 1280,
            height: 736,
            step: 2,
            steps: 6,
            total_blocks: 50,
            resident_blocks: 50,
            elapsed_s: 14.7,
            stage_elapsed_s: 12.7,
            last_step_ms: 3500.0,
            encode_ms: 1900.0,
            dit_ms: 12700.0,
            ..Default::default()
        };
        for step in [0usize, 1, 3, 6] {
            s.step = step;
            let ph = make_placeholder_rgb(tight.px_w() as usize, tight.px_h() as usize);
            let out = format_hud(&s, &ph, tight.rows as usize, tight.cols as usize, 74, false);
            let lines = split_lines(&strip_ansi(&out));
            assert_eq!(lines.len(), tight.rows as usize);
            for line in &lines {
                assert!(visible_cols(line) <= 74, "wrapped line: {line:?}");
            }
            assert!(!out.contains('\u{250c}') && !out.contains('\u{2502}'));
        }
    }

    #[test]
    fn five_line_hud_layout_matches_original_information() {
        let grid = fit_preview_grid(46, 82, 100, 0, 1.0);
        let ph = make_placeholder_rgb(grid.px_w() as usize, grid.px_h() as usize);
        let mut s = HudSnapshot {
            phase: HudPhase::Sample,
            output_name: "crush.mp4".into(),
            gpu_name: "RTX 4090".into(),
            arch: "sm_89".into(),
            quant: "W4A4".into(),
            frames: 73,
            width: 736,
            height: 1312,
            step: 2,
            steps: 6,
            packed_rows: 30310,
            resident_blocks: 50,
            total_blocks: 50,
            is_spark: true,
            spark_topk: 0.2,
            vram_used_bytes: 7usize << 30,
            vram_total_bytes: 24usize << 30,
            elapsed_s: 14.7,
            stage_elapsed_s: 12.7,
            last_step_ms: 3500.0,
            step_tflops: estimate_dense_tflops_per_step(30310, 50, 1),
            tops_estimated: true,
            encode_ms: 1900.0,
            dit_ms: 12700.0,
            decode_ms: -1.0,
            ..Default::default()
        };
        let first = format_hud(&s, &ph, grid.rows as usize, grid.cols as usize, 100, false);
        let redraw = format_hud(&s, &ph, grid.rows as usize, grid.cols as usize, 100, true);
        assert!(first.starts_with("\x1b[?25l"));
        assert!(redraw.starts_with(&format!("\x1b[{}A\r", grid.rows)));
        let plain = strip_ansi(&first);
        let lines = split_lines(&plain);
        assert_eq!(lines.len(), grid.rows as usize);
        for forbidden in ["┌", "┐", "└", "┘", "│", "─", "╭", "╮", "╰", "╯"] {
            assert!(!plain.contains(forbidden), "{forbidden}");
        }
        assert!(
            plain.contains("tela  0.92 MP · 73f · RTX 4090 (sm_89) · W4A4"),
            "{plain}"
        );
        let exp_bar = sfumato_glyphs(&sfumato_levels(2.0 / 6.0, 24));
        assert!(plain.contains(&format!("step 2/6   {exp_bar}")), "{plain}");
        assert!(plain.contains("33%"));
        assert!(plain.contains("14.7 s/~25s left"), "{plain}");
        assert!(plain.contains("7.0 / 24.0 GB · 50/50 res · ring idle"));
        assert!(plain.contains("spark 20% · 3.5 s/step · ~"));
        assert!(plain.contains(&format!(
            "~{:.0} TOPS",
            s.step_tflops / (s.last_step_ms / 1000.0)
        )));
        assert!(plain.contains("→ crush.mp4  (enc 1.9 s · dit 12.7 s · dec --)"));
        for cinnabar in ["238;75;43", "247;111;77", "204;54;30"] {
            assert!(!first.contains(cinnabar), "{cinnabar}");
        }
        let mut missing = s.clone();
        missing.step_tflops = 0.0;
        missing.last_step_ms = 0.0;
        let missing_plain = strip_ansi(&format_hud(
            &missing,
            &ph,
            grid.rows as usize,
            grid.cols as usize,
            100,
            true,
        ));
        assert!(missing_plain.contains("-- s/step · -- TOPS"));

        s.phase = HudPhase::Done;
        s.step = 6;
        s.resident_blocks = 19;
        s.stream_bytes = 7_000_000_000;
        s.vram_budget_bytes = 8usize << 30;
        s.decode_ms = 1300.0;
        let tight = fit_preview_grid(46, 82, 74, 0, 1.0);
        let ph_tight = make_placeholder_rgb(tight.px_w() as usize, tight.px_h() as usize);
        let done = format_hud(
            &s,
            &ph_tight,
            tight.rows as usize,
            tight.cols as usize,
            74,
            true,
        );
        let done_txt = strip_ansi(&done);
        assert!(done_txt.contains("done 6/6"));
        assert!(done_txt.contains("19/50 res"));
        assert!(done_txt.contains("ring 2.0 GB/s"));
        assert!(done_txt.contains("✓ crush.mp4  (enc 1.9 s · dit 12.7 s · dec 1.3 s)"));
        assert!(done_txt.contains("7.0 / 8.0 GB"));
        for line in split_lines(&done_txt) {
            assert!(visible_cols(&line) <= 74, "wrap: {line}");
        }
    }

    #[test]
    fn first_step_only_times_and_blocks_never_claim_completion() {
        let mut core = HudCore::new(replay_config());
        core.start(Duration::ZERO);
        assert!(core.tick(Duration::ZERO));
        core.take_output();
        core.plan(Duration::from_millis(2000), replay_plan());
        assert_eq!(core.snapshot().encode_ms, 2000.0);
        assert!(core.tick(Duration::from_millis(2000)));
        let frame = String::from_utf8(core.take_output()).unwrap();
        let plain = strip_ansi(&frame);
        assert!(plain.contains("step 0/6"), "{plain}");
        assert!(plain.contains("0%"));
        assert!(!plain.contains("left"));
        assert!(!plain.contains("/ ~"));
        assert!(plain.contains("-- s/step"));
        assert!(plain.contains("-- TOPS"));
        assert!(plain.contains("enc 2.0 s · dit 0.0 s · dec --"));

        for (t, block) in [(2500u64, 10usize), (2600, 20), (2700, 30), (2800, 40)] {
            core.block_submitted(Duration::from_millis(t), 1, 6, block, 50);
            assert!(
                !core.tick(Duration::from_millis(t)),
                "block callback must not force a redraw"
            );
            assert!(core.take_output().is_empty());
        }
        assert_eq!(core.snapshot().step, 0);
        assert_eq!(core.snapshot().submitted_block, 40);
        // One-second stall refresh keeps the HUD alive without advancing.
        assert!(core.tick(Duration::from_millis(3000)));
        let stuck = strip_ansi(&String::from_utf8(core.take_output()).unwrap());
        assert!(stuck.contains("step 0/6"));
        assert!(stuck.contains("0%"));
        assert!(stuck.contains("-- s/step"));
        assert!(!stuck.contains("left"));
        assert_eq!(core.snapshot().step, 0);

        core.step_done(
            Duration::from_millis(12000),
            1,
            6,
            0.99,
            &[],
            Duration::from_millis(9000),
        );
        assert_eq!(core.snapshot().step, 1);
        assert!(core.tick(Duration::from_millis(12001)));
        let after = strip_ansi(&String::from_utf8(core.take_output()).unwrap());
        assert!(after.contains("step 1/6"), "{after}");
        assert!(after.contains("16%"));
        assert!(after.contains("9.0 s/step"));
        assert!(after.contains("12.0 s/~50s left"), "{after}");
        assert!(after.contains("~") && after.contains("TOPS"));
    }

    #[test]
    fn animation_and_stall_refresh_are_throttled() {
        let mut core = HudCore::new(replay_config());
        core.start(Duration::ZERO);
        assert!(core.tick(Duration::ZERO));
        core.take_output();
        assert!(!core.tick(Duration::from_millis(79)));
        assert!(core.tick(Duration::from_millis(80)));
        core.take_output();
        assert!(!core.tick(Duration::from_millis(159)));
        assert!(core.tick(Duration::from_millis(160)));
        core.take_output();

        core.plan(Duration::from_millis(2000), replay_plan());
        assert!(core.tick(Duration::from_millis(2000)));
        core.take_output();
        core.step_done(
            Duration::from_millis(3000),
            1,
            6,
            0.99,
            &[],
            Duration::from_secs(1),
        );
        assert!(core.tick(Duration::from_millis(3000)));
        core.take_output();
        let mut last = 3000u64;
        let mut draws = 0usize;
        for t in (3050u64..=20000).step_by(50) {
            if core.tick(Duration::from_millis(t)) {
                assert!(
                    t - last >= HUD_SAMPLE_REFRESH.as_millis() as u64,
                    "sample redraw {t} ms after {last} ms"
                );
                last = t;
                draws += 1;
                core.take_output();
            }
        }
        assert!(
            (16..=17).contains(&draws),
            "expected ~1 Hz refresh, got {draws}"
        );

        core.sample_done(Duration::from_millis(21000), Duration::from_secs(19));
        assert!(core.tick(Duration::from_millis(21000)));
        let decode = strip_ansi(&String::from_utf8(core.take_output()).unwrap());
        assert!(decode.contains("decode"));
        assert!(!core.tick(Duration::from_millis(21079)));
        assert!(core.tick(Duration::from_millis(21080)));
        core.take_output();
    }

    #[test]
    fn success_requires_finish_and_abort_restores_cursor() {
        let mut status_only = HudCore::new(replay_config());
        status_only.start(Duration::ZERO);
        let boot = String::from_utf8(status_only.take_output()).unwrap();
        assert!(boot.contains('\r') && boot.contains("\x1b[K"));
        assert!(!boot.contains("\x1b[?25l"));
        status_only.abort(Duration::from_millis(100));
        let cleared = String::from_utf8(status_only.take_output()).unwrap();
        assert!(cleared.contains("\r\x1b[K"));
        assert!(!cleared.contains("\x1b[?25l") && !cleared.contains('✓'));
        assert!(!status_only.has_drawn());
        assert!(status_only.finished());
        assert!(!status_only.tick(Duration::from_millis(200)));

        let mut aborted = HudCore::new(replay_config());
        aborted.start(Duration::ZERO);
        assert!(aborted.tick(Duration::ZERO));
        aborted.take_output();
        aborted.plan(Duration::from_millis(1000), replay_plan());
        assert!(aborted.tick(Duration::from_millis(1000)));
        let drawn = String::from_utf8(aborted.take_output()).unwrap();
        assert!(!drawn.contains('✓'));
        aborted.abort(Duration::from_millis(2000));
        let restored = String::from_utf8(aborted.take_output()).unwrap();
        assert!(restored.ends_with("\x1b[?25h"));
        assert!(!restored.contains('✓'));
        assert!(aborted.finished());
        assert!(!aborted.tick(Duration::from_millis(3000)));

        let mut core = HudCore::new(replay_config());
        core.start(Duration::ZERO);
        assert!(core.tick(Duration::ZERO));
        core.take_output();
        core.plan(Duration::from_millis(1000), replay_plan());
        assert!(core.tick(Duration::from_millis(1000)));
        core.take_output();
        for step in 1..=6usize {
            let at = 1000 + step as u64 * 500;
            core.step_done(
                Duration::from_millis(at),
                step,
                6,
                0.5,
                &synthetic_latent(80, 46, step as f32),
                Duration::from_millis(500),
            );
            assert!(core.tick(Duration::from_millis(at)));
            let frame = String::from_utf8(core.take_output()).unwrap();
            assert!(!frame.contains('✓'), "premature success at step {step}");
        }
        core.sample_done(Duration::from_millis(5000), Duration::from_millis(4000));
        assert!(core.tick(Duration::from_millis(5000)));
        let decoding = strip_ansi(&String::from_utf8(core.take_output()).unwrap());
        assert!(decoding.contains("decode"));
        assert!(!decoding.contains('✓'));
        assert!(core.tick(Duration::from_millis(5080)));
        core.take_output();
        core.finish_success(Duration::from_millis(6000));
        let done = String::from_utf8(core.take_output()).unwrap();
        assert!(done.ends_with("\x1b[?25h"));
        assert!(!done.starts_with("\x1b[?25l"));
        let plain = strip_ansi(&done);
        assert!(plain.contains("done 6/6"), "{plain}");
        assert!(plain.contains("✓ studio_replay.mp4"));
        assert!(
            plain.contains("(enc 1.0 s · dit 4.0 s · dec 1.0 s)"),
            "{plain}"
        );
        assert!(core.finished());
        assert!(!core.tick(Duration::from_millis(7000)));
        core.finish_success(Duration::from_millis(8000));
        assert!(core.take_output().is_empty());
    }

    #[test]
    fn synthetic_latent_multistep_preview_is_projected_and_drawn() {
        let config = HudConfig {
            width: 64,
            height: 64,
            latent_w: 4,
            latent_h: 4,
            frames: 9,
            steps: 3,
            total_blocks: 50,
            quant: "INT4".into(),
            gpu_name: "GPU".into(),
            arch: "gfx1100".into(),
            term_cols: 100,
            term_rows: 0,
            compute_branches: 1,
            compute_estimate: false,
            ..Default::default()
        };
        let mut core = HudCore::new(config);
        core.start(Duration::ZERO);
        core.take_output();
        let px_w = core.grid.px_w() as usize;
        let px_h = core.grid.px_h() as usize;
        core.plan(Duration::from_millis(500), replay_plan());
        assert!(core.tick(Duration::from_millis(500)));
        core.take_output();

        let zero = vec![0f32; 24 * 16];
        let expected_zero = project_preview(&zero, 4, 4, px_w, px_h).unwrap();
        assert_eq!(&expected_zero[..3], &[146, 139, 130]);
        core.step_done(
            Duration::from_millis(1500),
            1,
            3,
            0.9,
            &zero,
            Duration::from_millis(1000),
        );
        assert_eq!(core.preview_rgb, expected_zero);
        assert!(core.tick(Duration::from_millis(1500)));
        let first = String::from_utf8(core.take_output()).unwrap();
        let mut row = String::new();
        encode_halfblock_row(&expected_zero, px_w, 0, 1, &mut row);
        assert!(first.contains(&row));
        assert!(first.contains(&format!(
            "\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m\u{2580}",
            expected_zero[0],
            expected_zero[1],
            expected_zero[2],
            expected_zero[px_w * 3],
            expected_zero[px_w * 3 + 1],
            expected_zero[px_w * 3 + 2],
        )));

        let p1 = synthetic_latent(4, 4, 0.3);
        core.step_done(
            Duration::from_millis(2500),
            2,
            3,
            0.7,
            &p1,
            Duration::from_millis(1000),
        );
        let expected_p1 = project_preview(&p1, 4, 4, px_w, px_h).unwrap();
        assert_eq!(core.preview_rgb, expected_p1);
        assert!(core.tick(Duration::from_millis(2500)));
        let second = String::from_utf8(core.take_output()).unwrap();
        assert_ne!(first, second);

        let p2 = synthetic_latent(4, 4, 1.7);
        core.step_done(
            Duration::from_millis(3500),
            3,
            3,
            0.4,
            &p2,
            Duration::from_millis(1000),
        );
        let expected_p2 = project_preview(&p2, 4, 4, px_w, px_h).unwrap();
        assert_eq!(core.preview_rgb, expected_p2);
        assert_ne!(expected_p1, expected_p2);
        assert!(core.tick(Duration::from_millis(3500)));
        let third = String::from_utf8(core.take_output()).unwrap();
        assert_ne!(second, third);

        // A malformed/short observation must not replace the last real frame.
        core.step_done(
            Duration::from_millis(4500),
            3,
            3,
            0.2,
            &p2[..12],
            Duration::from_millis(1000),
        );
        assert_eq!(core.preview_rgb, expected_p2);
    }

    #[test]
    fn route_preview_off_needs_no_pixels_and_legacy_line_has_eta() {
        let off = RoutePreview::new(None, Mode::Off, 8, 4);
        assert!(!off.want_pixels());
        assert!(RoutePreview::new(None, Mode::Ascii, 8, 4).want_pixels());
        assert!(RoutePreview::new(None, Mode::Ansi, 8, 4).want_pixels());
        let legacy = legacy_step_line(
            1,
            6,
            0.990476,
            Duration::from_secs(1),
            Duration::from_secs(1),
        );
        assert!(legacy.contains("Step 1/6"), "{legacy}");
        assert!(legacy.contains("sigma 0.9905"), "{legacy}");
        assert!(legacy.contains("1.00s"), "{legacy}");
        assert!(legacy.contains("1.00 steps/s"), "{legacy}");
        assert!(legacy.contains("ETA 5.0s"), "{legacy}");
        let art = ascii_thumbnail(&synthetic_latent(8, 4, 0.4), 8, 4).unwrap();
        assert!(!art.contains('\x1b'), "{art:?}");
        assert!(art.lines().count() >= 1);
    }

    struct ReplayFrame {
        at_ms: u64,
        bytes: Vec<u8>,
        snap: HudSnapshot,
        grid: PreviewGrid,
    }

    fn record_replay_frame(core: &mut HudCore, at_ms: u64, frames: &mut Vec<ReplayFrame>) {
        let bytes = core.take_output();
        if bytes.is_empty() {
            return;
        }
        frames.push(ReplayFrame {
            at_ms,
            bytes,
            snap: core.snapshot().clone(),
            grid: core.grid,
        });
    }

    fn replay_recording() -> (HudCore, Vec<ReplayFrame>) {
        let core = HudCore::new(replay_config());
        let frames = Vec::new();
        let (mut core, mut frames) = (core, frames);
        core.start(Duration::ZERO);
        core.tick(Duration::ZERO);
        record_replay_frame(&mut core, 0, &mut frames);
        core.plan(Duration::from_millis(2200), replay_plan());
        core.tick(Duration::from_millis(2200));
        record_replay_frame(&mut core, 2200, &mut frames);
        for (t, block) in [
            (2500u64, 10usize),
            (2600, 20),
            (2700, 30),
            (2800, 40),
            (2900, 50),
        ] {
            core.block_submitted(Duration::from_millis(t), 1, 6, block, 50);
        }
        core.tick(Duration::from_millis(3300));
        record_replay_frame(&mut core, 3300, &mut frames);
        let step_times = [8000u64, 17500, 26000, 33000, 39000, 44000];
        let sigmas = [0.990476f32, 0.95, 0.8, 0.55, 0.3, 0.08];
        let mut prev_time = 2200u64;
        for (i, &at) in step_times.iter().enumerate() {
            let step = i + 1;
            let step_ms = Duration::from_millis(at - prev_time);
            prev_time = at;
            core.step_done(
                Duration::from_millis(at),
                step,
                6,
                sigmas[i],
                &synthetic_latent(80, 46, step as f32 * 0.6),
                step_ms,
            );
            core.tick(Duration::from_millis(at));
            record_replay_frame(&mut core, at, &mut frames);
        }
        core.block_submitted(Duration::from_millis(44500), 6, 6, 10, 50);
        core.tick(Duration::from_millis(45000));
        record_replay_frame(&mut core, 45000, &mut frames);
        core.sample_done(Duration::from_millis(45500), Duration::from_millis(43300));
        core.tick(Duration::from_millis(45500));
        record_replay_frame(&mut core, 45500, &mut frames);
        core.tick(Duration::from_millis(45580));
        record_replay_frame(&mut core, 45580, &mut frames);
        core.finish_success(Duration::from_millis(52000));
        record_replay_frame(&mut core, 52000, &mut frames);
        (core, frames)
    }

    const REPLAY_FIXTURE_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/fixtures/video_hud_v1.ansi"
    );

    #[test]
    fn studio_replay_fixture_for_pipeline() {
        let pipeline_mode = resolve_mode("on", false, false, true).unwrap();
        assert_eq!(pipeline_mode, Mode::Ansi);
        let (core, recorded) = replay_recording();
        let mut raw = Vec::new();
        let mut frames = Vec::new();
        for f in &recorded {
            raw.extend_from_slice(&f.bytes);
            let text = String::from_utf8(f.bytes.clone()).unwrap();
            let plain = strip_ansi(&text);
            let snap = &f.snap;
            frames.push(serde_json::json!({
                "at_ms": f.at_ms,
                "phase": format!("{:?}", snap.phase),
                "step": snap.step,
                "steps": snap.steps,
                "bytes": f.bytes.len(),
                "hide_cursor": text.contains("\x1b[?25l"),
                "show_cursor": text.contains("\x1b[?25h"),
                "redraw_cursor_up": text.contains(&format!("\x1b[{}A\r", f.grid.rows)),
                "clear_eol": text.contains("\x1b[K"),
                "plain": plain,
            }));
        }

        if let Ok(path) = std::env::var("TELA_HUD_REPLAY_PATH") {
            if !path.trim().is_empty() {
                std::fs::write(&path, &raw).expect("write TELA_HUD_REPLAY_PATH");
            }
        }
        assert!(frames.len() >= 10);
        let ats: Vec<u64> = frames
            .iter()
            .map(|f| f["at_ms"].as_u64().unwrap())
            .collect();
        assert!(ats.windows(2).all(|w| w[0] <= w[1]), "{ats:?}");
        assert_eq!(frames[0]["phase"], "Encode");
        let stalled = frames
            .iter()
            .find(|f| f["at_ms"] == 3300)
            .expect("stall refresh frame");
        assert_eq!(stalled["step"], 0);
        assert!(stalled["plain"].as_str().unwrap().contains("step 0/6"));
        let done = frames.last().unwrap();
        assert_eq!(done["phase"], "Done");
        assert_eq!(done["show_cursor"], true);
        assert!(done["plain"].as_str().unwrap().contains('✓'));
        for frame in &frames {
            let plain = frame["plain"].as_str().unwrap();
            let lines: Vec<&str> = plain.lines().collect();
            assert_eq!(lines.len(), core.grid.rows as usize);
            for line in lines {
                assert!(line.chars().count() <= replay_config().term_cols);
            }
        }
        let fixture = serde_json::json!({
            "fixture": "tela-video-hud-v1",
            "pipeline_mode": format!("{pipeline_mode:?}"),
            "grid": {"rows": core.grid.rows, "cols": core.grid.cols},
            "frames": frames,
        });
        println!("{}", serde_json::to_string_pretty(&fixture).unwrap());
    }

    #[test]
    fn committed_video_hud_fixture_matches_production_format() {
        let (core, recorded) = replay_recording();
        let mut raw = Vec::new();
        for f in &recorded {
            raw.extend_from_slice(&f.bytes);
        }
        let text = String::from_utf8(raw.clone()).expect("fixture is UTF-8");
        let plain = strip_ansi(&text);
        let fixture = std::fs::read(REPLAY_FIXTURE_PATH)
            .expect("tests/fixtures/video_hud_v1.ansi must be committed");
        assert_eq!(
            fixture, raw,
            "tests/fixtures/video_hud_v1.ansi drifted from HudCore production output"
        );

        assert_eq!(core.grid.rows, 12);
        assert_eq!(core.grid.cols, 22);
        assert!(
            plain.contains("step 0/6"),
            "fixture must include initial 0/6 step"
        );
        assert!(plain.contains("0%"), "fixture must include 0% progress");
        let stall = recorded
            .iter()
            .find(|f| f.at_ms == 3300)
            .expect("stall frame");
        let stall_plain = strip_ansi(&String::from_utf8(stall.bytes.clone()).unwrap());
        assert!(stall_plain.contains("step 0/6") && stall_plain.contains("0%"));
        assert!(!stall_plain.contains("left"), "{stall_plain}");
        assert!(!std::str::from_utf8(&stall.bytes).unwrap().contains("100%"));
        for step in 1..=6 {
            assert!(
                plain.contains(&format!("step {step}/6")),
                "fixture missing sampling step {step}/6"
            );
        }
        assert!(plain.contains("33%") || plain.contains("16%"));
        assert!(
            plain.contains("~"),
            "fixture must include remaining-time estimate"
        );
        assert!(plain.contains("left"), "fixture must include ETA text");
        assert!(
            plain.contains(" s/~"),
            "fixture must include elapsed/ETA timing"
        );
        assert!(
            text.contains("\x1b[38;2;"),
            "fixture must include truecolor preview"
        );
        assert!(
            text.contains('\u{2580}'),
            "fixture must include half-block preview"
        );
        assert!(
            plain.contains("decode"),
            "fixture must include decode stage"
        );
        assert!(
            plain.contains("done 6/6"),
            "fixture must include done state"
        );
        assert!(
            plain.contains("✓ studio_replay.mp4"),
            "fixture must include delivery line"
        );
        assert!(plain.contains("enc "), "fixture must include stage timings");
        assert!(plain.contains("dit "), "fixture must include DiT timing");
        assert!(plain.contains("dec "), "fixture must include decode timing");
        assert!(
            text.starts_with('\r'),
            "fixture must include initial status line"
        );
        assert!(
            text.contains("\x1b[?25l"),
            "fixture must hide the cursor for the HUD"
        );
        assert_eq!(
            recorded.last().unwrap().bytes.last().copied(),
            Some(b'h'),
            "final fixture frame must end with cursor restore"
        );
        assert!(
            text.ends_with("\x1b[?25h"),
            "fixture must end with cursor restore"
        );
        assert_eq!(recorded.last().unwrap().snap.phase, HudPhase::Done);
        assert!(
            !text.contains("/home/"),
            "fixture must not contain host paths"
        );
    }

    // ---- child process stderr/HUD integration tests -----------------------

    const HUD_CHILD_ENV: &str = "TELA_HUD_TEST_CHILD";

    fn child_command(mode: &str) -> std::process::Command {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["hud_stderr_child_helper", "--nocapture", "--test-threads=1"])
            .env(HUD_CHILD_ENV, mode)
            .env_remove("TELA_HUD_REPLAY_PATH")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        cmd
    }

    fn spawn_hud_child(mode: &str) -> std::process::Output {
        child_command(mode).output().expect("run HUD child")
    }

    fn hud_child_logs() {
        use std::io::Write as _;
        let mut hud = VideoHud::open(replay_config());
        eprintln!("HUD_DIAG_NORMAL_SENTINEL after open");
        eprintln!("HUD_DIAG_WARNING_SENTINEL warning path");
        eprintln!("HUD_DIAG_ERROR_SENTINEL error path");
        {
            let mut err = std::io::stderr().lock();
            err.write_all(b"HUD_DIAG_SPLIT_").unwrap();
            err.write_all(b"LINE_SENTINEL\n").unwrap();
        }
        println!("\n{{\"hud_child_stdout\":true}}");
        hud.plan(replay_plan());
        hud.step_done(
            1,
            6,
            0.99,
            &synthetic_latent(80, 46, 0.5),
            Duration::from_millis(900),
        );
        std::thread::sleep(Duration::from_millis(150));
        eprintln!("HUD_DIAG_DURING_SAMPLE_SENTINEL");
        std::thread::sleep(Duration::from_millis(80));
        hud.sample_done(Duration::from_secs(3));
        std::thread::sleep(Duration::from_millis(120));
        eprintln!("HUD_DIAG_DURING_DECODE_SENTINEL");
        std::thread::sleep(Duration::from_millis(60));
        hud.finish_success();
        eprintln!("HUD_DIAG_AFTER_FINISH_SENTINEL");
    }

    fn hud_child_abort() {
        let mut hud = VideoHud::open(replay_config());
        hud.plan(replay_plan());
        hud.step_done(
            1,
            6,
            0.99,
            &synthetic_latent(80, 46, 0.4),
            Duration::from_millis(300),
        );
        std::thread::sleep(Duration::from_millis(120));
        eprintln!("HUD_DIAG_BEFORE_ABORT_SENTINEL");
        hud.abort();
        eprintln!("HUD_DIAG_AFTER_ABORT_SENTINEL");
    }

    fn hud_child_error() {
        let result: std::result::Result<(), String> = {
            let hud = VideoHud::open(replay_config());
            hud.plan(replay_plan());
            hud.step_done(
                1,
                6,
                0.99,
                &synthetic_latent(80, 46, 0.4),
                Duration::from_millis(300),
            );
            std::thread::sleep(Duration::from_millis(120));
            eprintln!("HUD_DIAG_ERROR_PATH_SENTINEL");
            Err("HUD_DIAG_RETURN_ERR_SENTINEL".to_string())
        };
        eprintln!("HUD_DIAG_AFTER_ERROR_RESTORE_SENTINEL");
        result.unwrap();
    }

    fn hud_child_panic() {
        let hud = VideoHud::open(replay_config());
        hud.plan(replay_plan());
        hud.step_done(
            1,
            6,
            0.99,
            &synthetic_latent(80, 46, 0.4),
            Duration::from_millis(300),
        );
        std::thread::sleep(Duration::from_millis(120));
        eprintln!("HUD_DIAG_PANIC_START_SENTINEL");
        panic!("HUD_DIAG_PANIC_SENTINEL");
    }

    #[cfg(unix)]
    fn hud_child_cancel() {
        let hud = VideoHud::open(replay_config());
        hud.plan(replay_plan());
        hud.step_done(
            1,
            6,
            0.99,
            &synthetic_latent(80, 46, 0.4),
            Duration::from_millis(300),
        );
        std::thread::sleep(Duration::from_millis(120));
        eprintln!("HUD_DIAG_CANCEL_READY_SENTINEL");
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    #[test]
    fn hud_stderr_child_helper() {
        let Ok(mode) = std::env::var(HUD_CHILD_ENV) else {
            return;
        };
        match mode.as_str() {
            "logs" => hud_child_logs(),
            "abort" => hud_child_abort(),
            "error" => hud_child_error(),
            "panic" => hud_child_panic(),
            #[cfg(unix)]
            "cancel" => hud_child_cancel(),
            other => panic!("unknown HUD child mode {other}"),
        }
    }

    fn assert_standalone_log_line(stderr: &str, line: &str) {
        assert!(stderr.contains(line), "missing log line {line:?}");
        for raw in stderr.split(['\n', '\r']) {
            if raw.contains(line) {
                let visible = strip_ansi(raw);
                assert_eq!(
                    visible.trim_end(),
                    line,
                    "log line mixed into HUD output: {raw:?}"
                );
            }
        }
    }

    #[test]
    fn hud_preserves_logs_without_polluting_hud_or_stdout() {
        let out = spawn_hud_child("logs");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "child failed: {}\nstderr tail: {}",
            out.status,
            &stderr[stderr.len().saturating_sub(800)..]
        );
        let ordered = [
            "HUD_DIAG_NORMAL_SENTINEL after open",
            "HUD_DIAG_WARNING_SENTINEL warning path",
            "HUD_DIAG_ERROR_SENTINEL error path",
            "HUD_DIAG_SPLIT_LINE_SENTINEL",
            "HUD_DIAG_DURING_SAMPLE_SENTINEL",
            "HUD_DIAG_DURING_DECODE_SENTINEL",
            "HUD_DIAG_AFTER_FINISH_SENTINEL",
        ];
        for line in ordered {
            assert_standalone_log_line(&stderr, line);
        }
        let positions: Vec<usize> = ordered
            .iter()
            .map(|line| stderr.find(line).unwrap())
            .collect();
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "log order changed: {positions:?}"
        );
        // The status line is restored after a log arrives while loading.
        let split_end = positions[3] + ordered[3].len();
        assert!(
            stderr[split_end..].contains("loading"),
            "status line was not restored after an early log"
        );
        // Logs during a drawn frame erase the HUD, print the log, and redraw.
        let rows = fit_preview_grid(80, 46, 80, 24, 1.0).rows as usize;
        let erase = format!("\x1b[{rows}A\r\x1b[J");
        for idx in [4usize, 5] {
            let line = ordered[idx];
            let pos = positions[idx];
            assert!(
                stderr[..pos].ends_with(&erase),
                "log {line:?} did not erase HUD first: {:?}",
                &stderr[pos.saturating_sub(40)..pos]
            );
            let after = &stderr[pos..];
            let newline = after.find('\n').expect("log line newline");
            assert!(
                after[newline + 1..].starts_with("\x1b[?25l"),
                "HUD frame was not redrawn after log {line:?}"
            );
        }
        assert!(
            stderr.contains("done 6/6") && stderr.contains("✓ studio_replay.mp4"),
            "final HUD frame missing"
        );
        let show = stderr.rfind("\x1b[?25h").expect("cursor restore missing");
        assert!(
            show < positions[6],
            "cursor was not restored before the post-finish log"
        );
        assert!(
            !stdout.as_bytes().contains(&0x1b),
            "HUD polluted stdout with ANSI bytes"
        );
        assert!(
            stdout
                .lines()
                .any(|line| line.trim() == "{\"hud_child_stdout\":true}"),
            "stdout JSON line missing: {stdout:?}"
        );
    }

    #[test]
    fn hud_abort_and_drop_restore_fd_and_cursor() {
        let out = spawn_hud_child("abort");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "abort child failed: {stderr}");
        assert_standalone_log_line(&stderr, "HUD_DIAG_BEFORE_ABORT_SENTINEL");
        assert_standalone_log_line(&stderr, "HUD_DIAG_AFTER_ABORT_SENTINEL");
        assert!(stderr.contains("\x1b[?25h"), "cursor restore missing");
        assert!(!stderr.contains('✓'), "abort drew a success frame");
        assert!(!stderr.contains("done 6/6"), "abort claimed completion");

        let out = spawn_hud_child("error");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "error child unexpectedly succeeded");
        assert_standalone_log_line(&stderr, "HUD_DIAG_ERROR_PATH_SENTINEL");
        assert_standalone_log_line(&stderr, "HUD_DIAG_AFTER_ERROR_RESTORE_SENTINEL");
        assert!(
            stderr.contains("\x1b[?25h"),
            "error path did not restore cursor"
        );
        assert!(!stderr.contains('✓'), "error path drew a success frame");
        assert!(
            !stderr.contains("done 6/6"),
            "error path claimed completion"
        );

        let out = spawn_hud_child("panic");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "panic child unexpectedly succeeded");
        assert!(stderr.contains("HUD_DIAG_PANIC_START_SENTINEL"));
        assert!(stderr.contains("HUD_DIAG_PANIC_SENTINEL"));
        assert!(
            stderr.contains("\x1b[?25h"),
            "panic path did not restore cursor"
        );
        assert!(!stderr.contains('✓'), "panic path drew a success frame");
    }

    #[test]
    #[cfg(unix)]
    fn hud_sigint_restores_cursor_and_cleans_up() {
        use std::io::Read as _;
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        let mut cmd = child_command("cancel");
        cmd.stdout(std::process::Stdio::null());
        let mut child = cmd.spawn().expect("spawn cancel child");
        let pid = child.id() as i32;
        let mut stderr = child.stderr.take().unwrap();
        let marker = b"HUD_DIAG_CANCEL_READY_SENTINEL";
        let reader = std::thread::spawn(move || {
            let mut all = Vec::new();
            let mut buf = [0u8; 4096];
            let mut sent = false;
            loop {
                match stderr.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        all.extend_from_slice(&buf[..n]);
                        if !sent && all.windows(marker.len()).any(|w| w == marker) {
                            sent = true;
                            unsafe {
                                kill(pid, 2);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            all
        });
        let status = child.wait().expect("wait cancel child");
        let bytes = reader.join().unwrap();
        let stderr = String::from_utf8_lossy(&bytes).into_owned();
        assert_eq!(
            status.code(),
            Some(130),
            "unexpected status {status}: {stderr}"
        );
        assert!(stderr.contains("HUD_DIAG_CANCEL_READY_SENTINEL"));
        assert!(
            stderr.contains("\x1b[?25h"),
            "SIGINT did not restore cursor"
        );
        assert!(!stderr.contains('✓'), "cancelled run drew a success frame");
        assert!(
            !stderr.contains("done 6/6"),
            "cancelled run claimed completion"
        );
    }
}
