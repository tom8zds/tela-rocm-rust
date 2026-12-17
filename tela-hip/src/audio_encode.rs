//! H3 Remake driving sound. Reference paths below are relative to
//! reference/tela/native/src/models, using the full implementation in h3/.
mod gpu;
mod weights;

use gpu::Signal;
use std::f32::consts::PI;
use tela_core::MappedSafeTensors;
use weights::Model;

type Result<T> = std::result::Result<T, String>;
const STEP: usize = 800;
const CORE: usize = 200;
const HALO: usize = 12;
// 64 KiB LDS on gfx1100, minus the query and reduction arrays. One FP32
// score per time step, independent of the number of output ticks.
const MAX_STEPS: usize = 65536 / 4 - 2 * 256;

fn check_lengths(len: usize, steps: usize, ticks: usize) -> Result<()> {
    if !len.is_multiple_of(2) {
        return Err("expected interleaved stereo PCM".into());
    }
    if steps == 0 {
        return Err("audio needs at least 800 stereo frames (25 ms)".into());
    }
    if len == 0 {
        return Err("empty stereo PCM".into());
    }
    if steps > MAX_STEPS {
        return Err(format!(
            "audio exceeds {MAX_STEPS} encoder steps on gfx1100"
        ));
    }
    if ticks == 0
        || ticks
            .checked_mul(STEP)
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return Err("invalid audio target length".into());
    }
    Ok(())
}

fn steps_for(len: usize, ticks: usize) -> Result<usize> {
    let steps = len / (2 * STEP);
    check_lengths(len, steps, ticks)?;
    Ok(steps)
}

fn remake_wave(pcm: &[f32], encoder_steps: usize, ticks: usize) -> Result<Vec<f32>> {
    check_lengths(pcm.len(), encoder_steps, ticks)?;
    // MAX_STEPS bounds the products here and in wave before allocation.
    if pcm.len() / 2 > encoder_steps * STEP || ticks > encoder_steps {
        return Err("Remake encoder steps must cover the guide PCM and output ticks".into());
    }
    wave(pcm, encoder_steps)
}

// codecs.cpp:118-126 also resamples 32 kHz input. Specialize the equal-rate
// polyphase filter (common/resample.cpp:20-55) to a single 15-tap phase.
// Keep the full input for taps across a partial-step crop. If the encoder
// extends past the guide, leave that context zero (audio_vae.cpp:103-110).
fn wave(pcm: &[f32], steps: usize) -> Result<Vec<f32>> {
    wave_crop(pcm, 0, steps)
}

/// Equal-rate polyphase filter for an arbitrary crop `[first_sample,
/// first_sample + steps*800)`. Samples past the source stay zero, matching
/// audio_vae encode reads beyond `wave.count`.
fn wave_crop(pcm: &[f32], first_sample: usize, steps: usize) -> Result<Vec<f32>> {
    if !pcm.len().is_multiple_of(2) {
        return Err("expected interleaved stereo PCM".into());
    }
    if pcm.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite stereo PCM".into());
    }
    let taps: [f32; 15] = std::array::from_fn(|j| {
        let t = ((j as f32 - 7.) * 0.99).clamp(-6., 6.);
        let window = (t * PI / 6. / 2.).cos().powi(2);
        let x = t * PI;
        let sinc = if x == 0. { 1. } else { x.sin() / x };
        sinc * (window * 0.99)
    });
    let valid = pcm.len() / 2;
    let frames = steps.checked_mul(STEP).ok_or("audio crop step overflow")?;
    let end = first_sample
        .checked_add(frames)
        .ok_or("audio crop sample overflow")?;
    let mut samples = vec![0.; frames * 2];
    let upper = end.min(valid);
    if first_sample < upper {
        for i in first_sample..upper {
            let local = i - first_sample;
            let mut lr = [0f64; 2];
            for (j, &tap) in taps.iter().enumerate() {
                let at = i + j;
                if at >= 7 && at - 7 < valid {
                    let k = 2 * (at - 7);
                    lr[0] += f64::from(tap) * f64::from(pcm[k]);
                    lr[1] += f64::from(tap) * f64::from(pcm[k + 1]);
                }
            }
            samples[local] = lr[0] as f32;
            samples[frames + local] = lr[1] as f32;
        }
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err("audio filter overflow".into());
    }
    Ok(samples)
}

// audio_vae.cpp:25-29,103-110,168-173. Convolutions see both sides of a
// seam. Attention sees the entire sequence even when ticks < steps.
fn chunks(steps: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    let single = steps <= CORE + 2 * HALO;
    let stride = if single { steps } else { CORE };
    (0..steps).step_by(stride).map(move |start| {
        let end = (start + stride).min(steps);
        (
            start,
            end,
            start.saturating_sub(HALO),
            (end + HALO).min(steps),
        )
    })
}

fn project(model: &Model<'_>, samples: &[f32], steps: usize) -> Result<Vec<f32>> {
    if steps <= CORE + 2 * HALO {
        return Signal::chunk(model, samples)?.head(model);
    }
    let mut encoded = Signal::empty(steps, 2048)?;
    for (start, end, lo, hi) in chunks(steps) {
        let mut part = Vec::with_capacity((hi - lo) * STEP * 2);
        for stream in samples.chunks_exact(steps * STEP) {
            part.extend_from_slice(&stream[lo * STEP..hi * STEP]);
        }
        let chunk = Signal::chunk(model, &part)?;
        encoded.copy_core(&chunk, start, start - lo, end - start)?;
    }
    encoded.head(model)
}

// h3/kernels/audio_vae_kernels.cu:79-85 followed by codecs.cpp:991-997.
// Check the entire normalized result, including values discarded by cropping.
fn normalize(
    z: &[f32],
    mean: &[f32],
    stddev: &[f32],
    steps: usize,
    ticks: usize,
) -> Result<Vec<f32>> {
    let mut latent = Vec::new();
    latent
        .try_reserve_exact(64 * ticks)
        .map_err(|e| format!("audio latent allocation: {e}"))?;
    latent.resize(64 * ticks, 0.);
    for (i, row) in z.as_chunks::<32>().0.iter().enumerate() {
        let (s, t) = (i / steps, i % steps);
        for c in 0..32 {
            let v = (row[c] - mean[c]) / stddev[c];
            if !v.is_finite() {
                return Err("nonfinite audio VAE latent".into());
            }
            if t < ticks {
                latent[(2 * c + s) * ticks + t] = v;
            }
        }
    }
    Ok(latent)
}

/// Encode duration-aligned, interleaved 32 kHz stereo FP32 PCM into contiguous
/// `[32, 2, ticks]` latents (feature, left/right, time), ready for H3 sampling.
/// The crop starts at zero and uses floor(frames / 800) complete steps.
/// After normalization each of the 64 rows is trimmed or right-padded with zeros.
/// Rejects incomplete stereo pairs, less than one step, nonfinite values,
/// invalid checkpoints and lengths outside the native sample or LDS limits.
pub fn encode(st: &MappedSafeTensors, pcm: &[f32], ticks: usize) -> Result<Vec<f32>> {
    let steps = steps_for(pcm.len(), ticks)?;
    let samples = wave(pcm, steps)?;
    encode_wave(st, &samples, steps, ticks)
}

/// Encode unpadded, interleaved 32 kHz stereo FP32 guide PCM for Remake.
/// Filter only the supplied pairs, then zero-fill to `encoder_steps * 800`
/// pairs for the full VAE. Keep the first `ticks` in each of the 64 rows.
/// Both the nonempty guide and the requested ticks must fit the encoder span.
pub fn encode_remake(
    st: &MappedSafeTensors,
    pcm: &[f32],
    encoder_steps: usize,
    ticks: usize,
) -> Result<Vec<f32>> {
    let samples = remake_wave(pcm, encoder_steps, ticks)?;
    encode_wave(st, &samples, encoder_steps, ticks)
}

/// Ref2VA target crop `{0, audio_t}` over the guide soundtrack waveform.
/// Source audio shorter than the crop is zero-filled by the VAE window.
pub fn encode_ref2va_target(
    st: &MappedSafeTensors,
    pcm: &[f32],
    steps: usize,
    ticks: usize,
) -> Result<Vec<f32>> {
    check_lengths(pcm.len(), steps, ticks)?;
    let samples = wave_crop(pcm, 0, steps)?;
    encode_wave(st, &samples, steps, ticks)
}

/// Ref2VA reference crop `{first_sample, steps}`. The full `steps` latent is
/// returned; callers transpose it with `reference_audio_rows`.
pub fn encode_ref2va_reference(
    st: &MappedSafeTensors,
    pcm: &[f32],
    first_sample: usize,
    steps: usize,
) -> Result<Vec<f32>> {
    check_lengths(pcm.len(), steps, steps)?;
    let samples = wave_crop(pcm, first_sample, steps)?;
    encode_wave(st, &samples, steps, steps)
}

/// Upstream common/resample.cpp equal/different-rate polyphase resampler.
/// Input is interleaved `frames * in_channels`; output is planar
/// `out_channels * count` with `count = ceil(out_rate * frames / in_rate)`.
pub fn resample_polyphase(
    pcm: &[f32],
    frames: usize,
    in_channels: usize,
    in_rate: usize,
    out_channels: usize,
    out_rate: usize,
) -> Result<(Vec<f32>, usize)> {
    if frames == 0
        || !(1..=2).contains(&in_channels)
        || !(1..=2).contains(&out_channels)
        || in_rate == 0
        || out_rate == 0
        || pcm.len()
            != frames
                .checked_mul(in_channels)
                .ok_or("audio input overflow")?
        || pcm.iter().any(|v| !v.is_finite())
    {
        return Err("invalid polyphase resample input".into());
    }
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    };
    let g = gcd(in_rate, out_rate);
    let orig = in_rate / g;
    let neu = out_rate / g;
    let lowpass = 6f32;
    let rolloff = 0.99f32;
    let min_rate = orig.min(neu) as f64;
    let base = (min_rate * f64::from(rolloff)) as f32;
    let width =
        (f64::from(lowpass) * orig as f64 / (min_rate * f64::from(rolloff))).ceil() as usize;
    let taps = width
        .checked_mul(2)
        .and_then(|w| w.checked_add(orig))
        .ok_or("polyphase tap overflow")?;
    let rows = neu.checked_mul(taps).ok_or("polyphase table overflow")?;
    let mut filters = vec![0f32; rows];
    for i in 0..neu {
        for j in 0..taps {
            let mut t = -(i as f32) / neu as f32 + (j as f32 - width as f32) / orig as f32;
            t = (t * base).clamp(-lowpass, lowpass);
            let window = (t * PI / lowpass / 2.).cos().powi(2);
            t *= PI;
            let sinc = if t == 0. { 1. } else { t.sin() / t };
            filters[i * taps + j] = sinc * (window * (base / orig as f32));
        }
    }
    let count = (neu as u128 * frames as u128)
        .checked_add(orig as u128 - 1)
        .ok_or("polyphase count overflow")?
        .checked_div(orig as u128)
        .ok_or("polyphase count overflow")?;
    let count = usize::try_from(count).map_err(|_| "polyphase count overflow")?;
    let mut out = vec![
        0f32;
        out_channels
            .checked_mul(count)
            .ok_or("polyphase output overflow")?
    ];
    for s in 0..out_channels {
        let source = s.min(in_channels - 1);
        for o in 0..count {
            let group = (o / neu) as i64;
            let row = &filters[(o % neu) * taps..(o % neu + 1) * taps];
            let mut sum = 0f64;
            for (j, &tap) in row.iter().enumerate() {
                let at = group * orig as i64 + j as i64 - width as i64;
                if at >= 0 && (at as usize) < frames {
                    sum += f64::from(tap) * f64::from(pcm[at as usize * in_channels + source]);
                }
            }
            out[s * count + o] = sum as f32;
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("polyphase resample overflow".into());
    }
    Ok((out, count))
}

/// Encode an already resampled 32 kHz planar stereo wave crop (upstream
/// audio_vae encode): copy the crop into a zero-filled `steps * 800` window.
fn wave_window(
    wave: &[f32],
    wave_count: usize,
    first_sample: usize,
    steps: usize,
) -> Result<Vec<f32>> {
    let len = wave_count
        .checked_mul(2)
        .ok_or("audio wave length overflow")?;
    if wave.len() != len || wave.iter().any(|v| !v.is_finite()) {
        return Err("invalid resampled Ref2VA wave".into());
    }
    let frames = steps.checked_mul(STEP).ok_or("audio crop step overflow")?;
    first_sample
        .checked_add(frames)
        .ok_or("audio crop sample overflow")?;
    let mut samples = vec![0f32; 2 * frames];
    for s in 0..2 {
        for i in 0..frames {
            let at = first_sample + i;
            if at < wave_count {
                samples[s * frames + i] = wave[s * wave_count + at];
            }
        }
    }
    Ok(samples)
}

pub fn encode_ref2va_wave(
    st: &MappedSafeTensors,
    wave: &[f32],
    wave_count: usize,
    first_sample: usize,
    steps: usize,
    ticks: usize,
) -> Result<Vec<f32>> {
    let len = wave_count
        .checked_mul(2)
        .ok_or("audio wave length overflow")?;
    check_lengths(len, steps, ticks)?;
    if ticks > steps {
        return Err("invalid resampled Ref2VA wave".into());
    }
    let samples = wave_window(wave, wave_count, first_sample, steps)?;
    encode_wave(st, &samples, steps, ticks)
}

fn encode_wave(
    st: &MappedSafeTensors,
    samples: &[f32],
    steps: usize,
    ticks: usize,
) -> Result<Vec<f32>> {
    let model = Model::load(st)?;
    let z = project(&model, samples, steps)?;
    normalize(&z, &model.mean, &model.stddev, steps, ticks)
}

#[cfg(test)]
mod tests;
