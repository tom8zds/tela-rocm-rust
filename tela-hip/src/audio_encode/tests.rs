use super::*;

// Positive half (including the center) of the unit impulse response from
// native/src/models/common/resample.cpp:15-58, count 15, L[7]=1, 32k -> 32k.
// Allow 1e-7 absolute for platform sinf/cosf differences (one FP32 ulp near 1).
const IMPULSE: [f32; 8] = [
    0.99,
    0.0093415985,
    -0.007540225,
    0.0050710216,
    -0.0025844106,
    0.0007337749,
    -2.452603e-6,
    4.786712e-24,
];

#[test]
fn remake_filters_only_valid_stereo_before_padding() {
    // Internal video frames, valid pairs, encoder steps, DiT ticks. A 120-frame
    // delivery uses all 124 internal frames of guide audio.
    for (frames, valid, steps, ticks) in [
        (22, 29333, 39, 37),
        (39, 52000, 67, 65),
        (124, 165333, 209, 207),
    ] {
        let width = steps * 800;
        let mut pcm = vec![0.; 2 * valid];
        pcm[..2].copy_from_slice(&[-0.25, 0.75]);
        pcm[2 * valid - 2..].copy_from_slice(&[1., -0.5]);
        let original = pcm.clone();

        // Reproduce the former caller: extend the input before filtering.
        let mut padded = pcm.clone();
        padded.resize(2 * width, 0.);
        let old = wave(&padded, steps_for(padded.len(), ticks).unwrap()).unwrap();
        for (s, row) in old.chunks_exact(width).enumerate() {
            let peak = row[valid..].iter().map(|x| x.abs()).fold(0., f32::max);
            eprintln!("frames={frames} stream={s} old_padding_max_abs={peak:e}");
            assert!((peak - IMPULSE[1] * original[2 * valid - 2 + s].abs()).abs() <= 1e-7);
        }

        let actual = remake_wave(&pcm, steps, ticks).unwrap();
        assert_eq!(pcm, original);
        assert_eq!(actual.len(), 2 * width);
        for (s, row) in actual.chunks_exact(width).enumerate() {
            // Superpose the two native impulse responses within the guide,
            // independently of the production tap generation and indexing.
            let mut expected = vec![0.; valid];
            for (i, tap) in IMPULSE.iter().enumerate() {
                expected[i] = original[s] * tap;
                expected[valid - 1 - i] = original[2 * valid - 2 + s] * tap;
            }
            let peak = row[..valid]
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            eprintln!("frames={frames} stream={s} valid_max_abs={peak:e}");
            assert!(peak <= 1e-7);
            assert!(row[valid..].iter().all(|v| v.to_bits() == 0));
        }
    }
}

#[test]
fn final_silent_pair_is_part_of_the_guide() {
    let mut pcm = vec![0.; 1600];
    pcm[1596..1598].copy_from_slice(&[1., -0.5]);
    let complete = wave(&pcm, steps_for(pcm.len(), 2).unwrap()).unwrap();
    let extended = remake_wave(&pcm, 2, 1).unwrap();
    for (s, row) in extended.as_chunks::<1600>().0.iter().enumerate() {
        assert_eq!(&row[..800], &complete[s * 800..(s + 1) * 800]);
        assert!((row[799] - pcm[1596 + s] * IMPULSE[1]).abs() <= 1e-7);
        assert!(row[800..].iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn invalid_remake_lengths_and_samples() {
    let pcm = [0.; 1602];
    for (len, steps, ticks) in [
        (0, 1, 1),
        (1599, 1, 1),
        (1602, 1, 1),
        (1600, 0, 1),
        (1600, MAX_STEPS + 1, 1),
        (1600, usize::MAX / 800 + 1, 1),
        (1600, usize::MAX, 1),
        (1600, 1, 0),
        (1600, 1, 2),
        (1600, 1, usize::MAX),
    ] {
        assert!(remake_wave(&pcm[..len], steps, ticks).is_err());
    }
    assert!(remake_wave(&pcm[..1600], 1, 1).is_ok());
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut pcm = pcm;
        pcm[1601] = bad;
        assert!(remake_wave(&pcm, 2, 1).is_err());
    }
    let mut pcm = pcm;
    pcm[1596..].fill(f32::MAX);
    assert!(remake_wave(&pcm, 2, 1).is_err());
}

#[test]
fn stereo_impulses_and_partial_step_filter_boundary() {
    // Right impulse is in the partial step, one frame past the crop.
    let mut pcm = vec![0.; 2 * 817];
    pcm[0] = 1.;
    pcm[2 * 800 + 1] = -0.5;
    let y = wave(&pcm, steps_for(pcm.len(), 1).unwrap()).unwrap();
    assert_eq!(y.len(), 1600);
    let mut peak = 0f32;
    for t in 0..800 {
        let left = IMPULSE.get(t).copied().unwrap_or_default();
        let right = -0.5 * IMPULSE.get(800 - t).copied().unwrap_or_default();
        peak = peak
            .max((y[t] - left).abs())
            .max((y[800 + t] - right).abs());
    }
    eprintln!("resample impulse max_abs={peak:e}");
    assert!(peak <= 1e-7);
    let mut swapped = pcm;
    for frame in swapped.as_chunks_mut::<2>().0 {
        frame.swap(0, 1);
    }
    let swapped = wave(&swapped, 1).unwrap();
    assert_eq!(swapped[..800], y[800..]);
    assert_eq!(swapped[800..], y[..800]);
}

#[test]
fn complete_steps_and_invalid_lengths() {
    for len in [0, 2, 1598, 1599, 1601, usize::MAX - 1, usize::MAX] {
        assert!(steps_for(len, 1).is_err());
    }
    for ticks in [
        0,
        i32::MAX as usize / 800 + 1,
        usize::MAX / 64 + 1,
        usize::MAX,
    ] {
        assert!(steps_for(1600, ticks).is_err());
    }
    for (frames, steps) in [
        (800, 1),
        (1599, 1),
        (1600, 2),
        (1601, 2),
        (800 * 15872, 15872),
    ] {
        assert_eq!(steps_for(2 * frames, 3).unwrap(), steps);
    }
    assert!(steps_for(1600 * 15873, 1).is_err());
}

#[test]
fn full_sequence_chunk_context() {
    assert_eq!(chunks(224).collect::<Vec<_>>(), [(0, 224, 0, 224)]);
    assert_eq!(
        chunks(225).collect::<Vec<_>>(),
        [(0, 200, 0, 212), (200, 225, 188, 225)]
    );
    assert_eq!(
        chunks(401).collect::<Vec<_>>(),
        [(0, 200, 0, 212), (200, 400, 188, 401), (400, 401, 388, 401)]
    );
    for n in [1, 200, 224, 225, 412, 600, 2400] {
        let mut next = 0;
        for (start, end, lo, hi) in chunks(n) {
            assert_eq!(start, next);
            assert_eq!(start - lo, start.min(12));
            assert_eq!(hi - end, (n - end).min(12));
            assert!(hi - lo <= 224);
            next = end;
        }
        assert_eq!(next, n);
    }
}

#[test]
fn feature_stream_time_normalization_crop_pad() {
    // Build the two matrices in time-major order, then check the inverse
    // decoder index (audio_decode.hip:5-7) at every channel and every tick.
    let mean: Vec<f32> = (0..32).map(|c| c as f32 - 16.).collect();
    let stddev: Vec<f32> = (1..=32).map(|c| c as f32).collect();
    let z: Vec<f32> = (0..192).map(|i| i as f32 - 96.).collect();
    for ticks in [1, 2, 3, 5] {
        let y = normalize(&z, &mean, &stddev, 3, ticks).unwrap();
        assert_eq!(y.len(), 64 * ticks);
        for (row, values) in y.chunks_exact(ticks).enumerate() {
            let c = row / 2;
            for (t, &value) in values.iter().enumerate() {
                let expected = if t < 3 {
                    let x = (row % 2 * 96 + 32 * t) as f32 - 80.;
                    x / (c + 1) as f32
                } else {
                    0.
                };
                assert_eq!(value, expected);
            }
        }
    }
}

#[test]
fn reject_nonfinite_even_outside_keep_range() {
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut pcm = vec![0.; 1620];
        pcm[1619] = bad;
        assert!(wave(&pcm, 1).is_err());
        let mut z = [0.; 128];
        z[127] = bad;
        assert!(normalize(&z, &[0.; 32], &[1.; 32], 2, 1).is_err());
    }
    assert!(normalize(&[f32::MAX; 64], &[0.; 32], &[0.5; 32], 1, 1).is_err());
}

#[test]
fn invalid_mapped_weights_fail_before_hip() {
    use std::io::Write;
    let path = std::env::current_exe()
        .unwrap()
        .with_file_name(format!("audio-invalid-{}.bin", std::process::id()));
    for (dtype, dims, size, value, reason) in [
        ("F32", "[1,32]", 128, 1., "expected FP32"),
        ("F16", "[32]", 64, 1., "expected FP32"),
        ("F32", "[32]", 124, 1., "expected FP32"),
        ("F32", "[32]", 128, f32::NAN, "nonfinite"),
        ("F32", "[32]", 128, -0.1, "positive"),
        ("F32", "[32]", 128, 0., "positive"),
        ("F32", "[32]", 128, 1., "encoder.block.0.weight"),
    ] {
        let header = format!(
            r#"{{"latents_mean":{{"shape":[32],"dtype":"F32","data_offsets":[0,128]}},"latents_std":{{"shape":{dims},"dtype":"{dtype}","data_offsets":[128,{}]}}}}"#,
            128 + size
        );
        {
            let mut file = std::fs::File::create_new(&path).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(header.as_bytes()).unwrap();
            file.write_all(&[0; 128]).unwrap();
            file.write_all(&value.to_le_bytes().repeat(32)).unwrap();
        }
        let st = MappedSafeTensors::open(&path).unwrap();
        let error = encode(&st, &[0.; 1600], 1).unwrap_err();
        let remake_error = encode_remake(&st, &[0.; 1602], 2, 1).unwrap_err();
        drop(st);
        std::fs::remove_file(&path).unwrap();
        assert!(error.contains(reason), "{error}");
        assert!(remake_error.contains(reason), "{remake_error}");
    }
}

mod oracle;

fn target_model() -> MappedSafeTensors {
    assert_eq!(std::env::var("TELA_GPU").as_deref(), Ok("1"));
    assert_eq!(env!("TELA_COMPILED_ARCH"), "gfx1100");
    let devices = crate::visible_devices().unwrap();
    assert_eq!(devices[0].arch, "gfx1100");
    crate::select_device(0).unwrap();
    MappedSafeTensors::open(std::env::var_os("H3_AUDIO_VAE").expect("set H3_AUDIO_VAE")).unwrap()
}

// The three complete steps exercise causal pooling; the unequal stereo tones,
// edge impulses and partial fourth step also expose stream/crop errors.
#[test]
#[ignore = "requires exclusive gfx1100, TELA_GPU=1 and H3_AUDIO_VAE"]
fn gfx1100_known_stereo_vs_fp64() {
    let st = target_model();
    let mut pcm = Vec::new();
    for i in 0..2417 {
        let phase = i as f32 * std::f32::consts::TAU / 32000.;
        pcm.extend([0.18 * (440. * phase).sin(), -0.11 * (713. * phase).cos()]);
    }
    pcm[0] = 0.75;
    pcm[2 * 799 + 1] = -0.7;
    pcm[2 * 2400] = -0.5;
    let start = std::time::Instant::now();
    let reference = [oracle::stream(&st, &pcm, 0), oracle::stream(&st, &pcm, 1)];
    eprintln!("FP64 reference {:?}", start.elapsed());
    assert_ne!(reference[0], reference[1]);
    for ticks in [4, 2] {
        let start = std::time::Instant::now();
        let actual = encode(&st, &pcm, ticks).unwrap();
        eprintln!("HIP encode ticks={ticks} {:?}", start.elapsed());
        assert_eq!(actual.len(), 64 * ticks);
        assert!(actual.iter().all(|v| v.is_finite()));
        for (s, rows) in reference.iter().enumerate() {
            assert_eq!(rows.len(), 3);
            let (mut peak, mut diff, mut power) = (0f64, 0., 0.);
            for (c, channel) in actual.chunks_exact(ticks).skip(s).step_by(2).enumerate() {
                for (t, &sample) in channel.iter().enumerate() {
                    if t >= 3 {
                        assert_eq!(sample, 0.);
                        continue;
                    }
                    let expected = rows[t][c];
                    assert!(expected.is_finite());
                    let delta = f64::from(sample) - expected;
                    peak = peak.max(delta.abs());
                    diff += delta * delta;
                    power += expected * expected;
                }
            }
            let rel_l2 = (diff / power).sqrt();
            eprintln!("ticks={ticks} stream={s} max_abs={peak:e} rel_l2={rel_l2:e}");
            // FP32 dot products up to 10240 terms plus Snake vs FP64. Bound
            // local outliers as well as aggregate relative error (the latter
            // follows native/tests/l1/audio_vae_encode.cpp:204-207).
            assert!(peak <= 3e-4 && rel_l2 < 1e-4);
        }
    }
}

// native/tests/l1/audio_vae_encode.cpp:175-207. Compare across the first
// chunk seam and verify that step 199 actually sees the following sound.
#[test]
#[ignore = "requires exclusive gfx1100, TELA_GPU=1 and H3_AUDIO_VAE"]
fn gfx1100_chunk_seam() {
    let st = target_model();
    let mut pcm = Vec::with_capacity(400 * 1600);
    for i in 0..400 * 800 {
        let phase = (i % 32000) as f32 * std::f32::consts::TAU / 32000.;
        let hz = if i < 200 * 800 { 220. } else { 659. };
        pcm.extend([0.24 * (hz * phase).cos(), -0.17 * (2. * hz * phase).cos()]);
    }
    let run = |n| encode(&st, &pcm[..n * 1600], n).unwrap();
    let short = run(200);
    let single = run(224);
    let long = run(400);
    assert_eq!(long.len(), 64 * 400);
    assert!(long.iter().all(|x| x.is_finite()));
    let (mut diff, mut norm, mut peak) = (0., 0., 0f64);
    let (mut ctx, mut ctx_norm) = (0., 0.);
    for c in 0..64 {
        for t in 0..212 {
            let b = f64::from(single[c * 224 + t]);
            let delta = f64::from(long[c * 400 + t]) - b;
            diff += delta * delta;
            norm += b * b;
            peak = peak.max(delta.abs());
        }
        let b = f64::from(short[c * 200 + 199]);
        ctx += (f64::from(long[c * 400 + 199]) - b).powi(2);
        ctx_norm += b * b;
    }
    let seam = (diff / norm).sqrt();
    let halo = (ctx / ctx_norm).sqrt();
    eprintln!("seam max_abs={peak:e} rel_l2={seam:e} step199_halo_delta={halo:e}");
    assert!(seam < 1e-4);
    assert!(halo > 1e-2);
}

#[test]
fn ref2va_crop_offsets_filter_absolute_sample_indices_and_zero_fill() {
    let valid = 1700usize;
    let mut pcm = vec![0.; 2 * valid];
    for i in 0..valid {
        pcm[2 * i] = (i as f32 * 0.001).sin();
        pcm[2 * i + 1] = (i as f32 * -0.002).cos() * 0.5;
    }
    let full = wave_crop(&pcm, 0, 3).unwrap();
    // A 2-step crop starting at sample 100 uses absolute filter indices.
    let crop = wave_crop(&pcm, 100, 2).unwrap();
    for s in 0..2 {
        for i in 0..1600 {
            let absolute = 100 + i;
            let want = if absolute < valid {
                full[s * 2400 + absolute]
            } else {
                0.
            };
            assert!(
                (crop[s * 1600 + i] - want).abs() <= 1e-7,
                "s={s} i={i} abs={absolute} {} != {want}",
                crop[s * 1600 + i]
            );
        }
    }
    // Partial final step from reference offset: remainder is /2.
    let offset = (1700 % 800) / 2;
    let ref_crop = wave_crop(&pcm, offset, 2).unwrap();
    for s in 0..2 {
        for i in 0..1600 {
            let absolute = offset + i;
            let want = if absolute < valid {
                full[s * 2400 + absolute]
            } else {
                0.
            };
            assert!((ref_crop[s * 1600 + i] - want).abs() <= 1e-7);
        }
    }
    assert!(wave_crop(&[0.; 1001], 0, 1).is_err());
    assert!(wave_crop(&[f32::NAN; 1600], 0, 1).is_err());
    assert!(wave_crop(&[0.; 1600], usize::MAX, 1).is_err());
}

#[test]
fn ref2va_polyphase_matches_upstream_and_equal_rate_crop() {
    let valid = 1700usize;
    let mut pcm = vec![0.; 2 * valid];
    for i in 0..valid {
        pcm[2 * i] = (i as f32 * 0.001).sin();
        pcm[2 * i + 1] = (i as f32 * -0.002).cos() * 0.5;
    }
    let (wave, count) = resample_polyphase(&pcm, valid, 2, 32000, 2, 32000).unwrap();
    assert_eq!(count, valid);
    assert_eq!(wave.len(), 2 * valid);
    let filtered = wave_crop(&pcm, 0, 2).unwrap();
    for s in 0..2 {
        for i in 0..1600 {
            assert!(
                (wave[s * valid + i] - filtered[s * 1600 + i]).abs() <= 1e-7,
                "s={s} i={i}"
            );
        }
    }
    // 48 kHz -> 32 kHz uses gcd(48000, 32000) = 16000 (3:2).
    let frames = 1001usize;
    let mut hi = vec![0.; 2 * frames];
    for i in 0..frames {
        hi[2 * i] = (i as f32 * 0.01).sin();
        hi[2 * i + 1] = (i as f32 * 0.03).cos();
    }
    let (down, out_count) = resample_polyphase(&hi, frames, 2, 48000, 2, 32000).unwrap();
    assert_eq!(out_count, (2 * frames).div_ceil(3));
    assert_eq!(down.len(), 2 * out_count);
    assert!(down.iter().all(|v| v.is_finite()));
    // Mono is duplicated into both planar streams.
    let mono: Vec<f32> = (0..800).map(|i| (i as f32 * 0.01).sin()).collect();
    let (dup, n) = resample_polyphase(&mono, 800, 1, 48000, 2, 32000).unwrap();
    assert_eq!(n, 534);
    assert_eq!(&dup[..n], &dup[n..]);
    // 44.1 kHz -> 32 kHz: count = ceil(32000 * frames / 44100).
    let cd: Vec<f32> = vec![0.25; 2 * 441];
    let (_, n) = resample_polyphase(&cd, 441, 2, 44100, 2, 32000).unwrap();
    assert_eq!(n, 320);
    assert!(resample_polyphase(&[], 0, 2, 32000, 2, 32000).is_err());
    assert!(resample_polyphase(&cd, 441, 3, 44100, 2, 32000).is_err());
    assert!(resample_polyphase(&cd, 441, 2, 0, 2, 32000).is_err());
    assert!(resample_polyphase(&cd[..3], 441, 2, 44100, 2, 32000).is_err());
    let mut bad = cd;
    bad[0] = f32::NAN;
    assert!(resample_polyphase(&bad, 441, 2, 44100, 2, 32000).is_err());
}

#[test]
fn ref2va_wave_window_crops_and_zero_fills_exactly() {
    let count = 1000usize;
    let wave: Vec<f32> = (0..2 * count).map(|i| i as f32).collect();
    let full = wave_window(&wave, count, 0, 2).unwrap();
    for s in 0..2 {
        for i in 0..1600 {
            let want = if i < count {
                (s * count + i) as f32
            } else {
                0.
            };
            assert_eq!(full[s * 1600 + i], want);
        }
    }
    let offset = (count % 800) / 2;
    assert_eq!(offset, 100);
    let partial = wave_window(&wave, count, offset, 1).unwrap();
    for s in 0..2 {
        for i in 0..800 {
            let at = offset + i;
            let want = if at < count {
                (s * count + at) as f32
            } else {
                0.
            };
            assert_eq!(partial[s * 800 + i], want);
        }
    }
    assert!(wave_window(&[0.; 1001], count, 0, 1).is_err());
    assert!(wave_window(&vec![f32::NAN; 2 * count], count, 0, 1).is_err());
    assert!(wave_window(&wave, count, usize::MAX, 1).is_err());
}
