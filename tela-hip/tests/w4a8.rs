//! W4A8 -> int8 bridge: the device kernel must match ComfyUI's reference conversion
//! (dequantize `codebook * s_channel * s_rel`, then per-row symmetric int8).

use tela_hip::DeviceScratch;
use tela_hip::GpuConvRotWeights;

fn e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if sign == 1 { -v } else { v }
}

fn lcg(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s
    }
}

#[test]
fn w4a8_bridge_matches_the_host_reference() {
    let mut rnd = lcg(12345);
    let (n, k, group) = (12usize, 128usize, 16usize);
    let num_groups = k / group;

    let codebook: Vec<f32> = (0..16).map(|i| -1.0 + 0.13 * i as f32).collect();
    let s_channel: Vec<f32> = (0..n).map(|_| 0.5 + (rnd() % 100) as f32 / 200.0).collect();
    let s_rel: Vec<u8> = (0..n * num_groups).map(|_| (rnd() % 256) as u8).collect();
    let packed: Vec<i8> = (0..n * k / 2).map(|_| (rnd() % 256) as u8 as i8).collect();

    // Host reference: dequantize to f32, then amax/127 with round-half-to-even.
    let mut want = vec![0i8; n * k];
    let mut want_scale = vec![0f32; n];
    for j in 0..n {
        let mut vals = vec![0f32; k];
        let mut amax = 0f32;
        for t in 0..k {
            let byte = packed[j * (k / 2) + t / 2] as u8;
            let code = if t % 2 == 0 { byte & 0xF } else { byte >> 4 } as usize;
            let v = codebook[code] * s_channel[j] * e4m3_to_f32(s_rel[j * num_groups + t / group]);
            vals[t] = v;
            amax = amax.max(v.abs());
        }
        let scale = amax.max(1e-30) / 127.0;
        want_scale[j] = scale;
        for t in 0..k {
            let r = (vals[t] / scale).round_ties_even().clamp(-127.0, 127.0);
            want[j * k + t] = r as i8;
        }
    }

    let w = GpuConvRotWeights::from_w4a8(
        &packed,
        &codebook,
        &s_channel,
        &s_rel,
        n,
        k,
        group,
        DeviceScratch::new(),
    )
    .unwrap();
    let mut got = vec![0i8; n * k];
    w.codes_buf().download(&mut got).unwrap();

    for j in 0..n {
        assert!(
            (w.scale[j] - want_scale[j]).abs() <= 1e-6 * want_scale[j],
            "row {j} scale {} vs {}",
            w.scale[j],
            want_scale[j]
        );
    }
    let mut worst = 0i32;
    for (a, b) in got.iter().zip(&want) {
        worst = worst.max((*a as i32 - *b as i32).abs());
    }
    println!("w4a8 bridge: max code diff {worst}");
    assert!(worst <= 1, "max code diff {worst}");
}
