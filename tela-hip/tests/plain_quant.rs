//! Plain (unrotated) per-row int8 activation quantization, as used by the W4A8 path.

use tela_hip::{prepare_bf16_plain, DeviceBuffer};

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

#[test]
fn plain_quantize_matches_the_host() {
    let (m, k) = (3usize, 512usize);
    let x: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 201) as f32 - 100.0) / 13.0).collect();
    let xb: Vec<u16> = x.iter().map(|&v| bf16_bits(v)).collect();
    let d_x = DeviceBuffer::upload(&xb).unwrap();
    let mut d_q = DeviceBuffer::new(m * k).unwrap();
    let mut d_sx = DeviceBuffer::new(m * 4).unwrap();
    prepare_bf16_plain(&d_x, &mut d_q, &mut d_sx, m, k).unwrap();

    let mut q = vec![0i8; m * k];
    let mut sx = vec![0f32; m];
    d_q.download(&mut q).unwrap();
    d_sx.download(&mut sx).unwrap();

    for r in 0..m {
        let row: Vec<f32> = (0..k)
            .map(|t| {
                let b = xb[r * k + t];
                f32::from_bits((b as u32) << 16)
            })
            .collect();
        let amax = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let scale = amax / 127.0;
        assert!((sx[r] - scale).abs() <= 1e-6 * scale, "row {r} scale {} vs {scale}", sx[r]);
        for t in 0..k {
            let want = (row[t] / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            assert_eq!(q[r * k + t], want, "row {r} col {t}");
        }
    }
}
