use super::*;
use crate::dev_block::HEAD_DIM as D;
use tela_core::to_bf16;

fn bits(x: f32) -> u16 {
    (to_bf16(x).to_bits() >> 16) as u16
}
fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

// Round to binary16, including subnormals. Test inputs are in the finite range.
fn half(x: f32) -> f32 {
    let exponent = ((x.abs().to_bits() >> 23) as i32 - 127).max(-14);
    let step = 2f32.powi(exponent - 10);
    (x / step).round_ties_even() * step
}

struct Inputs {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
}

fn fixture(t: usize) -> Inputs {
    let mut state = 17u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 24) as f32 * 2. - 255.) / 256.
    };
    let n = t * INNER;
    Inputs {
        q: (0..n)
            .map(|i| bits(if i % D == 0 { 1. } else { random() }))
            .collect(),
        // Different DC components per channel exercise K centering.
        k: (0..n)
            .map(|i| bits(random() + (i % D % 9) as f32 - 4.))
            .collect(),
        v: (0..n).map(|_| bits(2. * random())).collect(),
    }
}

// Deliberately scalar, row-major CPU oracle. Unlike device storage, leave the
// head dimension interleaved and unpack each scale at its actual row index.
struct Packed {
    codes: Vec<i8>,
    scales: Vec<f32>,
}
fn pack(data: &[u16], is_q: bool) -> Packed {
    let t = data.len() / INNER;
    let group = if is_q { 32 } else { 16 };
    let factor = if is_q {
        (1. / (D as f64).sqrt()) as f32 * std::f32::consts::LOG2_E
    } else {
        1.
    };
    let mut mean = vec![0.; INNER];
    if !is_q {
        for row in data.as_chunks::<INNER>().0 {
            for (m, &k) in mean.iter_mut().zip(row) {
                *m += bf(k) as f64;
            }
        }
        for m in &mut mean {
            *m = to_bf16((*m / t as f64) as f32) as f64;
        }
    }
    let at = |i: usize| bf(data[i]) - mean[i % INNER] as f32;
    let mut codes = vec![0; data.len()];
    let mut scales = vec![0.; t * HEADS];
    for h in 0..HEADS {
        for start in (0..t).step_by(group) {
            let rows = start..(start + group).min(t);
            let index = |r| (r * HEADS + h) * D;
            let mut peak = 1e-7f32;
            for r in rows.clone() {
                for i in index(r)..index(r) + D {
                    peak = peak.max((at(i) * factor).abs());
                }
            }
            for r in rows {
                scales[r * HEADS + h] = peak / 127.;
                let offset = index(r);
                for (d, code) in codes[offset..offset + D].iter_mut().enumerate() {
                    *code = (at(offset + d) * ((127. / peak) * factor))
                        .round()
                        .clamp(-128., 127.) as i8;
                }
            }
        }
    }
    Packed { codes, scales }
}

// Independent FP64 softmax over the original BF16 values. No K centering,
// tile maxima, base-2 conversion or quantization shared with the CK oracle.
fn exact(x: &Inputs, row: usize, h: usize) -> [f64; D] {
    let base = (row * HEADS + h) * D;
    let mut scores = Vec::new();
    for k in x.k.as_chunks::<INNER>().0 {
        let mut dot = 0.;
        for d in 0..D {
            dot += bf(x.q[base + d]) as f64 * bf(k[h * D + d]) as f64;
        }
        scores.push(dot / (D as f64).sqrt());
    }
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    let mut out = [0.; D];
    for (score, v) in scores.into_iter().zip(x.v.as_chunks::<INNER>().0) {
        let p = (score - max).exp();
        sum += p;
        for d in 0..D {
            out[d] += p * bf(v[h * D + d]) as f64;
        }
    }
    out.map(|a| a / sum)
}

fn quantized(q: &Packed, k: &Packed, v: &[u16], row: usize, h: usize) -> [f64; D] {
    let mut sum = 0.;
    let mut acc = [0f32; D];
    let mut max = -3e38f32;
    let query = row * HEADS + h;
    let t = v.len() / INNER;
    for start in (0..t).step_by(16) {
        let mut scores = [0.; 16];
        let old = max;
        let width = 16.min(t - start);
        for (j, s) in scores[..width].iter_mut().enumerate() {
            let key = (start + j) * HEADS + h;
            let mut dot = 0i32;
            for d in 0..D {
                dot += i32::from(q.codes[query * D + d]) * i32::from(k.codes[key * D + d]);
            }
            *s = dot as f32 * (q.scales[query] * k.scales[key]);
            max = max.max(*s);
        }
        let alpha = (old - max).exp2();
        sum *= alpha;
        for a in &mut acc {
            *a *= alpha;
        }
        for (j, &s) in scores[..width].iter().enumerate() {
            let p = half((s - max).exp2());
            sum += p;
            let offset = ((start + j) * HEADS + h) * D;
            for d in 0..D {
                acc[d] += p * half(bf(v[offset + d]));
            }
        }
    }
    acc.map(|a| to_bf16(a / sum) as f64)
}

#[derive(Default)]
struct Error {
    max: f64,
    squared: f64,
    norm: f64,
    n: usize,
}
impl Error {
    fn add(&mut self, x: f64, y: f64) {
        assert!(x.is_finite() && y.is_finite());
        let diff = (x - y).abs();
        self.max = self.max.max(diff);
        self.squared += diff * diff;
        self.norm += y * y;
        self.n += 1;
    }
    fn check(&self, label: &str, same: bool) {
        let rmse = (self.squared / self.n as f64).sqrt();
        let rel = (self.squared / self.norm.max(1e-30)).sqrt();
        eprintln!(
            "{label} n={} max_abs={:.7} rmse={rmse:.7} rel_l2={rel:.7}",
            self.n, self.max
        );
        let (abs, rms, l2) = if same {
            (0.008, 0.0006, 0.004)
        } else {
            (0.04, 0.005, 0.03)
        };
        assert!(self.max <= abs && rmse <= rms && rel <= l2, "{label}");
    }
}

#[test]
fn scalar_oracles() {
    assert_eq!(half(2f32.powi(-25)), 0.);
    assert_eq!(half(1. + 2f32.powi(-11)), 1.);
    let mut x = fixture(33);
    let q = pack(&x.q, true);
    let k = pack(&x.k, false);
    let mut err = Error::default();
    for row in 0..33 {
        for h in [0, 1, 55] {
            for (a, b) in quantized(&q, &k, &x.v, row, h)
                .into_iter()
                .zip(exact(&x, row, h))
            {
                err.add(a, b);
            }
        }
    }
    err.check("cpu vs fp64", false);
    x.k.fill(bits(4.));
    x.v.fill(bits(-2.));
    let k = pack(&x.k, false);
    assert!(k.codes.iter().all(|&i| i == 0));
    assert_eq!(quantized(&q, &k, &x.v, 32, 55), [-2.; D]);
    assert_eq!(exact(&x, 32, 55), [-2.; D]);
}

#[cfg(all(tela_gfx1030, target_os = "linux"))]
mod device {
    use super::*;
    fn launch(x: &Inputs) -> Result<Vec<u16>, String> {
        let rows = x.q.len() / INNER;
        let n = rows * INNER;
        let bytes = workspace_bytes(rows)?;
        let q = DeviceBuffer::upload(&x.q)?;
        let k = DeviceBuffer::upload(&x.k)?;
        let v = DeviceBuffer::upload(&x.v)?;
        let mut first = None;
        for poison in [0x7fu8, 0xff] {
            let mut host = vec![poison; bytes + 256];
            let mut work = DeviceBuffer::upload(&host)?;
            let mut y = vec![(poison as u16) << 8 | 0xc1; n + 128];
            let mut out = DeviceBuffer::upload(&y)?;
            run(&q, &k, &v, &mut out, &mut work, rows)?;
            work.download(&mut host)?;
            out.download(&mut y)?;
            assert!(host[bytes..].iter().all(|&v| v == poison));
            assert!(y[n..].iter().all(|&v| v == (poison as u16) << 8 | 0xc1));
            assert!(y[..n].iter().all(|&v| bf(v).is_finite()));
            y.truncate(n);
            host.truncate(bytes);
            if let Some((a, b)) = &first {
                assert!(a == &y, "nonrepeatable or unwritten output");
                assert!(b == &host, "nonrepeatable or unwritten packed workspace");
            } else {
                first = Some((y, host));
            }
        }
        Ok(first.unwrap().0)
    }

    fn compare(t: usize) -> Result<(), String> {
        let x = fixture(t);
        let y = launch(&x)?;
        let mut baseline = DeviceBuffer::new(y.len() * 2)?;
        crate::device_attn(
            &DeviceBuffer::upload(&x.q)?,
            &DeviceBuffer::upload(&x.k)?,
            &DeviceBuffer::upload(&x.v)?,
            &mut baseline,
            t,
            HEADS,
            D,
            1. / (D as f32).sqrt(),
        )?;
        let mut original = vec![0u16; y.len()];
        baseline.download(&mut original)?;
        let mut legacy = Error::default();
        for (&a, &b) in y.iter().zip(&original) {
            legacy.add(bf(a) as f64, bf(b) as f64);
        }
        legacy.check(&format!("t={t} vs bf16"), false);
        let q = pack(&x.q, true);
        let k = pack(&x.k, false);
        let mut approx = Error::default();
        let mut same = Error::default();
        for r in 0..t {
            if t > 129 && ![0, 15, 16, 31, 32, 127, 128, t / 2, t - 2, t - 1].contains(&r) {
                continue;
            }
            for h in 0..HEADS {
                let reference = exact(&x, r, h);
                let ck = quantized(&q, &k, &x.v, r, h);
                for d in 0..D {
                    let a = bf(y[(r * HEADS + h) * D + d]) as f64;
                    approx.add(a, reference[d]);
                    same.add(a, ck[d]);
                }
            }
        }
        same.check(&format!("t={t} vs same"), true);
        approx.check(&format!("t={t} vs fp64"), false);
        Ok(())
    }

    // Keep this dispatch test separate from the device BF16 comparison so its
    // HIP shader trace must contain only the CK prepare, Q, K and PV launches.
    #[test]
    #[ignore = "requires idle Linux gfx1030 device 0"]
    fn image_dispatch() -> Result<(), String> {
        use crate::dev_block::{Attention, DevBlockScratch, ImagePlan};
        crate::select_device(0)?;
        let rows = 1025;
        let mode = Attention::KitchenRdna2;
        let x = fixture(rows);
        let q = pack(&x.q, true);
        let k = pack(&x.k, false);
        let mut err = Error::default();
        for compact in [false, true] {
            let mut plan = ImagePlan::new(rows, compact)?;
            if compact {
                plan = plan.chunk("64")?;
            }
            let mut s = DevBlockScratch::for_image(plan.for_attention(mode))?;
            s.kernels.attention = mode;
            s.q.write_slice(0, &x.q)?;
            s.k.write_slice(0, &x.k)?;
            s.v.write_slice(0, &x.v)?;
            s.attend()?;
            let mut y = vec![0u16; x.q.len()];
            s.attn.as_ref().unwrap().download(&mut y)?;
            for r in [0, rows - 1] {
                for h in 0..HEADS {
                    let reference = quantized(&q, &k, &x.v, r, h);
                    for d in 0..D {
                        err.add(bf(y[(r * HEADS + h) * D + d]) as f64, reference[d]);
                    }
                }
            }
        }
        err.check("H3 dispatch vs same", true);
        let mut wrong = DevBlockScratch::new(1)?;
        wrong.kernels.attention = mode;
        assert!(wrong.attend().unwrap_err().contains("workspace"));
        let mut video = DevBlockScratch::video(64)?;
        video.kernels.attention = mode;
        assert!(video.attend().unwrap_err().contains("workspace"));
        Ok(())
    }

    #[test]
    #[ignore = "requires idle Linux gfx1030 device 0"]
    fn h3_attention() -> Result<(), String> {
        crate::select_device(0)?;
        let mut x = fixture(17);
        x.q.fill(0);
        x.k.fill(0);
        x.v.fill(0);
        assert!(launch(&x)?.iter().all(|&v| bf(v) == 0.));
        x.q.fill(bits(1e12));
        x.k.fill(bits(-1e12));
        for (i, v) in x.v.iter_mut().enumerate() {
            *v = bits([-65280., -2., 2., 65280.][i % 4]);
        }
        assert!(launch(&x)? == x.v, "signed PV clipped");
        for (input, bad) in [
            (0, f32::NAN),
            (1, f32::INFINITY),
            (2, f32::NEG_INFINITY),
            (0, 1e34),
            (1, -1e34),
            (2, 65536.),
        ] {
            let mut invalid = fixture(17);
            let data = [&mut invalid.q, &mut invalid.k, &mut invalid.v];
            *data[input].last_mut().unwrap() = bits(bad);
            assert!(launch(&invalid).unwrap_err().contains("out-of-range"));
        }
        let b = DeviceBuffer::upload(&x.q)?;
        let mut out = DeviceBuffer::new(x.q.len() * 2)?;
        let mut work = DeviceBuffer::new(workspace_bytes(17)? - 1)?;
        assert!(run(&b, &b, &b, &mut out, &mut work, 17).is_err());
        let mut short = DeviceBuffer::new(INNER * 2 - 1)?;
        assert!(run(&b, &b, &b, &mut short, &mut work, 1).is_err());
        for t in [
            1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025, 2049,
        ] {
            compare(t)?;
        }
        Ok(())
    }
}
